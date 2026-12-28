"""Separate planar and vertical arrival calibration for all 36 first items."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import STATION, as_array, dataset_reset
from full_shelf_recovery_probe import camera_stats, checked_catalog, matrix, settle_station
from probe_disturbance import StationHold
from probe_simulation import gpu_render_cpu_readback, open_scene
from verified_shelf_variant import SHA, VerifiedShelf


LIFT_MAX_M = .90
BOTTOM_RESERVE_M = .050
SECTION_HEIGHT_M = .060
MOUNT_FORWARD_M = 1.


def configure_lift(urdf):
    tree = ET.parse(urdf)
    joint = tree.find(".//joint[@name='torso_lift_joint']")
    limit = joint.find("limit")
    if joint.attrib["type"] != "prismatic" or joint.find("axis").attrib["xyz"] != "0 0 1":
        raise ValueError("lift is not the original vertical prismatic joint")
    if (float(limit.attrib["lower"]), float(limit.attrib["upper"])) != (0., .80):
        raise ValueError("expected the archived 0.80 m simulator joint")
    limit.set("upper", f"{LIFT_MAX_M:.5f}")
    tree.write(urdf, encoding="unicode")


def base_frame(shelf_world):
    horizontal = shelf_world[:3, 1].copy()
    if abs(horizontal[2]) > .00001:
        raise ValueError("shelf face not vertical")
    horizontal[2] = 0.
    horizontal /= np.linalg.norm(horizontal)
    return np.column_stack((horizontal, np.cross([0., 0., 1.], horizontal), [0., 0., 1.]))


def solve_arrival(anchor, forward_frame, mount_at_zero, desired, ground_z):
    world_offset = forward_frame @ (mount_at_zero + desired)
    base = np.r_[anchor[:2] - world_offset[:2], ground_z]
    lift = float(anchor[2] - ground_z - world_offset[2])
    return base, lift


def target_section(record):
    lower = np.asarray(record["collision_min_m"], dtype=float)
    upper = np.asarray(record["collision_max_m"], dtype=float)
    if upper[2] - lower[2] < SECTION_HEIGHT_M + .020:
        raise ValueError("shared 60 mm alignment landmark is outside a product body")
    return np.r_[.5 * (lower[:2] + upper[:2]), lower[2] + SECTION_HEIGHT_M]


def xyz_world(shelf, xyz):
    return shelf[:3, :3] @ xyz + shelf[:3, 3]


def verify_decoupling(anchor, frame, offsets, desired, ground):
    origin, z = solve_arrival(anchor, frame, offsets, desired, ground)
    at_other_height, higher = solve_arrival(anchor + [0., 0., .4], frame, offsets, desired, ground)
    at_other_xy, same_height = solve_arrival(anchor + [.23, -.08, 0.], frame, offsets, desired, ground)
    if not (np.array_equal(origin, at_other_height) and abs(higher - z - .4) < 1e-12
            and z == same_height and np.allclose(at_other_xy - origin, [.23, -.08, 0.])):
        raise ValueError("planar and vertical arrival changed one another")
    return dict(same_xy_base_shift_m=float(np.linalg.norm(origin - at_other_height)),
                same_xy_lift_delta_m=higher - z, same_height_lift_delta_m=same_height - z)


def run(assets, calibration, published_shelf, out):
    names, front, profiles = checked_catalog(assets, calibration)
    variant = VerifiedShelf(published_shelf, front)
    with gpu_render_cpu_readback(), open_scene(
            assets, None, out, "cuda:0", complete_shelf=True,
            prepare_scene=variant.stage, prepare_robot=configure_lift) as (env, _):
        b = env.unwrapped
        stock = b.actors["products"]
        if set(stock) != names:
            raise ValueError("full stock inventory changed")
        shelf = b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]
        s = matrix(shelf)
        robot = b.agent.robot
        links = {link.name: link for link in robot.get_links()}
        limits = {joint.name: (joint, as_array(joint.get_limits()).copy())
                  for joint in robot.get_active_joints() if joint.name in STATION}
        if not np.allclose(limits["torso_lift_joint"][1][0], [0., LIFT_MAX_M], atol=1e-6):
            raise ValueError("new lift travel does not match loaded physics joint")
        indices = {j.name: i for i, j in enumerate(robot.get_active_joints())}
        mount0 = np.linalg.solve(matrix(links["base_link"]), matrix(links["torso_lift_link"]))
        mount_offset = mount0[:3, 3] - [0., 0., as_array(robot.get_qpos())[0, indices["torso_lift_joint"]]]
        if not np.allclose(mount0[:3, :3], np.eye(3), atol=1e-5):
            raise ValueError("mount axis is not aligned with the base frame")
        forward = base_frame(s)
        q_base = Rotation.from_matrix(forward).as_quat()[[3, 0, 1, 2]].tolist()
        ground_values = {profile["base_world_xyz"][2] for profile in profiles.values()}
        if len(ground_values) != 1:
            raise ValueError("archive uses multiple floor heights")
        ground, = ground_values
        targets = {key: xyz_world(s, target_section(row)) for row, key in variant.front}
        lowest = min(point[2] for point in targets.values())
        desired = np.array([MOUNT_FORWARD_M, 0., lowest - ground - mount_offset[2] - BOTTOM_RESERVE_M])
        decoupling = verify_decoupling(next(iter(targets.values())), forward, mount_offset, desired, ground)

        # Let the published 2 mm asset spawn clearance settle, with the arm out of the rack.
        idle_profile = variant.profile("GenericRedWineBottle", profiles["GenericRedWineBottle"], s)
        idle_profile["base_world_xyz"] = (np.array(idle_profile["base_world_xyz"]) - .18 * s[:3, 1]).tolist()
        dataset_reset(env, idle_profile)
        idle = StationHold(env)
        for _ in range(60):
            idle.step()
        for joint, initial in limits.values():
            joint.set_limits(initial)
        settled = b.get_state_dict()
        rows = []
        for record, key in variant.front:
            anchor = targets[key]
            expected_base, lift = solve_arrival(anchor, forward, mount_offset, desired, ground)
            if not .045 <= lift <= LIFT_MAX_M - .045:
                raise ValueError(f"no feasible lift reserve at {key}")
            profile = dict(profiles[key], base_world_xyz=expected_base.tolist(),
                           base_world_quaternion_wxyz=q_base, lift_m=lift)
            row = dict(case=key, level=record["level"], column=record["column"], target_world_m=anchor.tolist(),
                       profile=profile)
            try:
                row["dataset_station"] = dataset_reset(env, profile)
                physics = settle_station(env, stock, shelf, 20)
                row["physics_hold"] = physics
                if not physics["passed"]:
                    raise ValueError("full-shelf collision or stock instability at the new arrival")
                mount = matrix(links["torso_lift_link"])
                reached = np.linalg.solve(mount, np.r_[anchor, 1.])[:3]
                drift = reached - desired
                row.update(measured_reference_in_mount_m=reached.tolist(),
                           alignment_error_m=drift.tolist())
                if np.max(np.abs(drift)) > .00025:
                    raise ValueError("mount-to-target alignment exceeds 0.25 mm")
                row["observations"] = camera_stats(b.get_obs())
                row["status"] = "aligned"
            except (ValueError, RuntimeError) as error:
                row.update(status="rejected", error=str(error))
            finally:
                for joint, initial in limits.values():
                    joint.set_limits(initial)
                b.set_state_dict(settled)
            rows.append(row)
            print("ARRIVAL", key, row["status"], row.get("error", ""), flush=True)
        summary = dict(source_shelf=str(variant.root), shelf_sha256=SHA["manifest.json"],
                       target_alignment_reference="nominal first-item XY center, 60 mm above the deck",
                       desired_in_mount_m=desired.tolist(), simulator_lift_range_m=[0., LIFT_MAX_M],
                       axis_decoupling=decoupling, verified=sum(r["status"] == "aligned" for r in rows),
                       rejected=[r for r in rows if r["status"] != "aligned"], poses=rows)
        (out / "aligned_stations.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "poses"}), flush=True)
        return not summary["rejected"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "calibration", "published-shelf", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    raise SystemExit(0 if run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True),
                               args.published_shelf.resolve(strict=True), args.out.resolve()) else 1)
