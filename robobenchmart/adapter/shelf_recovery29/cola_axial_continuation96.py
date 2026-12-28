"""Continue the verified low cola grasp along the observed bottle axis."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cola_replan_body_grasp import STATIONS
from cola_distinct_approach import DISTINCT_MAX_SAMPLES, DISTINCT_SLOWDOWN, checked_witness, plan_distinct
from cola_solver_comparison import SCENE_OPTIONS, verify_scene_config
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_recipe_close96 import fit_local_bypass_pose, pose_distance, require_recipe, run_close
from full_shelf_recovery_probe import matrix
from full_shelf_supported_departure import front_support_margin
from full_shelf_supported_transfer import carry_preview
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames


def retarget_grasp(plan_from_shelf, previous_package, current_package, old_tool):
    old_plan = plan_from_shelf @ previous_package
    new_plan = plan_from_shelf @ current_package
    return new_plan @ np.linalg.solve(old_plan, old_tool)


def retarget_seed_path(tip, initial_arm, target, limits):
    initial = tip(initial_arm)
    rotation = Rotation.from_matrix(target[:3, :3] @ initial[:3, :3].T).as_rotvec()
    step_count = max(2, int(np.ceil(np.rad2deg(np.linalg.norm(rotation)) / .75)),
                     int(np.ceil(np.linalg.norm(target[:3, 3] - initial[:3, 3]) / .0015)))
    cursor = initial_arm.copy()
    rows = []
    for u in np.linspace(0., 1., step_count + 1)[1:]:
        desired = initial.copy()
        desired[:3, :3] = Rotation.from_rotvec(u * rotation).as_matrix() @ initial[:3, :3]
        desired[:3, 3] = (1. - u) * initial[:3, 3] + u * target[:3, 3]
        low = np.maximum.reduce((cursor - .085, initial_arm - .27, limits[:, 0] + 1e-7))
        high = np.minimum.reduce((cursor + .085, initial_arm + .27, limits[:, 1] - 1e-7))
        arm, position, angle = fit_local_bypass_pose(tip, desired, np.clip(cursor, low, high), low, high)
        rows.append(dict(fraction=float(u), position_error_m=position, wrist_error_deg=angle))
        if position > .00025 or angle > .10:
            return None, rows
        cursor = arm
    return cursor, rows


def plan(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published,
         reference, original, witness, witness_receipt, lower_guard_pitch=None, style="ordinary",
         separated_staging=False, elbow_clearance=False, fresh_pose_retarget=False, numeric_ablation=None):
    frame = matrix(shelf)
    observation, _, points = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search,
                                                 model, connected_depth_refit=True, extend_lateral_refit=True)
    result = dict(status="axial_continuation_not_admitted", observation=observation, candidates=[],
                  approach_commands=0, closure_commands=0, independent_standing=False,
                  prior_approach_stop=witness_receipt)
    if numeric_ablation is not None:
        result["actual_physx_scene"] = verify_scene_config(hold, numeric_ablation)
    fit = observation.get("catalog_pose")
    if fit is None or points is None:
        return dict(result, reason="no current target pose")
    package = visual_matrix(fit)
    previous_package = np.asarray(reference["visual_pose_shelf"])
    shift, tilt = pose_distance(package, previous_package)
    check = SharedExitCheck(hold.env, target, frame, planner)
    seed = check.start.copy()
    arm_ids = check.indices
    translation_limit, tilt_limit = (.003, 5.) if fresh_pose_retarget else (.001, 1.5)
    if (shift > translation_limit or tilt > tilt_limit
            or np.max(abs(seed[arm_ids] - reference["measured_start_arm_rad"])) > .0015
            or np.max(abs(seed[check.jaws] - reference["measured_start_jaws_m"])) > .001):
        return dict(result, reason="fresh target or measured arm does not match the continuation reference",
                    visual_translation_m=shift, visual_rotation_deg=tilt)
    check.shelf_arm_frames = ShelfArmFrames(check, cell_from_verified_shelf(published, nominal))
    robot = check.pp
    fk = robot.pinocchio_model
    origin_arm = np.asarray(original["approach"]["arm_path_rad"][-1], dtype=float)
    limits = np.asarray(robot.joint_limits)[arm_ids]

    def tip(arm):
        q = seed.copy()
        q[arm_ids] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(robot.move_group_link_id).to_transformation_matrix()

    anchor = tip(origin_arm)
    if fresh_pose_retarget:
        anchor = retarget_grasp(check.scene.plan_from_slot, previous_package, package, anchor)
        seed_arm, steps = retarget_seed_path(tip, origin_arm, anchor, limits)
        result["live_grasp_retarget"] = dict(translation_m=shift, tilt_deg=tilt, original_plan_used_as_seed_only=True,
                                             seed_steps=steps)
        if seed_arm is None:
            return dict(result, reason="no continuous wrist inverse for the new visible package pose")
        origin_arm = seed_arm
    axis = check.scene.plan_from_slot[:3, :3] @ package[:3, 2]
    jaw_axis = np.linalg.solve(check.scene.plan_from_slot, anchor)[:3, 1]
    family = [package.copy() for _ in range(3)]
    family[1][:3, 3] += .001 * jaw_axis
    family[2][:3, 3] -= .001 * jaw_axis
    deck_mesh = published / "scene/shelf_metal_lateral_gap2.glb"
    deck_front = front_support_margin(deck_mesh, nominal[0, 2] + .004, fit)["deck_front_y_m"]
    home = np.eye(4)
    home[:3, 3] = np.r_[nominal.mean(axis=0)[:2], nominal[0, 2] + .004]
    dt = float(hold.env.control_timestep)
    cursor = origin_arm.copy()
    for offset in (.004, .008, .012, .016, .019):
        row = dict(axial_shift_m=offset, final_band_m=original["offset_m"] + offset)
        result["candidates"].append(row)
        desired = anchor.copy()
        desired[:3, 3] += offset * axis
        low = np.maximum(cursor - .12, limits[:, 0] + 1e-7)
        high = np.minimum(cursor + .12, limits[:, 1] - 1e-7)
        arm, pos, rot = fit_local_bypass_pose(tip, desired, np.clip(cursor, low, high), low, high)
        row.update(position_error_m=pos, wrist_error_deg=rot)
        if pos > .00025 or rot > .10:
            row["reason"] = "Cartesian continuation exceeded error bounds"
            break
        cursor = arm
        q = seed.copy()
        q[arm_ids] = arm
        radius = float(np.interp(model.z[-1] / 2. + row["final_band_m"], model.z, model.radius))
        try:
            require_arm_frames(check, arm, arm[None, :], row)
            pads = [check.pad_contact(pose, q, radius) for pose in family]
            row["bilateral_checks"] = pads
            row["approach"] = plan_distinct(check, tip, family, q, witness, dt, lower_guard_pitch=lower_guard_pitch,
                                            style=style, separated_staging=separated_staging,
                                            elbow_clearance=elbow_clearance)
            if row["approach"]["status"] != "open_approach_checked":
                continue
            outer_radius = float(model.radius.max())
            carry = carry_preview(check, package, q, pads[0], home, height=float(model.z[-1]), radius=outer_radius,
                                  aisle=(deck_front, float(model.z[-1]), outer_radius), reverse_return=True,
                                  free_return_yaw=True, axis_depth_extent=True, lateral_recenter=True,
                                  raise_during_withdrawal=True, left_post_clearance_m=-1.202,
                                  search_retreat_corridor=True)
            row["carry_preview"] = carry
            if carry["status"] != "dry_transfer_to_hover_verified":
                continue
        except Rejected as error:
            row["reason"] = str(error)
            continue

        recipe = dict(reference, visual_pose_shelf=package.tolist(), measured_start_arm_rad=seed[arm_ids].tolist(),
                      measured_start_jaws_m=seed[check.jaws].tolist())
        candidate = dict(original, approach=row["approach"], carry_preview=carry, offset_m=row["final_band_m"],
                         bilateral_checks=pads)
        (out / "continued_geometry.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        physical = run_close(hold, shelf, target, before, settled, nominal, search, model, out,
                             recipe=recipe, candidate=candidate, planner=planner, slowdown=DISTINCT_SLOWDOWN,
                             verify_occluded=True,
                             trace_contacts=True, balance_jaw=True, lift_proof=True, connected_refit=True,
                             shelf_cell_root=published, trace_neighbor_id="CocaColaPETProxy:0:1:0:2",
                             open_route_samples=DISTINCT_MAX_SAMPLES, approach_only=numeric_ablation is not None)
        return dict(result, status=physical["status"], approach_commands=physical["approach_commands"],
                    closure_commands=physical["closure_commands"], physical=physical)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "reference", "stop-witness", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--stop-witness-sha256", required=True)
    p.add_argument("--lower-guard-pitch", type=int, choices=(-1, 0))
    p.add_argument("--host", choices=STATIONS, default="96")
    p.add_argument("--connector", choices=("ordinary", "dogleg", "optical_tail"), default="ordinary")
    p.add_argument("--separated-staging", action="store_true")
    p.add_argument("--elbow-clearance", action="store_true")
    p.add_argument("--fresh-pose-retarget", action="store_true")
    p.add_argument("--numeric-ablation", choices=SCENE_OPTIONS)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    station_sha = STATIONS[args.host]
    if hashlib.sha256(stations.read_bytes()).hexdigest() != station_sha:
        p.error("requires the selected host alignment")
    profile = "cola_outer_edge"
    document, reference, original = require_recipe(args.reference, args.reference_sha256, "cola", profile)
    if document["aligned_stations_sha256"] != station_sha or original["offset_m"] != -.019:
        p.error("the reference must be the verified lower-band grasp on this host")
    witness, witness_receipt = checked_witness(args.stop_witness, args.stop_witness_sha256, station_sha)
    numeric = None if args.numeric_ablation is None else SCENE_OPTIONS[args.numeric_ablation]
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=published, aligned_stations=(stations, station_sha),
            scan=partial(plan, planner=args.planner.resolve(strict=True), published=published,
                         reference=reference, original=original, witness=witness, witness_receipt=witness_receipt,
                         lower_guard_pitch=args.lower_guard_pitch, style=args.connector,
                         separated_staging=args.separated_staging, elbow_clearance=args.elbow_clearance,
                         fresh_pose_retarget=args.fresh_pose_retarget, numeric_ablation=numeric),
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION),
            sim_config=None if numeric is None else {"scene_config": numeric})
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
