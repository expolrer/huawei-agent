"""Render the live full shelf and measure movement of all 107 non-target products."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import STATION, as_array, dataset_reset
from full_shelf_recovery_probe import SOURCE_SHA, checked_catalog, matrix
from neighbor_impact import NeighborImpact
from probe_disturbance import StationHold
from probe_simulation import gpu_render_cpu_readback, open_scene


CONDITIONS = (
    ("wine_forward_nudge", "GenericRedWineBottle", [0., -.035, 0.], [2.5, 0., 0.]),
    ("cola_outward_tip", "cola", [0., -.10, 0.], [6., 0., 0.]),
    ("cola_toward_next_lane", "cola", [.075, 0., 0.], [0., 7., 0.]),
)


def set_camera(camera, shelf, eye, focus):
    import sapien

    forward = np.array(focus) - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0., 0., 1.], forward)
    left /= np.linalg.norm(left)
    basis = np.stack((forward, left, np.cross(forward, left)), axis=1)
    quat = Rotation.from_matrix(shelf[:3, :3] @ basis).as_quat()[[3, 0, 1, 2]]
    camera.set_pose(sapien.Pose(p=shelf[:3, :3] @ eye + shelf[:3, 3], q=quat))


def shot(env, camera):
    env.scene.update_render()
    camera.take_picture()
    image = np.asarray(camera.get_picture("Color"))[:, :, :3]
    if image.dtype.kind == "f":
        image = (np.clip(image, 0., 1.) * 255).astype(np.uint8)
    if image.std() < 10.:
        raise RuntimeError("full shelf render is blank")
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def report_trial(hold, target_name, products, slots, shelf_world, linear, angular):
    import sapien

    target = products[target_name]
    body = target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    if body is None or body.kinematic:
        raise ValueError("static target in disturbance trial")
    initial = np.stack([matrix(actor) for actor in products.values()])
    names = list(products)
    peaks, tilts = np.zeros(len(names)), np.zeros(len(names))
    i = names.index(target_name)
    impact = NeighborImpact(hold.env, target)
    with impact.during_disturbance():
        body.linear_velocity = (shelf_world[:3, :3] @ linear).astype(np.float32)
        body.angular_velocity = (shelf_world[:3, :3] @ angular).astype(np.float32)
        for _ in range(80):
            hold.step()
            final = np.stack([matrix(actor) for actor in products.values()])
            movement = np.linalg.norm(final[:, :3, 3] - initial[:, :3, 3], axis=1)
            angle = np.rad2deg(Rotation.from_matrix(
                final[:, :3, :3] @ np.swapaxes(initial[:, :3, :3], 1, 2)).magnitude())
            peaks = np.maximum(peaks, movement)
            tilts = np.maximum(tilts, angle)
    data = []
    for j, name in enumerate(names):
        slot = slots[name]
        data.append(dict(actor=name, level=slot[0], column=slot[1], row=slot[2],
                         max_shift_mm=float(peaks[j]*1000), end_shift_mm=float(movement[j]*1000),
                         max_rotation_deg=float(tilts[j]), end_rotation_deg=float(angle[j]),
                         final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(final[j, 2, 2], -1., 1.)))),
                         direct_contact_with_target=name in impact.contacts))
    lane = [r for r in data if (r["level"], r["column"]) == slots[target_name][:2] and r["actor"] != target_name]
    other = [r for r in data if (r["level"], r["column"]) != slots[target_name][:2]]

    def summarize(rows):
        return dict(items=len(rows), max_motion=max(rows, key=lambda r: r["max_shift_mm"]),
                    max_final_shift=max(rows, key=lambda r: r["end_shift_mm"]),
                    max_final_rotation=max(rows, key=lambda r: r["end_rotation_deg"]),
                    shifted_over_2mm_at_end=sum(r["end_shift_mm"] > 2. for r in rows),
                    touched_target=sum(r["direct_contact_with_target"] for r in rows))

    return dict(target=data[i], same_lane=summarize(lane), other_lanes=summarize(other),
                all_products=data, station=hold.report())


def run(assets, calibration, out):
    expected, front, profiles = checked_catalog(assets, calibration)
    records = {key: r for r, key in front}
    with (assets / "shelf" / "scene" / "scene_items.csv").open(newline="") as handle:
        slots = {r["actor_name"]: (int(r["board_idxs"])+1, int(r["col_idxs"])+1, int(r["row_idxs"])+1)
                 for r in csv.DictReader(handle)}
    with gpu_render_cpu_readback(), open_scene(assets, None, out, "cuda:0",
                                                complete_shelf=True) as (env, _):
        b = env.unwrapped
        products = b.actors["products"]
        if set(products) != expected:
            raise ValueError("incomplete item inventory during render")
        shelf = b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]
        shelf_world = matrix(shelf)
        initial = b.get_state_dict()
        fixed_limits = [(j, as_array(j.get_limits()).copy()) for j in b.agent.robot.get_active_joints()
                        if j.name in STATION]
        camera = b.scene.sub_scenes[0].add_camera("shelf_overview", 1680, 1120, .66, .02, 15.)
        detail = b.scene.sub_scenes[0].add_camera("impact_compare", 1100, 850, .64, .02, 15.)
        results = []
        for name, key, linear, angular in CONDITIONS:
            target_name = records[key]["actor"]
            dataset_reset(env, profiles[key])
            hold = StationHold(env)
            for _ in range(24):
                hold.step()
            if name == CONDITIONS[0][0]:
                set_camera(camera, shelf_world, [1.10, -2.65, 1.76], [0., 0., 1.02])
                if not cv2.imwrite(str(out / "full_shelf_29.jpg"), shot(b, camera)):
                    raise RuntimeError("failed to write the full shelf image")
            x = records[key]["collision_min_m"][0] + .18
            z = records[key]["collision_min_m"][2] + .12
            set_camera(detail, shelf_world, [x+.55, -1.34, z+.34], [x, -.16, z-.06])
            before = shot(b, detail)
            impact = report_trial(hold, target_name, products, slots, shelf_world, linear, angular)
            after = shot(b, detail)
            frames = []
            for frame, title in ((before, "BEFORE"), (after, "AFTER 4 s")):
                cv2.rectangle(frame, (15, 12), (220, 58), (26, 29, 33), -1)
                cv2.putText(frame, title, (26, 45), cv2.FONT_HERSHEY_SIMPLEX, .85, (255, 255, 255), 2)
                frames.append(frame)
            if not cv2.imwrite(str(out / f"{name}.jpg"), np.hstack(frames)):
                raise RuntimeError("failed to write impact before/after")
            results.append(dict(case=name, linear_shelf_m_s=linear, angular_shelf_rad_s=angular, **impact))
            print(name, json.dumps({k: v for k, v in impact.items() if k != "all_products"}), flush=True)
            for joint, limits in fixed_limits:
                joint.set_limits(limits)
            b.set_state_dict(initial)
        (out / "full_shelf_impact.json").write_text(json.dumps(
            dict(loaded_products=len(products), source_sha256=SOURCE_SHA,
                 measured_frames_per_trial=80, trials=results), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve())
