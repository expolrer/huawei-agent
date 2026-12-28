"""Refit a disturbed front item from raw depth, using change pixels only as seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from full_shelf_visual_probe import VIEWS, detect, fixed_view_pairs, points_and_pixels
from radial_pose import DepthView, RadialProfile, estimate
from recovery import Rejected, cluster_indices


def replay_views(path, shelf_from_world):
    views = {}
    with np.load(path, allow_pickle=False) as data:
        for key in VIEWS:
            k = np.array(data[key + "_intrinsic_cv"], dtype=float)
            k[:2, 2] -= .5
            transform = shelf_from_world @ data[key + "_world_from_camera_cv"]
            views[key] = (data[key + "_depth_m"], data[key + "_rgb"], k, transform)
    return views


def pick_seeded_surface(points, seeds):
    # Work in 3D so textureless surfaces can join the motion evidence.
    groups = cluster_indices(points)
    ranked = []
    for group in groups:
        distance = cKDTree(points[group]).query(seeds)[0]
        ranked.append((float(np.mean(distance <= .009)), group))
    ranked.sort(key=lambda row: -row[0])
    if not ranked or ranked[0][0] < .60:
        raise Rejected("motion seeds do not support one connected depth surface")
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .22:
        raise Rejected("more than one depth surface matches the motion seeds")
    support, group = ranked[0]
    dense = cKDTree(points[group]).query(points)[0] <= .006
    return points[dense], dict(seed_support=support, connected_components=len(ranked),
                               retained_points=int(dense.sum()))


def recover_pose(before, after, nominal, search, model):
    change, _, seeds = detect(before, after, nominal, search)
    result = {"motion": change}
    if seeds is None:
        return dict(result, status="no_motion_seed")
    _, fixed_after, _ = fixed_view_pairs(before, after)
    # Exclude the board, front-row occlusion boundary and visible rear stock.
    crop = search.copy()
    crop[0, 2] = nominal[0, 2] + .012
    crop[1, 1] = nominal[1, 1] - .007
    try:
        points, _, _ = points_and_pixels(fixed_after, crop)
        expanded, evidence = pick_seeded_surface(points, seeds)
        result.update(surface=evidence, crop_shelf_m=crop.tolist())
        views = [DepthView.measured(depth, k, np.linalg.inv(frame))
                 for depth, _, k, frame in fixed_after.values()]
        origins = [frame[:3, 3] for _, _, _, frame in fixed_after.values()]
        _, _, fit = estimate(expanded, model, origins, views=views)
        return dict(result, status="surface_pose_verified", fit=fit)
    except Rejected as error:
        return dict(result, status="surface_pose_rejected", reason=str(error))


def replay(source, asset, report):
    model = RadialProfile.from_glb(asset)
    results = []
    with report.open("x", encoding="utf-8") as output:
        for trial in sorted(source.glob("*/visual_trial.json")):
            recorded = json.loads(trial.read_text())
            frame = np.array(recorded["shelf_from_world"])
            nominal = np.array(recorded["nominal_box_shelf_m"])
            search = np.array(recorded["search_box_shelf_m"])
            before = replay_views(trial.parent / "upright.npz", frame)
            row = dict(case=recorded["case"], impulse=recorded["impulse"], frames=[])
            for sample in recorded["samples"]:
                tick = sample["tick"]
                data = replay_views(trial.parent / f"disturbed_{tick:03}.npz", frame)
                found = recover_pose(before, data, nominal, search, model)
                found.update(tick=tick, recorded_tilt_deg=sample["tilt_deg"])
                if "fit" in found:
                    axis = found["fit"]["upright"]
                    tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1., 1.))))
                    found["tilt_error_deg"] = abs(tilt - sample["tilt_deg"])
                row["frames"].append(found)
            print(row["case"], row["impulse"],
                  [(frame["tick"], frame["status"], frame.get("tilt_error_deg"),
                    frame.get("reason")) for frame in row["frames"]], flush=True)
            results.append(row)
        if not results:
            raise ValueError("no recorded full-shelf trials found")
        json.dump(dict(sensor_only_fit=True, controller_actions=0, trials=results),
                  output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--asset", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    replay(args.source, args.asset, args.report)
