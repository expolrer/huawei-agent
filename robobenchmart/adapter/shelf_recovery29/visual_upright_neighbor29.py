"""Fit an upright neighboring can from calibrated RGB-D and the published shelf."""

import argparse
import json
from pathlib import Path

import numpy as np

from close_refit import depth_points
from full_shelf_recovery_probe import checked
from radial_pose import DepthView, RadialProfile, estimate_supported_upright
from recovery import Rejected
from verified_shelf_variant import SHA


VIEWS = ("head", "right_head", "wrist")


def calibrated_origin(record, spawn_lift):
    lo, hi = (np.asarray(record[k], dtype=float) for k in ("collision_min_m", "collision_max_m"))
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi, lo + spawn_lift]).all() or np.any(hi <= lo):
        raise Rejected("published stock bounds are invalid")
    if not 0. <= spawn_lift <= .006:
        raise Rejected("published stock spawn correction exceeds the supported range")
    return np.r_[(lo[:2] + hi[:2]) * .5, lo[2] - spawn_lift]


def stock_points(points, radius, height):
    radial = np.linalg.norm(points[:, :2], axis=1)
    return points[(points[:, 2] > .009) & (points[:, 2] < height - .003)
                  & (radial > radius - .009) & (radial < radius + .006)]


def fit_neighbor(data, shelf_from_world, record, spawn_lift, model):
    origin = calibrated_origin(record, spawn_lift)
    local_from_world = np.asarray(shelf_from_world, dtype=float).copy()
    local_from_world[:3, 3] -= origin
    radius, height = float(model.radius.max()), float(model.z[-1])
    clouds, views = {}, {}
    for camera in VIEWS:
        raw, _, transform = depth_points(data, camera, local_from_world, pixel_center=.5)
        clouds[camera] = stock_points(raw, radius, height)
        intrinsics = data[f"{camera}_intrinsic_cv"].astype(float)
        intrinsics[:2, 2] -= .5
        views[camera] = DepthView.measured(data[f"{camera}_depth_m"], intrinsics, np.linalg.inv(transform))
    interval = (-.005, .005)
    pose, _, evidence = estimate_supported_upright(np.vstack(list(clouds.values())), model, interval,
                                                  list(views.values()))
    leave_out = {}
    for omitted in VIEWS:
        try:
            subset = np.vstack([p for cam, p in clouds.items() if cam != omitted])
            alternative, _, _ = estimate_supported_upright(subset, model, interval, list(views.values()))
        except Rejected as exc:
            leave_out[omitted] = dict(reason=str(exc))
        else:
            leave_out[omitted] = dict(xy_change_m=float(np.linalg.norm(alternative[:2] - pose[:2])))
    return dict(status="visual_upright_neighbor_measured", sku=record["sku"],
                slot=[record[k] for k in ("level", "column", "row")], origin_shelf_m=(origin + pose).tolist(),
                support_plane_z_m=float(origin[2]), support_plane_source="published_shelf_minus_spawn_lift",
                points_by_view={camera: len(p) for camera, p in clouds.items()},
                fit=evidence, leave_one_out=leave_out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    trial, = report["trials"]
    level, column, row = trial["slot"]
    manifest = json.loads(checked(Path(report["published_shelf"]) / "manifest.json", SHA["manifest.json"]))
    neighbor, = [r for r in manifest["placement_records"]
                 if (r["level"], r["column"], r["row"]) == (level, column + 1, row)]
    profile = RadialProfile.from_glb(args.asset_root / f"{neighbor['sku']}.glb")
    with np.load(args.capture, allow_pickle=False) as data:
        result = fit_neighbor(data, trial["shelf_from_world"], neighbor, manifest["simulation_spawn_lift_m"], profile)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
