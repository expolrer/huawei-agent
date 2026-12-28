"""Read-only rear-stock fit from two completed head-scan captures."""

import argparse
import json

import numpy as np
from scipy.optimize import least_squares

from full_shelf_recovery_probe import checked
from full_shelf_visual_probe import points_and_pixels
from radial_pose import DepthView, RadialProfile, axes, estimate
from recovery import Rejected
from shelf_arm_frames import cell_from_verified_shelf
from short_bottle_upright_audit import read_views
from verified_shelf_variant import SHA


def deck_origin(profile, xy, axis, floor):
    vertical_lo = np.min(axis[2] * profile.z - np.linalg.norm(axis[:2]) * profile.radius)
    return np.r_[xy, floor - vertical_lo]


def fit_on_deck(points, profile, seed, floor, views=()):
    xy = np.asarray(seed["origin_m"][:2], dtype=float)
    initial_axis = np.asarray(seed["upright"])
    scale = np.array([.003, .003, .04, .04])
    bound = np.array([.006, .006, .12, .12])
    if not np.isfinite(floor) or initial_axis[2] <= 0:
        raise Rejected("invalid deck or upright RGB-D initializer")
    initial = np.r_[0., 0., initial_axis[:2] / initial_axis[2]]
    if np.any(abs(initial) >= bound):
        raise Rejected("RGB-D initializer exceeds the supported deck-fit range")

    def observation(params):
        axis = np.r_[params[2:], 1.]
        axis /= np.linalg.norm(axis)
        origin = deck_origin(profile, xy + params[:2], axis, floor)
        rel = points - origin
        h = rel @ axis
        return origin, axis, np.c_[h, np.linalg.norm(rel - h[:, None] * axis, axis=1)]

    def residual(params):
        return profile.residual(observation(params)[2])

    fit = least_squares(residual, initial, bounds=(-bound, bound), x_scale=scale,
                        loss="soft_l1", f_scale=.0007, max_nfev=100)
    jac_span = np.linalg.svd(fit.jac * scale, compute_uv=False)
    relative_rank = float(jac_span[-1] / max(jac_span[0], 1e-12))
    if not fit.success or np.any(abs(fit.x) >= .995 * bound) or relative_rank < 1e-4:
        raise Rejected("deck fit is at its bounds or lacks local geometric support")
    origin, axis, coords = observation(fit.x)
    d = residual(fit.x)
    coverage = float(np.mean(d < .005))
    span = float(np.ptp(np.quantile(coords[:, 0], [.02, .98])))
    if span < .43 * profile.z[-1] or coverage < .84 or d.mean() > .004:
        raise Rejected("deck fit lacks adequate coverage of measured surface")
    u, v = axes(axis)
    xyz = profile.support_points(128) @ np.column_stack((u, v, axis)).T + origin
    evidence = [c for view in views if (c := view.conflict(xyz)) is not None]
    if views and (not evidence or any(e["conflict_rate"] > .16 for e in evidence)):
        raise Rejected("deck fit would protrude into measured free space")
    return dict(origin_m=origin.tolist(), upright=axis.tolist(), support_plane_z_m=float(floor),
                error_m=float(np.sqrt(np.mean(np.minimum(d, .012) ** 2))), coverage=coverage,
                measured_axis_span_m=span, views=evidence, relative_jacobian_rank=relative_rank)


def centered_depth(views, step):
    result = {}
    for key, (depth, rgb, k, pose) in views.items():
        depth = np.asarray(depth, dtype=float).copy()
        valid = np.isfinite(depth) & (depth > .08)
        if np.any(abs(depth[valid] / step - np.rint(depth[valid] / step)) > .002):
            raise Rejected("depth capture does not match the verified millimeter bins")
        depth[valid] += .5 * step
        result[key] = (depth, rgb, k, pose)
    return result


def fuse(views, crop, profile, floor=None):
    clouds, calib, origins, counts = [], [], [], {}
    for key, view in views.items():
        try:
            points, _, _ = points_and_pixels({key: view}, crop)
        except Rejected:
            counts[key] = 0
            continue
        depth, _, k, t = view
        clouds.append(points)
        calib.append(DepthView.measured(depth, k, np.linalg.inv(t)))
        origins.append(t[:3, 3])
        counts[key] = len(points)
    result = dict(crop_samples=counts, unique_points=0, status="rear_fit_not_observable")
    if not clouds:
        return result
    points = np.vstack(clouds)
    _, ids = np.unique(np.rint(points / .001), axis=0, return_index=True)
    unique = points[ids]
    result["unique_points"] = len(unique)
    try:
        _, _, fit = estimate(unique, profile, origins, must_start_upright=True, views=calib)
    except Rejected as exc:
        return dict(result, reason=str(exc))
    result.update(status="rear_fit_diagnostic_only", fit=fit)
    if floor is not None:
        result["deck_sensitivity"] = {}
        for dz in (0., -.0003, .0003):
            try:
                row = dict(status="rear_fit_diagnostic_only",
                           fit=fit_on_deck(unique, profile, fit, floor + dz, calib))
            except Rejected as exc:
                row = dict(status="rear_fit_not_observable", reason=str(exc))
            result["deck_sensitivity"][str(dz)] = row
    return result


def return_clearance(estimate, profile, home):
    """Conservative depth-axis separation of two upright catalog envelopes."""
    checks = []
    for dz in ("0.0", "-0.0003", "0.0003"):
        fit = estimate.get("deck_sensitivity", {}).get(dz, {}).get("fit")
        if not fit:
            return dict(status="rear_unresolved", checks=checks)
        axis = np.asarray(fit["upright"],float)
        origin = np.asarray(fit["origin_m"],float)
        if (not np.isfinite(np.r_[axis,origin,home]).all() or abs(np.linalg.norm(axis)-1)>.0001
                or axis[2] <= 0):
            return dict(status="rear_unresolved", checks=checks)
        # Bound each frustum separately. Cover the entire hover-to-deck descent.
        radii = np.maximum(profile.radius[:-1], profile.radius[1:])
        height = profile.z-profile.z[0]
        rise = height*axis[2]
        margin = radii*np.sqrt(max(0.,1-axis[2]**2))
        base = np.min(height*axis[2]-profile.radius*np.sqrt(max(0.,1-axis[2]**2)))
        low = rise[:-1]-base-margin
        high = rise[1:]-base+margin
        overlap = ((low[:,None] <= height[None,1:]+.0065)
                   & (high[:,None] >= height[None,:-1]-.0005))
        center = origin[1]+profile.z*axis[1]
        front = np.minimum(center[:-1],center[1:])-radii*np.sqrt(max(0.,1-axis[1]**2))
        if not overlap.any():
            return dict(status="rear_unresolved", checks=checks)
        gap = np.min((front[:,None]-home[1]-radii[None,:])[overlap])
        checks.append(dict(floor_offset_m=float(dz), rear_front_m=float(front.min()), gap_m=float(gap)))
    minimum = min(c["gap_m"] for c in checks)
    return dict(status="rear_separated" if minimum > .001 else "rear_clearance_unconfirmed",
                minimum_m=minimum, checks=checks)


def observed_return_clearance(views, profile, published, nominal, home):
    manifest = json.loads(checked(published / "manifest.json", SHA["manifest.json"]))
    slot, = (r for r in manifest["placement_records"] if [r[k] for k in ("level","column","row")] == [4,12,2])
    crop = np.array([slot["collision_min_m"],slot["collision_max_m"]],float)
    crop[0,2] += .015
    floor = cell_from_verified_shelf(published, nominal).floor
    estimate = fuse(centered_depth(views,.001),crop,profile,floor)
    return dict(return_clearance(estimate,profile,home), estimate=estimate)


def compare_fit(fit, truth):
    axis = np.asarray(fit["upright"])
    return dict(origin_error_m=(np.asarray(fit["origin_m"]) - truth[:3, 3]).tolist(),
                axis_error_deg=float(np.degrees(np.arccos(np.clip(axis @ truth[:3, 2], -1., 1.)))))


def compare(result, references):
    output = {}
    for key, row in (("free", result), ("deck", result.get("deck_sensitivity", {}).get("0.0", {}))):
        if "fit" in row:
            output[key] = {name: compare_fit(row["fit"], t) for name, t in references.items()}
    return output


def main():
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "manifest", "asset"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--constrain-deck", action="store_true")
    p.add_argument("--sim-mm-bin-midpoint", action="store_true",
                   help="compare verified truncated integer-millimeter simulation depth only")
    p.add_argument("--phase", choices=("before", "after"), default="after")
    a = p.parse_args()
    report = json.loads(checked(a.run / "full_shelf_visual_readback.json", a.sha256))
    trial, = report["trials"]
    active = trial["active_view"]
    scan = active["rear_head_scan" if a.phase == "after" else "rear_head_baseline"]
    if (trial["slot"] != [4, 12, 1] or scan["status"] != "head_acquisition_complete"
            or scan["arm_motion_commands"] != 0 or scan["peak_target_shift_m"] > .0001
            or len(scan["accepted"]) != 2):
        p.error("audit requires the matched, stationary two-view head scan")
    source = a.run / f"{trial['case']}_{trial['impulse']}"
    inv = np.asarray(trial["shelf_from_world"])
    sets = [read_views(source / row["file"], inv) for row in scan["accepted"]]
    if a.sim_mm_bin_midpoint:
        sets = [centered_depth(s, .001) for s in sets]
    manifest = json.loads(checked(a.manifest, SHA["manifest.json"]))
    slot, = (r for r in manifest["placement_records"] if [r[k] for k in ("level", "column", "row")] == [4, 12, 2])
    crop = np.asarray([slot["collision_min_m"], slot["collision_max_m"]], dtype=float)
    crop[0, 2] += .015
    profile = RadialProfile.from_glb(a.asset)
    floor = (cell_from_verified_shelf(a.manifest.parent, np.asarray(trial["nominal_box_shelf_m"])).floor
             if a.constrain_deck else None)
    data = {"pooled": fuse({f"{i}:{k}": v for i, s in enumerate(sets) for k, v in s.items()}, crop, profile, floor),
            "each_head_pose": [fuse(s, crop, profile, floor) for s in sets],
            "phase": a.phase, "depth_bin_midpoint_m": .0005 if a.sim_mm_bin_midpoint else 0.,
            "motion_authorized": False}
    simultaneous = scan.get("offline_stock_pose_by_capture", {})
    refs = {row["file"]: np.asarray(simultaneous[row["file"]]["second"])
            for row in scan["accepted"] if row["file"] in simultaneous}
    if refs:
        data["offline_comparison"] = dict(synchronous=True, pooled=compare(data["pooled"], refs),
            each_head_pose=[compare(fit, {name: refs[name]}) if name in refs else {}
                            for fit, name in zip(data["each_head_pose"], (row["file"] for row in scan["accepted"]))])
        if len(refs) == 2:
            first, second = refs.values()
            data["offline_comparison"]["rear_translation_between_views_m"] = (
                second[:3, 3] - first[:3, 3]).tolist()
            data["offline_comparison"]["rear_axis_change_between_views_deg"] = float(np.degrees(
                np.arccos(np.clip(second[:3, 2] @ first[:3, 2], -1., 1.))))
    else:
        before_scan = active.get("gap_before" if a.phase == "before" else "gap_after", {})
        truth = before_scan.get("shelf_pose_truth", {}).get("second")
        if truth is not None:
            data["offline_comparison"] = dict(synchronous=False,
                pooled=compare(data["pooled"], {"pre_scan": np.asarray(truth)}))
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
