"""Use a saved closed-grasp RGB-D capture to diagnose local clearance."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from close_refit import depth_points, rgb_bins
from closure_tracking import CAMERAS, match_pair, target_support, track_rigid_pair
from radial_pose import RadialProfile, upright_to
from recovery import color_signature


def supported_center_height(profile, up, deck_z):
    vertical = float(up[2])
    radial = np.linalg.norm(up[:2])
    return float(deck_z - np.min((profile.z - .5 * profile.z[-1]) * vertical - profile.radius * radial))


def fit_package(points, profile, center, axis, *, support_deck_z=None):
    constrained = support_deck_z is not None
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if constrained and (not np.isfinite(support_deck_z) or not np.allclose(axis, [0., 0., 1.])):
        raise ValueError("layer constraint is only valid for a nominally upright package on a known deck")

    def pose(delta):
        if constrained:
            up = Rotation.from_rotvec([*delta[2:], 0.]).apply(axis)
            xyz = np.r_[center[:2] + delta[:2], supported_center_height(profile, up, support_deck_z)]
            return xyz, up
        return center + delta[:3], Rotation.from_rotvec(delta[3:]).apply(axis)

    def surface_error(delta, xyz):
        estimate, up = pose(delta)
        shifted = xyz - estimate
        h = shifted @ up
        r = np.linalg.norm(shifted - h[:, None] * up, axis=1)
        return profile.residual(np.c_[h + .5 * profile.z[-1], r])

    train = np.arange(len(points)) % 4 != 0
    size = 2 if constrained else 3
    scales = np.r_[[.009] * size, [np.deg2rad(7.)] * size]
    search = least_squares(surface_error, np.zeros(len(scales)), args=(points[train],), bounds=(-scales, scales),
                           x_scale=scales, diff_step=.002, loss="soft_l1", f_scale=.001, max_nfev=70)
    estimate, up = pose(search.x)
    d = points - estimate
    along = d @ up
    mid = abs(along) < .4 * profile.z[-1]
    radial = d[mid] - along[mid, None] * up
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    arc_span = (float(np.rad2deg(np.arccos(np.clip((radial @ radial.T).min(), -1., 1.))))
                if len(radial) > 1 else 0.)
    result = dict(center_slot_m=estimate.tolist(), up_slot=up.tolist(), points=len(points),
                  holdout_p90_m=float(np.quantile(surface_error(search.x, points[~train]), .9)),
                  side_direction_span_deg=arc_span, axial_span_m=float(np.ptp(along)),
                  optimizer_converged=bool(search.success),
                  near_fit_limit=bool(np.max(abs(search.x / scales)) > .95))
    if constrained:
        result.update(deck_constraint_m=float(support_deck_z),
                      tilt_within_prior=bool(up[2] >= np.cos(np.deg2rad(7.))))
    return result


def plane_gap(first, second, first_model, second_model, normal):
    """Signed separation along one direction between two enclosing cylinders."""
    def support(fit, profile):
        a = float(np.asarray(fit["up_slot"]) @ normal)
        return (.5 * profile.z[-1] * abs(a) + profile.radius.max() * np.sqrt(max(0., 1. - a * a)))

    between = np.subtract(second["center_slot_m"], first["center_slot_m"])
    return float(between @ normal - support(first, first_model) - support(second, second_model))


def stock_occupied_union(fits, profile, nominal_bounds):
    """Add agreed RGB-D obstacle volume without freeing unobserved space."""
    nominal = np.asarray(nominal_bounds, dtype=float)
    if nominal.shape != (2, 3) or not np.isfinite(nominal).all() or np.any(nominal[0] >= nominal[1]):
        raise ValueError("expected finite nominal stock bounds")
    result = dict(status="stock_vision_unresolved", occupied_bounds_m=nominal.tolist(), qualified_views=[],
                  clearance_verified=False)
    estimates = []
    for view in CAMERAS:
        fit = fits.get(view, {})
        if (not fit.get("optimizer_converged") or fit.get("near_fit_limit") or not fit.get("tilt_within_prior")
                or fit.get("points", 0) < 24 or not 0. <= fit.get("holdout_p90_m", np.inf) <= .0015
                or not 55. <= fit.get("side_direction_span_deg", 0.) <= 180.
                or not .04 <= fit.get("axial_span_m", 0.) <= profile.z[-1] + .02):
            continue
        center, axis = (np.asarray(fit[key], dtype=float) for key in ("center_slot_m", "up_slot"))
        if (center.shape != (3,) or axis.shape != (3,) or not np.isfinite(center).all()
                or not np.isclose(np.linalg.norm(axis), 1., atol=1e-5) or axis[2] < np.cos(np.deg2rad(7.))):
            continue
        estimates.append((center, axis))
        result["qualified_views"].append(view)
    if len(estimates) < 2:
        return dict(result, reason="fewer than two qualified views of supported stock")
    centers, axes = (np.asarray(values) for values in zip(*estimates))
    spread = float(np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1).max())
    angle = float(np.rad2deg(np.arccos(np.clip((axes @ axes.T).min(), -1., 1.))))
    result.update(center_spread_m=spread, axis_spread_deg=angle)
    if spread > .003 or angle > 3.:
        return dict(result, reason="supported stock estimates disagree")
    extent = (.5 * profile.z[-1] * abs(axes)
              + profile.radius.max() * np.sqrt(np.maximum(0., 1. - axes**2)) + .004)
    low = np.minimum(nominal[0], (centers - extent).min(axis=0))
    high = np.maximum(nominal[1], (centers + extent).max(axis=0))
    return dict(result, status="stock_vision_occupied_union", occupied_bounds_m=np.stack((low, high)).tolist())


def verified_head_frames(archive, scan_archive, reference, scan):
    """Reject mixing unrelated closure captures, even from the same fixture."""
    base = "shared_closed_rgbd.npz"
    if (reference["case"] != scan["case"]
            or reference["impulse"] != scan["impulse"]
            or reference["station"]["trace_sha256"] != scan["station"]["trace_sha256"]
            or sha256((archive / base).read_bytes()).digest() != sha256((scan_archive / base).read_bytes()).digest()):
        raise ValueError("head-scan archive does not match the reference closure capture")
    head = scan["shared_close_trial"]["held_head_scan"]
    if head["status"] != "head_scan_verified" or not head["scans"]:
        raise ValueError("head-scan archive lacks a verified held observation")
    return [scan_archive / name for name in head["scans"]]


def projected_coverage(points_slot, obs, camera, slot_from_world):
    """Classify rays to a nominal silhouette, keeping one front sample per pixel."""
    depth = obs[camera + "_depth_m"]
    t = slot_from_world @ obs[camera + "_world_from_camera_cv"]
    p = (points_slot - t[:3, 3]) @ t[:3, :3]
    p = p[p[:, 2] > .08]
    uv = (p @ obs[camera + "_intrinsic_cv"].T)[:, :2] / p[:, 2:3]
    x, y = np.floor(uv).astype(int).T
    keep = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    pixel = y[keep] * depth.shape[1] + x[keep]
    order = np.argsort(p[keep, 2])
    _, first = np.unique(pixel[order], return_index=True)
    pixel = pixel[order[first]]
    nominal = p[keep, 2][order[first]]
    measured = depth.ravel()[pixel]
    valid = np.isfinite(measured) & (measured > .08)
    delta = measured - nominal
    return dict(projected_pixels=len(pixel),
                clipped_sample_count=int((~keep).sum()),
                nearer_surface_10mm=int((valid & (delta < -.010)).sum()),
                matching_depth_10mm=int((valid & (abs(delta) <= .010)).sum()),
                farther_surface_10mm=int((valid & (delta > .010)).sum()),
                invalid_depth=int((~valid).sum()))


def catalog_palette(asset):
    import trimesh

    mesh = trimesh.load(asset, force="scene").to_mesh()
    rgb = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB")).reshape(-1, 3)
    return color_signature(rgb[::9])


def recorded_cameras(obs):
    channels = ("depth_m", "rgb", "intrinsic_cv", "world_from_camera_cv")
    return [c for c in CAMERAS if all(c + "_" + key in obs for key in channels)]


def audit(obs, frame, target_model, neighbor_model, endpoint, palette, neighbor_bounds_slot, *, neighbor_palette=None,
          neighbor_deck_z=None):
    local = np.linalg.inv(frame)
    center = np.asarray(endpoint["center_slot_m"], dtype=float)
    axis = np.asarray(endpoint["signed_axis_slot"], dtype=float)
    neighbor_center = np.mean(neighbor_bounds_slot, axis=0)
    vertical = np.array([0., 0., 1.])
    nominal_surfaces = {
        "target": (target_model.support_points(96) @ upright_to(axis).T
                   + center - .5 * target_model.z[-1] * axis),
        "neighbor": neighbor_model.support_points(96) + neighbor_center - .5 * neighbor_model.z[-1] * vertical,
    }
    cameras = recorded_cameras(obs)
    coverage = {label: {camera: projected_coverage(points, obs, camera, local) for camera in cameras}
                for label, points in nominal_surfaces.items()}
    groups = {"target": {}, "neighbor": {}}
    crop_counts = {}
    for camera in cameras:
        points, rgb, _ = depth_points(obs, camera, local, pixel_center=.5)
        target = target_support(target_model, points, rgb, center, axis, palette, tolerance=.007)
        cropped = np.all((points >= neighbor_bounds_slot[0] - .009)
                         & (points <= neighbor_bounds_slot[1] + .009), axis=1)
        radial = points - neighbor_center
        h = radial @ vertical
        r = np.linalg.norm(radial - h[:, None] * vertical, axis=1)
        shell = neighbor_model.residual(np.c_[h + .5 * neighbor_model.z[-1], r]) < .009
        crop_counts[camera] = dict(depth_in_neighbor_crop=int(cropped.sum()),
                                   consistent_with_catalog_shell=int((cropped & shell).sum()),
                                   excluded_as_target=int((cropped & shell & target).sum()))
        for label, selected in (("target", target & ~cropped), ("neighbor", cropped & shell & ~target)):
            hues = rgb_bins(rgb)
            if label == "neighbor" and neighbor_palette is not None:
                selected &= neighbor_palette[hues] > .075
            p = points[selected & (hues != 12)]
            groups[label][camera] = p[np.unique(np.floor(p / .002), axis=0, return_index=True)[1]]

    counts = {label: {view: len(p) for view, p in rows.items()} for label, rows in groups.items()}
    result = dict(status="clearance_unresolved", motion_authorized=False, measured_points=counts,
                  neighbor_crop_counts=crop_counts, nominal_silhouette_depth=coverage)
    pair = (("target", target_model, center, axis), ("neighbor", neighbor_model, neighbor_center, vertical))
    fits = {}
    for label, model, seed, up in pair:
        rows = groups[label]
        usable = {c: p for c, p in rows.items() if len(p) >= 24}
        if not usable:
            continue
        deck = neighbor_deck_z if label == "neighbor" else None
        fits[label] = {c: fit_package(p, model, seed, up, support_deck_z=deck) for c, p in usable.items()}
        fits[label]["fused"] = fit_package(np.concatenate(list(usable.values())), model, seed, up, support_deck_z=deck)
    result["fits"] = fits
    if set(fits) != set(groups):
        return dict(result, reason="insufficient independent geometric support on one or both packages")
    # Report only an observed-plane diagnostic. A negative projection is not a
    # mesh collision, and camera agreement alone is not a clearance guarantee.
    a, b = fits["target"]["fused"], fits["neighbor"]["fused"]
    n = np.subtract(b["center_slot_m"], a["center_slot_m"])
    n /= np.linalg.norm(n)
    result["center_direction_plane_gaps_m"] = [
        dict(target_view=va, neighbor_view=vb, gap_m=plane_gap(fa, fb, target_model, neighbor_model, n))
        for va, fa in fits["target"].items() for vb, fb in fits["neighbor"].items()]
    if min(len(rows) for rows in fits.values()) < 3:
        result["reason"] = "fewer than two independently supported views of one or both packages"
    else:
        result["reason"] = "enclosing-cylinder projections are diagnostic; require a validated clearance bound"
    return result


def track_neighbor(before, after, frame, model, seed, palette):
    local = np.linalg.inv(frame)
    center = np.asarray(seed["center_slot_m"])
    axis = np.asarray(seed["up_slot"])
    cameras = [c for c in recorded_cameras(before) if c in recorded_cameras(after)]
    if not cameras:
        return dict(status="tracking_stopped", reason="no common recorded RGB-D camera", motion_authorized=False)
    reports = [match_pair(before, after, c, local, model, center, axis, palette,
                          dense=True, subpixel=True) for c in cameras]
    source, dest = (np.concatenate([r[i] for r in reports]) for i in (0, 1))
    result = track_rigid_pair(source, dest, center)
    result.update(source_views={c: row[2] for c, row in zip(cameras, reports)}, motion_authorized=False)
    if result["status"] == "pair_matched":
        rot, offset = result.pop("R"), result.pop("t")
        result.update(center_before_slot_m=center.tolist(),
                      center_after_slot_m=(rot @ center + offset).tolist())
    return result


def main():
    from archived_fixture import build_fixtures
    from dataset_station import archive_profile, dataset_reset
    from probe_simulation import gpu_render_cpu_readback, open_scene

    cli = argparse.ArgumentParser()
    for name in ("assets", "archive", "out", "calibration", "fixture-sources"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--head-scan-archive", type=Path)
    cli.add_argument("--compare-open-closure", action="store_true")
    args = cli.parse_args()
    assets, archive, out = (p.resolve() for p in (args.assets, args.archive, args.out))
    receipt = json.loads((archive / "disturbance_receipt.json").read_text())
    endpoint = receipt["shared_close_trial"]["held_endpoint_check"]
    if receipt["case"] != "CherrySodaCan" or endpoint["status"] != "held_endpoint_cross_checked":
        raise ValueError("archive lacks a cross-checked closed Cherry can pose")
    bins = np.asarray(receipt["temporal_tip_track"]["final"]["color_signature"])
    scan_archive = args.head_scan_archive.resolve() if args.head_scan_archive else None
    if scan_archive:
        scan_receipt = json.loads((scan_archive / "disturbance_receipt.json").read_text())
        head_frames = verified_head_frames(archive, scan_archive, receipt, scan_receipt)
    else:
        head_frames = []
    calibration = json.loads(args.calibration.read_text())
    neighbor, = (r for r in calibration["scene"]["placement_records"]
                 if r["sku"] == "GrapeSodaCan" and r["level"] == 2 and r["column"] == 10 and r["row"] == 2)
    original, = (r for r in calibration["scene"]["placement_records"]
                 if r["sku"] == "CherrySodaCan" and r["level"] == 2 and r["column"] == 9 and r["row"] == 1)
    visual_assets = assets / "shelf" / "scene" / "bottles"
    target_model, neighbor_model = (RadialProfile.from_glb(visual_assets / (name + ".glb"))
                                    for name in ("CherrySodaCan", "GrapeSodaCan"))
    profile = archive_profile(args.calibration, receipt["case"])
    with gpu_render_cpu_readback(), open_scene(assets, receipt["case"], out, "cuda:1") as (env, _):
        dataset_reset(env, profile)
        tray, _, _ = build_fixtures(env, receipt["case"], out / "scene" / "scene_items.csv",
                                    args.fixture_sources.resolve(), profile["fixture"])
        shelf_origin = np.array([tray.middle_x, tray.stop_y, tray.dock_z])
        frame = tray.frame.copy()
        frame[:3, 3] += frame[:3, :3] @ shelf_origin
    # Planogram placement records are in the shelf frame, not simulation world.
    def slot_box(record):
        return np.asarray([record["collision_min_m"], record["collision_max_m"]]) - shelf_origin

    home_seed = np.mean(slot_box(original), axis=0)
    home_rgbd = np.asarray(receipt["temporal_tip_track"]["tracked"][0]["center"])
    calibration_error = float(np.linalg.norm(home_seed - home_rgbd))
    if calibration_error > .015:
        raise ValueError(f"planogram frame does not agree with archived upright observation: {calibration_error:.5f} m")
    box = slot_box(neighbor)
    grape_palette = catalog_palette(visual_assets / "GrapeSodaCan.glb") if args.compare_open_closure else None
    with np.load(archive / "shared_closed_rgbd.npz", allow_pickle=False) as obs:
        result = audit(obs, frame, target_model, neighbor_model, endpoint, bins, box,
                       neighbor_palette=grape_palette)
        if args.compare_open_closure:
            original_tip = receipt["temporal_tip_track"]["final"]
            open_pose = dict(center_slot_m=original_tip["center"], signed_axis_slot=original_tip["signed_axis"])
            open_results = {}
            neighbor_track = dict(status="no_open_neighbor_seed", motion_authorized=False)
            for name in ("after.npz", "shared_pregrasp_rgbd.npz", "shared_before_close_rgbd.npz"):
                with np.load(archive / name, allow_pickle=False) as view:
                    observed = audit(view, frame, target_model, neighbor_model, open_pose, bins, box,
                                     neighbor_palette=grape_palette)
                    open_results[name] = observed
                    if name == "shared_before_close_rgbd.npz" and "neighbor" in observed["fits"]:
                        neighbor_track = track_neighbor(
                            view, obs, frame, neighbor_model, observed["fits"]["neighbor"]["fused"], grape_palette)
            result.update(open_jaw_views=open_results, grape_catalog_hues=grape_palette.tolist(),
                          tracked_neighbor_through_closure=neighbor_track)
    scan_results = {}
    for file in head_frames:
        with np.load(file, allow_pickle=False) as obs:
            scan_results[file.name] = audit(obs, frame, target_model, neighbor_model, endpoint, bins, box)
    result.update(archive=str(archive), world_from_slot=frame.tolist(), neighbor_seed_bounds_slot_m=box.tolist(),
                  visual_home_to_layout_seed_m=calibration_error,
                  original_scene_rebuilt_for_calibration_only=True, arm_motion_executed=False)
    if scan_archive:
        result.update(head_scan_archive=str(scan_archive), identical_closure_capture=True,
                      head_scan_results=scan_results)
    (out / "held_neighbor_depth.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
