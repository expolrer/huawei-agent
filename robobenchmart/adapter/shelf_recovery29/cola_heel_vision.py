"""Verify a stationary target through gripper motion without tracking the moving occluder."""

import numpy as np
from scipy.spatial.transform import Rotation

from closure_tracking import project_surface, read_surface, rgb_bins, target_support, track_rigid_pair
from full_shelf_temporal_track import confirm_wrist_against_offsets


def stationary_ray_evidence(source, dest, axis, plausible, height, *, foreground=None):
    if len(source) == 0:
        return dict(passed=False, source=0, stable=0, span_m=0.)
    miss = np.linalg.norm(source - dest, axis=1)
    stable = plausible & (miss <= .0005)
    span = float(np.ptp(source[stable] @ axis)) if stable.any() else 0.
    n_foreground = int(np.count_nonzero(foreground)) if foreground is not None else 0
    visible = len(source) - n_foreground
    if n_foreground:
        coverage = stable.sum() >= 32 and stable.mean() >= .42 and stable.sum() >= .70 * visible
    else:
        coverage = stable.sum() >= 35 and stable.mean() >= .70
    return dict(source=len(source), plausible=int(plausible.sum()), stable=int(stable.sum()), span_m=span,
                foreground_occluded=n_foreground, visible=visible, passed=bool(coverage and span >= .45 * height))


def verify_stationary_heel(out, frame, model, pose, colors, *, first_name, last_name, allow_foreground_occlusion=False):
    local = np.linalg.inv(frame)
    axis = pose[:3, 2]
    center = pose[:3, 3] + .5 * model.z[-1] * axis
    palette = np.bincount(rgb_bins(colors), minlength=13).astype(float)
    if not palette.sum():
        return None, dict(status="heel_stationarity_not_verified", reason="missing reference appearance")
    palette /= palette.sum()
    witnesses = {}
    points, matches, origins = [], [], []
    report = dict(status="heel_stationarity_not_verified", fixed_head_rays=witnesses)
    with np.load(out / first_name, allow_pickle=False) as before, np.load(out / last_name, allow_pickle=False) as after:
        for camera in ("head", "right_head"):
            name = camera + "_world_from_camera_cv"
            a, b = before[name], after[name]
            angular = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
            if np.linalg.norm(a[:3, 3] - b[:3, 3]) > .00020 or np.rad2deg(angular) > .03:
                return None, dict(report, reason=f"{camera} not stationary during heel sweep")
            origins.append(b[:3, 3])
            y, x = np.nonzero(before[camera + "_depth_m"] > .08)
            p, rgb, valid = read_surface(before, camera, local, np.c_[x, y])
            valid &= target_support(model, p, rgb, center, axis, palette, tolerance=.006)
            p, rgb = p[valid], rgb[valid]
            uv, visible = project_surface(after, camera, local, p)
            p, rgb, uv = p[visible], rgb[visible], uv[visible]
            q, c, valid = read_surface(after, camera, local, uv, subpixel=True)
            color_diff = np.max(abs(rgb.astype(float) - c.astype(float)), axis=1)
            foreground = None
            if allow_foreground_occlusion:
                eye = (local @ b)[:3, 3]
                directions = p - eye
                directions /= np.linalg.norm(directions, axis=1)[:, None]
                depth_change = np.sum(directions * (q - p), axis=1)
                foreground = valid & (depth_change < -.010) & (color_diff > 30.)
                valid &= ~foreground
            valid &= target_support(model, q, c, center, axis, palette, tolerance=.006)
            valid &= color_diff <= 20.
            witnesses[camera] = stationary_ray_evidence(p, q, axis, valid, model.z[-1], foreground=foreground)
            if not witnesses[camera]["passed"]:
                return None, dict(report, reason=f"{camera} lacks measured RGB-D over distinct parts of the bottle")
            points.append(p[valid])
            matches.append(q[valid])
        if np.linalg.norm(origins[0] - origins[1]) < .04:
            return None, dict(report, reason="fixed head viewpoints are not independent")
        fit = track_rigid_pair(np.concatenate(points), np.concatenate(matches), center)
        if fit["status"] != "pair_matched":
            return None, dict(report, reason=fit.get("reason"))
        rotation, shift = fit.pop("R"), fit.pop("t")
        report["head_fit"] = fit
        if fit["center_shift_m"] > .00050 or fit["angle_deg"] > .20 or fit["residual_p90_m"] > .00025:
            return None, dict(report, reason="fixed head depth indicates motion or ambiguous fit")
        result = pose.copy()
        result[:3, :3] = rotation @ pose[:3, :3]
        result[:3, 3] = rotation @ pose[:3, 3] + shift
        k = after["wrist_intrinsic_cv"].astype(float)
        k[:2, 2] -= .5
        wrist = (after["wrist_depth_m"], after["wrist_rgb"], k, local @ after["wrist_world_from_camera_cv"])
        check = confirm_wrist_against_offsets(wrist,
                                              dict(origin_m=result[:3, 3].tolist(), upright=result[:3, 2].tolist()),
                                              model, colors)
        report["wrist_depth"] = check
        if check["status"] != "wrist_pose_confirmed_against_offsets":
            return None, dict(report, reason="new wrist depth could not distinguish the fitted bottle")
        report["status"] = "heel_stationarity_verified_from_two_fixed_heads_and_wrist"
        return result, report
