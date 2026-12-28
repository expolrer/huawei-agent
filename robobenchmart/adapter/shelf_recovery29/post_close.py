"""Refit a grasped can from calibrated RGB-D, retaining both end labels."""

from contextlib import ExitStack, nullcontext

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from close_refit import depth_points, rgb_bins, template_colors
from held_depth_agreement import CAMERAS, projected_depths, same_measured_surface
from radial_pose import DepthView, RadialProfile, axes, upright_to


def signed_residual(profile, points, middle, up):
    center = points - middle
    h = center @ up
    r = np.linalg.norm(center - h[:, None] * up, axis=1)
    half = profile.z[-1] / 2.
    return np.stack([profile.residual(np.c_[half + sign * h, r]) for sign in (-1, 1)])


def integer_mm_midpoint_frame(source):
    result = {name: source[name] for name in source.files}
    for camera in CAMERAS:
        name = camera + "_depth_m"
        raw = result[name]
        positive = raw > 0.
        mm = raw[positive].astype(float) * 1000.
        if not len(mm) or not np.isfinite(raw).all() or np.max(abs(mm - np.rint(mm))) > .003:
            raise ValueError("expected raw noninterpolated integer-millimetre depth")
        result[name] = np.where(positive, raw + .0005, raw)
    return result


def refit_signed_held_can(out, frame, asset, tip_track, *, extra_observations=(), depth_profile_audit=False,
                          integer_mm_midpoint_probe=False):
    """Refit fresh depth after grasping, without choosing the axis sign again."""
    if tip_track.get("status") != "signed_axis_tracked":
        return dict(status="signed_held_unresolved", reason="missing continuous visual end label")
    prior = tip_track["final"]
    middle, up = np.asarray(prior["center"]), np.asarray(prior["signed_axis"])
    local = np.linalg.inv(frame)
    model = RadialProfile.from_glb(asset)
    palette = np.asarray(prior.get("color_signature"), dtype=float)
    if palette.shape != (13,) or not np.isfinite(palette).all() or not np.isclose(palette.sum(), 1.):
        return dict(status="signed_held_unresolved", reason="missing tracked RGB target template")

    names = ("shared_closed_rgbd.npz", *extra_observations)
    if len(names) > 3 or len(set(names)) != len(names):
        raise ValueError("signed held refit needs at most three distinct stationary observations")
    clouds, depth_views, cameras, counts = {}, {}, {}, {}
    with ExitStack() as opened:
        before = opened.enter_context(np.load(out / "shared_before_close_rgbd.npz", allow_pickle=False))
        captures = [opened.enter_context(np.load(out / name, allow_pickle=False)) for name in names]
        if integer_mm_midpoint_probe:
            before = integer_mm_midpoint_frame(before)
            captures = [integer_mm_midpoint_frame(view) for view in captures]
        for camera in CAMERAS:
            pieces, color_count, neutral_count, best_count = [], 0, 0, -1
            for closed in captures:
                points, rgb, t = depth_points(closed, camera, local, pixel_center=.5)
                residual = signed_residual(model, points, middle, up)[1]
                h = abs((points - middle) @ up)
                bins = rgb_bins(rgb)
                shell = (residual < .011) & (h < model.z[-1] / 2. + .008)
                colored = shell & (palette[bins] > .075) & (bins != 12)
                neutral = np.flatnonzero(shell & (bins == 12) & (rgb.max(axis=1) >= 35) & (residual < .004))
                # Gray points need two corroborating views before contact.
                agreement = np.zeros((len(CAMERAS), len(neutral)), dtype=bool)
                for i, name in enumerate(CAMERAS):
                    z, pixels = projected_depths(points[neutral], before, name, local, pixel_center=.5)
                    agreement[i] = same_measured_surface(z, pixels, tolerance=.0025)
                accepted = np.zeros(len(neutral), dtype=bool)
                for i, a in enumerate(CAMERAS):
                    for j, b in enumerate(CAMERAS[:i]):
                        base = before[a + "_world_from_camera_cv"][:3, 3] - before[b + "_world_from_camera_cv"][:3, 3]
                        if np.linalg.norm(base) >= .04:
                            accepted |= agreement[i] & agreement[j]
                take = np.flatnonzero(colored).tolist() + neutral[accepted].tolist()
                pieces.append(points[take])
                color_count += int(colored.sum())
                neutral_count += int(accepted.sum())
                if len(take) > best_count:
                    best_count = len(take)
                    k = closed[camera + "_intrinsic_cv"].copy()
                    k[:2, 2] -= .5
                    depth_views[camera] = DepthView.measured(closed[camera + "_depth_m"], k, np.linalg.inv(t))
                    cameras[camera] = t[:3, 3]
            chosen = np.vstack(pieces)
            clouds[camera] = chosen[np.unique(np.floor(chosen / .0025), axis=0, return_index=True)[1]]
            counts[camera] = dict(color=color_count, corroborated_neutral=neutral_count,
                                  retained=len(clouds[camera]))
    used = [name for name, pts in clouds.items() if len(pts) >= 18]
    report = dict(status="signed_held_unresolved", points_by_camera=counts, prior_tick=prior["tick"],
                  stationary_observations=len(names))
    if (len(used) < 2 or sum(len(clouds[name]) for name in used) < 50
            or max(np.linalg.norm(cameras[a] - cameras[b]) for a in used for b in used) < .04):
        return dict(report, reason="insufficient fresh surface from independent views")

    u, v = axes(up)
    points = np.concatenate([clouds[name] for name in used])
    weights = np.concatenate([np.full(len(clouds[name]), 1. / np.sqrt(len(clouds[name]))) for name in used])
    bounds = np.r_[[.012] * 3, [np.deg2rad(7.)] * 2]

    def pose_at(x):
        return middle + x[:3], Rotation.from_rotvec(x[3] * u + x[4] * v).apply(up)

    def objective(x):
        center, axis = pose_at(x)
        return signed_residual(model, points, center, axis)[1] * weights

    fit = least_squares(objective, np.zeros(5), bounds=(-bounds, bounds), max_nfev=85,
                        loss="soft_l1", f_scale=.0004)
    center, axis = pose_at(fit.x)
    drift = float(np.linalg.norm(center - middle))
    angle = float(np.rad2deg(np.arccos(np.clip(axis @ up, -1., 1.))))
    span = float(np.ptp(np.quantile((points - center) @ axis, [.02, .98])))
    coverage = {name: float(np.mean(signed_residual(model, clouds[name], center, axis)[1] < .005)) for name in used}
    origin = center - axis * model.z[-1] / 2.
    rotation = upright_to(axis)
    surface = model.support_points(96) @ rotation.T + origin
    conflicts = {name: depth_views[name].conflict(surface) for name in used}
    report.update(center_slot_m=center.tolist(), signed_axis_slot=axis.tolist(), observed_shift_m=drift,
                  observed_axis_change_deg=angle, visible_span_m=span, inlier_fraction=coverage, free_space=conflicts)
    if (not fit.success or min(coverage.values()) < .84 or span < .45 * model.z[-1] or drift > .012 or angle > 7.
            or any(x is None or x["conflict_rate"] > .16 for x in conflicts.values())):
        return dict(report, reason="signed fit failed depth, motion, or free-space gates")
    if depth_profile_audit:
        report["depth_sensitivity"] = stationary_depth_sensitivity(model, clouds, used, pose_at, bounds, fit.x)
    if integer_mm_midpoint_probe:
        report["integer_mm_midpoint_probe_m"] = .0005
    return dict(report, status="signed_held_refit", motion_authorized=False)


def stationary_depth_sensitivity(model, clouds, used, pose_at, bounds, center_parameters):
    """Challenge the fitted depth with independent views and refitted nuisance parameters."""
    def error(name, x):
        center, direction = pose_at(x)
        return signed_residual(model, clouds[name], center, direction)[1]

    def score(x):
        return {name: float(np.quantile(error(name, x), .9)) for name in used}

    def objective(x, selected):
        return np.concatenate([error(name, x) / np.sqrt(len(clouds[name])) for name in selected])

    base = pose_at(center_parameters)[0]
    offsets = []
    idx = np.array([0, 2, 3, 4])
    for dy in (-.0015, -.001, -.0005, -.00025, 0., .00025, .0005, .001, .0015):
        params = center_parameters.copy()
        params[1] += dy
        if abs(params[1]) > bounds[1]:
            continue

        def expand(x):
            current = params.copy()
            current[idx] = x
            return current

        fit = least_squares(lambda x: objective(expand(x), used), params[idx], bounds=(-bounds[idx], bounds[idx]),
                            max_nfev=85, loss="soft_l1", f_scale=.0004)
        estimate = expand(fit.x)
        offsets.append(dict(offset_m=dy, optimizer_converged=bool(fit.success),
                            p90_by_camera_m=score(estimate), cost=float(fit.cost)))

    holdouts = []
    if len(used) >= 3:
        for held in used:
            keep = [name for name in used if name != held]
            fit = least_squares(lambda x: objective(x, keep), center_parameters, bounds=(-bounds, bounds),
                                max_nfev=85, loss="soft_l1", f_scale=.0004)
            offset = pose_at(fit.x)[0] - base
            holdouts.append(dict(held_out=held, fit_views=keep, center_offset_m=offset.tolist(),
                                 optimizer_converged=bool(fit.success), p90_by_camera_m=score(fit.x)))
    estimates = [0., *(row["center_offset_m"][1] for row in holdouts)]
    return dict(offset_hypotheses=offsets, leave_one_camera_out=holdouts,
                depth_spread_m=float(np.ptp(estimates)) if holdouts else None,
                calibration_claim=False, motion_authorized=False)


def refit_held_can(out, frame, asset, prior_poses, extra_observations=(), *, sparse_audit_only=False,
                  reject_occluders=None, synchronized_depth=False):
    """Estimate the axis line, not which end is up; never seed from actor poses."""
    model = RadialProfile.from_glb(asset)
    pose = np.asarray(prior_poses[1], dtype=float)
    up = pose[:3, 2]
    middle = pose[:3, 3] + up * model.z[-1] / 2.
    local = np.linalg.inv(frame)
    with np.load(out / "visual_points.npz", allow_pickle=False) as points, \
            np.load(out / "after.npz", allow_pickle=False) as reference:
        palette = template_colors(reference, points["after"], local)
    samples, depths, counts, origins = {}, {}, {}, {}
    added, depth_agreement = {}, {}
    for index, name in enumerate(("shared_closed_rgbd.npz", *extra_observations)):
        prep = np.load(out / "shared_before_close_rgbd.npz", allow_pickle=False) if (
            index == 0 and synchronized_depth) else nullcontext()
        with np.load(out / name, allow_pickle=False) as obs, prep as before:
            for camera in (("head", "right_head", "wrist") if index == 0 else ("head", "right_head")):
                label = f"head_scan_{index}_{camera}" if index else camera
                cloud, rgb, t = depth_points(obs, camera, local)
                h = (cloud - middle) @ up
                near = signed_residual(model, cloud, middle, up).min(0) < .014
                bins = rgb_bins(rgb)
                shell = near & (abs(h) < model.z[-1] / 2. + .010)
                take = shell & (palette[bins] > .075) & (bins != 12)
                if index == 0 and (reject_occluders is not None or before is not None):
                    gray = np.flatnonzero(shell & (bins == 12) & (rgb.max(axis=1) >= 35))
                    accepted = gray
                    if before is not None:
                        from held_depth_agreement import neutral_support

                        keep, agreement = neutral_support(cloud[gray], camera, before, obs, local)
                        depth_agreement[label] = agreement
                        accepted = gray[keep]
                    if reject_occluders is not None and len(accepted):
                        accepted = accepted[reject_occluders(camera, cloud[accepted], t[:3, 3])]
                    take[accepted] = True
                    added[label] = int(len(accepted))
                pts = cloud[take]
                samples[label] = pts[np.unique(np.floor(pts / .0025).astype(int), axis=0, return_index=True)[1]]
                counts[label] = len(samples[label])
                depths[label] = DepthView.measured(obs[camera + "_depth_m"], obs[camera + "_intrinsic_cv"],
                                                   np.linalg.inv(t))
                origins[label] = t[:3, 3]
    evidence = dict(status="held_observation_insufficient", points_by_camera=counts)
    if reject_occluders is not None:
        evidence["raw_neutral_pixels_cleared_by_geometry"] = added
    if synchronized_depth:
        evidence["synchronized_depth_agreement"] = depth_agreement
        evidence["raw_neutral_pixels_retained"] = added
    used = [name for name, n in counts.items() if n >= (5 if sparse_audit_only else 18)]
    if (len(used) < 2 or sum(counts[name] for name in used) < 50
            or max(np.linalg.norm(origins[a] - origins[b]) for a in used for b in used) < .04):
        evidence["reason"] = "insufficient target surface from independent views"
        return evidence
    u, v = axes(up)
    pts = np.concatenate([samples[name] for name in used])
    weights = np.concatenate([np.full(counts[name], np.sqrt(len(pts) / counts[name])) for name in used])

    def pose_at(params):
        return middle + params[:3], Rotation.from_rotvec(params[3] * u + params[4] * v).apply(up)

    def objective(params, indices=None):
        center, axis = pose_at(params)
        samples_ = pts if indices is None else pts[indices]
        scale = weights if indices is None else weights[indices]
        return signed_residual(model, samples_, center, axis).mean(0) * scale

    limits = np.r_[[.014] * 3, [np.deg2rad(7.)] * 2]
    solved = least_squares(objective, np.zeros(5), bounds=(-limits, limits), loss="soft_l1", f_scale=.003,
                           max_nfev=80)
    center, axis = pose_at(solved.x)
    end_span = float(np.ptp(np.quantile((pts - center) @ axis, [.02, .98])))
    delta = float(np.linalg.norm(center - middle))
    angle = float(np.rad2deg(np.arccos(np.clip(axis @ up, -1., 1.))))
    coverage = {name: np.mean(signed_residual(model, samples[name], center, axis) < .005, axis=1).tolist()
                for name in used}
    evidence.update(center_slot_m=center.tolist(), axis_slot=axis.tolist(), estimated_center_shift_m=delta,
                    estimated_axis_shift_deg=angle, signed_inlier_fraction=coverage, visible_span_m=end_span)
    if sparse_audit_only:
        rng = np.random.default_rng(426)
        segments = np.cumsum([0, *(counts[name] for name in used)])
        shifts = []
        angles = []
        for _ in range(32):
            selected = np.concatenate([rng.integers(lo, hi, hi - lo) for lo, hi in zip(segments[:-1], segments[1:])])
            audit = least_squares(objective, solved.x, args=(selected,), bounds=(-limits, limits),
                                  loss="soft_l1", f_scale=.003, max_nfev=60)
            other_center, other_axis = pose_at(audit.x)
            shifts.append(float(np.linalg.norm(other_center - center)))
            angles.append(float(np.rad2deg(np.arccos(np.clip(other_axis @ axis, -1., 1.)))))
        return dict(evidence, status="sparse_resampling_diagnostic_only",
                    center_resample_p95_m=float(np.quantile(shifts, .95)),
                    axis_resample_p95_deg=float(np.quantile(angles, .95)),
                    reason="resampling does not verify motion clearance or remove occlusion bias")
    if (not solved.success or delta > .014 or angle > 7. or end_span < .45 * model.z[-1]
            or any(min(x) < .84 for x in coverage.values())):
        evidence["reason"] = "retained views disagree or do not constrain both catalog hypotheses"
        return evidence
    fits = []
    for sign in (-1, 1):
        rot = upright_to(sign * axis)
        origin = center - sign * axis * model.z[-1] / 2.
        surface = model.support_points(96) @ rot.T + origin
        verification = {name: depths[name].conflict(surface) for name in used}
        if any(x is None or x["conflict_rate"] > .16 for x in verification.values()):
            evidence["reason"] = "depth projection conflicts with an updated orientation"
            evidence["conflicting_views"] = verification
            return evidence
        fit = np.eye(4)
        fit[:3, :3], fit[:3, 3] = rot, origin
        fits.append(fit.tolist())
    status = "two_pose_refit" if not synchronized_depth or reject_occluders is not None else "two_pose_depth_diagnostic"
    return dict(evidence, status=status, slot_poses=fits)


def checked_head_scan(env, target, frame, frozen_file, poses, tilt, pan, *, attached=True):
    from carry_check import contact_depths
    from shared_exit import SharedExitCheck

    checker = SharedExitCheck(env, target, frame, frozen_file)
    names = [joint.name for joint in checker.b.agent.robot.get_active_joints()][4:]
    indices = [names.index(name) for name in ("head_pan_joint", "head_tilt_joint")]
    start = checker.start[indices]
    end = np.array([pan, tilt], dtype=float)
    dt = float(checker.b.control_timestep)
    distance = float(np.max(np.abs(end - start)))
    seconds = max(.9, 1.875 * distance / .32, np.sqrt(5.8 * distance / 1.2))
    clock = np.linspace(0., 1., int(np.ceil(seconds / dt)) + 1)
    blend = clock**3 * (10. - 15. * clock + 6. * clock**2)
    path = start + blend[:, None] * (end - start)
    probes = np.stack((path[1:], (path[1:] + path[:-1]) / 2.), axis=1).reshape(-1, 2)
    for index, p in enumerate(poses):
        q = checker.start.copy()
        checker.place(np.asarray(p), q, attach=attached)
        initial = contact_depths(checker.world)
        if (not attached and initial) or any(checker.label not in pair or depth > .003 for pair, depth in initial.items()):
            return dict(status="head_scan_rejected", hypothesis=index, reason="unverified existing collision")
        for value in probes:
            q[indices] = value
            checker.pp.robot.set_qpos(q, True)
            checker.world.set_qpos_all(q[checker.indices])
            current = contact_depths(checker.world)
            for pair, depth in current.items():
                if pair not in initial or depth > initial[pair] + .0001:
                    return dict(status="head_scan_rejected", hypothesis=index,
                                reason=f"new or increased head motion contact: {pair}")
    return dict(status="head_scan_path_verified", head_path=path.tolist(), start_rad=start.tolist(),
                goal_rad=end.tolist(), swept_samples_per_pose=len(probes))
