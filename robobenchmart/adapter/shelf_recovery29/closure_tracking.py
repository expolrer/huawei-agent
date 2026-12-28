"""Track a labeled package through closure using fresh RGB-D and fixed-camera calibration."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from close_refit import rgb_bins
from post_close import signed_residual
from radial_pose import RadialProfile
from recovery import rigid


CAMERAS = ("head", "right_head", "wrist")


def read_surface(obs, camera, local, xy, *, subpixel=False):
    depth = obs[camera + "_depth_m"]
    x, y = np.rint(xy).astype(int).T
    good = (x >= 0) & (x < depth.shape[1]) & (y >= 0) & (y < depth.shape[0])
    x, y = np.clip(x, 0, depth.shape[1] - 1), np.clip(y, 0, depth.shape[0] - 1)
    d = depth[y, x]
    good &= np.isfinite(d) & (d > .08)
    k = obs[camera + "_intrinsic_cv"]
    pose = local @ obs[camera + "_world_from_camera_cv"]
    u, v = x.astype(float), y.astype(float)
    if subpixel:
        x0, y0 = np.floor(xy).astype(int).T
        inside = (x0 >= 0) & (x0 + 1 < depth.shape[1]) & (y0 >= 0) & (y0 + 1 < depth.shape[0])
        x1, y1 = np.clip(x0, 0, depth.shape[1] - 2), np.clip(y0, 0, depth.shape[0] - 2)
        quad = np.stack([depth[y1 + j, x1 + i] for j, i in ((0, 0), (0, 1), (1, 0), (1, 1))])
        tx, ty = np.clip((xy - np.c_[x0, y0]).T, 0., 1.)
        interp = (inside & np.all(np.isfinite(quad) & (quad > .08), axis=0)
                  & (np.ptp(quad, axis=0) < .004))
        weights = np.stack(((1. - ty) * (1. - tx), (1. - ty) * tx, ty * (1. - tx), ty * tx))
        d = np.where(interp, np.sum(quad * weights, axis=0), d)
        u, v = np.where(interp, xy[:, 0], u), np.where(interp, xy[:, 1], v)
    xyz = (np.linalg.solve(k, np.stack((u + .5, v + .5, np.ones_like(x)))) * d).T
    return xyz @ pose[:3, :3].T + pose[:3, 3], obs[camera + "_rgb"][y, x], good


def target_support(model, xyz, rgb, middle, up, palette, *, tolerance):
    bins = rgb_bins(rgb)
    axial = abs((xyz - middle) @ up)
    return ((bins != 12) & (palette[bins] > .075)
            & (axial <= model.z[-1] / 2. + tolerance)
            & (signed_residual(model, xyz, middle, up)[1] < tolerance))


def project_surface(obs, camera, local, points):
    """Project measured shelf-frame points into a calibrated depth image."""
    cam = local @ obs[camera + "_world_from_camera_cv"]
    relative = (points - cam[:3, 3]) @ cam[:3, :3]
    rays = relative @ obs[camera + "_intrinsic_cv"].T
    with np.errstate(divide="ignore", invalid="ignore"):
        coords = rays[:, :2] / rays[:, 2:] - .5
    shape = obs[camera + "_depth_m"].shape
    valid = np.isfinite(coords).all(axis=1) & (relative[:, 2] > .08)
    valid &= np.all((coords >= 0.) & (coords < np.array(shape[::-1]) - 1.), axis=1)
    return coords.astype(np.float32), valid


def match_pair(before, after, camera, local, model, middle, up, palette, *, dense=False, subpixel=False):
    def support(points, colors, tolerance):
        return target_support(model, points, colors, middle, up, palette, tolerance=tolerance)

    return match_region_pair(before, after, camera, local, support, dense=dense, subpixel=subpixel)


def match_region_pair(before, after, camera, local, support, *, dense=False, subpixel=False):
    source, dest = [cv2.cvtColor(obs[camera + "_rgb"], cv2.COLOR_RGB2GRAY) for obs in (before, after)]
    y, x = np.nonzero(before[camera + "_depth_m"] > .08)
    xy = np.c_[x, y]
    points, colors, good = read_surface(before, camera, local, xy)
    selected = good & support(points, colors, .008)
    mask = np.zeros(source.shape, dtype=np.uint8)
    mask[y[selected], x[selected]] = 255
    if dense:
        # Use multiple separated points on observed material, not every pixel in a texture patch.
        ys, xs = np.nonzero(mask)
        indices = np.unique(np.c_[ys // 2, xs // 2], axis=0, return_index=True)[1][:100]
        candidates = np.c_[xs[indices], ys[indices]].astype(np.float32)[:, None, :]
    else:
        candidates = cv2.goodFeaturesToTrack(source, maxCorners=50, qualityLevel=.006, minDistance=2,
                                            blockSize=3, mask=mask)
    if candidates is None or len(candidates) < 3:
        return np.empty((0, 3)), np.empty((0, 3)), dict(source_pixels=int(selected.sum()), features=0, matched=0)
    flow = dict(winSize=(13, 13), maxLevel=1,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01))
    end, ok, _ = cv2.calcOpticalFlowPyrLK(source, dest, candidates, None, **flow)
    if end is None or ok is None:
        return np.empty((0, 3)), np.empty((0, 3)), dict(source_pixels=int(selected.sum()),
                                                        features=len(candidates), matched=0)
    inverse, unambiguous, _ = cv2.calcOpticalFlowPyrLK(dest, source, end, None, **flow)
    if inverse is None or unambiguous is None:
        return np.empty((0, 3)), np.empty((0, 3)), dict(source_pixels=int(selected.sum()),
                                                        features=len(candidates), matched=0)
    stable = ok.ravel().astype(bool) & unambiguous.ravel().astype(bool)
    stable &= np.linalg.norm((inverse - candidates).reshape(-1, 2), axis=1) <= .65
    if not stable.any():
        return np.empty((0, 3)), np.empty((0, 3)), dict(source_pixels=int(selected.sum()),
                                                        features=len(candidates), matched=0)
    i, j = candidates.reshape(-1, 2)[stable], end.reshape(-1, 2)[stable]
    p, _, first = read_surface(before, camera, local, i, subpixel=subpixel)
    q, colors, second = read_surface(after, camera, local, j, subpixel=subpixel)
    same_package = first & second & support(q, colors, .015)
    same_package &= np.linalg.norm(q - p, axis=1) <= .018
    used = np.flatnonzero(same_package)
    if dense:
        _, unique = np.unique(np.rint(j[used]).astype(int), axis=0, return_index=True)
        used = used[unique]
    return p[used], q[used], dict(source_pixels=int(selected.sum()), features=len(candidates), matched=len(used))


def track_rigid_pair(p, q, center, *, seed=29):
    if len(p) < 6 or p.shape != q.shape:
        return dict(status="tracking_stopped", reason="fewer than six accepted RGB-D correspondences")
    rng = np.random.default_rng(seed)
    best = None
    for i in range(97):
        sample = np.arange(len(p)) if i == 0 else rng.choice(len(p), 3, replace=False)
        if np.linalg.svd(p[sample] - p[sample].mean(0), compute_uv=False)[1] < .001:
            continue
        r, t = rigid(p[sample], q[sample])
        delta = np.linalg.norm(p @ r.T + t - q, axis=1)
        inliers = delta <= .003
        score = (int(inliers.sum()), -float(np.minimum(delta, .003).sum()))
        if best is None or score > best[0]:
            best = score, inliers
    if best is None or best[0][0] < max(6, int(np.ceil(.75 * len(p)))):
        return dict(status="tracking_stopped", reason="RGB-D correspondences do not move rigidly")
    x, y = p[best[1]], q[best[1]]
    spans = np.linalg.svd(x - x.mean(0), compute_uv=False) / np.sqrt(len(x))
    if spans[0] < .005 or spans[1] < .002:
        return dict(status="tracking_stopped", reason="observed package features are too concentrated",
                    rms_feature_span_m=spans.tolist())
    r, t = rigid(x, y)
    residual = np.linalg.norm(x @ r.T + t - y, axis=1)
    angle = float(np.rad2deg(Rotation.from_matrix(r).magnitude()))
    shift = float(np.linalg.norm(r @ center + t - center))
    if angle > 20. or shift > .015 or np.quantile(residual, .9) > .003:
        return dict(status="tracking_stopped", reason="observed motion or fitting error exceeds the temporal gate",
                    angle_deg=angle, center_shift_m=shift, residual_p90_m=float(np.quantile(residual, .9)))
    return dict(status="pair_matched", R=r, t=t, inliers=len(x), rms_feature_span_m=spans.tolist(),
                residual_p90_m=float(np.quantile(residual, .9)), angle_deg=angle, center_shift_m=shift)


def track_held_step(before, after, frame, model, endpoint, palette, *, cameras=CAMERAS):
    """Relocalize the held package after a bounded guarded move."""
    center = np.asarray(endpoint["center_slot_m"], dtype=float)
    axis = np.asarray(endpoint["signed_axis_slot"], dtype=float)
    local = np.linalg.inv(frame)
    if len(cameras) < 2 or len(set(cameras)) != len(cameras) or not set(cameras) <= set(CAMERAS):
        raise ValueError("held tracking needs at least two distinct calibrated cameras")
    parts = [match_pair(before, after, camera, local, model, center, axis, palette, dense=True, subpixel=True)
             for camera in cameras]
    source, dest = (np.concatenate([v[i] for v in parts]) for i in (0, 1))
    result = track_rigid_pair(source, dest, center)
    result["view_support"] = {camera: v[2] for camera, v in zip(cameras, parts)}
    if result["status"] == "pair_matched":
        rotation, offset = result.pop("R"), result.pop("t")
        result.update(center_slot_m=(rotation @ center + offset).tolist(),
                      signed_axis_slot=(rotation @ axis).tolist())
    return result


def audit_closure_track(out, frame, asset, tip_track, samples, *, dense=False, subpixel=False):
    if tip_track.get("status") != "signed_axis_tracked" or not samples:
        return dict(status="tracking_stopped", reason="missing pre-closure signed axis or synchronized frames")
    prior = tip_track["final"]
    center, up, palette = [np.asarray(prior[k], float) for k in ("center", "signed_axis", "color_signature")]
    local = np.linalg.inv(frame)
    model = RadialProfile.from_glb(asset)
    trace = []
    for x, y in zip(samples, samples[1:]):
        if y["tick"] != x["tick"] + 1:
            return dict(status="tracking_stopped", reason="missing closure RGB-D frame", trace=trace)
        with np.load(out / x["file"], allow_pickle=False) as old, np.load(out / y["file"], allow_pickle=False) as new:
            views = [match_pair(old, new, camera, local, model, center, up, palette,
                                dense=dense, subpixel=subpixel)
                     for camera in CAMERAS]
        a, b = (np.concatenate([r[i] for r in views]) for i in (0, 1))
        fit = track_rigid_pair(a, b, center, seed=y["tick"])
        fit.update(tick=y["tick"], measured_jaws_m=y["jaws_m"],
                   evidence_by_camera={camera: r[2] for camera, r in zip(CAMERAS, views)})
        if fit["status"] != "pair_matched":
            return dict(status="tracking_stopped", reason=fit["reason"], stop_tick=y["tick"], last=fit, trace=trace)
        r, t = fit.pop("R"), fit.pop("t")
        center, up = r @ center + t, r @ up
        trace.append(dict(fit, center_slot_m=center.tolist(), signed_axis_slot=up.tolist()))
    if not trace:
        return dict(status="tracking_stopped", reason="no closure frame pairs", trace=[])
    return dict(status="closure_axis_tracked", final=trace[-1], trace=trace, motion_authorized=False)


def audit_held_endpoint(out, frame, asset, tip_track, samples, incremental, *, anchors=None):
    """Cross-check the chained estimate against direct matches to early closure frames."""
    if tip_track.get("status") != "signed_axis_tracked" or incremental.get("status") != "closure_axis_tracked":
        return dict(status="held_endpoint_unresolved", reason="missing continuous closure track")
    by_tick = {r["tick"]: r for r in samples}
    ticks = (1, 2, 3) if anchors is None else anchors
    early = [r for r in incremental["trace"] if r["tick"] in ticks and r["tick"] < samples[-1]["tick"]]
    if 0 not in by_tick or not early:
        return dict(status="held_endpoint_unresolved", reason="missing early synchronized frames")
    prior = tip_track["final"]
    states = [(0, np.asarray(prior["center"]), np.asarray(prior["signed_axis"]))]
    states.extend((r["tick"], np.asarray(r["center_slot_m"]), np.asarray(r["signed_axis_slot"])) for r in early)
    local, palette = np.linalg.inv(frame), np.asarray(prior["color_signature"])
    model = RadialProfile.from_glb(asset)
    latest = samples[-1]
    result = []
    with np.load(out / latest["file"], allow_pickle=False) as closed:
        for t, center, up in states:
            with np.load(out / by_tick[t]["file"], allow_pickle=False) as old:
                views = [match_pair(old, closed, camera, local, model, center, up, palette,
                                    dense=True, subpixel=True) for camera in CAMERAS]
            a, b = (np.concatenate([r[i] for r in views]) for i in (0, 1))
            fit = track_rigid_pair(a, b, center, seed=t)
            fit.update(anchor_tick=t, final_tick=latest["tick"],
                       evidence_by_camera={camera: r[2] for camera, r in zip(CAMERAS, views)})
            if fit["status"] == "pair_matched":
                rot, shift = fit.pop("R"), fit.pop("t")
                fit.update(center_slot_m=(rot @ center + shift).tolist(), signed_axis_slot=(rot @ up).tolist())
                if t == 0:
                    fit["measured_pair_slots_m"] = dict(before=a.tolist(), after=b.tolist())
            result.append(fit)
    matched = [r for r in result if r["status"] == "pair_matched"]
    note = dict(direct_matches=result, motion_authorized=False)
    if len(matched) < 2:
        return dict(note, status="held_endpoint_unresolved", reason="not enough direct matches across closure")
    trans = np.asarray([r["center_slot_m"] for r in matched])
    axes = np.asarray([r["signed_axis_slot"] for r in matched])
    shift_spread = float(np.max(np.linalg.norm(trans[:, None] - trans, axis=-1)))
    angle_spread = float(np.rad2deg(np.arccos(np.clip(np.min(axes @ axes.T), -1., 1.))))
    note.update(direct_center_spread_m=shift_spread, direct_axis_spread_deg=angle_spread)
    if shift_spread > .003 or angle_spread > 5.:
        return dict(note, status="held_endpoint_unresolved", reason="direct visual matches disagree")
    center = np.median(trans, axis=0)
    up = np.mean(axes, axis=0)
    up /= np.linalg.norm(up)
    previous = incremental["final"]
    return dict(note, status="held_endpoint_cross_checked", center_slot_m=center.tolist(), signed_axis_slot=up.tolist(),
                shift_from_incremental_m=float(np.linalg.norm(center - previous["center_slot_m"])),
                angle_from_incremental_deg=float(np.rad2deg(np.arccos(np.clip(up @ previous["signed_axis_slot"],
                                                                               -1., 1.)))))


def audit_supported_step_track(out, frame, asset, endpoint, palette, samples, expected_final_tick):
    """Require all synchronized frames and a final visual cross-check."""
    report = dict(status="post_step_pose_unresolved", motion_authorized=False)
    if [r["tick"] for r in samples] != list(range(expected_final_tick + 1)) or expected_final_tick < 4:
        return dict(report, reason="supported step did not capture every control tick")
    seed = dict(status="signed_axis_tracked",
                final=dict(center=endpoint["center_slot_m"], signed_axis=endpoint["signed_axis_slot"],
                           color_signature=palette))
    chained = audit_closure_track(out, frame, asset, seed, samples, dense=True, subpixel=True)
    report["incremental"] = chained
    if chained["status"] != "closure_axis_tracked":
        return dict(report, reason=chained["reason"])
    anchors = {expected_final_tick // 3, expected_final_tick // 2, 2 * expected_final_tick // 3}
    checked = audit_held_endpoint(out, frame, asset, seed, samples, chained, anchors=anchors)
    report["cross_check"] = checked
    if checked["status"] != "held_endpoint_cross_checked":
        return dict(report, reason=checked["reason"])
    if checked["shift_from_incremental_m"] > .003 or checked["angle_from_incremental_deg"] > 5.:
        return dict(report, reason="step endpoint disagrees with the consecutive-frame track")
    return dict(report, status="post_step_pose_cross_checked", center_slot_m=checked["center_slot_m"],
                signed_axis_slot=checked["signed_axis_slot"])
