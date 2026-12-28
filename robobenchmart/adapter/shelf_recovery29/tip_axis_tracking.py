"""Track which end of a round package is up while its axis is still visible."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from radial_pose import AmbiguousFit, DepthView, RadialProfile, estimate, estimate_supported_upright
from recovery import Rejected, cluster_indices, color_ranked_component, color_signature, foreground


def unsigned_fit(points, model, origins, views, *, upright=False, lateral=None):
    half = model.z[-1] / 2.
    try:
        base, axis, evidence = estimate(points, model, origins, upright, views)
        center = base + half * axis
    except Rejected as error:
        if upright and lateral is not None:
            base, axis, evidence = estimate_supported_upright(points, model, lateral, views)
            center = base + half * axis
            evidence["measured_axis_span_m"] = float(np.ptp(np.quantile(points[:, 2], [.02, .98])))
        elif isinstance(error, AmbiguousFit):
            fits = [r for r in error.hypotheses if r["views"]
                    and all(v["conflict_rate"] <= .16 for v in r["views"])]
            if not fits:
                raise Rejected("no depth-consistent can axis") from error
            evidence = min(fits, key=lambda r: r["error_m"])
            axis = np.asarray(evidence["upright"])
            center = np.asarray(evidence["origin_m"]) + half * axis
            for fit in fits:
                if fit["error_m"] > evidence["error_m"] + .00065:
                    continue
                other = np.asarray(fit["upright"])
                middle = np.asarray(fit["origin_m"]) + half * other
                if abs(other @ axis) < .95 or np.linalg.norm(middle - center) > .010:
                    raise Rejected("multiple different can axis lines explain the RGB-D")
        else:
            raise
    return dict(axis=axis.tolist(), center=center.tolist(), residual_m=evidence["error_m"],
                measured_span_m=evidence["measured_axis_span_m"])


def resolve_sequence(rows, *, settle_samples=4):
    """Carry the upright end label through a contiguous visual track."""
    previous = None
    history = []
    steady = 0
    for row in rows:
        if "axis" not in row:
            return dict(status="temporal_axis_unresolved", reason=row["reason"], stop_tick=row["tick"],
                        tracked=history)
        axis = np.asarray(row["axis"])
        center = np.asarray(row["center"])
        if previous is None:
            if row["tick"] != 0 or abs(axis[2]) < np.cos(np.deg2rad(12.)):
                return dict(status="temporal_axis_unresolved", reason="no visually upright initial axis", tracked=[])
            signed = axis if axis[2] > 0. else -axis
            angle, shift = 0., 0.
        else:
            last, old_center, tick = previous
            dot = float(axis @ last)
            signed = axis if dot >= 0. else -axis
            angle = float(np.rad2deg(np.arccos(np.clip(abs(dot), 0., 1.))))
            shift = float(np.linalg.norm(center - old_center))
            sparse = row["tick"] != tick + 1
            if (row["tick"] <= tick or angle > 58. or shift > .060
                    or (sparse and (steady < settle_samples or angle > 4. or shift > .003))):
                return dict(status="temporal_axis_unresolved", reason="axis continuity not observed",
                            stop_tick=row["tick"], angle_change_deg=angle, center_delta_m=shift, tracked=history)
            steady = steady + 1 if angle <= 4. and shift <= .003 else 0
        history.append(dict(row, signed_axis=signed.tolist(), axis_change_deg=angle, center_delta_m=shift))
        previous = signed, center, row["tick"]
    if not history or steady < settle_samples:
        return dict(status="temporal_axis_unresolved", reason="no sustained end-of-track stillness", tracked=history)
    return dict(status="signed_axis_tracked", final=history[-1], tracked=history)


def audit_tip_track(out, frame, roi, asset, tick_files, *, lateral=None):
    profile = RadialProfile.from_glb(asset)
    slot_from_world = np.linalg.inv(frame)
    expanded = roi.copy()
    expanded[0, :2] -= profile.z[-1]
    expanded[1, :2] += profile.z[-1]
    cameras = ("head", "right_head", "wrist")
    signature = None
    rows = []
    with np.load(out / "before_empty.npz", allow_pickle=False) as empty:
        for tick, path in tick_files:
            clouds, colors, origins, views = [], [], [], []
            try:
                with np.load(out / path, allow_pickle=False) as obs:
                    for name in cameras:
                        pose = obs[name + "_world_from_camera_cv"]
                        old = empty[name + "_world_from_camera_cv"]
                        k = obs[name + "_intrinsic_cv"]
                        drift_deg = np.rad2deg(Rotation.from_matrix(old[:3, :3].T @ pose[:3, :3]).magnitude())
                        if (np.linalg.norm(old[:3, 3] - pose[:3, 3]) > .0002 or drift_deg > .02
                                or not np.allclose(k, empty[name + "_intrinsic_cv"], rtol=0, atol=1e-5)):
                            raise Rejected("camera moved away from empty-slot calibration")
                        k = np.array(k, dtype=float, copy=True)
                        # Convert the renderer's half-pixel centers to array indices.
                        k[:2, 2] -= .5
                        slot_camera = slot_from_world @ pose
                        depth = obs[name + "_depth_m"]
                        points, pixels = foreground(depth, empty[name + "_depth_m"], k, slot_camera,
                                                    roi if tick == 0 else expanded, with_pixels=True)
                        if len(points):
                            clouds.append(points)
                            colors.append(obs[name + "_rgb"][pixels])
                            origins.append(slot_camera[:3, 3])
                        views.append(DepthView.measured(depth, k, np.linalg.inv(slot_camera)))
                if not clouds:
                    raise Rejected("no visible foreground depth")
                points, rgb = np.concatenate(clouds), np.concatenate(colors)
                if tick == 0:
                    groups = cluster_indices(points)
                    if len(groups) != 1:
                        raise Rejected("upright observation lacks a unique foreground component")
                    points, rgb = points[groups[0]], rgb[groups[0]]
                    signature = color_signature(rgb)
                else:
                    selected, _ = color_ranked_component(points, rgb, signature)
                    if selected is None:
                        raise Rejected("cannot re-identify the target by packaging color")
                    _, indices = cKDTree(points).query(selected)
                    points, rgb = selected, rgb[indices]
                fitted = unsigned_fit(points, profile, origins, views, upright=tick == 0, lateral=lateral)
                rows.append(dict(tick=tick, points=len(points), color_signature=color_signature(rgb).tolist(), **fitted))
            except Rejected as error:
                rows.append(dict(tick=tick, reason=str(error)))
                break
    return resolve_sequence(rows)
