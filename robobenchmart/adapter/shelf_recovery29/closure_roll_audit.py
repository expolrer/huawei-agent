"""Compare separate, depth-calibrated texture poses before and after closure."""

import numpy as np
from scipy.spatial.transform import Rotation

from bottle_roll import estimate_texture_roll
from metric_depth_refit import robust_depth_refit
from recovery import Rejected


def axial_change(before, after):
    q = Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).as_quat()
    return float((2. * np.rad2deg(np.arctan2(q[2], q[3])) + 180.) % 360. - 180.)


def closed_phase_report(out, frame, fit, asset, *, mid_insertion=()):
    names = ("pregrasp_scan.npz", "before_close_rgbd.npz", "after_close_rgbd.npz")
    phases = {}
    poses = {}
    for name in (*names, *mid_insertion):
        row = {}
        phases[name] = row
        with np.load(out / name, allow_pickle=False) as obs:
            row["wrist_origin_world_m"] = obs["wrist_world_from_camera_cv"][:3, 3].tolist()
        try:
            metric = robust_depth_refit(out, frame, fit, asset, frame_name=name, pixel_center=.5)
        except Rejected as error:
            row.update(status="depth_insufficient", reason=str(error))
            continue
        pose = np.asarray(metric["slot_pose"], dtype=float)
        texture = estimate_texture_roll(out, frame, asset, pose, filenames=(name,))
        row.update(metric=metric, texture=texture)
        best = texture.get("best")
        if best is None or metric["status"] != "mesh_depth_diagnostic_supported":
            row["status"] = "depth_or_texture_insufficient"
            continue
        heldout = [v["holdout"]["correlation"] for v in best["views"].values()]
        if any(c is None or c < .65 for c in heldout) or texture.get("nonlocal_peak_margin", 0.) < .08:
            row["status"] = "ambiguous_texture"
            continue
        row["status"] = "phase_texture_supported"
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", best["degrees"], degrees=True).as_matrix()
        poses[name] = pose
        row["depth_texture_pose_slot"] = pose.tolist()

    def compare(a, b):
        if a not in poses or b not in poses:
            return dict(status="insufficient_phase_evidence")
        left, right = poses[a], poses[b]
        base = left[:3, 3]
        after = right[:3, 3]
        axis = np.rad2deg(np.arccos(np.clip(left[:3, 2] @ right[:3, 2], -1., 1.)))
        return dict(status="two_phase_estimates", base_delta_m=float(np.linalg.norm(after - base)),
                    axis_delta_deg=float(axis), axial_delta_deg=axial_change(left, right))

    candidates = []
    for name in (names[0], *mid_insertion):
        separation = np.linalg.norm(np.subtract(phases[name]["wrist_origin_world_m"],
                                                phases[names[1]]["wrist_origin_world_m"]))
        same = compare(name, names[1])
        cross = (separation >= .04 and same["status"] == "two_phase_estimates"
                 and same["base_delta_m"] <= .004 and same["axis_delta_deg"] <= 2.
                 and abs(same["axial_delta_deg"]) <= 5.)
        candidates.append(dict(against_preclose=name, wrist_separation_m=float(separation),
                               comparison=same, sufficient_view_agreement=bool(cross)))
    return dict(phases=phases, preclosure_views=candidates,
                preclosure_two_views_agree=any(c["sufficient_view_agreement"] for c in candidates),
                closure=compare(*names[1:]),
                motion_authorized=False)
