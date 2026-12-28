"""Collect one more contact-band wrist observation without touching the shelf."""

import numpy as np

from cherry_axial_pusher29 import slow_exact_polyline
from cherry_calibrated_body29 import check_visual_translation
from cherry_visual_retarget29 import translated_prefix
from dataset_station import as_array, capture
from full_shelf_active_view import guarded_observe
from recovery import Rejected


OFFSETS = ((.070, -.065, .025), (.065, -.060, .035), (.055, -.055, .035),
           (-.060, -.045, .020), (-.050, -.060, .010))


def view_candidate(camera, intrinsic, shape, point, shift):
    destination = camera[:3, 3] + shift
    before = point - camera[:3, 3]
    after = point - destination
    distance = np.linalg.norm(after)
    cv = camera[:3, :3].T @ after
    if cv[2] <= .08 or distance >= .34:
        return None
    uv = intrinsic @ cv / cv[2]
    if not (12 <= uv[0] < shape[1] - 12 and 12 <= uv[1] < shape[0] - 12):
        return None
    cos = before @ after / (np.linalg.norm(before) * distance)
    return dict(angle_deg=float(np.rad2deg(np.arccos(np.clip(cos, -1., 1.)))),
                target_uv=uv[:2].tolist(), range_m=float(distance), camera_shelf_m=destination.tolist())


def clearance_stages(delta):
    # Clear the shelf before moving across the neighboring column.
    x, y, z = delta
    return ([0., y, 0.], [0., 0., z], [x, 0., 0.])


def collect_view(hold, shelf, checker, pose, family, refit, aim, source, output):
    frame = np.asarray(checker.frame)
    with np.load(source, allow_pickle=False) as data:
        camera = np.linalg.inv(frame) @ data["wrist_world_from_camera_cv"]
        k = data["wrist_intrinsic_cv"]
        shape = data["wrist_depth_m"].shape
    center, shifted = check_visual_translation(refit, pose, family)
    point = np.asarray(aim) + center[:3, 3] - pose[:3, 3]
    candidates = []
    for offset in OFFSETS:
        delta = np.asarray(offset, dtype=float)
        row = view_candidate(camera, k, shape, point, delta)
        if row and row["angle_deg"] >= 15.:
            candidates.append((row, delta))
    candidates.sort(key=lambda x: x[0]["angle_deg"], reverse=True)
    report = dict(status="contact_view_not_admitted", candidates=[], contact_commands=0, arm_commands=0)
    measured = as_array(checker.b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    joints = checker.b.agent.robot.get_active_joints()[4:]
    indices = checker.indices
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in indices])
    rotation = checker.scene.plan_from_slot[:3, :3]
    saved = checker.start.copy()
    try:
        for row, delta in candidates:
            row.update(delta_shelf_m=delta.tolist(), original_hypotheses=0, shifted_hypotheses=0)
            report["candidates"].append(row)
            try:
                raw = [measured]
                for step in clearance_stages(delta):
                    if np.linalg.norm(step) > 1e-9:
                        raw.extend(translated_prefix(checker, raw[-1], rotation @ step, limits, .002))
                for family_name, variants in (("original_hypotheses", family), ("shifted_hypotheses", shifted)):
                    for i, variant in enumerate(variants):
                        checker.place(variant, measured)
                        for tick, q in enumerate(raw):
                            checker.world.set_qpos_all(q[indices])
                            hits = checker.world.check_collision()
                            if hits:
                                row["collision"] = dict(sample=tick, pairs=sorted(
                                    {tuple(sorted((h.link_name1, h.link_name2))) for h in hits}))
                                raise Rejected(f"camera shift collision for {family_name} index {i}")
                        row[family_name] += 1
                path, timing = slow_exact_polyline(measured[indices], np.asarray(raw)[1:, indices],
                                                   float(hold.env.control_timestep))
                obs, replay = guarded_observe(hold, hold.env, shelf, path,
                                             at_view=lambda view: capture(view, output, include_right_head=True))
                report.update(status=replay["status"], replay=replay, arm_commands=replay["arm_commands"],
                              shift_timing=timing)
                if obs is not None:
                    report["capture"] = output.name
                return report
            except Rejected as exc:
                row["reason"] = str(exc)
    finally:
        checker.start = saved
        checker.place(pose, saved)
    return report
