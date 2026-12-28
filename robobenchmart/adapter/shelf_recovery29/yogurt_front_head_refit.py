"""Refit a foreground bottle from independent fixed-wrist and head observations."""

import numpy as np

from rear_depth_fusion_audit import centered_depth, fuse
from recovery import Rejected
from shelf_arm_frames import cell_from_verified_shelf
from short_bottle_upright_audit import read_views


def bundle(views, model, crop, floor):
    views = centered_depth(views, .001)
    result = fuse(views, crop, model, floor)
    row = result.get("deck_sensitivity", {}).get("0.0", {})
    return dict(fit=row.get("fit"), reason=row.get("reason", result.get("reason")),
                points=result["unique_points"], crop_samples=result["crop_samples"])


def compare_independent(front_wrist, head, original_wrist):
    labels = ("front_wrist", "head", "original_wrist")
    fits = (front_wrist, head, original_wrist)
    result = dict(status="head_front_not_observable", motion_authorized=False,
                  missing=[name for name, data in zip(labels, fits) if data is None])
    if result["missing"]:
        return result
    front, orbit, original = (np.asarray(fit["origin_m"]) for fit in fits)
    axes = [np.asarray(fit["upright"]) for fit in fits]
    angle = float(np.degrees(np.arccos(np.clip(axes[0] @ axes[1], -1., 1.))))
    position = float(np.linalg.norm(front - orbit))
    offset = (front + orbit) / 2 - original
    result.update(position_disagreement_m=position, axis_disagreement_deg=angle,
                  median_origin_delta_m=offset.tolist(),
                  tilt_range_deg=[float(np.degrees(np.arccos(np.clip(z, -1., 1.))))
                                  for z in sorted([axes[0][2], axes[1][2]], reverse=True)])
    if position > .003 or angle > 3.:
        return dict(result, status="head_wrist_disagree")
    return dict(result, status="head_and_wrist_confirm_same_front_geometry")


def refit_front(scan, frame, out, nominal, model, published, before):
    if scan["status"] != "head_acquisition_complete" or len(scan["accepted"]) != 2:
        raise Rejected("front refit needs two verified head viewpoints")
    crop = nominal.copy()
    crop[0, 2] += .015
    crop[1, 1] = nominal[:, 1].mean()
    floor = cell_from_verified_shelf(published, nominal).floor
    captures = [read_views(out / row["file"], np.linalg.inv(frame)) for row in scan["accepted"]]
    by_pose = [{key: view for key, view in row.items() if key != "wrist"} for row in captures]
    head_only = {f"{i}:{key}": view for i, row in enumerate(by_pose) for key, view in row.items()}
    old = bundle({"wrist": before["wrist"]}, model, crop, floor)
    front = bundle({"wrist": captures[0]["wrist"]}, model, crop, floor)
    head = bundle(head_only, model, crop, floor)
    evidence = compare_independent(front["fit"], head["fit"], old["fit"])
    return dict(evidence, original_wrist=old, front_wrist=front, head_only=head,
                each_head_pose=[bundle(row, model, crop, floor) for row in by_pose])
