"""Read-only simulator audits; never provide corrections to the policy."""
import numpy as np


def mask_box(mask):
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def tracking_verdict(rows):
    if not rows:
        return {"passed": False, "reason": "missing per-frame target audit"}
    initial = rows[0]
    metric = initial.get("grounded_instance") or {}
    initialized = (not initial.get("initialization_failed", True)
                   and (metric.get("iou") or 0) >= 0.5)
    visible = [row["grounded_instance"] for row in rows
               if row.get("grounded_instance", {}).get("target_area", 0) >= 15]
    good = [m for m in visible if (m.get("iou") or 0) >= 0.25
            and (m.get("precision") or 0) >= 0.6]
    # Be conservative for showcase videos: no clearly-visible wrong-mask frame.
    return {"passed": bool(initialized and visible and len(good) == len(visible)),
            "initial_mask_correct": bool(initialized), "visible_frames": len(visible),
            "valid_visible_frames": len(good), "bad_visible_frames": len(visible) - len(good),
            "minimum_visible_mask_iou": min((m.get("iou") or 0 for m in visible), default=None),
            "minimum_visible_precision": min((m.get("precision") or 0 for m in visible), default=None),
            "criteria": "initial IoU>=0.5; every frame with GT area>=15 pixels has IoU>=0.25 and precision>=0.6"}


def verified_success(result):
    return all(result.get(key) is True for key in (
        "success", "environment_success", "body_lock_valid", "is_obj_placed",
        "grounded_target_grasped", "grounded_target_lifted", "grounded_target_placed",
        "grounded_target_released")) and result.get("tracking_verdict", {}).get("passed") is True
