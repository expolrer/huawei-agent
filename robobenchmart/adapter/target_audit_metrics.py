"""Diagnostic-only mask metrics; undefined recall for invisible objects is null."""
import numpy as np


def mask_metrics(prediction, target):
    target = np.asarray(target, dtype=bool)
    if prediction is None:
        return {"iou": None, "recall": None, "precision": None,
                "target_area": int(target.sum()), "prediction_missing": True}
    prediction = np.asarray(prediction, dtype=bool)
    if prediction.shape != target.shape:
        raise ValueError("Predicted mask and simulator segmentation must align")
    overlap = int((prediction & target).sum())
    union = int((prediction | target).sum())
    return {"iou": overlap/union if target.any() else None,
            "recall": overlap/int(target.sum()) if target.any() else None,
            "precision": overlap/int(prediction.sum()) if prediction.any() else None,
            "target_area": int(target.sum()), "predicted_area": int(prediction.sum()),
            "prediction_missing": False}


def best_instance_metrics(prediction, segmentation, instance_ids):
    candidates = [{"instance_id":int(identity), **mask_metrics(prediction,segmentation==identity)}
                  for identity in instance_ids if np.any(segmentation==identity)]
    if not candidates:
        return {"instance_id":None, **mask_metrics(prediction,np.zeros_like(segmentation,dtype=bool))}
    return max(candidates,key=lambda row:row["iou"] if row["iou"] is not None else -1)
