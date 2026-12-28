"""CPU-only audit of recorded evaluation inputs; never runs policy or simulation."""
import argparse
from collections import Counter
import datetime
import json
from pathlib import Path

import cv2
import numpy as np


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def box_score(mask, box):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {"iou": None, "coverage": None, "gt_box": None}
    gt = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    if box is None:
        return {"iou": None, "coverage": None, "gt_box": gt}
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite(box).all() or x2 <= x1 or y2 <= y1:
        return {"iou": 0.0, "coverage": 0.0, "gt_box": None}
    inter = max(0, min(x2, gt[2]) - max(x1, gt[0])) * max(0, min(y2, gt[3]) - max(y1, gt[1]))
    union = (x2 - x1) * (y2 - y1) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - inter
    inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
    return {"iou": float(inter / union), "coverage": float(inside.mean()), "gt_box": gt}


def main(root, output):
    output.mkdir(parents=True, exist_ok=True)
    summaries, details = {}, []
    for result_path in sorted(root.glob("*/results_*.jsonl")):
        folder = result_path.parent
        rows = read_rows(result_path)
        counts = Counter()
        temporal = Counter()
        for result in rows:
            seed, mode = result["seed"], result["mask_mode"]
            stem = f"seed_{seed:06d}_{mode}"
            snapshot = folder / (stem + "_target_initial.npz")
            audit_path = folder / (stem + "_target_audit.jsonl")
            counts["completed_results"] += 1
            if not snapshot.exists() or not audit_path.exists():
                counts["missing_evidence"] += 1
                continue
            audits = read_rows(audit_path)
            initial = next(row for row in audits if row["step"] == 0)
            with np.load(snapshot) as data:
                rgb, seg = data["rgb"], data["segmentation"]
                mask = data["mask"] > 0
                selected = int(data["selected_id"])
                ids = data["sku_ids"].tolist()
            selected_box = box_score(seg == selected, initial["bbox"])
            candidates = [{"id": i, **box_score(seg == i, initial["bbox"])} for i in ids]
            best = max(candidates, key=lambda row: row["iou"] or 0)
            counts["audited"] += 1
            counts["initialization_failed"] += bool(initial["initialization_failed"])
            counts["initial_box_present"] += initial["bbox"] is not None
            counts["initial_box_selected_iou_ge_05"] += (selected_box["iou"] or 0) >= 0.5
            counts["initial_box_any_sku_iou_ge_05"] += (best["iou"] or 0) >= 0.5
            counts["initial_box_zero_sku_coverage"] += initial["bbox"] is not None and all((c["coverage"] or 0) == 0 for c in candidates)
            counts["initial_mask_selected_iou_ge_05"] += (initial["selected"]["iou"] or 0) >= 0.5
            counts["initial_mask_any_sku_iou_ge_05"] += (initial["sku_best_instance"]["iou"] or 0) >= 0.5
            counts["initial_mask_zero_sku_overlap"] += initial["sku_union"]["iou"] == 0
            counts["initial_mask_missing"] += bool(initial["sku_union"].get("prediction_missing"))
            for row in audits:
                if row["selected"]["target_area"] > 0:
                    temporal["selected_visible_samples"] += 1
                    temporal["selected_iou_ge_0999"] += (row["selected"]["iou"] or 0) >= 0.999
                if row["sku_union"]["target_area"] > 0:
                    temporal["visible_samples"] += 1
                    temporal["missing_mask"] += bool(row["sku_union"].get("prediction_missing"))
                    temporal["zero_sku_overlap"] += row["sku_union"]["iou"] == 0
                    temporal["any_sku_iou_ge_05"] += (row["sku_best_instance"]["iou"] or 0) >= 0.5
            intersection = np.logical_and(mask, seg == selected).sum()
            union = np.logical_or(mask, seg == selected).sum()
            calculated = float(intersection / union) if union else None
            logged = initial["selected"]["iou"]
            metric_match = bool(initial["selected"].get("prediction_missing")) or (calculated is not None and logged is not None and abs(calculated - logged) < 1e-6)
            counts["snapshot_matches_logged_mask_metric"] += metric_match
            cap = cv2.VideoCapture(str(folder / (stem + ".mp4")))
            ok, frame = cap.read()
            cap.release()
            mae = float(np.abs(cv2.cvtColor(frame[:, :rgb.shape[1]], cv2.COLOR_BGR2RGB).astype(float) - rgb).mean()) if ok else None
            detail = {"group": folder.name, "seed": seed, "mode": mode,
                      "initialization_failed": initial["initialization_failed"],
                      "box": initial["bbox"], "selected_box": selected_box,
                      "best_sku_box": best, "initial_selected_mask": initial["selected"],
                      "initial_best_sku_mask": initial["sku_best_instance"],
                      "initial_video_rgb_mae": mae, "snapshot_metric_matches": metric_match,
                      "sampled_tracking_frames": len(audits)}
            details.append(detail)
            # Save every available initial input as an audit image, not an annotation replacement.
            if mode == "auto":
                canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                canvas[mask] = (canvas[mask] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
                for box, color in [(initial["bbox"], (0, 255, 255)),
                                   (selected_box["gt_box"], (0, 255, 0))]:
                    if box is not None:
                        x1, y1, x2, y2 = map(round, box)
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
                panel = np.zeros((820, 768, 3), dtype=np.uint8)
                panel[52:] = cv2.resize(canvas, (768, 768), interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel, f"{folder.name} seed {seed}", (8, 21), 0, 0.55, (255, 255, 255), 1)
                cv2.putText(panel, "YELLOW: Qwen box / GREEN: selected GT / RED: predicted mask", (8, 43), 0, 0.52, (255, 255, 255), 1)
                cv2.imwrite(str(output / f"{folder.name}_{seed}.jpg"), panel)
        summaries[folder.name] = {"initial": dict(counts), "tracking_samples": dict(temporal)}
    report = {"created_at": datetime.datetime.now().isoformat(), "source": str(root),
              "scope": "Saved initial RGB/segmentation/prediction and tracking every 25 control frames; not every-frame verification",
              "threshold_note": "Box and mask IoU>=0.5 are diagnostic thresholds, not proof of complete annotation correctness",
              "groups": summaries, "episodes": details}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"created_at": report["created_at"], "groups": summaries}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.root.resolve(), args.output.resolve())
