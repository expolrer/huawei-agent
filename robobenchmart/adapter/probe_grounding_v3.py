"""Test RGB-only grounder; load simulator identities only after its prediction."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_recorded_targets import box_score
from grounding_v3 import PRODUCTS, SUPPORTED_PRODUCTS, VERSION, ReferenceGrounder


def build_reference(snapshot, output):
    with np.load(snapshot) as data:
        rgb, mask = data["rgb"], data["segmentation"] == int(data["selected_id"])
        if str(data["split"]) != "train":
            raise ValueError("Catalog references must be training-only")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Reference target is not visible")
    margin = max(3, round(0.08 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    x1, y1 = max(0, xs.min() - margin), max(0, ys.min() - margin)
    x2, y2 = min(rgb.shape[1], xs.max() + margin + 1), min(rgb.shape[0], ys.max() + margin + 1)
    crop = Image.fromarray(rgb[y1:y2, x1:x2])
    crop.resize((max(1, round(crop.width * 256 / crop.height)), 256)).save(output)
    rgba = np.dstack([rgb[y1:y2,x1:x2],mask[y1:y2,x1:x2].astype(np.uint8)*255])
    Image.fromarray(rgba).save(output.with_name(output.stem + "_template.png"))


def main(root, output, count, references=None, sam_checkpoint=None, candidates=False, pose_gate=False, proposals=None, items=None):
    output.mkdir(parents=True, exist_ok=True)
    grounder = ReferenceGrounder()
    cached = {(row["item"],row["seed"]):row["proposal"] for row in
              (json.loads(line) for line in proposals.read_text().splitlines()) if row.get("status")=="box_returned"} if proposals else {}
    predictor = None
    if sam_checkpoint:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        model = sam_model_registry["vit_h"](checkpoint=str(sam_checkpoint)).to("cuda")
        predictor = SamPredictor(model)
    result_path = output / "results.jsonl"
    done = set()
    if result_path.exists():
        done = {(r["item"], r["seed"]) for r in (json.loads(line) for line in result_path.read_text().splitlines())}
    products = {item: SUPPORTED_PRODUCTS[item] for item in items} if items else PRODUCTS
    for item, product in products.items():
        paths = sorted((root / item).glob("seed_*_initial.npz"))
        if not paths:
            continue
        reference_path = output / f"{item}_reference.png" if references is None else references / f"{item}_reference.png"
        if not reference_path.exists():
            build_reference(paths[0], reference_path)
        if candidates and references is None and len(paths)>1:
            second = output / f"{item}_reference_alt.png"
            if not second.exists():
                build_reference(paths[1],second)
        reference = np.asarray(Image.open(reference_path).convert("RGB"))
        templates = [np.asarray(Image.open(p)) for p in sorted(reference_path.parent.glob(f"{item}_reference*_template.png"))] if candidates else []
        for path in paths[:count]:
            seed = int(path.name.split("_")[1])
            if (item, seed) in done:
                continue
            with np.load(path) as data:
                rgb = data["rgb"].copy()
                if pose_gate and "gripper_pixel" not in data:
                    continue
                gripper_pixel = data["gripper_pixel"].copy() if pose_gate else None
            row = {"item": item, "seed": seed, "version": VERSION, "source": str(path),
                   "catalog_reference": references is None and path in paths[:2]}
            try:
                proposal = cached.get((item,seed)) or (grounder.locate_candidates(rgb, product, reference, templates, gripper_pixel) if candidates
                            else grounder.locate(rgb, product, reference))
                h, w = rgb.shape[:2]
                box = np.asarray(proposal["bbox_2d"]) * [w, h, w, h] / 1000
                if candidates and "foreground_points" not in proposal:
                    from reference_candidates import propose,overlap,foreground_points
                    matches=propose(rgb,templates)
                    best_match=max(matches,key=lambda match:overlap(match["bbox"],box))
                    if overlap(best_match["bbox"],box)<0.98:
                        raise ValueError("Cached RGB proposal no longer matches the current retrieval")
                    proposal["foreground_points"]=foreground_points(templates[best_match["template_index"]],box)
                # Ground truth is opened AFTER the RGB-only prediction has completed.
                with np.load(path) as data:
                    segmentation, selected, ids = data["segmentation"], int(data["selected_id"]), data["sku_ids"]
                candidates = [{"id": int(i), **box_score(segmentation == i, box)} for i in ids]
                best = max(candidates, key=lambda c: c["iou"] or 0)
                row.update(status="box_returned", proposal=proposal, selected=box_score(segmentation == selected, box), best_sku=best)
                predicted_mask = None
                if predictor is not None:
                    with torch.inference_mode():
                        from local_sam_grounding import segment_candidate
                        predicted_mask = segment_candidate(predictor,rgb,box,proposal.get("foreground_points"))>0
                    scores_by_id = []
                    for identity in ids:
                        truth = segmentation == identity
                        intersection = np.logical_and(predicted_mask, truth).sum()
                        union = np.logical_or(predicted_mask, truth).sum()
                        scores_by_id.append({"id": int(identity), "iou": float(intersection / union) if union else 0.0})
                    row["sam_best_sku"] = max(scores_by_id, key=lambda score: score["iou"])
                    row["sam_selected"] = next(score for score in scores_by_id if score["id"] == selected)
                    row["sam_area"] = int(predicted_mask.sum())
                    row["sam_protocol"] = "local_crop_positive_point_v3"
                if proposals:
                    row["cached_rgb_proposals"] = str(proposals)
                canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if predicted_mask is not None:
                    canvas[predicted_mask] = (canvas[predicted_mask]*0.5 + np.array([0,0,255])*0.5).astype(np.uint8)
                for bounds, color in [(box, (0,255,255)), (row["selected"]["gt_box"], (0,255,0))]:
                    if bounds is not None:
                        x1,y1,x2,y2 = map(round,bounds);cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
                cv2.imwrite(str(output / f"{item}_{seed}.jpg"), canvas)
            except Exception as exc:
                row.update(status="error_or_abstained", error=repr(exc))
            with result_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--pose-gate", action="store_true")
    parser.add_argument("--proposals",type=Path)
    parser.add_argument("--items", nargs="+", choices=tuple(SUPPORTED_PRODUCTS))
    args = parser.parse_args()
    main(args.root.resolve(), args.output.resolve(), args.count,
         args.references.resolve() if args.references else None, args.sam_checkpoint, args.candidates, args.pose_gate,args.proposals, args.items)
