"""Offline SAM/Cutie replay of logged initial boxes; no controller is run."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path.home()/"robot/dexgraspvla"
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from dexgraspvla_full_robotwin_policy import choose_sam_mask
from segment_anything import SamPredictor, sam_model_registry
from cutie.utils.get_default_model import get_default_model
from cutie.inference.inference_core import InferenceCore
from torchvision.transforms.functional import to_tensor


def metrics(pred, gt):
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return {"iou": intersection/union if union else None,
            "precision": intersection/int(pred.sum()) if pred.any() else None,
            "recall": intersection/int(gt.sum()) if gt.any() else None,
            "pred_area": int(pred.sum()), "gt_area": int(gt.sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.35,0)
    predictor = SamPredictor(sam_model_registry["vit_h"](
        checkpoint=str(ROOT/"assets/full_pipeline_weights/sam_vit_h_4b8939.pth")).cuda().eval())
    cutie = get_default_model()
    for folder in sorted(a.root.iterdir()):
        if not (folder/"boxes.jsonl").exists():
            continue
        rows = {r["seed"]:r for r in [json.loads(l) for l in (folder/"boxes.jsonl").read_text().splitlines()]}
        target_file = folder/"initial_masks.jsonl"
        done = {json.loads(l)["seed"] for l in target_file.read_text().splitlines()} if target_file.exists() else set()
        for path in sorted(folder.glob("seed_*_initial.npz")):
            seed = int(path.name.split("_")[1])
            if seed in done:
                continue
            source = rows[seed]
            with np.load(path) as data:
                rgb, seg, box = data["rgb"], data["segmentation"], data["box"]
                selected = seg == int(data["selected_id"])
                sku = np.isin(seg, data["sku_ids"])
            report = {"seed": seed, "scope": "initial_masks_only_not_full_tracking",
                      "setup_match_warning": source["setup_match_warning"]}
            try:
                with torch.inference_mode():
                    predictor.set_image(rgb)
                    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
                    pred = choose_sam_mask(masks, scores, rgb.shape[:2])
                    predictor.reset_image()
                    processor = InferenceCore(cutie, cfg=cutie.cfg)
                    processor.max_internal_size = -1
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = processor.step(to_tensor(rgb.copy()).cuda(), torch.from_numpy(pred).cuda(), objects=[1])
                        tracked = (processor.output_prob_to_mask(out).cpu().numpy()>0)
                    processor.clear_memory()
                report.update(status="scored", sam_selected=metrics(pred,selected), sam_sku=metrics(pred,sku),
                              cutie_selected=metrics(tracked,selected),cutie_sku=metrics(tracked,sku))
                Image.fromarray((tracked.astype(np.uint8)*255)).save(folder/f"seed_{seed:06d}_initial_mask.png")
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                report.update(status="initialization_error", error=repr(exc))
            with target_file.open("a") as handle:
                handle.write(json.dumps(report)+"\n")
            print(json.dumps({"item": folder.name, **report}),flush=True)


if __name__ == "__main__":
    main()
