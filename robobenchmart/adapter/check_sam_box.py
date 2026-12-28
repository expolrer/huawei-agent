#!/usr/bin/env python3
"""Measure SAM instance-mask quality for Qwen box expansion on training demos."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

DEX_ROOT = Path(os.environ.get("DEXGRASPVLA_ROOT", Path.home() / "robot/dexgraspvla"))
sys.path.insert(0, str(DEX_ROOT / "scripts"))
sys.path.insert(0, str(DEX_ROOT))

from dexgraspvla_full_robotwin_policy import choose_sam_mask  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402


def expanded_box(box: np.ndarray, factor: float, width: int, height: int) -> np.ndarray:
    center = (box[:2] + box[2:]) / 2
    half = (box[2:] - box[:2]) * factor / 2
    return np.concatenate([np.maximum(center - half, 0),
                           np.minimum(center + half, [width, height])]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--qwen-result", type=Path)
    parser.add_argument("--box", type=float, nargs=4)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.qwen_result is None) == (args.box is None):
        parser.error("Provide exactly one of --qwen-result or --box")

    with np.load(args.episode) as episode:
        rgb = episode["head_rgbm"][0, :, :, :3].copy()
        target = episode["head_rgbm"][0, :, :, 3] > 0
    height, width = target.shape
    box = np.asarray(args.box if args.box is not None else
                     json.loads(args.qwen_result.read_text())["box_if_normalized"], dtype=np.float32)
    predictor = SamPredictor(sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).cuda().eval())
    predictor.set_image(rgb)
    results = []
    for factor in (1.0, 1.5, 2.0, 2.5, 3.0):
        candidate = expanded_box(box, factor, width, height)
        with torch.inference_mode():
            masks, scores, _ = predictor.predict(box=candidate, multimask_output=True)
        chosen = choose_sam_mask(masks, scores, (height, width)).astype(bool)
        intersection = np.logical_and(chosen, target).sum()
        union = np.logical_or(chosen, target).sum()
        results.append({
            "factor": factor, "box": candidate.tolist(),
            "sam_area": int(chosen.sum()), "gt_area": int(target.sum()),
            "mask_iou": float(intersection / union) if union else 0.0,
            "target_recall": float(intersection / target.sum()) if target.any() else 0.0,
            "sam_scores": [float(score) for score in scores],
        })
    output = {"episode": str(args.episode.resolve()), "qwen_bbox": box.tolist(), "factors": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
