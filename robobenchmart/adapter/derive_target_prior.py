#!/usr/bin/env python3
"""Derive a fixed-scene head-camera target region from verified training demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    boxes = []
    seeds = []
    image_size = None
    for path in sorted(args.input_dir.glob("seed_*.npz")):
        report = path.with_suffix(".replay.json")
        if not report.is_file() or not json.loads(report.read_text()).get("verified"):
            continue
        with np.load(path) as episode:
            mask = episode["head_rgbm"][0, :, :, 3] > 0
            seed = int(episode["seed"])
        height, width = mask.shape
        if image_size is not None and image_size != [width, height]:
            raise ValueError("Head-camera sizes differ between training demonstrations")
        image_size = [width, height]
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            raise ValueError(f"Target is invisible in {path}")
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)])
        seeds.append(seed)
    if len(boxes) < 20:
        raise ValueError("At least 20 replay-verified demonstrations are required")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate training seed")
    union = [min(box[0] for box in boxes), min(box[1] for box in boxes),
             max(box[2] for box in boxes), max(box[3] for box in boxes)]
    margin = [3, 3, 4, 3]
    region = [max(0, union[0] - margin[0]), max(0, union[1] - margin[1]),
              min(image_size[0], union[2] + margin[2]),
              min(image_size[1], union[3] + margin[3])]
    normalized = [region[i] * 1000 / image_size[i % 2] for i in range(4)]
    payload = {
        "source": "first-frame target-instance masks from replay-verified training demonstrations",
        "training_seeds": seeds, "image_size": image_size,
        "training_bbox_union": union, "margin_pixels": margin,
        "region_pixels": region, "region_normalized_1000": normalized,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
