#!/usr/bin/env python3
"""Test Qwen's initial Fanta box on a held-out head-camera frame."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

DEX_ROOT = Path(os.environ.get("DEXGRASPVLA_ROOT", Path.home() / "robot/dexgraspvla"))
sys.path.insert(0, str(DEX_ROOT))
sys.path.insert(0, str(DEX_ROOT / "scripts"))

from dexgraspvla_full_robotwin_policy import qwen_box_to_pixels  # noqa: E402
from inference_utils.utils import get_image_url  # noqa: E402
from planner.dexgraspvla_planner import DexGraspVLAPlanner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--episode", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    parser.add_argument("--prompt", default="Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.")
    args = parser.parse_args()

    if args.episode:
        with np.load(args.episode) as episode:
            head_rgb = episode["head_rgbm"][0, :, :, :3].copy()
        head_bgr = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR)
    else:
        reader = cv2.VideoCapture(str(args.video))
        try:
            ok, frame = reader.read()
        finally:
            reader.release()
        if not ok:
            raise RuntimeError(f"Could not read first frame of {args.video}")
        head_bgr = frame[:, :frame.shape[1] // 2].copy()
        head_rgb = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2RGB)
    height, width = head_rgb.shape[:2]
    image_url = get_image_url(head_rgb)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    planner = DexGraspVLAPlanner(base_url=args.base_url, model_name="Qwen3-VL-4B-Instruct")
    images_dir = args.output.parent / "qwen_preflight_images"
    images_dir.mkdir(exist_ok=True)
    with args.output.with_suffix(".log").open("w", encoding="utf-8") as planner_log:
        planner.set_logging(planner_log, str(images_dir))
        instruction = planner.request_task(
            task_name="grasping_instruction_proposal",
            vl_inputs={"images": {"initial_head_image": image_url, "current_head_image": image_url},
                       "user_prompt": args.prompt},
        )
        proposal = planner.request_task(
            task_name="bounding_box_prediction",
            vl_inputs={"images": {"current_head_image": image_url},
                       "grasping_instruction": (
                           f"{instruction} Return bbox_2d as normalized coordinates "
                           "on a 0-1000 grid, following the Qwen3-VL grounding convention."
                       )},
        )
    raw = np.asarray(proposal["bbox_2d"], dtype=np.float32)
    normalized_box = qwen_box_to_pixels(raw, width, height)
    pixel_box_valid = (raw.shape == (4,) and 0 <= raw[0] < raw[2] <= width
                       and 0 <= raw[1] < raw[3] <= height)
    output = {
        "source": str((args.video or args.episode).resolve()),
        "image_size": [width, height],
        "instruction": instruction,
        "proposal": proposal,
        "box_if_normalized": normalized_box.tolist(),
        "box_if_pixels": raw.tolist() if pixel_box_valid else None,
    }
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")

    overlay = head_bgr.copy()
    for box, color in ((normalized_box, (0, 255, 255)),
                       (raw if pixel_box_valid else None, (255, 0, 0))):
        if box is not None:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    cv2.imwrite(str(args.output.with_suffix(".png")), overlay)
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
