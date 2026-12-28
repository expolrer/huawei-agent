#!/usr/bin/env python3
"""Serve the existing Qwen/SAM/Cutie/DexGraspVLA stack for Fetch observations."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DEX_ROOT = Path(os.environ.get("DEXGRASPVLA_ROOT", Path.home() / "robot/dexgraspvla"))
sys.path.insert(0, str(DEX_ROOT / "scripts"))
sys.path.insert(0, str(DEX_ROOT))

from dexgraspvla_full_robotwin_policy import Model as FullModel  # noqa: E402
from dexgraspvla_full_robotwin_policy import ModelServer  # noqa: E402
from dexgraspvla_robotwin_policy import Model as ControllerModel  # noqa: E402


class PriorGatedPlanner:
    def __init__(self, planner, region, record, min_coverage=0.6):
        self.planner = planner
        self.region = np.asarray(region, dtype=np.float32)
        if (self.region.shape != (4,) or not np.isfinite(self.region).all()
                or np.any(self.region < 0) or np.any(self.region > 1000)
                or np.any(self.region[2:] <= self.region[:2])):
            raise ValueError("Invalid training-derived target region")
        self.record = record
        self.min_coverage = min_coverage

    def request_task(self, task_name, *args, **kwargs):
        result = self.planner.request_task(task_name, *args, **kwargs)
        if task_name != "bounding_box_prediction":
            return result
        try:
            box = np.asarray(result["bbox_2d"], dtype=np.float32)
            if box.shape != (4,) or not np.isfinite(box).all():
                raise ValueError("Invalid Qwen bbox")
            if (np.any(box < 0) or np.any(box > 1000)
                    or np.any(box[2:] <= box[:2])):
                raise ValueError("Qwen bbox is outside the normalized image")
            overlap = np.maximum(0, np.minimum(box[2:], self.region[2:])
                                 - np.maximum(box[:2], self.region[:2]))
            coverage = float(np.prod(overlap) / np.prod(self.region[2:] - self.region[:2]))
        except (KeyError, TypeError, ValueError) as exc:
            coverage = 0.0
            self.record("qwen_box_invalid", reason=str(exc), proposal=result)
        if coverage < self.min_coverage:
            self.record("qwen_box_prior_fallback", qwen_proposal=result,
                        prior_bbox=self.region.tolist(), prior_coverage=coverage)
            replacement = dict(result) if isinstance(result, dict) else {"label": "Fanta bottle"}
            replacement["bbox_2d"] = self.region.tolist()
            return replacement
        self.record("qwen_box_prior_accepted", bbox=box.tolist(), prior_coverage=coverage)
        return result


class FetchModel(FullModel):
    def __init__(self, args):
        self.target_debug_bbox = None
        self.grounding_v3_catalog = getattr(args, "grounding_v3_catalog", None)
        self.grounding_v3_item = getattr(args, "grounding_v3_item", None)
        self.mask_mode = args.mask_mode
        if self.mask_mode == "oracle":
            args.bbox = [0.0, 0.0, 20.0, 20.0]
        super().__init__(args)
        if self.grounding_v3_catalog is not None and self.mask_mode=="auto":
            self.processor.max_internal_size=768
        self.deterministic_actions = getattr(args, "deterministic_actions", False)
        self._record("action_sampling_mode", deterministic=self.deterministic_actions)
        if self.mask_mode == "auto" and self.grounding_v3_catalog is not None:
            from grounding_v3 import ReferenceGrounder, SUPPORTED_PRODUCTS, VERSION
            from PIL import Image
            if self.grounding_v3_item not in SUPPORTED_PRODUCTS:
                raise ValueError("A supported exact product is required for grounding v3")
            self.rgb_grounder = ReferenceGrounder(args.planner_base_url)
            self.rgb_product = SUPPORTED_PRODUCTS[self.grounding_v3_item]
            self.rgb_reference = np.asarray(Image.open(self.grounding_v3_catalog / f"{self.grounding_v3_item}_reference.png").convert("RGB"))
            self.rgb_templates = [np.asarray(Image.open(p)) for p in sorted(self.grounding_v3_catalog.glob(f"{self.grounding_v3_item}_reference*_template.png"))]
            if not self.rgb_templates:
                raise ValueError("Training catalog templates are missing")
            self._record("grounding_protocol", version=VERSION,
                         strategy="rgb_catalog_candidates_robot_kinematics_qwen_verify",
                         catalog=str(self.grounding_v3_catalog))
        elif self.mask_mode == "auto" and os.getenv("FETCH_STRICT_SKU", "0") == "1":
            from strict_sku_planner import StrictSkuPlanner
            self.planner = StrictSkuPlanner(self.planner, self.task_prompt)
            self._record("grounding_protocol", version="strict_sku_v2")
        if self.mask_mode == "auto_prior":
            if args.target_prior_file is None:
                raise ValueError("--target-prior-file is required for auto_prior")
            prior = json.loads(args.target_prior_file.read_text())
            if prior["image_size"] != [256, 256]:
                raise ValueError("The prior was not derived for 256x256 head images")
            self.planner = PriorGatedPlanner(
                self.planner, prior["region_normalized_1000"], self._record,
            )

    def reset(self):
        self.target_debug_bbox = None
        return super().reset()

    def _record(self, event, **details):
        if event == "planner_target":
            self.target_debug_bbox = details["bbox"]
        return super()._record(event, **details)

    def get_target_debug(self):
        # Read-only diagnostic RPC: simulator truth never enters this process.
        return {"bbox": self.target_debug_bbox,
                "mask": None if self.current_mask is None else self.current_mask.copy(),
                "initialization_failed": self.target_initialization_failed,
                "frame_index": self.frame_index}

    def update_obs(self, obs):
        if self.mask_mode in ("auto", "auto_prior"):
            return super().update_obs(obs)
        ControllerModel.update_obs(self, obs)
        mask = np.asarray(obs["oracle_mask"], dtype=np.uint8)
        head = self._head_rgb()
        if mask.shape != head.shape[:2] or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Invalid simulator instance mask: {mask.shape}")
        self.current_mask = mask
        self.episode_seed = obs.get("additional_info", {}).get("episode_seed")
        self.frame_index += 1
        self._record("oracle_mask", area=int(mask.sum()))

    def _cutie_step(self,rgb,initial_mask=None):
        if self.grounding_v3_catalog is None or self.mask_mode!="auto":
            return super()._cutie_step(rgb,initial_mask)
        import cv2
        native=np.asarray(self.observation["planner_rgb"])
        tracked=super()._cutie_step(native,initial_mask)
        return cv2.resize(tracked,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)

    def _start_target(self):
        if self.grounding_v3_catalog is None or self.mask_mode != "auto":
            return super()._start_target()
        import cv2
        import torch
        from local_sam_grounding import segment_candidate
        rgb = np.asarray(self.observation["planner_rgb"])
        projection = self.observation["additional_info"]["gripper_pixel"]
        result = self.rgb_grounder.locate_candidates(rgb, self.rgb_product, self.rgb_reference,
                                                    self.rgb_templates, projection)
        high_h, high_w = rgb.shape[:2]
        head = self._head_rgb()
        h,w = head.shape[:2]
        normalized = np.asarray(result["bbox_2d"])
        high_box = normalized * [high_w,high_h,high_w,high_h] / 1000
        low_box = normalized * [w,h,w,h] / 1000
        self._record("planner_target", instruction=self.task_prompt,
                     normalized_bbox=normalized.tolist(), bbox=low_box.tolist(),
                     grounding_details=result, gripper_pixel=projection)
        with torch.inference_mode():
            mask = segment_candidate(self.predictor,rgb,high_box,result.get("foreground_points"))
        self.current_mask = self._cutie_step(head,mask)
        self._record_dual_mask()
        self._record("sam_cutie_initialized",sam_area=int(mask.sum()),tracked_area=int(self.current_mask.sum()))

    def get_action(self):
        if self.mask_mode in ("auto", "auto_prior"):
            return super().get_action()
        return ControllerModel.get_action(self)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, default=19081)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--deterministic-actions", action="store_true",
                        default=os.getenv("FETCH_POLICY_DETERMINISTIC_ACTIONS", "0") == "1")
    parser.add_argument("--mask-mode", choices=("auto", "auto_prior", "oracle"), required=True)
    parser.add_argument("--grounding-v3-catalog", type=Path)
    parser.add_argument("--grounding-v3-item", choices=("nivea","stars","nestle","slam","fanta"))
    parser.add_argument("--target-prior-file", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-model-type", default="vit_h")
    parser.add_argument("--tracker-size", type=int, default=-1)
    parser.add_argument("--planner-base-url", default=os.getenv("DEXGRASPVLA_PLANNER_BASE_URL"))
    parser.add_argument("--planner-model", default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--planner-api-key", default="EMPTY")
    parser.add_argument("--task-prompt", default="Pick up the Fanta Sabor Naranja 2L bottle from the shelf and place it in the basket.")
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    args.side = "left"  # Cosmetic checkpoint field; this checkpoint is trained on Fetch.
    args.record_dual_frames = None
    args.record_seed = None
    args.bbox = None
    trace_seconds = int(os.getenv("FETCH_POLICY_STARTUP_TRACE_SECONDS", "0"))
    if trace_seconds > 0:
        import faulthandler
        faulthandler.enable()
        faulthandler.dump_traceback_later(trace_seconds, repeat=True)
    try:
        model = FetchModel(args)
    finally:
        if trace_seconds > 0:
            faulthandler.cancel_dump_traceback_later()
    print(f"Fetch policy ready: {args.mask_mode}, {args.checkpoint}", flush=True)
    ModelServer(model, host="127.0.0.1", port=args.port).start()


if __name__ == "__main__":
    main()
