#!/usr/bin/env python3
"""Diagnose a held-out Qwen box against the target instance, outside policy input."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

RBM_ROOT = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
sys.path.insert(0, str(RBM_ROOT))

import dsynth.envs  # noqa: F401
import dsynth.robots  # noqa: F401
from collect_fixed_arm import ENV_ID, HEAD_CAMERA, as_numpy, choose_target, preposition
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--qwen-result", type=Path, required=True)
    parser.add_argument("--standoff", type=float, default=1.05)
    args = parser.parse_args()
    args.scene_dir = args.scene_dir.resolve()
    args.qwen_result = args.qwen_result.resolve()
    os.chdir(RBM_ROOT)

    env = gym.make(
        ENV_ID, robot_uids="ds_fetch_basket", config_dir_path=str(args.scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb+segmentation", parallel_in_single_scene=False,
    )
    try:
        env.reset(seed=args.seed, options={"reconfigure": True})
        base = env.unwrapped
        target_name, target = choose_target(base)
        planner = FetchMotionPlanningSapienSolver(env, debug=False, vis=False,
                                                   print_env_info=False, verbose=False)
        if preposition(base, planner, target, args.standoff, 0.0) == -1:
            raise RuntimeError("Could not reproduce the fixed stand setup")
        obs = base.get_obs()
        instance_id = int(as_numpy(target.per_scene_id).reshape(-1)[0])
        seg = as_numpy(obs["sensor_data"][HEAD_CAMERA]["segmentation"])[0, :, :, 0]
        mask = seg == instance_id
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            raise RuntimeError("Target instance is invisible in head camera")
        box = np.asarray(json.loads(args.qwen_result.read_text())["box_if_normalized"])
        x1, y1, x2, y2 = box
        contained = mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].sum()
        gt_box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        gx1, gy1, gx2, gy2 = gt_box
        intersection = max(0, min(x2, gx2) - max(x1, gx1)) * max(0, min(y2, gy2) - max(y1, gy1))
        union = (x2 - x1) * (y2 - y1) + (gx2 - gx1) * (gy2 - gy1) - intersection
        print(json.dumps({
            "seed": args.seed, "target_actor": target_name, "instance_id": instance_id,
            "gt_mask_area": int(mask.sum()), "gt_bbox": gt_box,
            "qwen_bbox": box.tolist(), "target_mask_coverage": float(contained / mask.sum()),
            "bbox_iou": float(intersection / union),
        }, ensure_ascii=False), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
