#!/usr/bin/env python3
"""Re-run a saved fixed-arm episode with the official task success predicate."""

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
from collect_fixed_arm import ENV_ID, HEAD_CAMERA, arm_joint_names, arm_state, as_numpy
from dsynth.planning.utils import get_base_pose


def replay(path: Path, scene_dir: Path, env_id: str | None = None):
    path = path.resolve()
    scene_dir = scene_dir.resolve()
    os.chdir(RBM_ROOT)
    data = np.load(path)
    seed = int(data["seed"])
    recorded_env_id = str(data["env_id"]) if "env_id" in data else ENV_ID
    if env_id is not None and env_id != recorded_env_id:
        raise ValueError(f"Episode environment {recorded_env_id} differs from {env_id}")
    if "scene_dir" in data and Path(str(data["scene_dir"])).resolve() != scene_dir:
        raise ValueError(f"Episode scene {data['scene_dir']} differs from {scene_dir}")
    env = gym.make(
        recorded_env_id, robot_uids="ds_fetch_basket", config_dir_path=str(scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb+segmentation",
        parallel_in_single_scene=False,
    )
    try:
        obs, _ = env.reset(seed=seed, options={"reconfigure": True})
        for action in data["setup_actions"]:
            obs, *_ = env.step(action)
        names = arm_joint_names(env.unwrapped)
        state_error = float(np.max(np.abs(arm_state(env.unwrapped, names) - data["robot_state"][0])))
        target_id = int(data["instance_id"])
        mask = (as_numpy(obs["sensor_data"][HEAD_CAMERA]["segmentation"])[0, :, :, 0] == target_id)
        saved_mask = data["head_rgbm"][0, :, :, 3].astype(bool)
        union = np.logical_or(mask, saved_mask).sum()
        mask_iou = float(np.logical_and(mask, saved_mask).sum() / union) if union else 1.0
        base_start = get_base_pose(env.unwrapped).p[:2].copy()
        base_translation_max = 0.0
        base_action_max = float(np.max(np.abs(data["full_actions"][:, 11:13])))
        for action in data["full_actions"]:
            obs, *_ = env.step(action)
            base_translation_max = max(
                base_translation_max,
                float(np.linalg.norm(get_base_pose(env.unwrapped).p[:2] - base_start)),
            )
        evaluation = env.unwrapped.evaluate()
        result = {
            "seed": seed, "source": str(path), "env_id": recorded_env_id,
            "scene_dir": str(scene_dir),
            "frames": int(len(data["full_actions"])),
            "initial_state_max_abs_error": state_error,
            "initial_mask_iou": mask_iou,
            "base_action_max_abs": base_action_max,
            "base_translation_max_m": base_translation_max,
            "success": bool(as_numpy(evaluation["success"]).reshape(-1)[0]),
            "is_obj_placed": bool(as_numpy(evaluation["is_obj_placed"]).reshape(-1)[0]),
            "is_robot_static": bool(as_numpy(evaluation["is_robot_static"]).reshape(-1)[0]),
        }
        base_limit = 0.02 if "max_base_translation_m" in data else 0.03
        result["verified"] = bool(
            result["success"] and state_error < 0.03 and mask_iou > 0.9
            and base_action_max < 1e-6 and base_translation_max <= base_limit
        )
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--env-id")
    args = parser.parse_args()
    args.episode = args.episode.resolve()
    result = replay(args.episode, args.scene_dir, args.env_id)
    args.episode.with_suffix(".replay.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["verified"] else 1)


if __name__ == "__main__":
    main()
