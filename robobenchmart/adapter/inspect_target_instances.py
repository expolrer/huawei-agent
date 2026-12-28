#!/usr/bin/env python3
"""Inspect target instance geometry for a fixed-base collection seed."""

from __future__ import annotations

import argparse
import json
import os

import gymnasium as gym
import numpy as np

from collect_fixed_arm import RBM_ROOT, get_base_pose


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    os.chdir(RBM_ROOT)
    env = gym.make(
        args.env_id, robot_uids="ds_fetch_basket", config_dir_path=args.scene_dir,
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb+segmentation",
        parallel_in_single_scene=False,
    )
    try:
        env.reset(seed=args.seed, options={"reconfigure": True})
        base = env.unwrapped
        origin = get_base_pose(base).p
        rows = []
        for name in set(base.target_products_df["actor_name"]):
            xyz = base.actors["products"][name].pose.sp.p
            rows.append({"name": name, "xyz": xyz.tolist(),
                         "distance_m": float(np.linalg.norm(xyz - origin))})
        rows.sort(key=lambda row: (row["distance_m"], row["name"]))
        print(json.dumps({"seed": args.seed, "env_id": args.env_id,
                          "base_xyz": origin.tolist(), "targets": rows}))
    finally:
        env.close()


if __name__ == "__main__":
    main()
