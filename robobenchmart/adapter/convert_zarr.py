#!/usr/bin/env python3
"""Combine replay-verified fixed-arm episodes for DexGraspVLA training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

KEYS = ("head_rgbm", "wrist_rgb", "robot_state", "action")


def convert(input_dir: Path, output: Path, min_episodes: int, env_id: str = "PickToBasketContFantaEnv"):
    attempt_log = input_dir / "attempts.jsonl"
    if not attempt_log.exists():
        raise FileNotFoundError(f"Missing collection provenance: {attempt_log}")
    attempts = {}
    for line in attempt_log.read_text().splitlines():
        record = json.loads(line)
        if record.get("status") == "saved":
            attempts[int(record["seed"])] = record
    episodes = sorted(input_dir.glob("seed_*.npz"))
    verified = []
    for path in episodes:
        report = path.with_suffix(".replay.json")
        if report.exists() and json.loads(report.read_text())["verified"]:
            verified.append(path)
    if len(verified) < min_episodes:
        raise RuntimeError(f"Need {min_episodes} replay-verified demos, found {len(verified)}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(output), mode="w")
    group = root.create_group("data")
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    ends = []
    total = 0
    seed_ids = []
    episode_metadata = []
    shapes = {}
    for path in verified:
        with np.load(path) as episode:
            seed = int(episode["seed"])
            if seed not in attempts:
                raise ValueError(f"No saved collection record for seed {seed}")
            provenance = attempts[seed]
            recorded_env_id = str(episode["env_id"]) if "env_id" in episode else "PickToBasketContFantaEnv"
            if recorded_env_id != env_id or provenance.get("env_id", recorded_env_id) != env_id:
                raise ValueError(f"Environment mismatch for seed {seed}: {recorded_env_id} != {env_id}")
            if "scene_dir" in episode and provenance.get("scene_dir") != str(episode["scene_dir"]):
                raise ValueError(f"Scene provenance mismatch for seed {seed}")
            if int(episode["instance_id"]) != int(provenance["instance_id"]):
                raise ValueError(f"Instance ID mismatch for seed {seed}")
            length = len(episode["action"])
            if length < 2 or any(len(episode[key]) != length for key in KEYS):
                raise ValueError(f"Frame alignment failure in {path}")
            if episode["head_rgbm"].shape[-1] != 4 or episode["wrist_rgb"].shape[-1] != 3:
                raise ValueError(f"Camera channel mismatch in {path}")
            if episode["robot_state"].shape[1:] != (8,) or episode["action"].shape[1:] != (8,):
                raise ValueError(f"Fetch state/action must be 8D in {path}")
            if not np.any(episode["head_rgbm"][..., 3]):
                raise ValueError(f"Target instance never visible in {path}")
            for key in KEYS:
                array = episode[key]
                if key not in group:
                    shapes[key] = array.shape[1:]
                    group.create_dataset(
                        key, shape=(0,) + shapes[key],
                        chunks=(1 if array.ndim == 4 else min(1024, length),) + shapes[key],
                        dtype=array.dtype, compressor=compressor,
                    )
                if array.shape[1:] != shapes[key]:
                    raise ValueError(f"Shape mismatch for {key} in {path}")
                dest = group[key]
                dest.resize((total + length,) + shapes[key])
                dest[total : total + length] = array
            total += length
            ends.append(total)
            seed_ids.append(seed)
            episode_metadata.append({
                "seed": seed,
                "env_id": env_id,
                "scene_dir": provenance.get("scene_dir"),
                "instance_id": int(episode["instance_id"]),
                "target_actor": provenance["target_actor"],
                "arm_joint_names": provenance["arm_joint_names"],
                "head_camera": provenance["head_camera"],
                "wrist_camera": provenance["wrist_camera"],
                "body_target": provenance["body_target"],
                "standoff": provenance["standoff"],
                "torso_extra": provenance.get("torso_extra", 0.0),
            })
    root.create_group("meta").create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
    root.attrs.update({
        "task": f"RoboBenchMart_{env_id}_fixed_base_torso",
        "embodiment": "Fetch_7arm_1gripper",
        "head_camera": "left_base_camera_link",
        "wrist_camera": "fetch_hand",
        "mask_source": "simulator_target_instance_segmentation_train_only",
        "action_semantics": "absolute_pd_joint_pos_arm7_plus_gripper_command",
        "state_action_alignment": "observation_before_action_t",
        "episode_seeds": seed_ids,
        "episode_metadata": episode_metadata,
        "official_score": False,
    })
    summary = {"episodes": len(verified), "frames": total, "seeds": seed_ids, "output": str(output)}
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-episodes", type=int, default=20)
    parser.add_argument("--env-id", default="PickToBasketContFantaEnv")
    args = parser.parse_args()
    print(json.dumps(convert(args.input_dir, args.output, args.min_episodes, args.env_id), indent=2))


if __name__ == "__main__":
    main()
