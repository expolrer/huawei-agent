"""Render high-resolution RGB after recorded preparation, for grounding audits."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from PIL import Image

from collect_fixed_arm import RBM_ROOT, HEAD_CAMERA, arm_joint_names, arm_state, as_numpy, get_tcp_pose
from evaluation_setup import load_preparation_commands, load_preparation_target_actor


def main(root, output, split, count, size, items=None, manifest_path=None):
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(RBM_ROOT)
    for item in items or ("nivea", "stars", "nestle", "slam"):
        dataset = "fanta_100" if item == "fanta" else item + "_75"
        manifest = json.loads((manifest_path or root / f"data/{dataset}/split_manifest.json").read_text())
        folder = output / item
        folder.mkdir(exist_ok=True)
        for entry in manifest[split]["episodes"][:count]:
            seed = entry["seed"]
            path = folder / f"seed_{seed:06d}_initial.npz"
            if path.exists():
                with np.load(path) as saved:
                    if "gripper_pixel" in saved:
                        print("EXISTING " + str(path), flush=True)
                        continue
            source = Path(entry["npz"])
            with np.load(source) as data:
                env_id = str(data["env_id"]) if "env_id" in data else "PickToBasketContFantaEnv"
                scene = Path(str(data["scene_dir"])) if "scene_dir" in data else RBM_ROOT / "demo_envs/pick_to_basket"
                initial_joints = data["robot_state"][0].copy()
            commands = load_preparation_commands(source, seed, env_id, scene)
            env = gym.make(env_id, robot_uids="ds_fetch_basket", config_dir_path=str(scene),
                           num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
                           render_mode="rgb_array", obs_mode="rgb+segmentation",
                           parallel_in_single_scene=False,
                           sensor_configs={HEAD_CAMERA: {"width": size, "height": size}})
            try:
                env.reset(seed=seed, options={"reconfigure": True})
                base = env.unwrapped
                # Commands do not depend on observations; render only the final state.
                with patch.object(base, "get_obs", return_value={}):
                    for command in commands:
                        env.step(command)
                error = float(np.max(np.abs(arm_state(base, arm_joint_names(base)) - initial_joints)))
                if error > 0.03:
                    raise ValueError(f"Preparation state mismatch: {error}")
                target_name = load_preparation_target_actor(source)
                if target_name not in set(base.target_products_df["actor_name"]):
                    raise ValueError("Recorded target identity mismatch")
                observation = base.get_obs()
                sensor = observation["sensor_data"][HEAD_CAMERA]
                rgb = as_numpy(sensor["rgb"])[0].astype(np.uint8)
                segmentation = as_numpy(sensor["segmentation"])[0, :, :, 0]
                selected_id = int(as_numpy(base.actors["products"][target_name].per_scene_id).reshape(-1)[0])
                ids = [int(as_numpy(base.actors["products"][name].per_scene_id).reshape(-1)[0])
                       for name in sorted(set(base.target_products_df["actor_name"]))]
                parameters = observation["sensor_param"][HEAD_CAMERA]
                extrinsic = as_numpy(parameters["extrinsic_cv"])[0]
                intrinsic = as_numpy(parameters["intrinsic_cv"])[0]
                point = extrinsic[:3,:3] @ get_tcp_pose(base).p + extrinsic[:3,3]
                pixel = intrinsic @ point
                gripper_pixel = pixel[:2] / pixel[2]
                np.savez_compressed(path, rgb=rgb, segmentation=segmentation,
                                    selected_id=selected_id, sku_ids=ids,
                                    gripper_pixel=gripper_pixel,
                                    source_episode=str(source), split=split, initial_state_error=error)
                Image.fromarray(rgb).save(folder / f"seed_{seed:06d}_rgb.png")
                print("CAPTURED " + json.dumps({"item": item, "seed": seed, "shape": list(rgb.shape),
                                               "initial_state_error": error, "split": split}), flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--items", nargs="+", choices=("fanta", "nivea", "stars", "nestle", "slam"))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.manifest is not None and (args.items is None or len(args.items) != 1):
        parser.error("A manifest override requires exactly one item")
    main(Path(__file__).resolve().parent, args.output.resolve(), args.split, args.count, args.size, args.items, args.manifest)
