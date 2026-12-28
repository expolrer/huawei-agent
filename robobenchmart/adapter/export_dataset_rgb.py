#!/usr/bin/env python3
"""Render complete RoboBenchMart/Fanta RGB trajectories and a demo reel."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import h5py
import numpy as np

RBM_ROOT = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
sys.path.insert(0, str(RBM_ROOT))

import dsynth.envs  # noqa: F401
import dsynth.robots  # noqa: F401
from collect_fixed_arm import ENV_ID, HEAD_CAMERA, WRIST_CAMERA, as_numpy
from dsynth.planning.utils import get_base_pose

RIGHT_HEAD_CAMERA = "right_base_camera_link"
FPS = 30


def encoder(path: Path, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)


def panel(views: list[tuple[str, np.ndarray]], caption: str, size: int) -> np.ndarray:
    canvas = np.full((size + 64, size * len(views), 3), 18, np.uint8)
    for index, (name, rgb) in enumerate(views):
        left = index * size
        image = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        canvas[30:30 + size, left:left + size] = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, name, (left + 10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, caption, (10, size + 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def emit(process, frame: np.ndarray, control_hz: int, index: int) -> int:
    start = round(index * FPS / control_hz)
    end = round((index + 1) * FPS / control_hz)
    for _ in range(start, end):
        process.stdin.write(frame.tobytes())
    return end - start


def finish(process):
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def sim_env(scene_dir: Path):
    os.chdir(RBM_ROOT)
    return gym.make(
        ENV_ID, robot_uids="ds_fetch_basket", config_dir_path=str(scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb", parallel_in_single_scene=False,
    )


def replay(args):
    if args.official_h5:
        with h5py.File(args.official_h5, "r") as file:
            actions = file["traj_0/actions"][:]
        seed = args.seed
        setup_count = 0
        saved = None
        source = "official_mobile_expert"
    else:
        report = args.episode.with_suffix(".replay.json")
        if not report.exists() or not json.loads(report.read_text()).get("verified"):
            raise ValueError("Fixed-arm episode must be replay-verified first")
        with np.load(args.episode) as file:
            saved = {key: file[key] for key in
                     ("seed", "setup_actions", "full_actions", "head_rgbm", "wrist_rgb")}
        seed = int(saved["seed"])
        setup_count = len(saved["setup_actions"])
        actions = np.concatenate((saved["setup_actions"], saved["full_actions"]))
        source = "fixed_arm_with_mobile_setup"

    env = sim_env(args.scene_dir)
    process = None
    head_errors, wrist_errors = [], []
    base_commands = 0
    frames = 0
    try:
        obs, _ = env.reset(seed=seed, options={"reconfigure": True})
        hz = int(env.unwrapped.control_freq)
        base_start = get_base_pose(env.unwrapped).p.copy()
        process = encoder(args.output, args.panel_size * 3, args.panel_size + 64)
        for index, action in enumerate(actions):
            sensor = obs["sensor_data"]
            left = as_numpy(sensor[HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
            wrist = as_numpy(sensor[WRIST_CAMERA]["rgb"])[0].astype(np.uint8)
            right = as_numpy(sensor[RIGHT_HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
            phase = "MOBILE SETUP" if index < setup_count else "ARM-ONLY PICK AND PLACE"
            if source == "official_mobile_expert":
                phase = "OFFICIAL MOBILE EXPERT"
            base_moving = bool(np.any(np.abs(action[11:13]) > 1e-5))
            base_commands += int(base_moving)
            if saved is not None and index >= setup_count:
                demo_index = index - setup_count
                head_errors.append(float(np.abs(left.astype(np.int16) -
                                                saved["head_rgbm"][demo_index, :, :, :3]).mean()))
                wrist_errors.append(float(np.abs(wrist.astype(np.int16) -
                                                 saved["wrist_rgb"][demo_index]).mean()))
            caption = (f"{source} | seed {seed} | {phase} | t={index / hz:.2f}s"
                       f" | base command: {'YES' if base_moving else 'NO'}")
            image = panel([("HEAD / LEFT", left), ("EXECUTING WRIST", wrist),
                           ("HEAD / RIGHT", right)], caption, args.panel_size)
            frames += emit(process, image, hz, index)
            obs, *_ = env.step(action)
        base_end = get_base_pose(env.unwrapped).p.copy()
        evaluation = env.unwrapped.evaluate()
        success = bool(as_numpy(evaluation["success"]).reshape(-1)[0])
    finally:
        if process is not None:
            finish(process)
        env.close()
    result = {
        "source": source, "seed": seed, "control_hz": hz, "video_fps": FPS,
        "control_steps": len(actions), "video_frames": frames,
        "duration_seconds": frames / FPS, "setup_steps": setup_count,
        "nonzero_base_command_steps": base_commands,
        "base_start_xyz": base_start.tolist(), "base_end_xyz": base_end.tolist(),
        "base_net_displacement_m": float(np.linalg.norm(base_end[:2] - base_start[:2])),
        "task_success": success,
        "resampling": "nearest held source frame; no new 30 Hz sensor measurements",
    }
    if head_errors:
        result["saved_head_rgb_mae_max"] = float(max(head_errors))
        result["saved_wrist_rgb_mae_max"] = float(max(wrist_errors))
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not success or (saved is not None and (max(head_errors) > 5 or max(wrist_errors) > 5)):
        raise RuntimeError("Replay success or RGB alignment check failed")


def reel(args):
    episodes = sorted(args.input_dir.glob("seed_*.npz"))
    verified = [p for p in episodes if p.with_suffix(".replay.json").exists()
                and json.loads(p.with_suffix(".replay.json").read_text()).get("verified")]
    if not verified:
        raise ValueError("No replay-verified episodes")
    process = encoder(args.output, args.panel_size * 2, args.panel_size + 64)
    total = 0
    entries = []
    try:
        for path in verified:
            with np.load(path) as data:
                seed = int(data["seed"])
                actions = data["full_actions"]
                head_rgb = data["head_rgbm"][:, :, :, :3]
                wrist_rgb = data["wrist_rgb"]
                if np.max(np.abs(actions[:, 11:13])) > 1e-6:
                    raise ValueError(f"Base commands in supposedly fixed demo: {path}")
                count = len(actions)
                if len(head_rgb) != count or len(wrist_rgb) != count:
                    raise ValueError(f"RGB/action alignment failed: {path}")
                for index in range(count):
                    image = panel([
                        ("HEAD / LEFT", head_rgb[index]),
                        ("EXECUTING WRIST", wrist_rgb[index]),
                    ], f"STATIONARY ARM DEMO | seed {seed} | {len(entries)+1}/{len(verified)}"
                       f" | t={index / 20:.2f}s", args.panel_size)
                    total += emit(process, image, 20, index)
                entries.append({"seed": seed, "source_frames": count})
                print(json.dumps(entries[-1]), flush=True)
    finally:
        finish(process)
    result = {"episodes": entries, "episode_count": len(entries),
              "control_hz": 20, "video_fps": FPS, "video_frames": total,
              "duration_seconds": total / FPS,
              "note": "Only fixed-arm demonstrations; prepositioning setup is not in this reel"}
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"episode_count": len(entries), "video_frames": total,
                      "duration_seconds": total / FPS}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--official-h5", type=Path)
    modes.add_argument("--episode", type=Path)
    modes.add_argument("--input-dir", type=Path)
    parser.add_argument("--scene-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panel-size", type=int, default=384)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.panel_size < 128 or args.panel_size % 2:
        raise ValueError("panel-size must be even and >= 128")
    if args.input_dir:
        reel(args)
    else:
        if not args.scene_dir:
            parser.error("--scene-dir is required for replay")
        args.scene_dir = args.scene_dir.resolve()
        replay(args)


if __name__ == "__main__":
    main()
