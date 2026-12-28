#!/usr/bin/env python3
"""Export synchronized RGB views from a verified fixed-arm Fanta demonstration."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

RBM_ROOT = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
sys.path.insert(0, str(RBM_ROOT))

import dsynth.envs  # noqa: F401
import dsynth.robots  # noqa: F401
from collect_fixed_arm import ENV_ID, HEAD_CAMERA, WRIST_CAMERA, as_numpy

RIGHT_HEAD_CAMERA = "right_base_camera_link"
OUTPUT_FPS = 30
PANEL_SIZE = 512


def replay_right_head(data: dict, scene_dir: Path) -> tuple[int, list[np.ndarray] | None, dict]:
    os.chdir(RBM_ROOT)
    env = gym.make(
        ENV_ID, robot_uids="ds_fetch_basket", config_dir_path=str(scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb", parallel_in_single_scene=False,
    )
    head_errors = []
    wrist_errors = []
    right_frames = []
    try:
        obs, _ = env.reset(seed=int(data["seed"]), options={"reconfigure": True})
        source_fps = int(env.unwrapped.control_freq)
        for action in data["setup_actions"]:
            obs, *_ = env.step(action)
        for index, action in enumerate(data["full_actions"]):
            sensor = obs["sensor_data"]
            head = as_numpy(sensor[HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
            wrist = as_numpy(sensor[WRIST_CAMERA]["rgb"])[0].astype(np.uint8)
            right = as_numpy(sensor[RIGHT_HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
            head_errors.append(float(np.abs(head.astype(np.int16) - data["head_rgbm"][index, :, :, :3]).mean()))
            wrist_errors.append(float(np.abs(wrist.astype(np.int16) - data["wrist_rgb"][index]).mean()))
            right_frames.append(right)
            obs, *_ = env.step(action)
        evaluation = env.unwrapped.evaluate()
        success = bool(as_numpy(evaluation["success"]).reshape(-1)[0])
    finally:
        env.close()
    diagnostics = {
        "replay_success": success,
        "head_mae_median": float(np.median(head_errors)),
        "head_mae_p95": float(np.percentile(head_errors, 95)),
        "wrist_mae_median": float(np.median(wrist_errors)),
        "wrist_mae_p95": float(np.percentile(wrist_errors, 95)),
    }
    aligned = (success and diagnostics["head_mae_median"] < 2
               and diagnostics["head_mae_p95"] < 5
               and diagnostics["wrist_mae_median"] < 2
               and diagnostics["wrist_mae_p95"] < 5)
    return source_fps, right_frames if aligned else None, diagnostics


def compose(views: list[tuple[str, np.ndarray]], time_seconds: float) -> np.ndarray:
    canvas = np.full((PANEL_SIZE + 58, PANEL_SIZE * len(views), 3), 17, dtype=np.uint8)
    for column, (label, rgb) in enumerate(views):
        left = column * PANEL_SIZE
        image = cv2.resize(rgb, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_LINEAR)
        canvas[32:32 + PANEL_SIZE, left:left + PANEL_SIZE] = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, label, (left + 12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {time_seconds:05.2f} s", (12, PANEL_SIZE + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def write_video(output: Path, data: dict, source_fps: int,
                right_frames: list[np.ndarray] | None) -> int:
    count = len(data["full_actions"])
    output_frames = int(round(count * OUTPUT_FPS / source_fps))
    panel_count = 3 if right_frames is not None else 2
    width = PANEL_SIZE * panel_count
    height = PANEL_SIZE + 58
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(OUTPUT_FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame_index in range(output_frames):
            sample = min(count - 1, frame_index * source_fps // OUTPUT_FPS)
            views = [
                ("HEAD / LEFT", data["head_rgbm"][sample, :, :, :3]),
                ("EXECUTING WRIST", data["wrist_rgb"][sample]),
            ]
            if right_frames is not None:
                views.append(("HEAD / RIGHT (REPLAY)", right_frames[sample]))
            process.stdin.write(compose(views, frame_index / OUTPUT_FPS).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding RGB video")
    return output_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.episode = args.episode.resolve()
    args.scene_dir = args.scene_dir.resolve()
    args.output = args.output.resolve()
    report = args.episode.with_suffix(".replay.json")
    if not report.is_file() or not json.loads(report.read_text()).get("verified"):
        raise ValueError("The source episode has not passed replay verification")
    with np.load(args.episode) as episode:
        data = {key: episode[key] for key in ("seed", "setup_actions", "full_actions", "head_rgbm", "wrist_rgb")}
    if len(data["full_actions"]) != len(data["head_rgbm"]) or len(data["full_actions"]) != len(data["wrist_rgb"]):
        raise ValueError("Stored RGB views and actions have different frame counts")
    source_fps, right_frames, diagnostics = replay_right_head(data, args.scene_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = write_video(args.output, data, source_fps, right_frames)
    manifest = {
        "episode": str(args.episode), "seed": int(data["seed"]),
        "source_control_hz": source_fps, "video_fps": OUTPUT_FPS,
        "source_frames": len(data["full_actions"]), "video_frames": frame_count,
        "duration_seconds": frame_count / OUTPUT_FPS,
        "right_head_included": right_frames is not None,
        "resampling": "nearest held source frame; no interpolated camera measurements",
        "replay_diagnostics": diagnostics,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
