#!/usr/bin/env python3
"""Replay-check and convert a newly collected fixed-arm training set."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from convert_zarr import convert


def wait_for_collector(pid: int) -> None:
    while True:
        cmdline = Path(f"/proc/{pid}/cmdline")
        if not cmdline.exists() or b"collect_fixed_arm.py" not in cmdline.read_bytes():
            return
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--old-dir", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--seeds-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-episodes", type=int, default=20)
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    args.input_dir = args.input_dir.resolve()
    args.old_dir = args.old_dir.resolve()
    args.scene_dir = args.scene_dir.resolve()
    args.seeds_json = args.seeds_json.resolve()
    args.output = args.output.resolve()
    status_path = args.input_dir / "finalization.json"
    if args.wait_pid:
        wait_for_collector(args.wait_pid)

    official = json.loads(args.seeds_json.read_text())
    all_seeds = [int(entry["episode_seed"]) for entry in official["episodes"]]
    train_seeds = set(all_seeds[:-51])
    eval_seeds = set(all_seeds[-51:])
    old_seeds = {int(path.stem.split("_")[-1]) for path in args.old_dir.glob("seed_*.npz")}
    episodes = sorted(args.input_dir.glob("seed_*.npz"))
    results = []
    for episode in episodes:
        with np.load(episode) as data:
            seed = int(data["seed"])
            action = data["full_actions"]
            if seed not in train_seeds or seed in eval_seeds or seed in old_seeds:
                raise ValueError(f"Seed overlap or held-out seed in {episode}")
            if action.ndim != 2 or action.shape[1] != 13:
                raise ValueError(f"Invalid Fetch action shape in {episode}")
            if float(np.max(np.abs(action[:, 11:13]))) > 1e-6:
                raise ValueError(f"Nonzero base command in {episode}")
            if float(data["max_base_translation_m"]) > 0.02:
                raise ValueError(f"Base moved more than 2 cm in {episode}")
        log_path = episode.with_suffix(".replay.log")
        report = episode.with_suffix(".replay.json")
        existing_report = json.loads(report.read_text()) if report.exists() else {}
        verified = bool(existing_report.get("verified")
                        and "base_translation_max_m" in existing_report)
        if not verified:
            for attempt in range(1, 4):
                with log_path.open("a") as log:
                    log.write(f"\n=== replay attempt {attempt} ===\n")
                    run = subprocess.run([
                        sys.executable, str(Path(__file__).with_name("replay_episode.py")),
                        "--episode", str(episode), "--scene-dir", str(args.scene_dir),
                    ], stdout=log, stderr=subprocess.STDOUT, check=False,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
                verified = bool(run.returncode == 0 and report.exists()
                                and json.loads(report.read_text()).get("verified"))
                if verified:
                    break
                time.sleep(3)
        results.append({"seed": seed, "verified": verified,
                        "replay_report": str(report), "replay_log": str(log_path)})
        print(json.dumps(results[-1]), flush=True)

    verified_count = sum(item["verified"] for item in results)
    summary = {"saved_episodes": len(results), "verified_episodes": verified_count,
               "required_episodes": args.min_episodes, "episodes": results,
               "zarr_output": str(args.output), "status": "incomplete"}
    if verified_count >= args.min_episodes and verified_count == len(results):
        summary["conversion"] = convert(args.input_dir, args.output, args.min_episodes)
        summary["status"] = "complete"
    status_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}), flush=True)
    if summary["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
