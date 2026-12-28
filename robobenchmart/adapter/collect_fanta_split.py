#!/usr/bin/env python3
"""Resume-safe, one-simulator-process-per-seed Fanta demonstration collection."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from collect_fixed_arm import ENV_ID


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verified_seeds(output: Path) -> set[int]:
    result = set()
    for path in output.glob("seed_*.npz"):
        report = path.with_suffix(".replay.json")
        if report.exists() and json.loads(report.read_text()).get("verified"):
            result.add(int(path.stem.split("_")[-1]))
    return result


def run_logged(command: list[str], log_path: Path, gpu: int) -> int:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        run = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                             check=False, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
    return run.returncode


def replay(path: Path, scene_dir: Path, gpu: int, env_id: str) -> bool:
    report = path.with_suffix(".replay.json")
    if report.exists():
        payload = json.loads(report.read_text())
        if (payload.get("verified") and payload.get("base_action_max_abs", 1) < 1e-6
                and payload.get("env_id", ENV_ID) == env_id
                and Path(payload.get("scene_dir", str(scene_dir))).resolve() == scene_dir.resolve()):
            return True
    for attempt in range(3):
        code = run_logged([
            sys.executable, str(Path(__file__).with_name("replay_episode.py")),
            "--episode", str(path), "--scene-dir", str(scene_dir),
            "--env-id", env_id,
        ], path.with_suffix(".replay.log"), gpu)
        if code == 0 and report.exists() and json.loads(report.read_text()).get("verified"):
            return True
        time.sleep(2 * (attempt + 1))
    return False


def candidate_seeds(args, official: list[int]) -> list[int]:
    if args.split == "val":
        official_set = set(official)
        return [seed for seed in range(args.seed_start, args.seed_end)
                if seed not in official_set]
    excluded_success = set()
    attempted = set()
    for directory in args.existing_train_dirs:
        excluded_success.update(int(path.stem.split("_")[-1])
                                for path in directory.glob("seed_*.npz"))
        attempted.update(int(row["seed"])
                         for row in records(directory / "attempts.jsonl"))
    eligible = [seed for seed in official[:-51] if seed not in excluded_success]
    return [seed for seed in eligible if seed not in attempted] + [
        seed for seed in eligible if seed in attempted]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--official-seeds-json", type=Path, required=True)
    parser.add_argument("--existing-train-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--seed-end", type=int, default=100600)
    parser.add_argument("--max-candidates", type=int,
                        help="Limit new seed attempts for a collection smoke test")
    parser.add_argument("--standoff", type=float, default=1.05)
    parser.add_argument("--torso-extra", type=float, default=0.0)
    parser.add_argument("--stand-lateral", type=float, default=0.0)
    parser.add_argument("--target-rank", type=int, default=0)
    parser.add_argument("--grasp-count", type=int, default=6)
    parser.add_argument("--approach-step", type=float, default=0.05)
    parser.add_argument("--max-approach-steps", type=int, default=12)
    parser.add_argument("--min-ik", type=int, default=1)
    parser.add_argument("--grasp-rank", type=int, default=0)
    parser.add_argument("--grasp-depth", type=float, default=0.03)
    parser.add_argument("--grasp-z-offset", type=float, default=0.0)
    parser.add_argument("--transfer-waypoint", action="store_true")
    parser.add_argument("--transfer-fraction", type=float, default=0.5)
    parser.add_argument("--setup-reachability-search", action="store_true")
    parser.add_argument("--allow-early-ee-failure", action="store_true")
    parser.add_argument("--allow-setup-lift-failure", action="store_true")
    parser.add_argument("--shelf-contact-expert", action="store_true")
    args = parser.parse_args()
    if args.target < 1 or args.seed_end <= args.seed_start:
        parser.error("Invalid target or validation seed range")
    args.output = args.output.resolve()
    args.scene_dir = args.scene_dir.resolve()
    args.official_seeds_json = args.official_seeds_json.resolve()
    args.existing_train_dirs = [path.resolve() for path in args.existing_train_dirs]
    args.output.mkdir(parents=True, exist_ok=True)
    official = json.loads(args.official_seeds_json.read_text())
    official_seeds = [int(row["episode_seed"]) for row in official["episodes"]]
    if len(official_seeds) != len(set(official_seeds)):
        raise ValueError("Official seed list contains duplicate seeds")
    if args.split == "train" and args.env_id == ENV_ID and not args.existing_train_dirs:
        parser.error("Training collection requires existing directories for seed exclusion")
    candidates = candidate_seeds(args, official_seeds)
    if args.max_candidates is not None:
        candidates = candidates[:args.max_candidates]
    driver_log = args.output / "driver_attempts.jsonl"
    already_attempted = {int(row["seed"]) for row in records(driver_log)}
    verified = verified_seeds(args.output)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    script = Path(__file__).with_name("collect_single_fanta.py")
    for seed in candidates:
        if len(verified) >= args.target:
            break
        path = args.output / f"seed_{seed:06d}.npz"
        if seed in already_attempted and seed not in verified and not path.exists():
            continue
        if path.exists():
            valid = replay(path, args.scene_dir, args.gpu, args.env_id)
            record = {"seed": seed, "status": "replay_existing", "verified": valid}
        else:
            command = [
                sys.executable, str(script), "--seed", str(seed),
                "--split", args.split,
                "--official-seeds-json", str(args.official_seeds_json),
                "--scene-dir", str(args.scene_dir), "--output", str(args.output),
                "--env-id", args.env_id,
                "--standoff", str(args.standoff),
                "--torso-extra", str(args.torso_extra),
                "--stand-lateral", str(args.stand_lateral),
                "--target-rank", str(args.target_rank),
                "--grasp-count", str(args.grasp_count),
                "--approach-step", str(args.approach_step),
                "--max-approach-steps", str(args.max_approach_steps),
                "--min-ik", str(args.min_ik),
                "--grasp-rank", str(args.grasp_rank),
                "--grasp-depth", str(args.grasp_depth),
                "--grasp-z-offset", str(args.grasp_z_offset),
                "--transfer-fraction", str(args.transfer_fraction),
            ]
            if args.setup_reachability_search:
                command.append("--setup-reachability-search")
            if args.allow_early_ee_failure:
                command.append("--allow-early-ee-failure")
            if args.allow_setup_lift_failure:
                command.append("--allow-setup-lift-failure")
            if args.shelf_contact_expert:
                command.append("--shelf-contact-expert")
            if args.transfer_waypoint:
                command.append("--transfer-waypoint")
            log_path = args.output / f"seed_{seed:06d}.collect.log"
            code = run_logged(command, log_path, args.gpu)
            if code < 0 or code >= 128:
                code = run_logged(command, log_path, args.gpu)
            valid = path.exists() and replay(path, args.scene_dir, args.gpu, args.env_id)
            record = {"seed": seed, "collect_exit_code": code,
                      "status": "verified" if valid else "rejected", "verified": valid}
        append_jsonl(driver_log, record)
        already_attempted.add(seed)
        if valid:
            verified.add(seed)
        state = {"split": args.split, "env_id": args.env_id, "target": args.target,
                 "verified_count": len(verified), "verified_seeds": sorted(verified),
                 "candidates_exhausted": False, "complete": len(verified) >= args.target,
                 "last_seed": seed}
        (args.output / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps({"seed": seed, "verified": valid,
                          "count": len(verified), "target": args.target}), flush=True)
    state = {"split": args.split, "env_id": args.env_id, "target": args.target,
             "verified_count": len(verified), "verified_seeds": sorted(verified),
             "candidates_exhausted": len(verified) < args.target,
             "complete": len(verified) >= args.target}
    (args.output / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state), flush=True)
    if not state["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
