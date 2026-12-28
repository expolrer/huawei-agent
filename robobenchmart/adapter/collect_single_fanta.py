#!/usr/bin/env python3
"""Collect one fixed-arm Fanta episode in an isolated simulator process."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from collect_fixed_arm import ENV_ID, RBM_ROOT, collect_one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--official-seeds-json", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--standoff", type=float, default=1.05)
    parser.add_argument("--torso-extra", type=float, default=0.0)
    parser.add_argument("--stand-lateral", type=float, default=0.0)
    parser.add_argument("--target-rank", type=int, default=0)
    parser.add_argument("--setup-align-ee", action="store_true")
    parser.add_argument("--setup-reachability-search", action="store_true")
    parser.add_argument("--allow-early-ee-failure", action="store_true")
    parser.add_argument("--allow-setup-lift-failure", action="store_true")
    parser.add_argument("--shelf-contact-expert", action="store_true")
    parser.add_argument("--approach-step", type=float, default=0.05)
    parser.add_argument("--max-approach-steps", type=int, default=12)
    parser.add_argument("--min-ik", type=int, default=1)
    parser.add_argument("--grasp-rank", type=int, default=0)
    parser.add_argument("--grasp-depth", type=float, default=0.03)
    parser.add_argument("--grasp-z-offset", type=float, default=0.0)
    parser.add_argument("--transfer-waypoint", action="store_true")
    parser.add_argument("--transfer-fraction", type=float, default=0.5)
    parser.add_argument("--grasp-count", type=int, default=6)
    parser.add_argument("--max-body-drift", type=float, default=0.03)
    parser.add_argument("--max-base-translation", type=float, default=0.02)
    args = parser.parse_args()
    if args.shelf_contact_expert:
        from shelf_contact_expert import install
        install()
        args.expert_version = "shelf_contact_v1"
    args.official_seeds_json = args.official_seeds_json.resolve()
    args.scene_dir = args.scene_dir.resolve()
    args.output = args.output.resolve()
    official = json.loads(args.official_seeds_json.read_text())
    seeds = [int(row["episode_seed"]) for row in official["episodes"]]
    if args.split == "train" and args.seed not in seeds[:-51]:
        parser.error("Train seed is not in the official training partition")
    if args.split == "val" and args.seed in seeds:
        parser.error("Validation seed overlaps an official seed, including held-out tests")
    args.output.mkdir(parents=True, exist_ok=True)
    existing = args.output / f"seed_{args.seed:06d}.npz"
    if existing.exists():
        print(json.dumps({"seed": args.seed, "split": args.split,
                          "status": "existing_npz_skipped", "path": str(existing)}), flush=True)
        return
    os.chdir(RBM_ROOT)
    try:
        record = collect_one(args.seed, args)
    except Exception as exc:
        record = {"seed": args.seed, "status": "exception", "error": repr(exc),
                  "traceback": traceback.format_exc()}
    record["split"] = args.split
    with (args.output / "attempts.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "traceback"}), flush=True)
    if record.get("status") != "saved":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
