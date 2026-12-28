#!/usr/bin/env python3
"""Assemble replay-verified per-item episodes without seed leakage."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import zarr

from assemble_fanta_100 import stage, verified_episodes
from convert_zarr import convert


def build(entries: list[dict], output: Path, split: str, env_id: str) -> dict:
    staged = output / "staging" / split
    stage(entries, staged)
    dataset = output / f"{split}_{len(entries)}.zarr"
    if dataset.exists():
        root = zarr.open_group(str(dataset), mode="r")
        if (list(root.attrs["episode_seeds"]) != [row["seed"] for row in entries]
                or root.attrs["task"] != f"RoboBenchMart_{env_id}_fixed_base_torso"):
            raise ValueError(f"Existing dataset has different episodes or task: {dataset}")
        return {"episodes": len(entries), "frames": int(root["meta/episode_ends"][-1]),
                "output": str(dataset), "reused": True}
    temporary = dataset.with_name(f"{dataset.stem}.building-{os.getpid()}.zarr")
    summary = convert(staged, temporary, len(entries), env_id)
    root = zarr.open_group(str(temporary), mode="a")
    root.attrs["split"] = split
    temporary.rename(dataset)
    temporary.with_suffix(".summary.json").rename(dataset.with_suffix(".summary.json"))
    return {"episodes": len(entries), "frames": summary["frames"],
            "output": str(dataset), "reused": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--official-seeds-json", type=Path, required=True)
    parser.add_argument("--train-scene-dir", type=Path, required=True)
    parser.add_argument("--validation-scene-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    official = json.loads(args.official_seeds_json.read_text())
    seeds = [int(row["episode_seed"]) for row in official["episodes"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seed manifest has duplicate seeds")
    train = verified_episodes(args.train_dir.resolve())
    validation = verified_episodes(args.validation_dir.resolve())
    if len(train) < 25 or len(validation) < 50:
        raise ValueError(f"Need 25 train and 50 validation episodes; found {len(train)} and {len(validation)}")
    train, validation = train[:25], validation[:50]
    train_seeds = {row["seed"] for row in train}
    val_seeds = {row["seed"] for row in validation}
    if len(train_seeds) != 25 or len(val_seeds) != 50 or train_seeds & val_seeds:
        raise ValueError("Duplicate or overlapping train/validation seeds")
    if not train_seeds.issubset(set(seeds[:-51])):
        raise ValueError("Training seeds must come from the configured training partition")
    if val_seeds & set(seeds):
        raise ValueError("Validation seeds overlap the seed manifest, including reserved tests")
    for entries, scene_dir in ((train, args.train_scene_dir), (validation, args.validation_scene_dir)):
        for entry in entries:
            recorded = entry["attempt"].get("env_id", "PickToBasketContFantaEnv")
            if recorded != args.env_id:
                raise ValueError(f"Seed {entry['seed']} has environment {recorded}")
            if Path(entry["attempt"].get("scene_dir", "")).resolve() != scene_dir.resolve():
                raise ValueError(f"Seed {entry['seed']} came from a different scene split")
    train_layouts = {path.name for path in args.train_scene_dir.glob("*layout_data*.json")}
    val_layouts = {path.name for path in args.validation_scene_dir.glob("*layout_data*.json")}
    if not train_layouts or not val_layouts or train_layouts & val_layouts:
        raise ValueError("Train and validation scene layouts must be nonempty and disjoint")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    train_summary = build(train, output, "train", args.env_id)
    val_summary = build(validation, output, "val", args.env_id)
    manifest = {
        "task": args.env_id,
        "train_scene_dir": str(args.train_scene_dir.resolve()),
        "validation_scene_dir": str(args.validation_scene_dir.resolve()),
        "train_layouts": sorted(train_layouts),
        "validation_layouts": sorted(val_layouts),
        "seed_manifest": str(args.official_seeds_json.resolve()),
        "train": {"episodes": train, "summary": train_summary},
        "validation": {"episodes": validation, "summary": val_summary},
        "split_unit": "scene_layout_and_episode_seed",
        "reserved_closed_loop_test_seeds": seeds[-51:],
    }
    manifest_path = output / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"train": train_summary, "validation": val_summary,
                      "manifest": str(manifest_path)}), flush=True)


if __name__ == "__main__":
    main()
