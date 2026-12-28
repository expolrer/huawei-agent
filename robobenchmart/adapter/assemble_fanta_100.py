#!/usr/bin/env python3
"""Assemble 50 train and 50 validation Fanta demonstrations without seed leakage."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import zarr

from convert_zarr import convert


def saved_attempts(directory: Path) -> dict[int, dict]:
    path = directory / "attempts.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    result = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("status") == "saved":
            result[int(record["seed"])] = record
    return result


def verified_episodes(directory: Path) -> list[dict]:
    attempts = saved_attempts(directory)
    result = []
    for path in sorted(directory.glob("seed_*.npz")):
        report_path = path.with_suffix(".replay.json")
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text())
        if not report.get("verified"):
            continue
        with np.load(path) as data:
            seed = int(data["seed"])
            frames = len(data["action"])
            if int(path.stem.split("_")[-1]) != seed:
                raise ValueError(f"Seed/filename mismatch: {path}")
            if frames != len(data["full_actions"]):
                raise ValueError(f"Action/frame mismatch: {path}")
            if np.max(np.abs(data["full_actions"][:, 11:13])) > 1e-6:
                raise ValueError(f"Base command in fixed-arm demonstration: {path}")
            if "max_base_translation_m" in data and float(data["max_base_translation_m"]) > 0.02:
                raise ValueError(f"Base translation exceeds 2 cm: {path}")
            if seed not in attempts or int(data["instance_id"]) != int(attempts[seed]["instance_id"]):
                raise ValueError(f"Missing or mismatched collection provenance: {path}")
        result.append({"seed": seed, "frames": frames, "npz": str(path.resolve()),
                       "report": str(report_path.resolve()), "attempt": attempts[seed]})
    return result


def stage(entries: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        for key in ("npz", "report"):
            source = Path(entry[key])
            target = directory / source.name
            if target.is_symlink() and target.resolve() == source:
                continue
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Staging target differs from expected source: {target}")
            target.symlink_to(source)
    attempts = directory / "attempts.jsonl"
    expected = "".join(json.dumps(entry["attempt"], ensure_ascii=False) + "\n" for entry in entries)
    if attempts.exists():
        if attempts.read_text() != expected:
            raise ValueError(f"Existing staging provenance differs: {attempts}")
    else:
        attempts.write_text(expected)


def build_zarr(entries: list[dict], stage_dir: Path, output: Path, split: str) -> dict:
    if output.exists():
        root = zarr.open_group(str(output), mode="r")
        if list(root.attrs["episode_seeds"]) != [entry["seed"] for entry in entries]:
            raise ValueError(f"Existing Zarr has different seeds: {output}")
        if int(root["meta/episode_ends"][-1]) != sum(entry["frames"] for entry in entries):
            raise ValueError(f"Existing Zarr has different frame count: {output}")
        return {"episodes": len(entries), "frames": int(root["meta/episode_ends"][-1]),
                "output": str(output), "reused": True}
    temporary = output.with_name(f"{output.stem}.building-{os.getpid()}.zarr")
    if temporary.exists():
        raise FileExistsError(temporary)
    summary = convert(stage_dir, temporary, len(entries))
    root = zarr.open_group(str(temporary), mode="a")
    root.attrs["split"] = split
    root.attrs["source_episode_count"] = len(entries)
    temporary.rename(output)
    temporary.with_suffix(".summary.json").rename(output.with_suffix(".summary.json"))
    return {"episodes": len(entries), "frames": summary["frames"],
            "output": str(output), "reused": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-train", type=Path, required=True)
    parser.add_argument("--extra-train", type=Path, required=True)
    parser.add_argument("--new-train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--official-seeds-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.old_train, args.extra_train, args.new_train] + args.validation
    paths = [path.resolve() for path in paths]
    args.output = args.output.resolve()
    official = json.loads(args.official_seeds_json.resolve().read_text())
    official_seeds = [int(row["episode_seed"]) for row in official["episodes"]]
    train_allowed = set(official_seeds[:-51])
    test_reserved = set(official_seeds[-51:])
    groups = [verified_episodes(path) for path in paths]
    counts = [len(group) for group in groups]
    if counts[:3] != [22, 20, 8] or sum(counts[3:]) < 50:
        raise ValueError(f"Expected 22 + 20 + 8 train and at least 50 validation episodes, got {counts}")
    train = groups[0] + groups[1] + groups[2]
    all_val = [entry for group in groups[3:] for entry in group]
    val = all_val[:50]
    train_seeds = [entry["seed"] for entry in train]
    val_seeds = [entry["seed"] for entry in val]
    if len(set(train_seeds + val_seeds)) != 100:
        raise ValueError("Duplicate seed across train or validation")
    if not set(train_seeds).issubset(train_allowed):
        raise ValueError("Train split includes a non-training official seed")
    if set(val_seeds) & set(official_seeds):
        raise ValueError("Validation split overlaps official seeds or held-out tests")
    if (set(train_seeds) | set(val_seeds)) & test_reserved:
        raise ValueError("A reserved closed-loop evaluation seed leaked into a split")
    args.output.mkdir(parents=True, exist_ok=True)
    stage(train, args.output / "staging" / "train")
    stage(val, args.output / "staging" / "val")
    train_summary = build_zarr(train, args.output / "staging" / "train",
                               args.output / "train_50.zarr", "train")
    val_summary = build_zarr(val, args.output / "staging" / "val",
                             args.output / "val_50.zarr", "val")
    manifest = {
        "task": "PickToBasketContFantaEnv_fixed_arm",
        "train": {"episodes": train, "summary": train_summary},
        "validation": {"episodes": val, "summary": val_summary},
        "reserved_closed_loop_test_seed_count": len(test_reserved),
        "verified_validation_candidates_not_selected": len(all_val) - len(val),
        "split_unit": "episode_seed",
        "validation_use": "offline imitation metrics; not a closed-loop success rate",
    }
    (args.output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"train": train_summary, "validation": val_summary,
                      "reserved_test_seeds": len(test_reserved)}), flush=True)


if __name__ == "__main__":
    main()
