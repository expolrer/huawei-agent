#!/usr/bin/env python3
"""Summarize paired held-out Fetch evaluations without labeling them official."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def load_mode(directory: Path, mode: str) -> dict:
    results_path = directory / f"results_{mode}.jsonl"
    results = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    seeds = [row["seed"] for row in results]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds in {results_path}")

    events = []
    for path in sorted(directory.glob("pipeline_*/pipeline_events.jsonl")):
        events.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    target_failures = sorted({event["episode_seed"] for event in events
                              if event["event"] == "target_initialization_failed"})
    planner_boxes = {str(event["episode_seed"]): event["bbox"] for event in events
                     if event["event"] == "planner_target"}
    return {
        "count": len(results),
        "seeds": seeds,
        "success_count": sum(bool(row.get("success")) for row in results),
        "success_rate": sum(bool(row.get("success")) for row in results) / len(results) if results else None,
        "status_counts": dict(Counter(row.get("status", "unknown") for row in results)),
        "body_drift_count": sum(row.get("body_lock_valid") is False for row in results),
        "setup_sources": sorted({row.get("setup_source", "legacy_stand_preposition") for row in results}),
        "target_initialization_failure_seeds": target_failures,
        "planner_boxes_by_seed": planner_boxes,
        "pipeline_event_counts": dict(Counter(event["event"] for event in events)),
        "per_seed": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--auto", type=Path, required=True)
    parser.add_argument("--automatic-mode", choices=("auto", "auto_prior"), default="auto")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="PickToBasketContFantaEnv")
    args = parser.parse_args()
    oracle = load_mode(args.oracle, "oracle")
    automatic = load_mode(args.auto, args.automatic_mode)
    if oracle["seeds"] != automatic["seeds"]:
        raise ValueError("Oracle and automatic-mask evaluations used different seeds")
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    summary = {
        "task": args.task,
        "adaptation": "fixed-base/torso Fetch single arm; privileged environment preparation",
        "official_score": False,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest.hexdigest(),
        "automatic_mode": args.automatic_mode,
        "oracle": oracle,
        "auto": automatic,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"oracle {oracle['success_count']}/{oracle['count']}; "
          f"automatic {automatic['success_count']}/{automatic['count']}")


if __name__ == "__main__":
    main()
