#!/usr/bin/env python3
"""Freeze OOD scene seeds before zero-shot evaluation and data collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-dir", type=Path, required=True)
    args = parser.parse_args()
    scenes = sorted(path.name for path in args.scene_dir.glob("*_mixed_shelf.json"))
    if len(scenes) != 8:
        raise ValueError(f"Expected 8 generated OOD scene layouts, found {len(scenes)}")
    seeds = list(range(210000, 210197)) + [219999] + list(range(220000, 220050))
    payload = {
        "source": "deterministic_ood_seed_manifest_not_official_expert_trajectories",
        "scene_dir": str(args.scene_dir.resolve()),
        "scene_layouts": scenes,
        "train_candidate_count": 197,
        "reserved_seed": 219999,
        "fixed_closed_loop_test_count": 50,
        "validation_candidate_range": [230000, 230600],
        "episodes": [{"episode_seed": seed} for seed in seeds],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if existing != payload:
            raise ValueError(f"Refusing to change a frozen seed manifest: {args.output}")
    else:
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "scenes": len(scenes),
                      "train_candidates": 197, "fixed_tests": 50}), flush=True)


if __name__ == "__main__":
    main()
