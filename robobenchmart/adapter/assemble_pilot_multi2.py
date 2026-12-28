#!/usr/bin/env python3
"""Freeze a small, leakage-checked Stars/Nestle training pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from assemble_fanta_100 import verified_episodes
from assemble_item_75 import build


ITEMS = {
    "stars": ("PickToBasketContStarsEnv", "pick_to_basket"),
    "nestle": ("PickToBasketContNestleEnv", "test_unseen_items_pick_to_basket"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rbm-root", type=Path, default=Path.home() / "robot/RoboBenchMart")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    manifest = {"pilot_only": True, "episodes_per_item_per_split": args.count, "items": {}}
    selected = {}
    for item, (env_id, scene) in ITEMS.items():
        train_scene = (args.rbm_root / "demo_envs" / f"{scene}_train").resolve()
        val_scene = (args.rbm_root / "demo_envs" / f"{scene}_validation").resolve()
        train_layouts = {p.name for p in train_scene.glob("*layout_data*.json")}
        val_layouts = {p.name for p in val_scene.glob("*layout_data*.json")}
        if not train_layouts or not val_layouts or train_layouts & val_layouts:
            raise ValueError(f"{item}: train/validation layouts overlap or are missing")
        train = verified_episodes(root / "data" / f"{item}_75" / "train_disjoint")[:args.count]
        val = verified_episodes(root / "data" / f"{item}_75" / "val_validation_scene")[:args.count]
        if len(train) != args.count or len(val) != args.count:
            raise ValueError(f"{item}: need {args.count} replay-verified episodes per split")
        train_seeds = {row["seed"] for row in train}
        val_seeds = {row["seed"] for row in val}
        if train_seeds & val_seeds:
            raise ValueError(f"{item}: train/validation seeds overlap")
        for split, entries, scene_dir in (("train", train, train_scene), ("val", val, val_scene)):
            for row in entries:
                source = row["attempt"]
                if source.get("env_id") != env_id or Path(source.get("scene_dir", "")).resolve() != scene_dir:
                    raise ValueError(f"{item} seed {row['seed']}: incorrect source scene or task")
        selected[item] = (train, val)
        manifest["items"][item] = {
            "env_id": env_id,
            "train_scene_dir": str(train_scene),
            "validation_scene_dir": str(val_scene),
            "train_seeds": sorted(train_seeds),
            "validation_seeds": sorted(val_seeds),
        }
    output.mkdir(parents=True, exist_ok=True)
    for item, (train, val) in selected.items():
        target = output / item
        target.mkdir(exist_ok=True)
        manifest["items"][item]["train"] = build(train, target, "train", ITEMS[item][0])
        manifest["items"][item]["validation"] = build(val, target, "val", ITEMS[item][0])
    manifest_path = output / "pilot_manifest.json"
    payload = json.dumps(manifest, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_text() != payload:
        raise ValueError("Existing pilot manifest differs from the selected episodes")
    manifest_path.write_text(payload)
    print(json.dumps({"manifest": str(manifest_path), "items": manifest["items"]}))


if __name__ == "__main__":
    main()
