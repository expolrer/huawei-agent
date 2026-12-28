#!/usr/bin/env python3
"""Stage disjoint RoboBenchMart layouts for whole-episode train/validation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def link(source: Path, destination: Path) -> None:
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f"Existing scene link points elsewhere: {destination}")
        return
    if destination.exists():
        raise FileExistsError(destination)
    destination.symlink_to(source.resolve())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--train-layout-count", type=int, required=True)
    args = parser.parse_args()
    source = args.scene_dir.resolve()
    layouts = sorted(source.glob("*layout_data*.json"))
    if len(layouts) not in (8, 20) or args.train_layout_count != len(layouts) // 2:
        raise ValueError(f"Expected an 8- or 20-layout 50/50 split, found {len(layouts)}")
    train = layouts[:args.train_layout_count]
    val = layouts[args.train_layout_count:]
    train_names = {path.name for path in train}
    val_names = {path.name for path in val}
    if train_names & val_names:
        raise ValueError("Scene layout leakage")
    shared = [path for path in source.iterdir()
              if path.is_file() and path.suffix in (".json", ".yaml", ".jpg")
              and path not in layouts]
    for destination, selected in ((args.train_dir.resolve(), train), (args.val_dir.resolve(), val)):
        destination.mkdir(parents=True, exist_ok=True)
        for path in shared + selected:
            link(path, destination / path.name)
    manifest = {
        "source": str(source),
        "train_scene_dir": str(args.train_dir.resolve()),
        "validation_scene_dir": str(args.val_dir.resolve()),
        "train_layouts": sorted(train_names),
        "validation_layouts": sorted(val_names),
        "split_unit": "scene_layout_and_episode_seed",
    }
    path = args.train_dir.parent / f"{source.name}_scene_split.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Refusing to modify frozen scene split: {path}")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(path), "train_layouts": len(train),
                      "validation_layouts": len(val)}), flush=True)


if __name__ == "__main__":
    main()
