#!/usr/bin/env python3
"""Evaluate a frozen Fetch controller on every held-out imitation window."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader

DEX_ROOT = Path(os.environ.get("DEXGRASPVLA_ROOT", Path.home() / "robot/dexgraspvla"))
sys.path.insert(0, str(DEX_ROOT))

from controller.dataset.single_arm_mask_image_dataset import SingleArmMaskImageDataset
from controller.workspace.train_dexgraspvla_controller_workspace import TrainDexGraspVLAControllerWorkspace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prediction-stride", type=int, default=10)
    args = parser.parse_args()
    if args.batch_size < 1 or args.prediction_stride < 1:
        parser.error("Batch size and prediction stride must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    dataset = SingleArmMaskImageDataset(
        zarr_paths=[str(args.validation.resolve())], horizon=32, n_obs_steps=1,
        pad_before=0, pad_after=31, val_ratio=0, image_size=(518, 518),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    workspace = TrainDexGraspVLAControllerWorkspace.create_from_checkpoint(
        str(args.checkpoint.resolve()))
    with args.normalizer.open("rb") as handle:
        workspace.model.set_normalizer(pickle.load(handle))
    model = workspace.model.cuda().eval()
    episode_seeds = list(zarr.open_group(str(args.validation.resolve()), mode="r").attrs["episode_seeds"])
    ends = np.asarray(dataset.replay_buffers[0].episode_ends[:])
    indices = dataset.samplers[0].indices
    if len(episode_seeds) != 50 or len(indices) == 0:
        raise ValueError("Expected a complete 50-episode validation dataset")
    if len(set(episode_seeds)) != 50:
        raise ValueError("Duplicate validation seed")

    by_seed = {int(seed): {"windows": 0, "loss_sum": 0.0,
                           "predicted_windows": 0, "action_abs_sum": 0.0,
                           "action_sq_sum": 0.0} for seed in episode_seeds}
    consumed = 0
    with torch.inference_mode():
        for batch_idx, batch in enumerate(loader):
            count = batch["action"].shape[0]
            rows = np.arange(consumed, consumed + count)
            starts = indices[rows, 0]
            episodes = np.searchsorted(ends, starts, side="right")
            batch = {"obs": {key: value.cuda(non_blocking=True)
                             for key, value in batch["obs"].items()},
                     "action": batch["action"].cuda(non_blocking=True)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = float(model(batch, training=False).item())
            if not np.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at batch {batch_idx}")
            for episode in episodes:
                row = by_seed[int(episode_seeds[episode])]
                row["windows"] += 1
                row["loss_sum"] += loss

            selected = np.flatnonzero(rows % args.prediction_stride == 0)
            if selected.size:
                obs = {key: value[selected] for key, value in batch["obs"].items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model.predict_action(obs)
                delta = prediction[:, 0, :] - batch["action"][selected, 0, :]
                for index, error in zip(selected, delta):
                    row = by_seed[int(episode_seeds[episodes[index]])]
                    row["predicted_windows"] += 1
                    row["action_abs_sum"] += float(error.abs().sum().item())
                    row["action_sq_sum"] += float(error.square().sum().item())
            consumed += count
            if batch_idx % 100 == 0:
                print(json.dumps({"processed_windows": consumed,
                                  "total_windows": len(dataset)}), flush=True)
    if consumed != len(dataset):
        raise RuntimeError("Not all validation windows were evaluated")
    total_loss = sum(row["loss_sum"] for row in by_seed.values())
    total_predicted = sum(row["predicted_windows"] for row in by_seed.values())
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "normalizer": str(args.normalizer.resolve()),
        "validation": str(args.validation.resolve()),
        "episodes": len(episode_seeds), "windows": consumed,
        "prediction_stride": args.prediction_stride,
        "predicted_windows": total_predicted,
        "diffusion_noise_mse": total_loss / consumed,
        "first_action_mae": sum(row["action_abs_sum"] for row in by_seed.values()) / (8 * total_predicted),
        "first_action_rmse": (sum(row["action_sq_sum"] for row in by_seed.values()) / (8 * total_predicted)) ** 0.5,
        "per_seed": by_seed,
        "note": "Offline imitation metrics only; not closed-loop task success.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "per_seed"}), flush=True)


if __name__ == "__main__":
    main()
