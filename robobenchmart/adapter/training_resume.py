"""Restore epoch-boundary optimizer and schedule state for single-GPU runs."""

import math

import dill
import torch
from omegaconf import OmegaConf


def restore_training_checkpoint(workspace, path):
    payload = torch.load(path, map_location="cpu", pickle_module=dill)
    states = payload["state_dicts"]
    if "optimizer" not in states:
        raise ValueError("Checkpoint has no optimizer; use an explicitly labeled weight restart")
    if workspace.cfg.training.use_ema:
        raise ValueError("EMA continuation needs its update counter; this adapter supports non-EMA runs")
    for key in (
        "training.num_epochs", "training.gradient_accumulate_every",
        "training.lr_scheduler", "training.lr_warmup_steps", "optimizer.lr",
        "task.dataset_paths", "task.dataset.validation_zarr_paths", "dataloader.batch_size",
    ):
        if OmegaConf.select(payload["cfg"], key) != OmegaConf.select(workspace.cfg, key):
            raise ValueError(f"Resume configuration changed: {key}")
    counters = {float(state["step"]) for state in states["optimizer"]["state"].values() if "step" in state}
    if len(counters) != 1 or next(iter(counters)) < 1:
        raise ValueError("Cannot reconstruct one scheduler position from optimizer counters")
    updates = next(iter(counters))
    if not updates.is_integer():
        raise ValueError("Noninteger optimizer update counter")
    epoch = int(dill.loads(payload["pickles"]["epoch"])) + 1
    if not 0 < epoch <= workspace.cfg.training.num_epochs:
        raise ValueError("Checkpoint epoch is outside the configured training range")
    workspace.model.load_state_dict(states["model"], strict=True)
    workspace.optimizer.load_state_dict(states["optimizer"])
    workspace.epoch = epoch
    workspace.global_step = int(dill.loads(payload["pickles"]["global_step"])) + 1
    info = {
        "checkpoint": str(path),
        "next_epoch": epoch,
        "optimizer_updates": int(updates),
        "learning_rates": [float(group["lr"]) for group in workspace.optimizer.param_groups],
        "scheduler_state": states.get("lr_scheduler"),
        "random_state_restored": False,
    }
    print(f"RESTORED_TRAINING epoch={epoch} global_step={workspace.global_step} optimizer_updates={int(updates)}", flush=True)
    return info


def verify_restored_scheduler(scheduler, optimizer, info):
    if info["scheduler_state"] is not None:
        scheduler.load_state_dict(info["scheduler_state"])
    actual = [float(group["lr"]) for group in optimizer.param_groups]
    expected = info["learning_rates"]
    if len(actual) != len(expected) or any(
        not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12) for a, b in zip(actual, expected)
    ):
        raise ValueError(f"Learning-rate restoration mismatch: {actual} != {expected}")
    print(f"RESTORED_LEARNING_RATES {actual}", flush=True)
