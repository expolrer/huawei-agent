"""Isolated behavior-cloning baseline for grasp and shelf exit in simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, action_window, save_json
from train_depth_grasp_dit import camera, depth_input, save_checkpoint, state_input, train_only_stats


PROTOCOL = "depth_phase_residual_bc_v1"
CHUNK = EXECUTION_CHUNK
CLOSE_CHUNKS = 3


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def read_cohort(root):
    plan = json.loads((root / "plan.json").read_text())
    outcomes = json.loads((root / "progress.json").read_text())
    expected = {job["id"]: job for job in plan}
    if len(plan) != 50 or len(expected) != 50 or len(outcomes) != 50 or {
        r["job"]["id"] for r in outcomes
    } != expected.keys():
        raise ValueError("Expected the original 50 unique episodes")
    for row in outcomes:
        if row["job"] != expected[row["job"]["id"]] or row["status"] != "accepted":
            raise ValueError("Unexpected cohort outcome")
        if digest(root / row["file"]) != row["sha256"]:
            raise ValueError(f"Episode hash mismatch: {row['file']}")
    train, val = ([r for r in outcomes if r["job"]["split"] == s] for s in ("train", "validation"))
    if (len(train), len(val)) != (41, 9) or {r["job"]["actor"] for r in train} & {
        r["job"]["actor"] for r in val
    }:
        raise ValueError("Expected the locked actor-disjoint 41/9 split")
    return train, val


class PhaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = camera(4, 128)
        self.wrist = camera(3, 128)
        self.state = nn.Sequential(nn.Linear(17, 128), nn.SiLU(), nn.Linear(128, 128))
        self.fuse = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.SiLU())
        self.arm = nn.Sequential(nn.Linear(259, 256), nn.SiLU(), nn.Linear(256, CHUNK * 7))
        self.grasp = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, head, wrist, state, phase):
        context = self.fuse(torch.cat((self.head(head), self.wrist(wrist), self.state(state)), -1))
        conditioned = torch.cat((context, F.one_hot(phase, 3).to(context.dtype)), -1)
        grip = self.grasp(context)
        return self.arm(conditioned).reshape(-1, CHUNK, 7), grip[:, 0], grip[:, 1].tanh()


def target_window(action, state, phase, t):
    commands, valid = action_window(action, t, CHUNK)
    # A near-future transition offsets the six-step inference stride.
    close = phase[min(t + 2, len(phase) - 1)] >= 1
    return commands[:, :7] - state[t, :7], valid, min(int(phase[t]), 2), close, commands[0, 7]


class PhaseEpisodes(torch.utils.data.Dataset):
    def __init__(self, root, rows, stats):
        self.episodes = []
        self.items = []
        self.stats = stats
        keys = ["state", "action", "slot_in_arm", "phase", "head_mask"]
        keys.extend(f"{side}_{suffix}" for side in ("head", "wrist")
                    for suffix in ("depth_fused_mm", "valid_raw", "valid_fused"))
        for row in rows:
            with np.load(root / row["file"], allow_pickle=False) as f:
                ep = {k: f[k] for k in keys}
            phase = ep["phase"]
            if len(phase) != row["frames"] or set(phase) != {0, 1, 2, 3} or np.any(
                np.diff(phase.astype(int)) < 0
            ):
                raise ValueError(f"Invalid phase labels: {row['file']}")
            self.items.extend((len(self.episodes), t) for t in range(len(phase)))
            self.episodes.append(ep)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ep, t = self.items[i]
        p = self.episodes[ep]
        arm, valid, phase, close, grip = target_window(p["action"], p["state"], p["phase"], t)
        state = (state_input(p, t) - self.stats["state_mean"]) / self.stats["state_std"]
        return (depth_input(p, t, "head"), depth_input(p, t, "wrist"), state, arm,
                valid.astype(np.float32), phase, np.float32(close), np.float32(grip))


def metrics_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    totals = torch.zeros(10, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(optimizer is not None):
        for head, wrist, state, arm, valid, phase, close, grip in loader:
            head, wrist, state, arm, valid, phase, close, grip = (
                a.to(device) for a in (head, wrist, state, arm, valid, phase, close, grip)
            )
            pred, logit, aperture = model(head, wrist, state, phase)
            approaching = phase == 0
            # All 3 expert phases supply arm targets. Only approach observations
            # supervise the decision to start closing and the open command.
            phase_weight = torch.where(phase == 1, 2., 1.)
            weight = valid * phase_weight[:, None]
            arm_loss = (F.smooth_l1_loss(pred, arm, beta=.025, reduction="none").mean(-1)
                        * weight).sum() / weight.sum()
            trigger = F.binary_cross_entropy_with_logits(logit, close, reduction="none")
            trigger_weight = approaching * torch.where(close > 0, 16., 1.)
            trigger_loss = (trigger * trigger_weight).sum() / trigger_weight.sum().clamp_min(1.)
            open_only = approaching & (close == 0)
            aperture_loss = ((aperture - grip).abs() * open_only).sum() / open_only.sum().clamp_min(1)
            loss = arm_loss + .015 * trigger_loss + .015 * aperture_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite behavior cloning objective")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                delta = (pred - arm).abs().mean(-1)
                for k in range(3):
                    mask = valid * (phase == k)[:, None]
                    totals[k] += (delta * mask).sum()
                    totals[3 + k] += mask.sum()
                positives = approaching & (close > 0)
                totals[6] += ((logit >= 0) & open_only).sum()
                totals[7] += open_only.sum()
                totals[8] += ((logit >= 0) & positives).sum()
                totals[9] += positives.sum()
    a = totals.tolist()
    if min(a[3:6] + [a[7], a[9]]) <= 0:
        raise ValueError("Missing phase or transition supervision")
    return dict(arm_mae_rad={k: a[i] / a[3 + i] for i, k in enumerate(("approach", "close", "exit"))},
                close_false_positive_rate=a[6] / a[7], close_recall=a[8] / a[9])


class PhaseClock:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = 0
        self.remaining = 0

    def observe(self, close_probability):
        if self.phase == 0 and close_probability >= .5:
            self.phase = 1
            self.remaining = CLOSE_CHUNKS
        return self.phase

    def issued(self):
        if self.phase == 1:
            self.remaining -= 1
            if self.remaining == 0:
                self.phase = 2


class PhasePolicy:
    def __init__(self, path, device):
        self.device = torch.device(device)
        p = torch.load(path, map_location=self.device, weights_only=True)
        if p["protocol"] != PROTOCOL or p["chunk"] != CHUNK:
            raise ValueError("Incompatible phase checkpoint")
        self.model = PhaseModel().to(self.device).eval()
        self.model.load_state_dict(p["model"])
        self.state_mean = p["state_mean"]
        self.state_std = p["state_std"]
        self.clock = PhaseClock()

    @torch.inference_mode()
    def predict(self, frame, rng):
        h, w = (depth_input(frame, 0, side)[None].to(self.device) for side in ("head", "wrist"))
        measured = torch.from_numpy(state_input(frame, 0))[None].to(self.device)
        x = (measured - self.state_mean) / self.state_std
        phase = torch.tensor([self.clock.phase], device=self.device)
        arm, logit, aperture = self.model(h, w, x, phase)
        mode = self.clock.observe(float(logit.sigmoid().item()))
        if mode != phase.item():
            phase.fill_(mode)
            arm, _, _ = self.model(h, w, x, phase)
        out = torch.empty((ACTION_HORIZON, 8), device=self.device)
        out[:CHUNK, :7] = arm[0] + measured[0, :7]
        out[:CHUNK, 7] = aperture.clamp(.05, 1.) if mode == 0 else -1.
        out[CHUNK:] = out[CHUNK - 1]
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite policy actions")
        self.clock.issued()
        return out.cpu().numpy()


def train(root, output, epochs, device):
    torch.manual_seed(42)
    train_rows, val_rows = read_cohort(root)
    stats = train_only_stats(root, train_rows)
    output.mkdir()
    record = dict(protocol=PROTOCOL, chunk=CHUNK, close_hold_steps=CLOSE_CHUNKS * CHUNK,
                  data_plan_sha256=digest(root / "plan.json"),
                  data_progress_sha256=digest(root / "progress.json"),
                  hardware_deployment_ready=False,
                  train_ids=[r["job"]["id"] for r in train_rows],
                  validation_ids=[r["job"]["id"] for r in val_rows])
    save_json(output / "protocol.json", record)
    loader = lambda data, shuffle: torch.utils.data.DataLoader(
        PhaseEpisodes(root, data, stats), batch_size=64, shuffle=shuffle, pin_memory=device.type == "cuda")
    tr, va = loader(train_rows, True), loader(val_rows, False)
    model = PhaseModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        print("EPOCH_START", epoch, flush=True)
        fit = metrics_epoch(model, tr, device, optimizer)
        val = metrics_epoch(model, va, device)
        score = (sum(val["arm_mae_rad"].values()) / 3
                 + .05 * (val["close_false_positive_rate"] + 1. - val["close_recall"]))
        metrics = dict(epoch=epoch, train=fit, validation=val, validation_selection_score=score)
        history.append(metrics)
        state = dict(**record, model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     state_mean=torch.from_numpy(stats["state_mean"]), state_std=torch.from_numpy(stats["state_std"]))
        save_checkpoint(state, output / "latest.pt")
        if score < best:
            best = score
            save_checkpoint(state, output / "best_val.pt")
            save_json(output / "best_validation.json", metrics)
        save_json(output / "metrics.json", history)
        print("RESULT", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    train(args.data, args.output, args.epochs, torch.device(args.device))
