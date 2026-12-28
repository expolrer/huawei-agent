"""Sensor-conditioned full-trajectory imitation baseline for simulation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, save_json
from train_depth_grasp_phase_bc import digest, read_cohort


PROTOCOL = "depth_fixed_trajectory_bc_v1"
KNOTS = 24
HZ = 20
VEL, ACC = .9, 2.5


class TrajectoryRejected(ValueError):
    pass


def features(frame):
    z = frame["head_depth_fused_mm"][0]
    mask = frame["head_mask"][0].astype(bool) & frame["head_valid_fused"][0].astype(bool)
    v, u = np.where(mask & (z > 0))
    if len(u) < 16:
        raise TrajectoryRejected("Too few target depth pixels for a trajectory")
    k = frame["head_intrinsic_cv"][0]
    d = z[v, u].astype(np.float64) * .001
    points = np.stack(((u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d), -1)
    lo, mid, hi = np.percentile(points, (20, 50, 80), axis=0)
    slot = frame["slot_in_arm"][0]
    return np.r_[mid, hi - lo, slot[:3, 3], slot[0, 1]]


def interpolate(a, n):
    return np.stack([np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), y)
                     for y in a.T], axis=-1)


def recorded_trajectory(ep):
    phases = ep["phase"]
    q = ep["action"].copy()
    q[:, :7] -= ep["state"][0, :7]
    stages = [q[phases == p] for p in range(3)]
    if min(map(len, stages)) < 2:
        raise ValueError("Invalid trajectory stages")
    return np.stack([interpolate(a, KNOTS) for a in stages]), np.array([len(a) for a in stages])


def kernel(a, b):
    return np.exp(-.7 * ((a[:, None] - b[None, :]) ** 2).mean(-1))


def train_vectors(train_x, y):
    center = train_x.mean(0)
    scale = np.maximum(train_x.std(0), [.01] * 6 + [.02, .02, .02, .01])
    x = (train_x - center) / scale
    mean = y.mean(0)
    weights = np.linalg.solve(kernel(x, x) + .08 * np.eye(len(x)), y - mean)
    return dict(center=center, scale=scale, x=x, mean=mean, weights=weights)


def predict_vectors(model, x):
    return model["mean"] + kernel((x - model["center"]) / model["scale"], model["x"]) @ model["weights"]


def bounded_trajectory(knots, lengths, initial):
    lengths = np.maximum(2, np.rint(lengths).astype(int))
    lengths[1] = max(14, lengths[1])
    q = np.concatenate([interpolate(k, n) for k, n in zip(knots, lengths)])
    q[:, :7] += initial
    q[:lengths[0], 7] = np.clip(q[:lengths[0], 7], .05, 1.)
    q[lengths[0]:, 7] = -1.
    arm = np.vstack((initial, q[:, :7]))
    # Smooth at knot and phase joins; preserve the measured start and final pose.
    for _ in range(5):
        arm[1:-1] = .25 * arm[:-2] + .5 * arm[1:-1] + .25 * arm[2:]
    for scale in (1., 1.25, 1.5, 2., 2.5):
        n = int(np.ceil(len(q) * scale))
        if n > 594:
            break
        motion = interpolate(arm, n + 1)
        v = np.diff(motion, axis=0) * HZ
        a = np.diff(np.vstack((np.zeros(7), v, np.zeros(7))), axis=0) * HZ
        if np.abs(v).max() <= VEL and np.abs(a).max() <= ACC:
            ticks = (np.arange(1, n + 1) * len(q) / n - 1).clip(0, len(q) - 1).astype(int)
            return np.c_[motion[1:], q[ticks, 7]].astype(np.float32)
    raise TrajectoryRejected("Trajectory could not be retimed within the motion bounds")


class TrajectoryPolicy:
    def __init__(self, path):
        self.device = torch.device("cpu")
        with np.load(path, allow_pickle=False) as f:
            if f["protocol"].item() != PROTOCOL:
                raise ValueError("Unexpected trajectory policy")
            self.model = {k: f[k] for k in ("center", "scale", "x", "mean", "weights")}
        self.reset()

    def reset(self):
        self.plan = None
        self.step = 0

    def predict(self, frame, rng):
        if self.plan is None:
            v = predict_vectors(self.model, features(frame)[None])[0]
            self.plan = bounded_trajectory(v[:-3].reshape(3, KNOTS, 8), v[-3:], frame["state"][0, :7])
        ids = np.minimum(self.step + np.arange(ACTION_HORIZON), len(self.plan) - 1)
        self.step += EXECUTION_CHUNK
        return self.plan[ids]


def fit(data, output, preparation_audit=None):
    train, val = read_cohort(data)
    excluded = set()
    if preparation_audit is not None:
        with (preparation_audit / "protocol.json").open() as f:
            protocol = json.load(f)
        with (preparation_audit / "summary.json").open() as f:
            records = json.load(f)
        with (preparation_audit / "finished.json").open() as f:
            finished = json.load(f)
        if (protocol["verified_manifest_sha256"] != digest(data / "progress.json")
                or len(records) != 50 or finished["cases"] != 50):
            raise ValueError("Preparation audit does not match the verified dataset")
        excluded = {row["id"] for row in records if row["split"] == "train"
                    and row.get("matched_first_frame") and row["unscored_preparation_exceeds_guards"]}
        if len(excluded) != 5 or not excluded <= {r["job"]["id"] for r in train}:
            raise ValueError("Unexpected preparation-audit training roster")
        train = [r for r in train if r["job"]["id"] not in excluded]
    fit_cohort(data,output,train,val,dict(
        preparation_audit_sha256=digest(preparation_audit / "summary.json") if preparation_audit else None,
        excluded_preparation_failure_ids=sorted(excluded)))


def fit_cohort(data, output, train, val, provenance):
    if (not train or not val or {r["job"]["actor"] for r in train}&{r["job"]["actor"] for r in val}
            or {r["job"]["id"] for r in train}&{r["job"]["id"] for r in val}):
        raise ValueError("Whole-trajectory fitting needs disjoint training and validation recordings")
    rows = train + val
    x, y, sizes = [], [], []
    for row in rows:
        with np.load(data / row["file"], allow_pickle=False) as ep:
            x.append(features(ep))
            q, n = recorded_trajectory(ep)
            y.append(q)
            sizes.append(n)
    x, y, sizes = np.stack(x), np.stack(y), np.stack(sizes)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite trajectory training example")
    n = len(train)
    v = np.c_[y.reshape(len(rows), -1), sizes]
    model = train_vectors(x[:n], v[:n])
    fit = predict_vectors(model, x[n:])
    errors = np.abs(fit[:, :-3].reshape(y[n:].shape)[..., :7] - y[n:, ..., :7]).mean((2, 3))
    output.mkdir()
    np.savez_compressed(output / "model.npz", protocol=PROTOCOL, **model)
    save_json(output / "validation.json", dict(
        protocol=PROTOCOL, plan_sha256=digest(data / "plan.json"),
        train_episode_ids=[r["job"]["id"] for r in train],
        validation_episode_ids=[r["job"]["id"] for r in val],
        normalized_phase_mae_rad=errors.mean(0).tolist(),
        per_episode_mae_rad=errors.tolist(), duration_error_steps=np.abs(fit[:, -3:] - sizes[n:]).mean(0).tolist(),
        hardware_deployment_ready=False,model_sha256=digest(output/"model.npz"),**provenance))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preparation-audit", type=Path)
    args = p.parse_args()
    fit(args.data, args.output, args.preparation_audit)
