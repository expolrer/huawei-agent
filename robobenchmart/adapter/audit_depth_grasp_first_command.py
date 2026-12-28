"""Measure fixed-observation DiT first-command bias and sampling variation on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from depth_grasp_target_anchor import digest, load
from evaluate_depth_grasp_dit import Policy


ARCHIVED_IDS = (4, 22, 34, 42)
SEEDS = tuple(range(8))


def command_stats(samples, expected, posture):
    samples, expected, posture = (np.asarray(x, dtype=float) for x in (samples, expected, posture))
    if (samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1:] != (8,)
            or expected.shape != (8,) or posture.shape != (8,)
            or not all(np.isfinite(x).all() for x in (samples, expected, posture))):
        raise ValueError("Invalid first-command evidence")
    errors = samples[:, :7] - expected[:7]
    bias = errors.mean(axis=0)
    return dict(raw_arm_mae_rad=float(np.abs(errors).mean()),
                noise_average_bias_arm_mae_rad=float(np.abs(bias).mean()),
                seed_sd_arm_rad=float(np.std(errors, axis=0).mean()),
                error_average_by_joint_rad=bias.tolist(),
                samples_over_20hz_arm_delta_limit=float((np.abs(samples[:, :7] - posture[:7]) > .9 / 20).mean()),
                first_gripper_command_mae=float(np.abs(samples[:, 7] - expected[7]).mean()),
                teacher_first_arm_change_rad=float(np.max(np.abs(expected[:7] - posture[:7]))))


def observations(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Verified recording changed: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k][:1] for k in z.files if k in {"action", "state", "slot_in_arm", "head_mask"}
                or k.endswith("_fused_mm") or "_valid_" in k}


def main(run, archived_protocol, collection, old_model, screened_model):
    torch.set_num_threads(1)
    archive = load(archived_protocol)
    if (archive["protocol"] != "rescreened_dit_archived_and_uninterrupted_v1"
            or not set(ARCHIVED_IDS) <= set(archive["archived_ids"])):
        raise ValueError("Unknown archived rollout protocol")
    policies = {}
    for label, path, count in (("previous_39", old_model, 39), ("replay_screened", screened_model, 27)):
        if digest(path) != archive["checkpoint_sha256"][label]:
            raise ValueError("Checkpoint does not match the archived comparison")
        policies[label] = Policy(path, "cpu", bounded_ddim=True, audited_contract=dict(
            epoch=16, train_episode_count=count, validation_episode_count=9))
    data = run / "verified_pilot50/verified_episodes"
    recs = {r["job"]["id"]: r for r in load(data / "progress.json")}
    cases = []
    for i in ARCHIVED_IDS:
        r = recs[i]
        if r["status"] != "accepted" or r["job"]["split"] != "validation":
            raise ValueError("Unverified archived start")
        cases.append(("archive_holdout", r["job"], data / r["file"], r["sha256"]))
    built = load(collection / "summary.json")
    for lane in built:
        if not lane["passed"]:
            continue
        folder = collection / f"level_{lane['level']}_column_{lane['column']:02d}"
        recorded = load(folder / "lane.json")
        if len(recorded["rows"]) != 3 or recorded["reset_after_start"]:
            raise ValueError("Rebuilt lane is not an uninterrupted three-row capture")
        for pick, proof in zip(recorded["rows"], lane["verified_rows"], strict=True):
            record = pick["recording"]
            if ((pick["row"], pick["actor"], record["sha256"]) != (proof["row"], proof["actor"], proof["sha256"])
                    or not pick["held_clear"]):
                raise ValueError("Unverified rebuilt start")
            job = {k: lane[k] for k in ("sku", "level", "column")} | {k: pick[k] for k in ("row", "actor")}
            group = "rebuilt_post_opening" if pick["row"] == 3 else "rebuilt_before_opening"
            cases.append((group, job, folder / "episodes" / record["file"], proof["sha256"]))
    result = []
    for group, job, path, sha in cases:
        frame = observations(path, sha)
        for label, policy in policies.items():
            samples = [policy.predict(frame, torch.Generator(device="cpu").manual_seed(s))[0] for s in SEEDS]
            result.append(dict(group=group, job=job, label=label, recording_sha256=sha,
                               **command_stats(samples, frame["action"][0], frame["state"][0])))
    print(json.dumps(dict(seeds=SEEDS, sim_commands_executed=0, averaged_commands_used_for_evaluation=False,
                          rows=result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "archived-protocol", "collection", "old-model", "screened-model"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    main(**vars(p.parse_args()))
