"""Replay the expert and evaluate the candidate from restored holdout starts."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_base_hold import hold_arrival_pose
from depth_grasp_contract import save_json
from depth_grasp_trajectory_bc import TrajectoryPolicy, TrajectoryRejected
from diagnose_depth_grasp_drift import control, install_trace
from evaluate_depth_grasp_dit import build_manifest, rollout
from train_depth_grasp_phase_bc import digest, read_cohort


class RestoreMismatch(ValueError):
    pass


def start_spec(row):
    job = row["job"]
    source = Path(row["source"])
    attempts = source.parent / f"attempts_{job['id']:03d}.json"
    if "initial_arm_source" in row:
        return int(row["profile"]), True, float(row["nominal_advance_total_m"]), int(row["initial_arm_source"])
    if attempts.is_file():
        reports = json.loads(attempts.read_text())
        profile, = [a["profile"] for a in reports if a["status"] == "accepted"]
    else:
        reports = json.loads((source.parent / "progress.json").read_text())
        profile, = [a["profile"] for a in reports
                    if a["status"] == "accepted" and a["job"] == job and a["file"] == source.name]
    advance = float(row.get("setup_nominal_advance_m", 0.))
    if advance and advance != (.13 if job["level"] == 2 else .07):
        raise ValueError("Unrecognized deep standoff")
    return profile, bool(advance), advance, None


@contextmanager
def restore_collection_start(env, sim, ref, row, root, rows, ep, audits, base_hold=True):
    profile, deep, advance, donor_id = start_spec(row)
    q, base, slot = ref
    q, base = q.copy(), base.copy()
    job = row["job"]
    if deep:
        # Reproduce the recorded advance without relying on the newer collector's kwarg.
        base[1, 3] += advance
    if donor_id is not None:
        with np.load(root / rows[donor_id]["file"], allow_pickle=False) as donor:
            initial_arm = donor["state"][24, :7]
        b = env.unwrapped
        env.reset(seed=1, options={"reconfigure": True})
        names = [j.name for j in b.agent.robot.get_active_joints()]
        q[0, [names.index(n) for n in sim.collect.arm_joint_names(b)]] = initial_arm
    original = sim.prepare_exposed_slot

    def prepare(env, requested, unused, scene):
        if requested["actor"] != job["actor"]:
            raise ValueError("Attempt to restore a different actor")
        obs, actor, shelf, slot_pose, body, arrival = original(
            env, requested, (q, base, slot), scene, profile
        )
        b = env.unwrapped
        actual = sim.collect.arm_state(b, sim.collect.arm_joint_names(b))
        actual_slot = np.linalg.solve(sim.transform(b.agent.torso_lift_link.pose), slot_pose)
        depth = sim.collect.as_numpy(obs["sensor_data"][sim.collect.HEAD_CAMERA]["depth"])[0].squeeze()
        seg = sim.collect.as_numpy(obs["sensor_data"][sim.collect.HEAD_CAMERA]["segmentation"])[0, :, :, 0]
        mask = seg == int(sim.scalar(actor.per_scene_id))
        expected_mask = ep["head_mask"][0].astype(bool)
        iou = float(np.count_nonzero(mask & expected_mask) / max(1, np.count_nonzero(mask | expected_mask)))
        errors = dict(base_max=float(np.abs(np.asarray(arrival["realized_base_in_shelf"])
                      - row["realized_base_in_shelf"]).max()),
                      lift_m=abs(arrival["realized_initial_lift_m"] - row["realized_initial_lift_m"]),
                      state_max=float(np.abs(actual - ep["state"][0]).max()),
                      slot_pose_max=float(np.abs(actual_slot - ep["slot_in_arm"][0]).max()),
                      mask_iou=iou,
                      head_depth_equal_fraction=float(np.mean(depth == ep["head_depth_raw_mm"][0])))
        audits.append(errors)
        if (max(errors[k] for k in ("base_max", "lift_m", "state_max", "slot_pose_max")) > 1e-5
                or iou < .999 or errors["head_depth_equal_fraction"] < .999):
            raise RestoreMismatch(f"Could not restore recorded initial conditions: {errors}")
        if base_hold:
            arrival["base_hold_joint_target"] = hold_arrival_pose(env)
        return obs, actor, shelf, slot_pose, body, arrival

    sim.prepare_exposed_slot = prepare
    try:
        yield
    finally:
        sim.prepare_exposed_slot = original


def compare_commands(trace, ep):
    q = np.asarray([f["command_arm"] for f in trace])
    a = ep["action"][:, :7]
    n = min(60, len(q), len(a))
    close = next((i for i, f in enumerate(trace) if f["command_gripper"] < -.5), None)
    close_expert = int(np.flatnonzero(ep["phase"] == 1)[0])
    approach_mae = None
    if close and close_expert:
        from depth_grasp_trajectory_bc import interpolate
        approach_mae = float(np.abs(interpolate(q[:close], 64) - interpolate(a[:close_expert], 64)).mean())
    return dict(first60_steps=n, first60_arm_mae_rad=float(np.abs(q[:n] - a[:n]).mean()) if n else None,
                first_close_step=None if close is None else close + 1,
                expert_close_phase_step=close_expert + 1,
                normalized_approach_mae_rad=approach_mae,
                arm_mae_at_close_rad=None if close is None else float(np.abs(q[close] - a[close_expert]).mean()),
                held_steps=sum(bool(f["event"] and f["event"]["held"]) for f in trace))


class GuardedTrajectory(TrajectoryPolicy):
    def predict(self, frame, rng):
        try:
            return super().predict(frame, rng)
        except TrajectoryRejected as e:
            raise sim.Rejected(str(e)) from e


def main(run, checkpoint, out, expert_drive_ablation=False, collection_drive=False):
    data = run / "verified_pilot50/verified_episodes"
    train, holdout = read_cohort(data)
    rows = {r["job"]["id"]: r for r in train + holdout}
    if expert_drive_ablation:
        holdout = [rows[i] for i in (4, 17, 37)]
        modes = (("expert_original_base_drive", False), ("expert_position_hold", True))
    elif collection_drive:
        modes = (("trajectory_collection_drive", False),)
    else:
        modes = (("expert", True), ("trajectory", True))
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    manifest = build_manifest(scene, base_hold=not collection_drive)
    nominal = {j["actor"]: j for j in manifest["jobs"] if not any(j["errors"])}
    controls = dict(manifest["control"], control_hz=20)
    out.mkdir()
    save_json(out / "protocol.json", dict(
        diagnostic=("restored_holdout_expert_base_drive_ablation_v1" if expert_drive_ablation
                    else "restored_holdout_trajectory_collection_drive_v1" if collection_drive
                    else "restored_holdout_expert_and_trajectory_v1"),
        dataset_plan_sha256=digest(data / "plan.json"), candidate_sha256=digest(checkpoint),
        control=controls, holdout_ids=[r["job"]["id"] for r in holdout],
        drive_modes={"expert_original_base_drive": "collection", "expert_position_hold": controls["base_hold"]}
        if expert_drive_ablation else {"trajectory": "collection"} if collection_drive
        else {"expert": controls["base_hold"], "trajectory": controls["base_hold"]},
        candidate_oracle_assisted=False))
    trace = install_trace()
    sim.initialize_sim()
    ref = sim.reconstruct_reference()
    policy = GuardedTrajectory(checkpoint)
    results = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for row in holdout:
                job = dict(row["job"], rollout_seed=nominal[row["job"]["actor"]]["rollout_seed"])
                with np.load(data / row["file"], allow_pickle=False) as source:
                    ep = {k: source[k] for k in ("action", "phase", "state", "slot_in_arm",
                                                  "head_mask", "head_depth_raw_mm")}
                checks = []
                for label, base_hold in modes:
                    with restore_collection_start(env, sim, ref, row, data, rows, ep, checks, base_hold):
                        trace.clear()
                        try:
                            if label.startswith("expert"):
                                report = control(env, job, ref, scene, len(ep["action"]),
                                                 ep["action"], ep["phase"], ep["state"][0])
                            else:
                                policy.reset()
                                report = rollout(sim, env, policy, job, ref, scene, controls)
                            report["initial_conditions_restored"] = True
                        except RestoreMismatch as e:
                            report = dict(initial_conditions_restored=False, error=str(e))
                        report.update(compare_commands(trace, ep), initial_check=checks[-1],
                                      label=label, id=job["id"], sku=job["sku"], actor=job["actor"])
                        save_json(out / f"{job['id']:03d}_{label}.json", dict(result=report, frames=trace))
                        results.append(report)
                        save_json(out / "summary.json", results)
                        print("RESULT", json.dumps(report), flush=True)
                        if not report["initial_conditions_restored"]:
                            break
        finally:
            env.close()
    save_json(out / "finished.json", dict(results=len(results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--expert-drive-ablation", action="store_true")
    modes.add_argument("--collection-drive", action="store_true")
    args = p.parse_args()
    main(args.run, args.checkpoint, args.out, args.expert_drive_ablation, args.collection_drive)
