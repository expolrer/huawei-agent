"""Compare policies with the same simulator, success criteria, and starts."""

import argparse
import json
from pathlib import Path

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_drift import install_trace, setup_profile
from evaluate_depth_grasp_dit import Policy, build_manifest, rollout
from train_depth_grasp_phase_bc import PhasePolicy, PROTOCOL, digest


def run_eval(run, model_dir, output, trajectory=None):
    data = run / "verified_pilot50/verified_episodes"
    rows = json.loads((data / "progress.json").read_text())
    accepted = {r["job"]["actor"]: r for r in rows}
    pair = json.loads((run / "evaluations/compare_epoch15_epoch125_three_layers_v01/comparison_plan.json").read_text())
    checkpoint = run / "continuation125_v01/model/best_val.pt"
    if digest(checkpoint) != pair["checkpoint_hashes"]["epoch15"]:
        raise ValueError("Mismatched baseline checkpoint")
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    manifest = build_manifest(scene, base_hold=True)
    nominal = {j["actor"]: j for j in manifest["jobs"] if not any(j["errors"])}
    cases = []
    for row in rows:
        if row["job"]["split"] == "validation":
            cases.append(("heldout_nominal", row["job"]["id"], nominal[row["job"]["actor"]], 0))
    for job in pair["cases"]:
        row = accepted[job["actor"]]
        source = Path(row["source"])
        attempts = json.loads((source.parent / f"attempts_{row['job']['id']:03d}.json").read_text())
        profile, = (a["profile"] for a in attempts if a["status"] == "accepted")
        cases.append(("train_matched", row["job"]["id"],
                      dict(row["job"], rollout_seed=job["rollout_seed"]), profile))
    if len(cases) != 12:
        raise ValueError("Expected 9 held-out and 3 matched regression cases")

    candidate = model_dir / "best_val.pt"
    control = dict(manifest["control"], control_hz=20)
    protocol = PROTOCOL
    hashes = {"original_ddim": digest(checkpoint), "bounded_ddim": digest(checkpoint),
              "phase_bc": digest(candidate)}
    if trajectory:
        from depth_grasp_trajectory_bc import PROTOCOL as FIXED_PROTOCOL
        from depth_grasp_trajectory_bc import TrajectoryPolicy, TrajectoryRejected

        class GuardedTrajectory(TrajectoryPolicy):
            def predict(self, frame, rng):
                try:
                    return super().predict(frame, rng)
                except TrajectoryRejected as e:
                    raise sim.Rejected(str(e)) from e

        protocol = FIXED_PROTOCOL
        hashes = {"trajectory_bc": digest(trajectory)}
        cases.sort(key=lambda case: case[0] != "train_matched")
    output.mkdir()
    save_json(output / "protocol.json", dict(protocol=protocol, control=control, cases=cases,
              policies=hashes, assisted=False))
    trace = install_trace()
    sim.initialize_sim()
    ref = sim.reconstruct_reference()
    if trajectory:
        path_policy = GuardedTrajectory(trajectory)
        reset = path_policy.reset
        policies = {"trajectory_bc": path_policy}
    else:
        phase_policy = PhasePolicy(candidate, "cuda")
        reset = phase_policy.clock.reset
        policies = {"phase_bc": phase_policy,
                    "bounded_ddim": Policy(checkpoint, "cuda", bounded_ddim=True),
                    "original_ddim": Policy(checkpoint, "cuda")}
    result_rows = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for group, cohort_id, job, profile in cases:
                baseline_start = None
                for label, policy in policies.items():
                    print("CASE_START", group, cohort_id, label, flush=True)
                    reset()
                    trace.clear()
                    with setup_profile(profile, base_hold=True):
                        result = rollout(sim, env, policy, job, ref, scene, control)
                    start = np.r_[np.asarray(result["realized_base_in_shelf"]).ravel(), result["realized_initial_lift_m"]]
                    if baseline_start is None:
                        baseline_start = start
                    elif not np.allclose(baseline_start, start, atol=1e-6, rtol=0):
                        raise ValueError("Policies rolled out from different poses")
                    result.update(policy=label, group=group, cohort_id=cohort_id,
                                  held_steps=sum(bool(x["event"] and x["event"]["held"]) for x in trace),
                                  first_close_step=next((x["step"] for x in trace if x["command_gripper"] < -.5), None))
                    if group == "train_matched":
                        rec = accepted[job["actor"]]
                        if not np.allclose(result["realized_base_in_shelf"],
                                           rec["realized_base_in_shelf"], atol=1e-5, rtol=0):
                            raise ValueError("Trajectory comparison did not match the demonstration pose")
                        with np.load(data / rec["file"], allow_pickle=False) as episode:
                            count = min(60, len(trace), len(episode["action"]))
                            commands = np.asarray([x["command_arm"] for x in trace[:count]])
                            result["first60_compared_steps"] = count
                            result["first60_arm_mae_rad"] = float(
                                np.abs(commands - episode["action"][:count, :7]).mean()) if count else None
                            result["expert_first_close_step"] = int(np.flatnonzero(episode["phase"] == 1)[0]) + 1
                    save_json(output / f"{group}_{cohort_id:03d}_{label}.json", dict(result=result, frames=trace))
                    result_rows.append(result)
                    save_json(output / "summary.json", result_rows)
                    print("CASE_RESULT", json.dumps(result), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(cases=len(result_rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trajectory", type=Path)
    args = p.parse_args()
    run_eval(args.run, args.model_dir, args.output, args.trajectory)
