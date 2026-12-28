"""Distinguish stationary, expert, and policy drift without bypassing guards."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from evaluate_depth_grasp_dit import Policy, rollout
from launch_depth_grasp_eval import check_cohort


def install_trace():
    original = sim.Capture

    class TracedCapture(original):
        trace = []

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.trace.clear()
            self.prev = sim.collect.arm_state(self.unwrapped, self.joint_names)[:7].copy()
            self.velocity = np.zeros(7)

        def tick(self, q, g):
            command = np.asarray(q, dtype=float)
            rate = self.unwrapped.control_freq
            v = (command - self.prev) * rate
            a = (v - self.velocity) * rate
            self.prev, self.velocity = command.copy(), v
            try:
                return super().tick(q, g)
            finally:
                state = sim.collect.fixed_body_state(self.unwrapped)
                actual = sim.collect.arm_state(self.unwrapped, self.joint_names)
                tcp = sim.collect.get_tcp_pose(self.unwrapped)
                self.trace.append(dict(
                    step=len(self.trace) + 1, phase=self.phase,
                    base_xyz=state[-7:-4].tolist(), base_quat=state[-4:].tolist(),
                    lift_m=float(state[2]), max_base_drift_m=self.max_base_drift,
                    max_lift_drift_m=self.max_lift_drift,
                    target_xyz=self.actor.pose.sp.p.tolist(),
                    command_arm=command.tolist(), command_gripper=float(g),
                    measured_arm=actual[:7].tolist(), measured_gripper=float(actual[7]),
                    measured_tcp_xyz=tcp.p.tolist(), measured_tcp_quat=tcp.q.tolist(),
                    max_arm_tracking_error_rad=float(np.abs(command-actual[:7]).max()),
                    max_command_velocity=float(np.abs(v).max()),
                    max_command_acceleration=float(np.abs(a).max()),
                    contacts=sorted(self.contacts), completed_guard_step=len(self.events) == len(self.trace) + 1,
                    event=self.events[-1] if len(self.events) == len(self.trace) + 1 else None))

    sim.Capture = TracedCapture
    return TracedCapture.trace


def control(env, job, ref, scene, limit, actions=None, phases=None, expected=None):
    obs, actor, shelf, slot, body, arrival = sim.prepare_exposed_slot(env, job, ref, scene)
    with sim.Capture(env, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        initial_arm = sim.collect.arm_state(env.unwrapped, cap.joint_names)
        if expected is not None and not np.allclose(initial_arm, expected, atol=1e-5, rtol=0):
            raise ValueError("Replay reset did not match the accepted initial arm state")
        held = clear = 0
        reached = exited = False
        error = None
        try:
            for i in range(limit):
                if actions is None:
                    q, g = initial_arm[:7], 1.
                else:
                    j = min(i, len(actions) - 1)
                    q, g = actions[j, :7], actions[j, 7]
                    cap.phase = int(phases[j])
                cap.tick(q, g)
                ev = cap.events[-1]
                held = held + 1 if ev["held"] else 0
                reached |= held >= 6
                clear = clear + 1 if reached and ev["held"] and ev["clearance_m"] >= .017 and not ev["target_neighbor_contact"] else 0
                exited |= clear >= 6
        except sim.Rejected as exc:
            error = str(exc)
        return dict(**arrival, steps=len(cap.trace), reached_grasp=reached, held_clear=exited,
                    max_base_drift_m=cap.max_base_drift, max_lift_drift_m=cap.max_lift_drift,
                    forbidden_contacts=sorted(cap.contacts), error=error)


@contextlib.contextmanager
def setup_profile(profile, base_hold=False):
    original = sim.prepare_exposed_slot

    def prepare(env, job, ref, scene):
        result = original(env, job, ref, scene, profile=profile)
        if base_hold:
            from depth_grasp_base_hold import hold_arrival_pose
            result[-1]["base_hold_joint_target"] = hold_arrival_pose(env)
        return result

    sim.prepare_exposed_slot = prepare
    try:
        yield
    finally:
        sim.prepare_exposed_slot = original


def main(root, output, gpu, base_hold=False):
    with (root.parent / "after_contact_collection.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
            raise ValueError("CUDA_VISIBLE_DEVICES must match the requested physical GPU")
        pids = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                                        "--format=csv,noheader"], text=True)
        if pids.strip():
            raise RuntimeError(f"GPU occupied: {pids.strip()}")
        artifacts = root / "continuation125_v01/model"
        data = root / "verified_pilot50/verified_episodes"
        eval_plan = json.loads((root / "evaluations/compare_epoch15_epoch125_three_layers_v01/comparison_plan.json").read_text())
        ckpts = {"epoch15": artifacts / "best_val.pt", "epoch125": artifacts / "latest.pt"}
        for label, path in ckpts.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != eval_plan["checkpoint_hashes"][label]:
                raise ValueError(f"Checkpoint changed: {path}")
            check_cohort(root, data, torch.load(path, map_location="cpu", weights_only=True))
        scene_path = Path(sim.SCENE_ROOT)
        scene = json.loads((scene_path / "manifest.json").read_text())
        accepted = {r["job"]["actor"]: r for r in json.loads((data / "progress.json").read_text())}
        controls = dict(eval_plan["control"], control_hz=20)
        output.mkdir(exist_ok=False)
        if base_hold:
            from depth_grasp_base_hold import BASE_HOLD
            save_json(output / "intervention.json", BASE_HOLD)
        trace = install_trace()
        sim.initialize_sim()
        ref = sim.reconstruct_reference()
        policies = {key: Policy(path, "cuda") for key, path in ckpts.items()}
        rows = []

        def record(group, case, label, result):
            row = dict(result, group=group, level=case["level"], sku=case["sku"], mode=label)
            save_json(output / f"{case['level']}_{group}_{label}.json", dict(result=row, frames=trace))
            rows.append(row)
            save_json(output / "summary.json", rows)
            print(json.dumps(row), flush=True)

        with sim.extended_lift():
            env = sim.get_env(scene_path / "scene")
            try:
                for nominal in eval_plan["cases"]:
                    rec = accepted[nominal["actor"]]
                    src = Path(rec["source"])
                    if src.parent != root / "episodes":
                        raise ValueError("Only the original collection setup is supported")
                    content = (data / rec["file"]).read_bytes()
                    if hashlib.sha256(content).hexdigest() != rec["sha256"]:
                        raise ValueError("Acceptance hash mismatch")
                    attempts = json.loads((src.parent / f"attempts_{rec['job']['id']:03d}.json").read_text())
                    profile, = (a["profile"] for a in attempts if a["status"] == "accepted")
                    matched = dict(rec["job"], rollout_seed=nominal["rollout_seed"])
                    with np.load(data / rec["file"], allow_pickle=False) as episode:
                        actions, phases, initial = episode["action"], episode["phase"], episode["state"][0]
                    with setup_profile(profile, base_hold):
                        for label, args in (("idle", ()), ("expert", (actions, phases, initial))):
                            trace.clear()
                            result = control(env, matched, ref, scene, len(actions), *args)
                            if not np.allclose(result["realized_base_in_shelf"], rec["realized_base_in_shelf"], atol=1e-5, rtol=0):
                                raise ValueError("Reset base pose differed from the accepted episode")
                            record("matched", matched, label, result)
                        for label, policy in policies.items():
                            trace.clear()
                            record("matched", matched, label, rollout(sim, env, policy, matched, ref, scene, controls))
                    with setup_profile(0, base_hold):
                        for label in ("idle", *policies):
                            trace.clear()
                            result = (control(env, nominal, ref, scene, controls["max_steps"]) if label == "idle"
                                      else rollout(sim, env, policies[label], nominal, ref, scene, controls))
                            record("nominal", nominal, label, result)
            finally:
                env.close()
    save_json(output / "finished.json", dict(rows=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--base-hold", action="store_true")
    args = parser.parse_args()
    main(args.run.resolve(strict=True), args.output.resolve(), args.gpu, args.base_hold)
