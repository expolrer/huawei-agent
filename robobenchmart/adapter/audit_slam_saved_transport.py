"""Separate physics audit of existing policy actions; never change original scores."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from eval_fixed_arm import (gym, HEAD_CAMERA, as_numpy, fixed_body_state,
                            load_preparation_commands, load_preparation_target_actor, get_tcp_pose)


ROOT = Path(__file__).resolve().parent
GROUP = ROOT / "evaluations/slam_full_only_20261028/scratch_slam_oracle50"


def stable_transport(rows, hz):
    best = None
    run = []
    for row in rows:
        if row["held"]:
            run.append(row)
            if len(run) < hz // 2 + 1:
                continue
            for first in range(len(run) - hz // 2):
                segment = run[first:]
                distance = float(np.linalg.norm(np.array(segment[-1]["position"]) - segment[0]["position"]))
                relative = np.array([r["object_in_tcp"] for r in segment])
                drift = float(np.linalg.norm(relative - relative[0], axis=1).max())
                if distance >= 0.08 and drift <= 0.025:
                    candidate = {"first_step": segment[0]["step"], "last_step": segment[-1]["step"],
                                 "held_duration_s": (len(segment) - 1) / hz,
                                 "transport_m": distance, "max_tcp_relative_drift_m": drift}
                    if best is None or candidate["transport_m"] > best["transport_m"]:
                        best = candidate
        else:
            run = []
    return best


def main():
    os.chdir(Path.home() / "robot/RoboBenchMart")
    busy = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True)
    if any(r.strip().isdigit() for r in busy.splitlines()):
        raise RuntimeError("GPU1 occupied; do not share or preempt")
    for seed in (240048, 240053):
        source = GROUP / f"seed_{seed}_oracle_actions.npz"
        result = next(json.loads(line) for line in (GROUP / "results_oracle.jsonl").read_text().splitlines()
                      if json.loads(line)["seed"] == seed)
        with np.load(source) as data:
            actions = data["full_actions"].copy()
            setup = str(data["setup_episode"])
            env_id, scene = str(data["env_id"]), str(data["scene_dir"])
        env = gym.make(env_id, robot_uids="ds_fetch_basket", config_dir_path=scene,
                       num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
                       render_mode="rgb_array", obs_mode="rgb+segmentation", parallel_in_single_scene=False,
                       sensor_configs={HEAD_CAMERA: {"width": 1024, "height": 1024}})
        try:
            env.reset(seed=seed, options={"reconfigure": True})
            base = env.unwrapped
            name = load_preparation_target_actor(setup)
            if name != result["target_actor"]:
                raise ValueError("Recorded target mismatch")
            for action in load_preparation_commands(setup, seed, env_id, Path(scene)):
                env.step(action)
            if bool(as_numpy(base.evaluate()["success"]).reshape(-1)[0]):
                raise ValueError("Preparation already solved task")
            actor = base.actors["products"][name]
            fixed = fixed_body_state(base).copy()
            hz = int(base.control_freq)
            trace = []
            initial = actor.pose.sp.p.copy()
            for index in range(len(actions) + hz * 2):
                env.step(actions[min(index, len(actions) - 1)])
                tcp = get_tcp_pose(base).to_transformation_matrix()
                pos = actor.pose.sp.p.copy()
                relative = np.linalg.inv(tcp) @ np.append(pos, 1.0)
                held = bool(as_numpy(base.agent.is_grasping(actor)).reshape(-1)[0])
                info = base.evaluate()
                center = as_numpy(base.calc_target_pose().p)[0]
                trace.append({"step": index, "held": held, "position": pos.tolist(),
                              "object_in_tcp": relative[:3].tolist(),
                              "environment_success": bool(as_numpy(info["success"]).reshape(-1)[0]),
                              "target_in_basket": bool(np.all(np.abs(pos - center) <= float(base.TARGET_POS_THRESH))),
                              "body_drift": float(np.max(np.abs(fixed_body_state(base) - fixed)))})
            evidence = stable_transport(trace[:len(actions)], hz)
            terminal = trace[len(actions) - 1]
            settling = trace[len(actions):]
            # Require the recorded policy rollout to finish correctly before the hold audit.
            settled = all(r["environment_success"] and r["target_in_basket"] and not r["held"] for r in settling)
            accepted = bool(evidence and terminal["environment_success"] and terminal["target_in_basket"]
                            and not terminal["held"] and settled and max(r["body_drift"] for r in trace) <= .03)
            audit = {"seed": seed, "mode": "oracle", "source_actions": str(source),
                     "original_verified_full_success": result["verified_full_success"],
                     "original_positive_z_lift_flag": result["grounded_target_lifted"],
                     "fixed_action_replay": True, "new_policy_inference": False,
                     "stable_transport_evidence": evidence, "terminal": terminal,
                     "settle_duration_s": len(settling) / hz, "released_and_stayed_in_basket": settled,
                     "accepted_stable_transport_and_place": accepted,
                     "criterion": "continuous grasp >=0.5s, object displacement >=8cm, TCP-relative drift <=2.5cm, target released in basket and remains there 2s, body drift <=3cm",
                     "max_upward_z_during_grasp_m": max((r["position"][2] - initial[2] for r in trace if r["held"]), default=None),
                     "original_scores_unchanged": True, "official_score": False}
            (GROUP / f"seed_{seed}_transport_trace.json").write_text(json.dumps(trace) + "\n")
            (GROUP / f"seed_{seed}_transport_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            print(json.dumps(audit), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
