"""Compare early body motion under expert, model, and stationary commands."""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RBM = Path.home() / "robot/RoboBenchMart"
sys.path.insert(0, str(RBM))
os.chdir(RBM)
import gymnasium as gym
import dsynth.envs
import dsynth.robots
from collect_fixed_arm import arm_joint_names, arm_state, as_numpy, fixed_body_state


def main():
    output = ROOT / "audits/evaluation_contract_20261020"
    audit = json.loads((output / "policy.json").read_text())
    nestle = next(row for row in audit if row["item"] == "nestle")
    frame = next(row for row in nestle["frames"] if row["split"] == "validation")
    with np.load(frame["source"], allow_pickle=False) as episode:
        seed = int(episode["seed"])
        setup = episode["setup_actions"].copy()
        scene, env_id = str(episode["scene_dir"]), str(episode["env_id"])
        expert = episode["action"][:4].copy()
    predicted = np.asarray(frame["oracle_frame_predicted_actions"], dtype=np.float32)
    env = gym.make(env_id, robot_uids="ds_fetch_basket", config_dir_path=scene, num_envs=1,
                   control_mode="pd_joint_pos", sim_backend="cpu", render_mode="rgb_array",
                   obs_mode="rgb+segmentation", parallel_in_single_scene=False)
    reports = []
    try:
        for label, actions in (("expert", expert), ("model_cpu_oracle", predicted), ("hold", None)):
            env.reset(seed=seed, options={"reconfigure": True})
            for command in setup:
                env.step(command)
            base = env.unwrapped
            body_names = list(base.agent.controller.controllers["body"].config.joint_names)
            body_target = as_numpy(base.agent.controller.controllers["body"].qpos)[0].copy()
            initial = fixed_body_state(base).copy()
            if actions is None:
                state = arm_state(base, arm_joint_names(base))
                actions = np.repeat(np.concatenate([state[:7], [1.0]])[None], 4, axis=0)
            steps = []
            for index, row in enumerate(actions):
                full = np.concatenate([row[:7], np.clip(row[7:8], -1, 1), body_target, np.zeros(2)])
                env.step(full.astype(np.float32))
                delta = fixed_body_state(base) - initial
                steps.append({"step": index + 1, "body_joint_delta": dict(zip(body_names, delta[:3].tolist())),
                              "base_position_delta_m": delta[3:6].tolist(),
                              "base_quaternion_delta": delta[6:].tolist(),
                              "legacy_max_abs_drift": float(np.abs(delta).max()),
                              "environment_success": bool(as_numpy(base.evaluate()["success"]).reshape(-1)[0])})
            reports.append({"case": label, "seed": seed, "steps": steps})
            (output / "first_actions.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps(reports[-1]), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
