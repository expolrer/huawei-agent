"""Verify grasp/lift stages by replaying recorded policy actions, never experts."""
import argparse
import json
import os
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

START_DIRECTORY = Path.cwd()
RBM = Path.home() / "robot/RoboBenchMart"
os.chdir(RBM)
sys.path.insert(0, str(RBM))
import dsynth.envs
import dsynth.robots
from collect_fixed_arm import as_numpy, arm_joint_names, arm_state, fixed_body_state, get_actor_obb, get_tcp_pose
from evaluation_setup import load_preparation_commands


class GraspMonitor:
    def __init__(self, base):
        self.base = base
        self.targets = {}
        for name in sorted(set(base.target_products_df["actor_name"])):
            actor = base.actors["products"][name]
            pose = actor.pose.sp
            vertices = np.asarray(get_actor_obb(actor).vertices)
            homogeneous = np.column_stack([vertices, np.ones(len(vertices))])
            local = homogeneous @ np.linalg.inv(pose.to_transformation_matrix()).T
            self.targets[name] = {"actor": actor, "local_vertices": local[:, :3],
                                  "z": float(pose.p[2]), "bottom_z": float(vertices[:, 2].min()),
                                  "run": 0, "best_run": 0, "held_frames": 0,
                                  "max_held_lift_m": 0.0, "first_qualified_step": None}
        self.evidence = None

    def update(self, step, body_valid):
        tcp = get_tcp_pose(self.base).p
        for name, row in self.targets.items():
            actor = row["actor"]
            pose = actor.pose.sp
            near = np.linalg.norm(pose.p - tcp) < 0.30
            held = near and bool(as_numpy(self.base.agent.is_grasping(actor)).reshape(-1)[0])
            lift = float(pose.p[2] - row["z"])
            matrix = pose.to_transformation_matrix()
            corners = row["local_vertices"] @ matrix[:3, :3].T + matrix[:3, 3]
            clearance = float(corners[:, 2].min() - row["bottom_z"])
            if held:
                row["held_frames"] += 1
                row["max_held_lift_m"] = max(row["max_held_lift_m"], lift)
            qualified = held and body_valid and lift >= 0.02 and clearance >= 0.01
            row["run"] = row["run"] + 1 if qualified else 0
            row["best_run"] = max(row["best_run"], row["run"])
            if row["run"] >= 3 and self.evidence is None:
                row["first_qualified_step"] = step - 2
                self.evidence = {"actor": name, "first_qualified_step": step - 2,
                                 "confirmed_step": step, "lift_m": lift,
                                 "bounding_box_bottom_clearance_m": clearance,
                                 "consecutive_held_lift_frames": 3}


def review(source, output):
    source = source.resolve()
    data = np.load(source)
    seed, env_id = int(data["seed"]), str(data["env_id"])
    scene = Path(str(data["scene_dir"])).resolve()
    setup_file = Path(str(data["setup_episode"])).resolve()
    actions = np.asarray(data["full_actions"])
    if actions.ndim != 2 or actions.shape[1] != 13 or not np.isfinite(actions).all():
        raise ValueError("Invalid recorded policy actions")
    if np.max(np.abs(actions[:, 11:13])) > 1e-6:
        raise ValueError("Base motion commands are present")
    if data["setup_source"].item() != "recorded_preparation_commands":
        raise ValueError("Expected recorded preparation only")
    os.chdir(RBM)
    env = gym.make(env_id, robot_uids="ds_fetch_basket", config_dir_path=str(scene),
                   num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
                   render_mode="rgb_array", obs_mode="none", parallel_in_single_scene=False)
    try:
        env.reset(seed=seed, options={"reconfigure": True})
        base = env.unwrapped
        for action in load_preparation_commands(setup_file, seed, env_id, scene):
            env.step(action)
        with np.load(setup_file) as setup:
            initial_error = float(np.max(np.abs(arm_state(base, arm_joint_names(base)) - setup["robot_state"][0])))
        if initial_error >= 0.03:
            raise ValueError(f"Initial replay state differs: {initial_error}")
        fixed = fixed_body_state(base).copy()
        monitor = GraspMonitor(base)
        max_drift = 0.0
        for step, action in enumerate(actions):
            env.step(action)
            max_drift = max(max_drift, float(np.max(np.abs(fixed_body_state(base) - fixed))))
            monitor.update(step, max_drift <= 0.03)
        final_success = bool(as_numpy(base.evaluate()["success"]).reshape(-1)[0])
        result = {"source_actions": str(source), "seed": seed, "env_id": env_id,
                  "diagnostic_backend":"cpu_physics_no_policy_inference_renderer_may_initialize_gpu",
                  "source_control_hz": int(base.control_freq), "action_frames": len(actions),
                  "initial_state_max_abs_error": initial_error, "max_body_drift": max_drift,
                  "replay_full_task_success": final_success, "stage_grasp_success": monitor.evidence is not None,
                  "stage_evidence": monitor.evidence,
                  "criteria": "correct SKU; dual-finger grasp; origin lift >=2cm; OBB bottom lift >=1cm; >=3 consecutive control frames; locked body",
                  "objects": {name: {key: value for key, value in row.items()
                                     if key not in ("actor", "local_vertices", "z", "bottom_z", "run")}
                              for name, row in monitor.targets.items()}}
        output.write_text(json.dumps(result, indent=2) + "\n")
        print("STAGE_RESULT " + json.dumps({key: value for key, value in result.items() if key != "objects"}), flush=True)
        return result
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--actions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = (START_DIRECTORY / args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for source in [(START_DIRECTORY / path).resolve() for path in args.actions]:
        target = destination / (source.parent.name + "_" + source.stem + ".json")
        if target.exists():
            print("EXISTING_REVIEW " + str(target), flush=True)
            continue
        review(source, target)
