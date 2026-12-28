#!/usr/bin/env python3
"""Collect arm-only Fetch demonstrations for RoboBenchMart Fanta-to-basket.

The navigation/torso alignment is an explicit privileged episode setup. Only
the subsequent 7-joint arm and 1-joint gripper actions enter the training set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import gymnasium as gym
import numpy as np
import sapien

RBM_ROOT = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
sys.path.insert(0, str(RBM_ROOT))

import dsynth.envs  # noqa: F401 - registers the official environment
import dsynth.robots  # noqa: F401 - registers ds_fetch_basket
from dsynth.planning.fetch_skills import align_ee_to_target_pos, align_to_target_pose
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver
from dsynth.planning.utils import (
    compute_box_grasp_thin_side_info,
    compute_cylinder_grasp_info,
    get_base_pose,
    get_fcl_object_name,
    get_tcp_pose,
    is_mesh_cylindrical,
)
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb

HEAD_CAMERA = "left_base_camera_link"
WRIST_CAMERA = "fetch_hand"
ENV_ID = "PickToBasketContFantaEnv"


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def arm_joint_names(base):
    names = list(base.agent.controller.controllers["arm"].config.joint_names)
    if len(names) != 7 or len(set(names)) != 7:
        raise RuntimeError(f"Expected seven distinct Fetch arm joints, got {names}")
    return names


def arm_state(base, names):
    joints = base.agent.robot.get_active_joints()
    qpos = as_numpy(base.agent.robot.get_qpos())[0]
    q_by_name = {joint.name: qpos[i] for i, joint in enumerate(joints)}
    finger_names = ("l_gripper_finger_joint", "r_gripper_finger_joint")
    missing = set(names + list(finger_names)) - set(q_by_name)
    if missing:
        raise RuntimeError(f"Missing Fetch joints: {sorted(missing)}")
    return np.asarray(
        [q_by_name[name] for name in names]
        + [np.mean([q_by_name[name] for name in finger_names])],
        dtype=np.float32,
    )


def fixed_body_state(base):
    joints = base.agent.robot.get_active_joints()
    qpos = as_numpy(base.agent.robot.get_qpos())[0]
    q_by_name = {joint.name: qpos[i] for i, joint in enumerate(joints)}
    body_names = list(base.agent.controller.controllers["body"].config.joint_names)
    missing = set(body_names) - set(q_by_name)
    if missing:
        raise RuntimeError(f"Missing Fetch body joints: {sorted(missing)}")
    pose = get_base_pose(base)
    return np.concatenate([np.asarray([q_by_name[name] for name in body_names]), pose.p, pose.q])


class CapturingEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.phase = "setup"
        self.obs = None
        self.setup_actions = []
        self.full_actions = []
        self.head_rgbm = []
        self.wrist_rgb = []
        self.robot_state = []
        self.action = []
        self.target_id = None
        self.body_target = None
        self.joint_names = None
        self.max_body_drift = 0.0
        self.max_base_translation = 0.0
        self.lock_body_state = None

    def reset(self, **kwargs):
        self.obs, info = self.env.reset(**kwargs)
        self.phase = "setup"
        self.setup_actions = []
        self.full_actions = []
        self.head_rgbm = []
        self.wrist_rgb = []
        self.robot_state = []
        self.action = []
        self.max_body_drift = 0.0
        self.max_base_translation = 0.0
        return self.obs, info

    def freeze(self, target_actor):
        base = self.unwrapped
        self.target_id = int(as_numpy(target_actor.per_scene_id).reshape(-1)[0])
        self.joint_names = arm_joint_names(base)
        self.body_target = as_numpy(base.agent.controller.controllers["body"].qpos)[0].copy()
        self.lock_body_state = fixed_body_state(base).copy()
        self.phase = "demo"

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if action.shape != (13,):
            raise ValueError(f"Expected full Fetch action [arm7,gripper1,body3,base2], got {action.shape}")
        if self.phase == "setup":
            self.setup_actions.append(action.copy())
        elif self.phase == "demo":
            commanded_drift = float(np.max(np.abs(action[8:11] - self.body_target)))
            if commanded_drift > 0.03:
                raise RuntimeError(f"Torso/head command changed by {commanded_drift:.4f}")
            action[8:11] = self.body_target
            if not np.allclose(action[11:13], 0, atol=1e-6):
                raise RuntimeError("Base motion commanded after fixed-arm setup")
            current_body_state = fixed_body_state(self.unwrapped)
            self.max_body_drift = max(
                self.max_body_drift,
                float(np.max(np.abs(current_body_state - self.lock_body_state))),
            )
            self.max_base_translation = max(
                self.max_base_translation,
                float(np.linalg.norm(current_body_state[-7:-5] - self.lock_body_state[-7:-5])),
            )
            sensor = self.obs["sensor_data"]
            rgb = as_numpy(sensor[HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
            seg = as_numpy(sensor[HEAD_CAMERA]["segmentation"])[0, :, :, 0]
            mask = (seg == self.target_id).astype(np.uint8)
            wrist = as_numpy(sensor[WRIST_CAMERA]["rgb"])[0].astype(np.uint8)
            self.head_rgbm.append(np.concatenate([rgb, mask[..., None]], axis=-1))
            self.wrist_rgb.append(wrist)
            self.robot_state.append(arm_state(self.unwrapped, self.joint_names))
            self.action.append(action[:8].copy())
            self.full_actions.append(action.copy())
        else:
            raise RuntimeError(f"Unknown phase: {self.phase}")
        self.obs, reward, terminated, truncated, info = self.env.step(action)
        return self.obs, reward, terminated, truncated, info


def choose_target(base, rank=0):
    origin = get_base_pose(base).p
    names = sorted(set(base.target_products_df["actor_name"]),
                   key=lambda n: np.linalg.norm(base.actors["products"][n].pose.sp.p - origin))
    if rank < 0 or rank >= len(names):
        raise ValueError(f"Target rank {rank} outside {len(names)} available instances")
    print(json.dumps({"event": "target_candidates", "count": len(names),
                      "rank": rank, "nearest": names[:5]}), flush=True)
    name = names[rank]
    return name, base.actors["products"][name]


def grasp_poses(base, actor, count, depth=0.03, z_offset=0.0):
    obb = get_actor_obb(actor)
    center = np.asarray(obb.primitive.transform)[:3, 3]
    approach = np.asarray(base.directions_to_shelf[0], dtype=np.float64)
    closing = np.cross(approach, [0.0, 0.0, 1.0])
    if is_mesh_cylindrical(actor):
        infos = compute_cylinder_grasp_info(
            actor, target_closing=closing, ee_direction=approach, depth=depth,
            n_grasps_central=count, n_grasps_lateral=count,
            central_angle_range=[-np.pi / 4, np.pi / 4],
            lateral_angle_range=[-np.pi / 4, np.pi / 4],
        )
    else:
        tcp_axes = get_tcp_pose(base).to_transformation_matrix()[:3, :3]
        infos = compute_box_grasp_thin_side_info(
            obb, target_closing=tcp_axes[:, 1], ee_direction=tcp_axes[:, 2], depth=depth,
            n_grasps=count,
        )
    poses = [
        base.agent.build_grasp_pose(
            x["approaching"], x["closing"],
            x["center"] + np.array([0.0, 0.0, z_offset]),
        ) for x in infos
    ]
    return center, approach, poses


def preposition(base, planner, actor, offset, torso_extra=0.0, stand_lateral=0.0,
                allow_setup_lift_failure=False):
    obb = get_actor_obb(actor)
    center = np.asarray(obb.primitive.transform)[:3, 3]
    direction = base.directions_to_shelf[0]
    closing = np.cross(direction, [0.0, 0.0, 1.0])
    pose = base.agent.build_grasp_pose(direction, closing, center + stand_lateral * closing)
    if allow_setup_lift_failure:
        # Very low shelves cannot be aligned by the prismatic torso alone.
        # Permit the arm IK search to address the remaining height difference.
        reset_actions = planner.plan_reset_arm()
        if isinstance(reset_actions, (int, np.integer)) and reset_actions == -1:
            reset_actions = None
        direction = pose.to_transformation_matrix()[:3, 2]
        base_position = pose.p - offset * direction
        base_position[2] = 0
        result = planner.drive_base(base_position, direction, arm_actions=reset_actions)
        if result == -1:
            return result
        result = planner.lift_body(pose.p[2] - get_tcp_pose(base).p[2])
        if result == -1:
            print(json.dumps({"event":"setup_lift_failure_arm_fallback",
                              "target_z":float(pose.p[2]),
                              "tcp_z":float(get_tcp_pose(base).p[2])}),flush=True)
            result = 0
    else:
        result = align_to_target_pose(base, planner, pose, offset_from_pose=offset)
    if result == -1 or torso_extra == 0:
        return result
    return planner.lift_body(torso_extra)


def find_reachable_stand(base, planner, actor, grasp_count, step, max_steps,
                         min_ik, depth, z_offset, allow_early_ee_failure=False):
    center = np.asarray(get_actor_obb(actor).primitive.transform)[:3, 3]
    if align_ee_to_target_pos(base, planner, center) == -1 and not allow_early_ee_failure:
        return "setup_ee_failed"
    planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
        get_fcl_object_name(actor), True
    )
    for index in range(max_steps + 1):
        planner.planner.update_from_simulation()
        _, _, poses = grasp_poses(base, actor, grasp_count, depth, z_offset)
        reachable = sum(bool(planner.check_IK(pose)) for pose in poses)
        print(json.dumps({"event": "stand_search", "step": index,
                          "pose_count": len(poses), "ik_reachable": reachable,
                          "base_xyz": get_base_pose(base).p.tolist()}), flush=True)
        if reachable >= min_ik:
            return "reachable"
        if index == max_steps:
            break
        result = planner.move_base_forward_delta(step)
        if (result[0] if isinstance(result, tuple) else result) == -1:
            return "setup_approach_failed"
        if align_ee_to_target_pos(base, planner, center) == -1 and not allow_early_ee_failure:
            return "setup_ee_failed"
    return "setup_no_reachable_grasp"


def grasp_snapshot(base, actor, stage):
    print(json.dumps({"event": "grasp_snapshot", "stage": stage,
                      "target_xyz": actor.pose.sp.p.tolist(),
                      "tcp_xyz": get_tcp_pose(base).p.tolist(),
                      "evaluation": {
                          key: bool(as_numpy(value).reshape(-1)[0])
                          for key, value in base.evaluate().items()
                      }}), flush=True)


def execute_arm_only(base, planner, actor, grasp_count, grasp_rank=0,
                     grasp_depth=0.03, transfer_waypoint=False,
                     transfer_fraction=0.5, grasp_z_offset=0.0):
    center, direction, poses = grasp_poses(
        base, actor, grasp_count, grasp_depth, grasp_z_offset,
    )
    planner.planner.planning_world.get_allowed_collision_matrix().set_default_entry(
        get_fcl_object_name(actor), True
    )
    planner.planner.update_from_simulation()

    reached = False
    ik_reachable = 0
    for pose_index, pose in enumerate(poses):
        if not planner.check_IK(pose):
            continue
        ik_reachable += 1
        if ik_reachable <= grasp_rank:
            continue
        if planner.static_manipulation(pose) != -1:
            print(json.dumps({"event": "grasp_selected", "pose_index": pose_index,
                              "ik_rank": ik_reachable}), flush=True)
            reached = True
            break
    if not reached:
        print(json.dumps({"event": "grasp_diagnostics", "pose_count": len(poses), "ik_reachable": ik_reachable}), flush=True)
        return "grasp_unreachable"
    planner.close_gripper(t=10)
    grasp_snapshot(base, actor, "closed")

    tcp = get_tcp_pose(base)
    retreat = sapien.Pose(p=tcp.p - 0.18 * direction + np.array([0.0, 0.0, 0.07]), q=tcp.q)
    if planner.static_manipulation(retreat) == -1:
        return "retreat_unreachable"
    grasp_snapshot(base, actor, "retreated")

    basket = base.calc_target_pose().sp.p + np.array([0.05, 0.0, 0.4])
    if transfer_waypoint:
        tcp = get_tcp_pose(base)
        transfer_xy = tcp.p[:2] + transfer_fraction * (basket[:2] - tcp.p[:2])
        transfer = sapien.Pose(
            p=np.array([*transfer_xy, max(tcp.p[2], basket[2] + 0.35)]),
            q=tcp.q,
        )
        if planner.static_manipulation(transfer, refine_steps=5) == -1:
            return "transfer_unreachable"
        grasp_snapshot(base, actor, "transferred")
    closing = -get_base_pose(base).to_transformation_matrix()[:3, 1]
    goal = base.agent.build_grasp_pose(np.array([0.0, 0.0, -1.0]), closing, basket)
    if not planner.check_IK(goal) or planner.static_manipulation(goal) == -1:
        return "basket_unreachable"
    grasp_snapshot(base, actor, "at_basket")
    planner.open_gripper(t=10)
    planner.idle_steps(t=20)
    grasp_snapshot(base, actor, "released")
    return "executed"


def collect_one(seed, args):
    env = gym.make(
        args.env_id, robot_uids="ds_fetch_basket", config_dir_path=str(args.scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb+segmentation",
        parallel_in_single_scene=False,
    )
    capture = CapturingEnv(env)
    try:
        capture.reset(seed=seed, options={"reconfigure": True})
        base = capture.unwrapped
        target_name, actor = choose_target(base, args.target_rank)
        planner = FetchMotionPlanningSapienSolver(
            capture, debug=False, vis=False, print_env_info=False, verbose=False,
        )
        if planner.planner.planning_world.check_collision():
            return {"seed": seed, "status": "initial_collision"}
        result = preposition(base, planner, actor, args.standoff, args.torso_extra, args.stand_lateral,
                             getattr(args,"allow_setup_lift_failure",False))
        if result == -1:
            return {"seed": seed, "status": "preposition_failed"}
        if args.setup_reachability_search:
            setup_status = find_reachable_stand(
                base, planner, actor, args.grasp_count,
                args.approach_step, args.max_approach_steps, args.min_ik,
                args.grasp_depth, args.grasp_z_offset,
                args.allow_early_ee_failure,
            )
            if setup_status != "reachable":
                return {"seed": seed, "status": setup_status}
        elif args.setup_align_ee:
            center = np.asarray(get_actor_obb(actor).primitive.transform)[:3, 3]
            if align_ee_to_target_pos(base, planner, center) == -1:
                return {"seed": seed, "status": "setup_ee_failed"}
        capture.freeze(actor)
        status = execute_arm_only(base, planner, actor, args.grasp_count,
                                  args.grasp_rank, args.grasp_depth,
                                  args.transfer_waypoint, args.transfer_fraction,
                                  args.grasp_z_offset)
        final_body_state = fixed_body_state(base)
        capture.max_body_drift = max(
            capture.max_body_drift,
            float(np.max(np.abs(final_body_state - capture.lock_body_state))),
        )
        capture.max_base_translation = max(
            capture.max_base_translation,
            float(np.linalg.norm(final_body_state[-7:-5] - capture.lock_body_state[-7:-5])),
        )
        evaluation = {
            key: bool(as_numpy(value).reshape(-1)[0])
            for key, value in base.evaluate().items()
        }
        success = evaluation["success"]
        selected_target_in_goal = None
        if getattr(args,"shelf_contact_expert",False):
            goal = base.calc_target_pose().sp.p
            tolerance = float(base.TARGET_POS_THRESH)
            selected_target_in_goal = bool(np.all(np.abs(actor.pose.sp.p-goal)<tolerance))
            success = success and status == "executed" and selected_target_in_goal
            if evaluation["success"] and not selected_target_in_goal:
                status = "selected_target_not_in_goal"
        record = {
            "seed": seed, "status": status, "success": success,
            "evaluation": evaluation,
            "env_id": args.env_id,
            "scene_dir": str(args.scene_dir.resolve()),
            "target_actor": target_name, "instance_id": capture.target_id,
            "head_camera": HEAD_CAMERA, "wrist_camera": WRIST_CAMERA,
            "arm_joint_names": capture.joint_names,
            "body_target": capture.body_target.tolist(),
            "max_body_drift": capture.max_body_drift,
            "max_base_translation_m": capture.max_base_translation,
            "base_command_max_abs": float(np.max(np.abs(capture.full_actions)[:, 11:13])) if capture.full_actions else 0.0,
            "frames": len(capture.action), "standoff": args.standoff,
            "torso_extra": args.torso_extra, "stand_lateral": args.stand_lateral,
            "grasp_depth": args.grasp_depth,
            "grasp_z_offset": args.grasp_z_offset,
            "transfer_waypoint": args.transfer_waypoint,
            "transfer_fraction": args.transfer_fraction,
            "allow_setup_lift_failure":getattr(args,"allow_setup_lift_failure",False),
            "expert_version":getattr(args,"expert_version","legacy_fixed_arm"),
            "selected_target_in_goal":selected_target_in_goal,
        }
        if (success and capture.action and capture.max_body_drift <= args.max_body_drift
                and capture.max_base_translation <= args.max_base_translation):
            path = args.output / f"seed_{seed:06d}.npz"
            np.savez_compressed(
                path, seed=np.int64(seed), env_id=np.asarray(args.env_id),
                scene_dir=np.asarray(str(args.scene_dir.resolve())),
                setup_actions=np.asarray(capture.setup_actions),
                full_actions=np.asarray(capture.full_actions),
                head_rgbm=np.asarray(capture.head_rgbm),
                wrist_rgb=np.asarray(capture.wrist_rgb),
                robot_state=np.asarray(capture.robot_state),
                action=np.asarray(capture.action),
                instance_id=np.int32(capture.target_id),
                target_actor=np.asarray(target_name),
                arm_joint_names=np.asarray(capture.joint_names),
                body_target=capture.body_target.astype(np.float32),
                head_camera=np.asarray(HEAD_CAMERA),
                wrist_camera=np.asarray(WRIST_CAMERA),
                standoff=np.float32(args.standoff),
                torso_extra=np.float32(args.torso_extra),
                expert_version=np.asarray(getattr(args,"expert_version","legacy_fixed_arm")),
                max_base_translation_m=np.float32(capture.max_base_translation),
            )
            record["path"] = str(path)
            record["status"] = "saved"
        elif success:
            record["status"] = "body_drift_or_empty"
        return record
    finally:
        capture.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--seeds-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--standoff", type=float, default=1.05)
    parser.add_argument("--torso-extra", type=float, default=0.0)
    parser.add_argument("--stand-lateral", type=float, default=0.0)
    parser.add_argument("--setup-align-ee", action="store_true")
    parser.add_argument("--setup-reachability-search", action="store_true")
    parser.add_argument("--allow-early-ee-failure", action="store_true")
    parser.add_argument("--approach-step", type=float, default=0.05)
    parser.add_argument("--max-approach-steps", type=int, default=12)
    parser.add_argument("--min-ik", type=int, default=1)
    parser.add_argument("--grasp-rank", type=int, default=0)
    parser.add_argument("--grasp-depth", type=float, default=0.03)
    parser.add_argument("--grasp-z-offset", type=float, default=0.0)
    parser.add_argument("--transfer-waypoint", action="store_true")
    parser.add_argument("--transfer-fraction", type=float, default=0.5)
    parser.add_argument("--grasp-count", type=int, default=6)
    parser.add_argument("--max-body-drift", type=float, default=0.03)
    parser.add_argument("--max-base-translation", type=float, default=0.02)
    parser.add_argument("--exclude-dir", type=Path,
                        help="Skip seeds already saved in another training set")
    parser.add_argument("--max-saved", type=int,
                        help="Stop after this many new successful demonstrations")
    args = parser.parse_args()
    args.scene_dir = args.scene_dir.resolve()
    args.seeds_json = args.seeds_json.resolve()
    args.output = args.output.resolve()
    if args.exclude_dir:
        args.exclude_dir = args.exclude_dir.resolve()
    os.chdir(RBM_ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = json.loads(args.seeds_json.read_text())
    seeds = [int(x["episode_seed"]) for x in payload["episodes"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Official seed list contains duplicates")
    train_limit = len(seeds) - 51
    if args.first < 0 or args.count < 1 or args.first + args.count > train_limit:
        raise ValueError(f"Training selection must stay within the first {train_limit} seeds")
    saved_count = 0
    for seed in seeds[args.first : args.first + args.count]:
        if args.max_saved is not None and saved_count >= args.max_saved:
            break
        if args.exclude_dir and (args.exclude_dir / f"seed_{seed:06d}.npz").exists():
            print(json.dumps({"seed": seed, "status": "existing_other_dataset_skipped"}), flush=True)
            continue
        if (args.output / f"seed_{seed:06d}.npz").exists():
            print(json.dumps({"seed": seed, "status": "existing_demo_skipped"}), flush=True)
            continue
        try:
            record = collect_one(seed, args)
        except Exception as exc:
            record = {"seed": seed, "status": "exception", "error": repr(exc),
                      "traceback": traceback.format_exc()}
        with (args.output / "attempts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "traceback"}), flush=True)
        if record.get("status") == "saved":
            saved_count += 1


if __name__ == "__main__":
    main()
