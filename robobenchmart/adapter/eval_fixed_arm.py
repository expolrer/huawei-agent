#!/usr/bin/env python3
"""Closed-loop, fixed-base Fetch Fanta evaluation with oracle/automatic masks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
from evaluation_setup import load_preparation_commands, load_preparation_target_actor
from target_audit_metrics import mask_metrics, best_instance_metrics
from verified_video_metrics import mask_box, tracking_verdict, verified_success

RBM_ROOT = Path(os.environ.get("ROBOBENCHMART_ROOT", Path.home() / "robot/RoboBenchMart"))
sys.path.insert(0, str(RBM_ROOT))

import dsynth.envs  # noqa: F401
import dsynth.robots  # noqa: F401
from collect_fixed_arm import (
    ENV_ID, HEAD_CAMERA, WRIST_CAMERA, arm_joint_names, arm_state, as_numpy,
    fixed_body_state,
    choose_target, preposition, get_tcp_pose, get_actor_obb,
)
from dsynth.planning.motionplanner import FetchMotionPlanningSapienSolver

DEX_ROOT = Path(os.environ.get("DEXGRASPVLA_ROOT", Path.home() / "robot/dexgraspvla"))
sys.path.insert(0, str(DEX_ROOT / "third_party/RoboTwin/XPolicyLab"))
from client_server.tcp.model_client import ModelClient  # noqa: E402


def model_observation(obs, base, seed, mode, target_id, highres_grounding=False):
    sensor = obs["sensor_data"]
    head = as_numpy(sensor[HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
    planner_rgb = head
    if highres_grounding:
        head = cv2.resize(head,(256,256),interpolation=cv2.INTER_AREA)
    wrist = as_numpy(sensor[WRIST_CAMERA]["rgb"])[0].astype(np.uint8)
    state = arm_state(base, arm_joint_names(base))
    payload = {
        "vision": {"cam_head": {"color": head}, "cam_left_wrist": {"color": wrist}},
        "state": {"left_arm_joint_state": state[:7], "left_ee_joint_state": state[7:8]},
        "additional_info": {"episode_seed": seed},
    }
    if mode == "oracle":
        seg = as_numpy(sensor[HEAD_CAMERA]["segmentation"])[0, :, :, 0]
        payload["oracle_mask"] = (seg == target_id).astype(np.uint8)
        if highres_grounding:
            payload["oracle_mask"] = cv2.resize(payload["oracle_mask"],(256,256),interpolation=cv2.INTER_NEAREST)
    elif highres_grounding:
        parameters = obs["sensor_param"][HEAD_CAMERA]
        extrinsic = as_numpy(parameters["extrinsic_cv"])[0]
        intrinsic = as_numpy(parameters["intrinsic_cv"])[0]
        point = extrinsic[:3,:3] @ get_tcp_pose(base).p + extrinsic[:3,3]
        pixel = intrinsic @ point
        payload["planner_rgb"] = planner_rgb
        payload["additional_info"]["gripper_pixel"] = (pixel[:2]/pixel[2]).tolist()
    return payload, head, wrist


def video_frame(head, wrist):
    height, width = head.shape[:2]
    frame = np.zeros((height, width * 2, 3), dtype=np.uint8)
    frame[:, :width] = head
    frame[:, width:] = cv2.resize(wrist, (width, height))
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def evaluate_seed(seed, args, client, standoff=None, torso_extra=None, setup_episode=None):
    sensor_options = {"sensor_configs":{HEAD_CAMERA:{"width":1024,"height":1024}}} if args.highres_grounding else {}
    env = gym.make(
        args.env_id, robot_uids="ds_fetch_basket", config_dir_path=str(args.scene_dir),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu",
        render_mode="rgb_array", obs_mode="rgb+segmentation" if args.mask_mode == "oracle" or getattr(args,"audit_targets",False) else "rgb",
        parallel_in_single_scene=False, **sensor_options,
    )
    video = None
    try:
        obs, _ = env.reset(seed=seed, options={"reconfigure": True})
        base = env.unwrapped
        target_name, target = choose_target(base)
        standoff = args.standoff if standoff is None else standoff
        torso_extra = args.torso_extra if torso_extra is None else torso_extra
        setup_action_count = 0
        if setup_episode is not None:
            commands = load_preparation_commands(setup_episode, seed, args.env_id, args.scene_dir)
            recorded_target = load_preparation_target_actor(setup_episode)
            if recorded_target is not None:
                if recorded_target not in set(base.target_products_df["actor_name"]):
                    raise ValueError("Recorded preparation target is not a valid task product")
                target_name = recorded_target
                target = base.actors["products"][target_name]
            for command in commands:
                env.step(command)
            setup_action_count = len(commands)
            setup_source = "recorded_preparation_commands"
            if bool(as_numpy(base.evaluate()["success"]).reshape(-1)[0]):
                raise ValueError("Preparation completed the task before model control")
        else:
            planner = FetchMotionPlanningSapienSolver(env, debug=False, vis=False, print_env_info=False, verbose=False)
            result = preposition(base, planner, target, standoff, torso_extra)
            if result == -1:
                return {"seed": seed, "status": "preposition_failed", "success": False,
                        "mask_mode": args.mask_mode, "standoff": standoff,
                        "torso_extra": torso_extra}
            setup_source = "privileged_stand_preposition"
        obs = base.get_obs()
        body_target = as_numpy(base.agent.controller.controllers["body"].qpos)[0].copy()
        fixed_state = fixed_body_state(base).copy()
        target_id = int(as_numpy(target.per_scene_id).reshape(-1)[0]) if args.mask_mode == "oracle" else None
        audit_enabled = getattr(args,"audit_targets",False)
        audit_rows = []
        if audit_enabled:
            audit_id = int(as_numpy(target.per_scene_id).reshape(-1)[0])
            sku_ids = [int(as_numpy(base.actors["products"][name].per_scene_id).reshape(-1)[0])
                       for name in set(base.target_products_df["actor_name"])]
            recorded_actions = []
            grounded_audit_id = None
            audit_masks = []
            actors_by_id = {int(as_numpy(base.actors["products"][name].per_scene_id).reshape(-1)[0]):
                            base.actors["products"][name] for name in set(base.target_products_df["actor_name"])}
            initial_z = {identity: float(actor.pose.sp.p[2]) for identity, actor in actors_by_id.items()}
            actor_names_by_id = {int(as_numpy(base.actors["products"][name].per_scene_id).reshape(-1)[0]): name
                                 for name in set(base.target_products_df["actor_name"])}
            initial_bounds = {}
            if args.verified_video_mode:
                for identity, actor in actors_by_id.items():
                    vertices = np.asarray(get_actor_obb(actor).vertices)
                    homogeneous = np.column_stack([vertices, np.ones(len(vertices))])
                    local = homogeneous @ np.linalg.inv(actor.pose.sp.to_transformation_matrix()).T
                    initial_bounds[identity] = (local[:, :3], float(vertices[:, 2].min()))
            grasped = lifted = False
            stage_run = 0
            stage_evidence = None

        def capture_audit(observation, head_image, frame_step):
            nonlocal grounded_audit_id
            debug = client.call("get_target_debug")
            segmentation = as_numpy(observation["sensor_data"][HEAD_CAMERA]["segmentation"])[0, :, :, 0]
            if args.highres_grounding:
                segmentation = cv2.resize(segmentation.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST).astype(np.int64)
            predicted = debug["mask"]
            best_sku = best_instance_metrics(predicted, segmentation, sku_ids)
            if frame_step == 0 and (best_sku.get("iou") or 0) >= 0.5:
                grounded_audit_id = best_sku["instance_id"]
            audit_row = {"step": frame_step, "seed": seed, "bbox": debug["bbox"], "max_body_drift": max_drift,
                         "predicted_box": mask_box(predicted),
                         "initialization_failed": debug["initialization_failed"],
                         "selected": mask_metrics(predicted, segmentation == audit_id),
                         "sku_best_instance": best_sku,
                         "sku_union": mask_metrics(predicted, np.isin(segmentation, sku_ids))}
            identity = grounded_audit_id if grounded_audit_id is not None else audit_id
            truth = segmentation == identity
            if grounded_audit_id is not None:
                audit_row["grounded_instance_id"] = grounded_audit_id
                audit_row["grounded_instance"] = mask_metrics(predicted, truth)
                audit_row["grounded_target_box"] = mask_box(truth)
            audit_rows.append(audit_row)
            with (args.output / f"seed_{seed:06d}_{args.mask_mode}_target_audit.jsonl").open("a") as handle:
                handle.write(json.dumps(audit_row) + "\n")
            if getattr(args, "save_audit_masks", False):
                wrist_seg = as_numpy(observation["sensor_data"][WRIST_CAMERA]["segmentation"])[0, :, :, 0]
                wrist_truth = cv2.resize((wrist_seg == identity).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
                audit_masks.append(np.stack([np.zeros((256, 256), dtype=np.uint8) if predicted is None else predicted,
                                             truth.astype(np.uint8), wrist_truth], axis=-1))
            if frame_step == 0:
                np.savez_compressed(args.output / f"seed_{seed:06d}_{args.mask_mode}_target_initial.npz",
                                    rgb=head_image, segmentation=segmentation,
                                    mask=np.zeros(head_image.shape[:2], dtype=np.uint8) if predicted is None else predicted,
                                    selected_id=audit_id, sku_ids=sku_ids)

        def record_video(observation, head_image, wrist_image):
            if video is None:
                return
            if args.video_size != 256:
                head_image = as_numpy(observation["sensor_data"][HEAD_CAMERA]["rgb"])[0].astype(np.uint8)
                head_image = cv2.resize(head_image, (args.video_size, args.video_size), interpolation=cv2.INTER_AREA)
            video.write(video_frame(head_image, wrist_image))

        client.call("reset")
        if args.save_video:
            video_path = args.output / f"seed_{seed:06d}_{args.mask_mode}.mp4"
            video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (args.video_size * 2, args.video_size))
            if not video.isOpened():
                raise RuntimeError(f"Cannot open video writer: {video_path}")
        actions = []
        result_info = None
        max_drift = 0.0
        rejected_initial = False
        released = placed = False
        for step in range(args.horizon):
            payload, head, wrist = model_observation(obs, base, seed, args.mask_mode, target_id,args.highres_grounding)
            client.call("update_obs", payload)
            record_video(obs, head, wrist)
            if not actions:
                actions = list(client.call("get_action"))
            if not actions:
                raise RuntimeError("Controller returned no action")
            if audit_enabled and step % args.audit_stride == 0:
                capture_audit(obs, head, step)
                if args.verified_video_mode and step == 0 and not tracking_verdict(audit_rows)["passed"]:
                    rejected_initial = True
                    result_info = base.evaluate()
                    break
            row = actions.pop(0)
            arm = np.asarray(row["left_arm_joint_state"], dtype=np.float32).reshape(7)
            grip = np.asarray(row["left_ee_joint_state"], dtype=np.float32).reshape(1)
            if not np.isfinite(arm).all() or not np.isfinite(grip).all():
                raise RuntimeError("Non-finite controller action")
            full = np.concatenate([arm, np.clip(grip, -1, 1), body_target, np.zeros(2, dtype=np.float32)])
            if audit_enabled:
                recorded_actions.append(full.copy())
            obs, _, terminated, truncated, _ = env.step(full)
            current_state = fixed_body_state(base)
            max_drift = max(max_drift, float(np.max(np.abs(current_state - fixed_state))))
            result_info = base.evaluate()
            released = placed = False
            if audit_enabled and grounded_audit_id is not None:
                actor = actors_by_id[grounded_audit_id]
                held = bool(as_numpy(base.agent.is_grasping(actor)).reshape(-1)[0])
                grasped = grasped or held
                lifted = lifted or (held and float(actor.pose.sp.p[2]) - initial_z[grounded_audit_id] >= 0.02)
                if args.verified_video_mode:
                    local_vertices, bottom_z = initial_bounds[grounded_audit_id]
                    matrix = actor.pose.sp.to_transformation_matrix()
                    clearance = float((local_vertices @ matrix[:3, :3].T + matrix[:3, 3])[:, 2].min() - bottom_z)
                    lift = float(actor.pose.sp.p[2]) - initial_z[grounded_audit_id]
                    stage_run = stage_run + 1 if held and lift >= 0.02 and clearance >= 0.01 and max_drift <= args.max_body_drift else 0
                    if stage_run >= 3 and stage_evidence is None:
                        stage_evidence = {"actor": actor_names_by_id[grounded_audit_id], "instance_id": grounded_audit_id,
                                          "first_qualified_step": step - 2, "confirmed_step": step,
                                          "lift_m": lift, "bottom_clearance_m": clearance,
                                          "consecutive_held_lift_frames": 3, "body_lock_valid_at_event": True}
                released = not held
                center = as_numpy(base.calc_target_pose().p)[0]
                placed = bool(np.all(np.abs(actor.pose.sp.p - center) <= float(base.TARGET_POS_THRESH)))
            success = bool(as_numpy(result_info["success"]).reshape(-1)[0])
            if ((success and (not args.verified_video_mode or (placed and released))) or max_drift > args.max_body_drift
                    or bool(as_numpy(terminated).reshape(-1)[0])
                    or bool(as_numpy(truncated).reshape(-1)[0])):
                break
        environment_success = bool(as_numpy(result_info["success"]).reshape(-1)[0]) if result_info else False
        if args.verified_video_mode:
            payload, head, wrist = model_observation(obs, base, seed, args.mask_mode, target_id, args.highres_grounding)
            client.call("update_obs", payload)
            record_video(obs, head, wrist)
            capture_audit(obs, head, step + 1)
        body_lock_valid = max_drift <= args.max_body_drift
        diagnostic = {}
        if audit_enabled:
            np.savez_compressed(args.output/f"seed_{seed:06d}_{args.mask_mode}_actions.npz",
                                full_actions=np.asarray(recorded_actions),seed=seed,
                                env_id=args.env_id,scene_dir=str(args.scene_dir),
                                setup_source=setup_source,setup_episode=str(setup_episode or ""))
            visible = [r["selected"]["iou"] for r in audit_rows if r["selected"]["iou"] is not None]
            diagnostic = {"target_audit_samples":len(audit_rows),
                          "mean_visible_selected_mask_iou":float(np.mean(visible)) if visible else None,
                          "initial_target_audit":audit_rows[0] if audit_rows else None}
            if args.save_audit_masks:
                np.savez_compressed(args.output / f"seed_{seed:06d}_{args.mask_mode}_audit_masks.npz",
                                    masks=np.asarray(audit_masks, dtype=np.uint8),
                                    steps=np.asarray([row["step"] for row in audit_rows]),
                                    channels=np.asarray(["policy_head", "GT_head_audit_only", "GT_wrist_audit_only"]))
            if args.verified_video_mode:
                stage_rows = [row for row in audit_rows if stage_evidence is not None and row["step"] <= stage_evidence["confirmed_step"] + 1]
                stage_tracking = tracking_verdict(stage_rows)
                diagnostic.update(tracking_verdict=tracking_verdict(audit_rows),
                                  grounded_target_grasped=bool(grasped), grounded_target_lifted=bool(lifted),
                                  grounded_target_placed=bool(placed), grounded_target_released=bool(released),
                                  terminal_frame_recorded=True, source_control_hz=int(base.control_freq),
                                  stage_evidence=stage_evidence, stage_tracking_verdict=stage_tracking,
                                  verified_grasp_stage=bool(stage_evidence is not None and stage_tracking["passed"]))
        result = {
            "seed": seed, "status": "initial_target_rejected" if rejected_initial else ("completed" if body_lock_valid else "body_drift"),
            "mask_mode": args.mask_mode, "success": environment_success and body_lock_valid,
            "environment_success": environment_success, "body_lock_valid": body_lock_valid,
            "steps": step + 1, "target_actor": target_name,
            "is_obj_placed": bool(as_numpy(result_info["is_obj_placed"]).reshape(-1)[0]),
            "is_robot_static": bool(as_numpy(result_info["is_robot_static"]).reshape(-1)[0]),
            "max_body_drift": max_drift, "privileged_stand_setup": True,
            "official_score": False, "standoff": standoff,
            "torso_extra": torso_extra,
            "setup_source": setup_source, "setup_action_count": setup_action_count,
            **diagnostic,
        }
        if args.verified_video_mode:
            result["steps"] = len(recorded_actions)
            result["verified_full_success"] = verified_success(result)
        return result
    finally:
        if video is not None:
            video.release()
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--env-id", default=ENV_ID)
    parser.add_argument("--seeds-json", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-mode", choices=("oracle", "auto", "auto_prior"), required=True)
    parser.add_argument("--highres-grounding", action="store_true")
    parser.add_argument("--policy-port", type=int, default=19081)
    parser.add_argument("--first", type=int, default=-50)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--no-debug-seed", action="store_true",
                        help="Use the final 50 seeds without the Fanta-style debug seed exclusion")
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--standoff", type=float, default=1.05)
    parser.add_argument("--torso-extra", type=float, default=0.0)
    parser.add_argument("--max-body-drift", type=float, default=0.03)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-size", type=int, default=256, choices=(256, 512))
    parser.add_argument("--audit-stride", type=int, default=25)
    parser.add_argument("--save-audit-masks", action="store_true")
    parser.add_argument("--verified-video-mode", action="store_true")
    parser.add_argument("--stop-after-verified-success", action="store_true")
    parser.add_argument("--require-full-success", action="store_true",
                        help="Do not stop the seed search for a temporary grasp/lift stage")
    parser.add_argument("--audit-targets", action="store_true",
                        default=os.getenv("FETCH_EVAL_AUDIT_TARGETS","0")=="1")
    parser.add_argument("--fail-fast", action="store_true",
                        default=os.getenv("FETCH_EVAL_FAIL_FAST", "0") == "1")
    args = parser.parse_args()
    if args.audit_stride < 1:
        raise ValueError("Audit stride must be positive")
    if args.verified_video_mode and not (args.audit_targets and args.audit_stride == 1 and args.save_audit_masks and args.save_video):
        raise ValueError("Verified videos require per-frame audits, saved masks and RGB video")
    args.scene_dir = args.scene_dir.resolve()
    args.seeds_json = args.seeds_json.resolve()
    args.output = args.output.resolve()
    os.chdir(RBM_ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = [int(x["episode_seed"]) for x in json.loads(args.seeds_json.read_text())["episodes"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Official seed list contains duplicates")
    heldout = seeds[-50:] if args.no_debug_seed else seeds[-51:]
    if not args.no_debug_seed:
        if 87 not in heldout:
            raise ValueError("Debug seed 87 is absent from the held-out block")
        heldout.remove(87)
    start = args.first if args.first >= 0 else len(heldout) + args.first
    if start < 0 or args.count < 1 or start + args.count > len(heldout):
        raise ValueError("Evaluation selection must stay within the 50 fixed held-out seeds")
    if args.validation_manifest is not None:
        manifest = json.loads(args.validation_manifest.resolve().read_text())
        episodes = manifest["validation"]["episodes"]
        validation_seeds = [int(entry["seed"]) for entry in episodes]
        training_seeds = {int(entry["seed"]) for entry in manifest["train"]["episodes"]}
        if len(validation_seeds) != 50 or len(set(validation_seeds)) != 50:
            raise ValueError("Validation manifest must contain 50 distinct seeds")
        if training_seeds.intersection(validation_seeds) or set(seeds).intersection(validation_seeds):
            raise ValueError("Validation seeds overlap training or official test seeds")
        validation_setups = {
            int(entry["seed"]): (float(entry["attempt"]["standoff"]),
                                 float(entry["attempt"].get("torso_extra", 0.0)))
            for entry in episodes
        }
        validation_setup_files = {int(entry["seed"]): entry["npz"] for entry in episodes}
        start = args.first if args.first >= 0 else len(validation_seeds) + args.first
        if start < 0 or args.count < 1 or start + args.count > len(validation_seeds):
            raise ValueError("Evaluation selection exceeds the 50 validation seeds")
        selection = validation_seeds[start : start + args.count]
    else:
        selection = heldout[start : start + args.count]
        validation_setups = {}
        validation_setup_files = {}
    training_summary = Path(__file__).resolve().parent / "data/fanta_fixed_arm_verified.summary.json"
    if training_summary.exists():
        training_seeds = set(json.loads(training_summary.read_text())["seeds"])
        if training_seeds.intersection(selection):
            raise ValueError("Evaluation seed overlaps replay-verified training data")
    results_path = args.output / f"results_{args.mask_mode}.jsonl"
    done = set()
    if results_path.exists():
        done = {json.loads(line)["seed"] for line in results_path.read_text().splitlines() if line.strip()}
    with ModelClient(host="127.0.0.1", port=args.policy_port, timeout=120) as client:
        for seed in selection:
            if seed in done:
                print(json.dumps({"seed": seed, "status": "existing_result_skipped"}), flush=True)
                continue
            try:
                setup = validation_setups.get(seed, (args.standoff, args.torso_extra))
                result = evaluate_seed(seed, args, client, *setup,
                                       setup_episode=validation_setup_files.get(seed))
            except Exception as exc:
                result = {"seed": seed, "status": "exception", "success": False,
                          "mask_mode": args.mask_mode, "error": repr(exc),
                          "traceback": traceback.format_exc()}
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps({k: v for k, v in result.items() if k != "traceback"}), flush=True)
            try:
                from success_video_archive import archive_experiment
                archive_experiment(args.output.parent)
            except Exception as exc:
                print(json.dumps({"success_video_archive_error": repr(exc), "seed": seed}), flush=True)
            if args.fail_fast and result["status"] == "exception":
                raise RuntimeError(f"Infrastructure exception at seed {seed}; evaluation stopped")
            if args.stop_after_verified_success and (result.get("verified_full_success") is True or
                    (not args.require_full_success and result.get("verified_grasp_stage") is True)):
                break


if __name__ == "__main__":
    main()
