"""Reproduce an archived station in the simulator and export calibrated observations."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


STATION = ("root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint", "torso_lift_joint")
ARM = ("shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
       "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
FINGERS = ("l_gripper_finger_joint", "r_gripper_finger_joint")
CAMERAS = {"head": "left_base_camera_link", "wrist": "fetch_hand"}
CALIBRATION_SHA = "2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971"


def as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def archive_profile(calibration: Path, case: str):
    data = calibration.read_bytes()
    if hashlib.sha256(data).hexdigest() != CALIBRATION_SHA:
        raise ValueError("dataset station calibration SHA256 mismatch")
    return json.loads(data)["profiles"][case]


def dataset_reset(env, profile):
    import sapien

    robot = env.unwrapped.agent.robot
    joints = {joint.name: (i, joint) for i, joint in enumerate(robot.get_active_joints())}
    base = next(link for link in robot.get_links() if link.name == "base_link")
    start = np.r_[profile["dataset_station_pose_joint_targets"][:3], profile["lift_m"],
                  profile["measured_arm_rad"], [profile["measured_jaw_m"]] * 2]
    labels = STATION + ARM + FINGERS
    if start.shape != (len(labels),) or not np.isfinite(start).all():
        raise ValueError("invalid dataset joint vector")
    ids = [joints[name][0] for name in labels]
    q = as_array(robot.get_qpos()).copy()
    original_limits = np.stack([as_array(joints[name][1].get_limits())[0] for name in labels])
    if np.any(start < original_limits[:, 0] - 1e-5) or np.any(start > original_limits[:, 1] + 1e-5):
        raise ValueError("archived station is outside active URDF joint limits")
    q[0, ids] = np.clip(start, *original_limits.T)
    robot.set_qpos(q)
    robot.set_qvel(np.zeros_like(q))
    expected = sapien.Pose(profile["base_world_xyz"], profile["base_world_quaternion_wxyz"])
    robot.set_pose(expected * base.pose.sp.inv() * robot.pose.sp)
    errors = {}
    actual = as_array(robot.get_qpos())[0, ids]
    errors["joint_max_abs"] = float(np.max(np.abs(actual - start)))
    errors["base_translation_m"] = float(np.linalg.norm(base.pose.sp.p - expected.p))
    delta = expected.inv() * base.pose.sp
    errors["base_rotation_deg"] = float(np.rad2deg(Rotation.from_quat(np.roll(delta.q, -1)).magnitude()))
    if max(errors["joint_max_abs"], errors["base_translation_m"]) > 1e-5 or errors["base_rotation_deg"] > .002:
        raise ValueError(f"dataset station readback mismatch: {errors}")
    for i, name in enumerate(STATION):
        lo, hi = original_limits[i]
        interval = np.array([[max(lo, actual[i] - 1e-6), min(hi, actual[i] + 1e-6)]], np.float32)
        joints[name][1].set_limits(interval)
        if not np.array_equal(as_array(joints[name][1].get_limits()), interval):
            raise RuntimeError(f"station lock did not read back: {name}")
    return {"trace_sha256": profile["trace_sha256"], "locked_joints": list(STATION),
            "arm_joints": list(ARM), "arm_reference_rad": start[4:11].tolist(),
            "lift_reference_m": float(start[3]), "max_readback_errors": errors}


def capture(obs, out: Path, *, include_right_head=False):
    # ManiSkill supplies native millimetre depth and OpenGL camera poses.
    gl_from_cv = np.diag([1., -1., -1., 1.])
    payload = {}
    report = {}
    cameras = dict(CAMERAS, right_head="right_base_camera_link") if include_right_head else CAMERAS
    for label, camera in cameras.items():
        sensor, intrinsics = obs["sensor_data"][camera], obs["sensor_param"][camera]
        depth = as_array(sensor["depth"])[0, ..., 0]
        rgb = as_array(sensor["rgb"])[0]
        k = as_array(intrinsics["intrinsic_cv"])[0]
        t = as_array(intrinsics["cam2world_gl"])[0] @ gl_from_cv
        if (depth.ndim != 2 or depth.dtype.kind not in ("i", "u") or rgb.shape != depth.shape + (3,)
                or k.shape != (3, 3) or t.shape != (4, 4) or not np.isfinite(k).all()
                or not np.isfinite(t).all() or not np.allclose(t[3], [0., 0., 0., 1.])):
            raise ValueError(f"incompatible calibrated RGB-D sensor: {camera}")
        valid = depth > 0
        if valid.sum() < 100:
            raise ValueError(f"not enough measured depth from {camera}")
        payload.update({f"{label}_rgb": rgb, f"{label}_depth_m": depth.astype(np.float32) * .001,
                        f"{label}_intrinsic_cv": k, f"{label}_world_from_camera_cv": t})
        report[label] = {"camera": camera, "pixels_valid": int(valid.sum()), "shape": list(depth.shape)}
    np.savez_compressed(out, **payload)
    return report
