"""Shared SE(3) transforms, OpenNero mount parsing, workspace clamping, and pyAgxArm helpers."""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

DEFAULT_DUAL_NERO_URDF = (
    Path(__file__).resolve().parent.parent / "open_nero" / "open_nero_description" / "urdf" / "dual_nero.urdf"
)
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
OPEN_NERO_MJCF: dict[str, Path] = {
    "left": ASSETS_DIR / "open_nero_left.xml",
    "right": ASSETS_DIR / "open_nero_right.xml",
}

# Measured MiniArm leader J2 shoulder centers and OpenNero follower J2 shoulder centers (m)
LEADER_SHOULDER_POS: dict[str, np.ndarray] = {
    "left": np.array([-0.0209, 0.1089, 0.464], dtype=float),
    "right": np.array([-0.0209, -0.1089, 0.464], dtype=float),
}
FOLLOWER_SHOULDER_POS: dict[str, np.ndarray] = {
    "left": np.array([-0.0021, 0.2380, 0.590], dtype=float),
    "right": np.array([-0.0021, -0.2380, 0.590], dtype=float),
}

# Exact J2-to-end-effector reach ratios (OpenNero J2->gripper_flange = 0.6120m)
DEFAULT_POSITION_SCALE_FLANGE = 1.70  # MiniArm J2->hand flange (0.3595m) -> 0.6120 / 0.3595
DEFAULT_POSITION_SCALE_TCP = 1.39     # MiniArm J2->hand_tcp (0.4393m) -> 0.6120 / 0.4393
LEADER_FLANGE_TO_TCP_Z_M = 0.08       # openarm_{side}_hand -> openarm_{side}_hand_tcp in MiniArm URDF

# Exact centered gripper_flange transform from link7 (dual_nero.urdf: xyz=(0.032, 0, -0.0235), rpy=(-pi/2, 0, -pi/2))
T_LINK7_TO_GRIPPER_FLANGE = np.array(
    [
        [0.0, 0.0, 1.0, 0.032],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, -0.0235],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)
T_GRIPPER_FLANGE_TO_LINK7 = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.0235],
        [1.0, 0.0, 0.0, -0.032],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

# Fixed vertical-hang reference flange orientations (MiniArm hand flange & OpenNero gripper_flange)
LEADER_HANG_ROT = np.diag([1.0, -1.0, -1.0])
FOLLOWER_HANG_ROT = np.diag([-1.0, 1.0, -1.0])

# Fallback arm mounts matching dual_nero.urdf (left_arm_joint / right_arm_joint)
_FALLBACK_MOUNTS_XYZ_RPY: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "left": ((-0.002, 0.1, 0.59), (-1.57, -1.57, 0.0)),
    "right": ((-0.002, -0.1, 0.59), (1.57, -1.57, 0.0)),
}

# Joint limits from open_nero_description/urdf/dual_nero.urdf (rad)
URDF_JOINT_LIMITS_RAD: list[tuple[float, float]] = [
    (-2.70526, 2.70526),   # J1
    (-1.74, 1.74),         # J2 (note: manual lists -15..190 deg; check live firmware!)
    (-2.75, 2.75),         # J3
    (-1.01, 2.14),         # J4
    (-2.75, 2.75),         # J5
    (-0.73, 0.95),         # J6
    (-1.5707963, 1.5707963),  # J7
]

# Natural vertical-hang ready poses with J4=+12 deg (0.21 rad) to avoid straight-arm singularity
DEFAULT_READY_Q_RAD: dict[str, list[float]] = {
    "left": [0.0, 1.52, -1.57, 0.21, 0.0, 0.0, 0.0],
    "right": [0.0, 1.52, 1.57, 0.21, 0.0, 0.0, 0.0],
}

# World-frame workspace bounds centered on true J2 shoulders for centered gripper_flange (reach 0.6120m), with Y-axis separation.
DEFAULT_WORLD_WORKSPACE_BOUNDS: dict[str, dict[str, Any]] = {
    "left": {
        "box_min": [-0.15, 0.03, -0.04],
        "box_max": [0.68, 0.88, 0.98],
        "shoulder_pos": [-0.0021, 0.2380, 0.590],
        "r_min": 0.14,
        "r_max": 0.620,
    },
    "right": {
        "box_min": [-0.15, -0.88, -0.04],
        "box_max": [0.68, -0.03, 0.98],
        "shoulder_pos": [-0.0021, -0.2380, 0.590],
        "r_min": 0.14,
        "r_max": 0.620,
    },
}


def leader_tcp_to_flange(T_tcp: np.ndarray) -> np.ndarray:
    """Convert MiniArm hand_tcp SE(3) pose to wrist flange (openarm_<side>_hand) SE(3) pose."""
    mat = np.asarray(T_tcp, dtype=float).reshape(4, 4).copy()
    mat[:3, 3] = mat[:3, 3] - mat[:3, :3] @ np.array([0.0, 0.0, LEADER_FLANGE_TO_TCP_Z_M], dtype=float)
    return mat


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert extrinsic XYZ (intrinsic ZYX) Euler angles (rad) to a 3x3 rotation matrix."""
    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def rot_to_rpy(R: np.ndarray) -> np.ndarray:
    """Extract extrinsic XYZ (intrinsic ZYX) [roll, pitch, yaw] (rad) from a 3x3 rotation matrix."""
    mat = np.asarray(R, dtype=float).reshape(3, 3)
    s = float(np.clip(-mat[2, 0], -1.0, 1.0))
    if abs(s) < 1.0 - 1e-7:
        pitch = math.asin(s)
        roll = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    elif s >= 1.0 - 1e-7:
        pitch = 0.5 * math.pi
        roll = math.atan2(float(mat[0, 1]), float(mat[1, 1]))
        yaw = 0.0
    else:
        pitch = -0.5 * math.pi
        roll = math.atan2(-float(mat[0, 1]), float(mat[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=float)


def pose6_to_mat(pose6: Any) -> np.ndarray:
    """Convert [x, y, z, roll, pitch, yaw] (m, rad) into a 4x4 SE(3) matrix."""
    arr = np.asarray(pose6, dtype=float).reshape(6)
    T = np.eye(4, dtype=float)
    T[:3, :3] = rpy_to_rot(arr[3], arr[4], arr[5])
    T[:3, 3] = arr[:3]
    return T


def mat_to_pose6(T: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) matrix into [x, y, z, roll, pitch, yaw] (m, rad)."""
    mat = np.asarray(T, dtype=float).reshape(4, 4)
    rpy = rot_to_rpy(mat[:3, :3])
    return np.concatenate([mat[:3, 3], rpy])


def so3_log(r: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector."""
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float)
    if math.pi - theta < 1e-5:
        diag = np.maximum(0.0, 0.5 * (np.diag(r) + 1.0))
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=float)
        axis[k] = math.sqrt(float(diag[k]))
        for i in range(3):
            if i != k:
                axis[i] = 0.25 * (r[i, k] + r[k, i]) / max(float(axis[k]), 1e-12)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-12:
            axis /= norm
        skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float)
        if np.dot(axis, skew) < 0.0:
            axis = -axis
        return theta * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=float)


def so3_exp(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map R^3 rotation vector -> SO(3)."""
    vec = np.asarray(rotvec, dtype=float).reshape(3)
    theta = float(np.linalg.norm(vec))
    if theta < 1e-10:
        skew = np.array(
            [
                [0.0, -vec[2], vec[1]],
                [vec[2], 0.0, -vec[0]],
                [-vec[1], vec[0], 0.0],
            ],
            dtype=float,
        )
        return np.eye(3, dtype=float) + skew + 0.5 * (skew @ skew)
    axis = vec / theta
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3, dtype=float) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def _xyz_rpy_to_mat(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rpy_to_rot(rpy[0], rpy[1], rpy[2])
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def load_open_nero_mounts(urdf_path: str | Path = DEFAULT_DUAL_NERO_URDF) -> dict[str, np.ndarray]:
    """Load world->arm_base transforms from dual_nero.urdf (or fallback constants)."""
    path = Path(urdf_path)
    mounts: dict[str, np.ndarray] = {
        side: _xyz_rpy_to_mat(xyz, rpy) for side, (xyz, rpy) in _FALLBACK_MOUNTS_XYZ_RPY.items()
    }
    if not path.is_file():
        return mounts

    root = ET.parse(path).getroot()
    by_name = {j.get("name"): j for j in root.findall("joint")}
    for side in ("left", "right"):
        j = by_name.get(f"{side}_arm_joint")
        if j is None:
            continue
        orig = j.find("origin")
        if orig is None:
            continue
        xyz = tuple(float(x) for x in (orig.get("xyz") or "0 0 0").split())
        rpy = tuple(float(x) for x in (orig.get("rpy") or "0 0 0").split())
        mounts[side] = _xyz_rpy_to_mat(xyz, rpy)
    return mounts


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Fast exact inverse of a 4x4 SE(3) rigid transform."""
    mat = np.asarray(T, dtype=float).reshape(4, 4)
    R_t = mat[:3, :3].T
    out = np.eye(4, dtype=float)
    out[:3, :3] = R_t
    out[:3, 3] = -R_t @ mat[:3, 3]
    return out


def base_pose6_to_world_mat(side: str, pose6: Any, mounts: dict[str, np.ndarray]) -> np.ndarray:
    """Transform a follower flange pose6 in ``side`` arm-base frame into OpenNero world frame."""
    return mounts[side] @ pose6_to_mat(pose6)


def world_mat_to_base_pose6(side: str, T_world: np.ndarray, mounts: dict[str, np.ndarray]) -> np.ndarray:
    """Transform an OpenNero world-frame flange target into ``side`` arm-base pose6."""
    T_base = invert_se3(mounts[side]) @ np.asarray(T_world, dtype=float).reshape(4, 4)
    return mat_to_pose6(T_base)


def clamp_workspace(p: np.ndarray, bounds: dict[str, Any] | None) -> np.ndarray:
    """Clamp 3D target point inside axis-aligned box and spherical shell around shoulder_pos."""
    out = np.asarray(p, dtype=float).reshape(3).copy()
    if not bounds:
        return out
    has_box = "box_min" in bounds and "box_max" in bounds
    has_sphere = "shoulder_pos" in bounds and ("r_min" in bounds or "r_max" in bounds)
    if has_box:
        box_min = np.asarray(bounds["box_min"], dtype=float).reshape(3)
        box_max = np.asarray(bounds["box_max"], dtype=float).reshape(3)
    if has_sphere:
        shoulder = np.asarray(bounds["shoulder_pos"], dtype=float).reshape(3)
        r_min = float(bounds.get("r_min", 0.0))
        r_max = float(bounds.get("r_max", float("inf")))

    iters = 128 if (has_box and has_sphere) else 1
    for _ in range(iters):
        if has_box:
            out = np.clip(out, box_min, box_max)
        if has_sphere:
            diff = out - shoulder
            dist = float(np.linalg.norm(diff))
            if dist < 1e-9:
                if r_min > 0.0:
                    fallback = np.array([1.0, 0.0, 0.0], dtype=float)
                    if has_box and shoulder[0] + r_min > box_max[0]:
                        center_dir = 0.5 * (box_min + box_max) - shoulder
                        c_norm = float(np.linalg.norm(center_dir))
                        if c_norm > 1e-9:
                            fallback = center_dir / c_norm
                    out = shoulder + fallback * r_min
            elif dist < r_min:
                out = shoulder + diff * (r_min / dist)
            elif dist > r_max:
                out = shoulder + diff * (r_max / dist)
        if has_box and has_sphere:
            in_box = bool(np.all(out >= box_min - 1e-12) and np.all(out <= box_max + 1e-12))
            d = float(np.linalg.norm(out - shoulder))
            in_sphere = (r_min - 1e-12) <= d <= (r_max + 1e-12)
            if in_box and in_sphere:
                break
    if has_box:
        out = np.clip(out, box_min, box_max)
    return out


class RelativeSE3Mapper:
    """Clutch-based relative SE(3) teleoperation mapper from leader pose to follower world pose."""

    def __init__(
        self,
        position_scale: float = DEFAULT_POSITION_SCALE_FLANGE,
        leader_to_follower_rot: Any = None,
        workspace_bounds: dict[str, Any] | None = None,
        *,
        shoulder_anchor: bool = False,
        leader_shoulder: Any = None,
        follower_shoulder: Any = None,
        leader_ref_rot: Any = None,
        follower_ref_rot: Any = None,
    ) -> None:
        self.position_scale = float(position_scale)
        self.r_align = (
            np.eye(3, dtype=float)
            if leader_to_follower_rot is None
            else np.asarray(leader_to_follower_rot, dtype=float).reshape(3, 3)
        )
        self.workspace_bounds = workspace_bounds
        self.shoulder_anchor = bool(shoulder_anchor)
        self.leader_shoulder = (
            None if leader_shoulder is None else np.asarray(leader_shoulder, dtype=float).reshape(3).copy()
        )
        self.follower_shoulder = (
            None if follower_shoulder is None else np.asarray(follower_shoulder, dtype=float).reshape(3).copy()
        )
        self.leader_ref_rot = (
            LEADER_HANG_ROT.copy()
            if leader_ref_rot is None
            else np.asarray(leader_ref_rot, dtype=float).reshape(3, 3).copy()
        )
        self.follower_ref_rot = (
            FOLLOWER_HANG_ROT.copy()
            if follower_ref_rot is None
            else np.asarray(follower_ref_rot, dtype=float).reshape(3, 3).copy()
        )
        self._p_l0: np.ndarray | None = None
        self._r_l0: np.ndarray | None = None
        self._p_f0: np.ndarray | None = None
        self._r_f0: np.ndarray | None = None

    @property
    def engaged(self) -> bool:
        return self._p_l0 is not None and self._p_f0 is not None

    def reset(self) -> None:
        self._p_l0 = None
        self._r_l0 = None
        self._p_f0 = None
        self._r_f0 = None

    def engage(self, leader_pose: np.ndarray, follower_pose: np.ndarray) -> None:
        T_L0 = np.asarray(leader_pose, dtype=float).reshape(4, 4)
        T_F0 = np.asarray(follower_pose, dtype=float).reshape(4, 4)
        if self.shoulder_anchor:
            if self.leader_shoulder is None or self.follower_shoulder is None:
                raise ValueError("shoulder_anchor=True requires leader_shoulder and follower_shoulder")
            self._p_l0 = self.leader_shoulder.copy()
            self._p_f0 = self.follower_shoulder.copy()
            self._r_l0 = self.leader_ref_rot.copy()
            self._r_f0 = self.follower_ref_rot.copy()
        else:
            self._p_l0 = T_L0[:3, 3].copy()
            self._p_f0 = T_F0[:3, 3].copy()
            self._r_l0 = T_L0[:3, :3].copy()
            self._r_f0 = T_F0[:3, :3].copy()

    def map(self, leader_pose: np.ndarray) -> np.ndarray:
        if not self.engaged:
            raise RuntimeError("RelativeSE3Mapper is not engaged")
        T_L = np.asarray(leader_pose, dtype=float).reshape(4, 4)
        dp_L = T_L[:3, 3] - self._p_l0
        dR_L = T_L[:3, :3] @ self._r_l0.T
        R_delta_F = self.r_align @ dR_L @ self.r_align.T
        R_target = R_delta_F @ self._r_f0

        u, _, vt = np.linalg.svd(R_target)
        R_target = u @ vt
        if np.linalg.det(R_target) < 0:
            u[:, -1] *= -1.0
            R_target = u @ vt

        p_target = self._p_f0 + self.position_scale * (self.r_align @ dp_L)
        if self.workspace_bounds is not None:
            p_target = clamp_workspace(p_target, self.workspace_bounds)

        T_out = np.eye(4, dtype=float)
        T_out[:3, :3] = R_target
        T_out[:3, 3] = p_target
        return T_out


def _clamp_norm(vec: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > limit and limit > 0.0:
        return vec * (limit / norm)
    return vec


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / dt)


class OneEuroSE3Smoother:
    """Speed-adaptive SE(3) One-Euro filter with Cartesian velocity and angular rate clamping."""

    def __init__(
        self,
        dt: float,
        min_cutoff_pos: float = 3.5,
        beta_pos: float = 15.0,
        min_cutoff_rot: float = 3.5,
        beta_rot: float = 15.0,
        d_cutoff: float = 1.5,
        max_cutoff: float = 15.0,
        max_pos_vel: float = 0.40,
        max_omega: float = 1.5,
    ) -> None:
        self.dt = float(dt)
        self.min_cutoff_pos = float(min_cutoff_pos)
        self.beta_pos = float(beta_pos)
        self.min_cutoff_rot = float(min_cutoff_rot)
        self.beta_rot = float(beta_rot)
        self.d_cutoff = float(d_cutoff)
        self.max_cutoff = float(max_cutoff)
        self.max_pos_vel = float(max_pos_vel)
        self.max_omega = float(max_omega)

        self.p_ref = np.zeros(3, dtype=float)
        self.p_prev = np.zeros(3, dtype=float)
        self.v_hat = np.zeros(3, dtype=float)
        self.r_ref = np.eye(3, dtype=float)
        self.r_prev = np.eye(3, dtype=float)
        self.w_hat = np.zeros(3, dtype=float)

    def reset(self, p0: np.ndarray, r0: np.ndarray) -> None:
        p0_arr = np.asarray(p0, dtype=float).reshape(3)
        r0_arr = np.asarray(r0, dtype=float).reshape(3, 3)
        self.p_ref = p0_arr.copy()
        self.p_prev = p0_arr.copy()
        self.v_hat.fill(0.0)
        self.r_ref = r0_arr.copy()
        self.r_prev = r0_arr.copy()
        self.w_hat.fill(0.0)

    def step(self, p_tgt: np.ndarray, r_tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_des = np.asarray(p_tgt, dtype=float).reshape(3)
        r_des = np.asarray(r_tgt, dtype=float).reshape(3, 3)
        a_d = _one_euro_alpha(self.d_cutoff, self.dt)

        v_raw = _clamp_norm((p_des - self.p_prev) / self.dt, self.max_pos_vel)
        self.v_hat = a_d * v_raw + (1.0 - a_d) * self.v_hat
        fc_pos = min(self.max_cutoff, self.min_cutoff_pos + self.beta_pos * float(np.linalg.norm(self.v_hat)))
        a_p = _one_euro_alpha(fc_pos, self.dt)
        p_next = a_p * p_des + (1.0 - a_p) * self.p_ref
        v_ref = _clamp_norm((p_next - self.p_ref) / self.dt, self.max_pos_vel)
        p_next = self.p_ref + v_ref * self.dt

        w_raw = _clamp_norm(so3_log(r_des @ self.r_prev.T) / self.dt, self.max_omega)
        self.w_hat = a_d * w_raw + (1.0 - a_d) * self.w_hat
        fc_rot = min(self.max_cutoff, self.min_cutoff_rot + self.beta_rot * float(np.linalg.norm(self.w_hat)))
        a_r = _one_euro_alpha(fc_rot, self.dt)
        e_ori = so3_log(r_des @ self.r_ref.T)
        step_rot = _clamp_norm(a_r * e_ori, self.max_omega * self.dt)
        r_next = so3_exp(step_rot) @ self.r_ref

        self.p_prev = p_des.copy()
        self.r_prev = r_des.copy()
        self.p_ref = p_next.copy()
        self.r_ref = r_next.copy()
        return p_next, r_next


def extract_msg(item: Any) -> Any:
    """Unwrap pyAgxArm MessageAbstract(.msg) safely."""
    if item is None:
        return None
    return getattr(item, "msg", item)


def gripper_status_width_m(gs: Any) -> float | None:
    """Extract gripper width in meters from pyAgxArm ArmMsgFeedbackGripper (already in meters)."""
    if gs is None:
        return None
    val = getattr(gs, "value", None)
    if val is None:
        return None
    v = float(val)
    return v * 1e-6 if abs(v) > 1.0 else v


def resolve_nero_firmware_profile(fw_info: Any) -> str:
    """Resolve pyAgxArm NeroFW tag from get_firmware() output, defaulting to 'default'."""
    import pyAgxArm

    ver = fw_info.get("software_version") if isinstance(fw_info, dict) else fw_info
    if not isinstance(ver, str) or not ver.strip():
        return "default"
    try:
        return str(pyAgxArm.resolve_firmware_profile(pyAgxArm.ArmModel.NERO, ver.strip()))
    except (ValueError, TypeError):
        return "default"


def _create_connected_nero_arm(channel: str, firmware: str) -> Any:
    import pyAgxArm

    # Note: pyAgxArm 1.0.0 spells this keyword `firmeware_version`.
    cfg = pyAgxArm.create_agx_arm_config(
        robot="nero",
        comm="can",
        firmeware_version=firmware,
        channel=channel,
        interface="socketcan",
    )
    arm = pyAgxArm.AgxArmFactory.create_arm(cfg)
    arm.connect()
    return arm


def connect_nero_arm(
    channel: str,
    *,
    firmware: str = "auto",
    enable_gripper: bool = True,
) -> tuple[Any, Any]:
    """Create and connect a pyAgxArm Nero driver (with optional firmware='auto') and AgxGripper."""
    requested = str(firmware).strip() or "auto"
    if requested == "auto":
        arm = _create_connected_nero_arm(channel, "default")
        try:
            fw_info = extract_msg(arm.get_firmware(timeout=1.5))
            resolved = resolve_nero_firmware_profile(fw_info)
        except Exception:
            arm.disconnect()
            raise
        if resolved != "default":
            arm.disconnect()
            time.sleep(0.05)
            arm = _create_connected_nero_arm(channel, resolved)
    else:
        resolved = requested
        arm = _create_connected_nero_arm(channel, resolved)

    arm._resolved_firmware_profile = resolved
    gripper = None
    if enable_gripper and hasattr(arm, "init_effector") and hasattr(arm.OPTIONS, "EFFECTOR"):
        gripper = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
    return arm, gripper


def wait_for_feedback(arm: Any, timeout_s: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Wait until both joint angles (7) and flange pose (6) feedback are populated."""
    deadline = time.monotonic() + float(timeout_s)
    last_j = None
    last_p = None
    while time.monotonic() < deadline:
        j_raw = extract_msg(arm.get_joint_angles())
        p_raw = extract_msg(arm.get_flange_pose())
        if j_raw is not None:
            last_j = np.asarray(j_raw, dtype=float).reshape(7)
        if p_raw is not None:
            last_p = np.asarray(p_raw, dtype=float).reshape(6)
        if last_j is not None and last_p is not None:
            return last_j, last_p
        time.sleep(0.02)
    raise RuntimeError(
        f"Timed out waiting for Nero CAN feedback on {arm.get_channel() if hasattr(arm, 'get_channel') else '?'}: "
        f"joints={'ok' if last_j is not None else 'missing'}, "
        f"flange_pose={'ok' if last_p is not None else 'missing'}"
    )


def _enable_and_set_mode(arm: Any, speed_percent: int, mode: str, *, timeout_s: float = 3.0) -> None:
    if mode not in ("p", "j", "js"):
        raise ValueError(f"Unsupported Nero motion mode: {mode!r}")
    profile = getattr(arm, "_resolved_firmware_profile", "default")
    if profile in ("default", "v111"):
        arm.set_normal_mode()
        time.sleep(0.05)

    deadline = time.monotonic() + float(timeout_s)
    enabled = False
    while time.monotonic() < deadline:
        if arm.enable():
            enabled = True
            break
        time.sleep(0.05)
    if not enabled:
        ch = arm.get_channel() if hasattr(arm, "get_channel") else "?"
        raise RuntimeError(f"Failed to enable Nero arm on {ch} within {timeout_s:.1f} s")

    arm.set_speed_percent(int(speed_percent))
    arm.set_motion_mode(mode)

    can_ctrl = arm.ARM_STATUS.CtrlMode.CAN_CTRL
    mf = arm.ARM_STATUS.ModeFeedback
    if mode == "p":
        target_fbs = (mf.MOVE_P,)
    elif mode == "j":
        target_fbs = (mf.MOVE_J,)
    else:
        target_fbs = (mf.MOVE_J, mf.MOVE_MIT)

    t_start = time.monotonic()
    retried = False
    while True:
        elapsed = time.monotonic() - t_start
        st = extract_msg(arm.get_arm_status())
        ready = (
            st is not None
            and getattr(st, "ctrl_mode", None) == can_ctrl
            and getattr(st, "mode_feedback", None) in target_fbs
        )
        if ready and elapsed >= 0.10:
            break
        if not retried and elapsed >= 0.20:
            arm.set_motion_mode(mode)
            retried = True
        if elapsed >= 0.50:
            break
        time.sleep(0.02)

    if hasattr(arm, "set_auto_set_motion_mode_enabled"):
        arm.set_auto_set_motion_mode_enabled(False)


def prepare_nero_move_p(arm: Any, speed_percent: int, *, timeout_s: float = 3.0) -> None:
    """Enable arm and ensure CAN_CTRL + MOVE_P mode are settled before sending move_p()."""
    _enable_and_set_mode(arm, speed_percent, "p", timeout_s=timeout_s)


def prepare_nero_move_j(arm: Any, speed_percent: int, *, timeout_s: float = 3.0) -> None:
    """Enable arm and ensure CAN_CTRL + MOVE_J mode are settled before sending move_j()."""
    _enable_and_set_mode(arm, speed_percent, "j", timeout_s=timeout_s)


def prepare_nero_move_js(arm: Any, speed_percent: int, *, timeout_s: float = 3.0) -> None:
    """Enable arm and ensure CAN_CTRL + JS (fast joint follow) mode are settled before sending move_js()."""
    _enable_and_set_mode(arm, speed_percent, "js", timeout_s=timeout_s)


def start_nero_move_to_ready(
    arm: Any,
    side: str,
    *,
    speed_percent: int = 15,
    timeout_s: float = 3.0,
) -> np.ndarray:
    """Switch ``side`` arm to MOVE_J and command DEFAULT_READY_Q_RAD[side] without blocking."""
    if side not in DEFAULT_READY_Q_RAD:
        raise ValueError(f"Unsupported arm side: {side!r}")
    q_goal = np.asarray(DEFAULT_READY_Q_RAD[side], dtype=float).reshape(7)
    safe_speed = max(5, min(30, int(speed_percent)))
    _enable_and_set_mode(arm, safe_speed, "j", timeout_s=timeout_s)
    arm.move_j(q_goal.tolist())
    return q_goal


def move_nero_to_ready(
    arm: Any,
    side: str,
    *,
    speed_percent: int = 15,
    timeout_s: float = 6.0,
) -> np.ndarray:
    """Smoothly move ``side`` arm in joint space to DEFAULT_READY_Q_RAD[side]."""
    q_goal = start_nero_move_to_ready(arm, side, speed_percent=speed_percent, timeout_s=3.0)

    deadline = time.monotonic() + float(timeout_s)
    last_q = q_goal.copy()
    t0 = time.monotonic()
    while time.monotonic() < deadline:
        q_raw = extract_msg(arm.get_joint_angles())
        if q_raw is not None:
            last_q = np.asarray(q_raw, dtype=float).reshape(7)
            if time.monotonic() - t0 > 0.35 and float(np.max(np.abs(last_q - q_goal))) < 0.04:
                break
        time.sleep(0.05)
    return last_q
