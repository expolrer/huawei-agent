"""OpenNero policy ↔ Isaac asset contract. No Isaac, hardware or dataset I/O.

J1..J7 are absolute radians, gain +1 and zero offset on BOTH arms. Mirroring
is in the URDF mounts, not the policy vector. Finger travel is in meters.
This is the software convention, not an encoder-zero, jaw-gap, firmware-limit
or hand-eye calibration. In particular see the J2 note in teleop/nero_common.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from teleop.nero_common import DEFAULT_READY_Q_RAD, URDF_JOINT_LIMITS_RAD, rpy_to_rot

ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "open_nero/open_nero_description/urdf/dual_nero_isaac.urdf"
USD_PATH = URDF_PATH.with_suffix(".usd")
BRACKET_PATH = ROOT / "cad/nero_d405_mount_isaac.usda"
D405_STL_PATH = ROOT / "open_nero/agx_arm_sim/realsense2_description/meshes/d405.stl"
WORKCELL_ASSETS_DIR = ROOT / "sim/assets/assets_v2"
SHELF_ROOM_USD = WORKCELL_ASSETS_DIR / "white_shelf_room_v2.usd"
TRAY_USD = ROOT / "sim/assets/brown_cardboard_tray.usda"


@dataclass(frozen=True)
class BottleSpec:
    name: str
    usd_path: Path
    empty_mass_kg: float
    full_mass_kg: float
    height_m: float
    friction_range: tuple[float, float]


_BOTTLE_DIR = ROOT / "sim/assets/bottles"
BOTTLE_SPECS = {
    "ganten": BottleSpec("Ganten 570 mL", _BOTTLE_DIR / "ganten_570ml.usd", .025, .595, .232, (.35, .65)),
    "mizone": BottleSpec("Mizone 600 mL", _BOTTLE_DIR / "mizone_600ml.usd", .030, .630, .215, (.40, .60)),
    "nongfu": BottleSpec("Nongfu Spring 550 mL", _BOTTLE_DIR / "nongfu_550ml.usd", .018, .568, .230, (.40, .60)),
}
DEFAULT_BOTTLE_VARIANT = "ganten"
BOTTLE_USD = BOTTLE_SPECS[DEFAULT_BOTTLE_VARIANT].usd_path


def sample_bottle_mass_and_com(
    variant: str, rng: np.random.Generator,
) -> tuple[float, tuple[float, float, float]]:
    """Sample coupled mass/CoM using the shell and an approximate water column."""
    spec = BOTTLE_SPECS[variant]
    empty, full, height = spec.empty_mass_kg, spec.full_mass_kg, spec.height_m
    mass = float(rng.uniform(empty, full))
    water = mass - empty
    fill = water / (full - empty)
    z = (empty * .45 * height + water * .5 * fill * .82 * height) / mass
    z = float(np.clip(z + rng.uniform(-.005, .005), .025, .55 * height))
    return mass, (0., 0., z)


# Scene tuning on top of the unchanged AgileX model topology and inertias.
GRIPPER_STIFFNESS = 2500.0
GRIPPER_DAMPING = 80.0
GRIPPER_MAX_FORCE_N = 45.0  # per prismatic drive, not a measured grasp force
GRIPPER_STATIC_FRICTION = 1.2
GRIPPER_DYNAMIC_FRICTION = 1.0
GRIPPER_RESTITUTION = 0.0
GRIPPER_CONTACT_OFFSET_M = 0.001
GRIPPER_REST_OFFSET_M = 0.0
GRIPPER_COMPLIANT_STIFFNESS = 25000.0
GRIPPER_COMPLIANT_DAMPING = 250.0
TORSIONAL_PATCH_RADIUS_M = 0.015
MIN_TORSIONAL_PATCH_RADIUS_M = 0.008

DATASET = ROOT / "data/datasets/pi0.5_baseline/baseline_20261212_193159_ep000"
SIDES = ("left", "right")
TOP_JOINT_NAME = "top_camera_stand_joint"
ARM_INDICES = np.r_[0:7, 8:15]
GRIP_INDICES = np.array([7, 15])
ARM_NAMES = tuple(f"{side}_joint{i}" for side in SIDES for i in range(1, 8))
FINGER_NAMES = tuple(f"{side}_gripper_joint{i}" for side in SIDES for i in (1, 2))
STATE_NAMES = tuple(
    name for side in SIDES
    for name in (*(f"{side}.joint{i}.rad" for i in range(1, 8)), f"{side}.gripper.m")
)
# Frame-zero median widths (81 episodes); not offsets applied to later commands.
READY_Q16 = np.array([*DEFAULT_READY_Q_RAD["left"], 0.000820, *DEFAULT_READY_Q_RAD["right"], 0.0])
LIMITS_16D = np.array([*URDF_JOINT_LIMITS_RAD, (0.0, 0.10)] * 2)
for _array in (ARM_INDICES, GRIP_INDICES, READY_Q16, LIMITS_16D):
    _array.setflags(write=False)

_JOINTS = {j.get("name"): j for j in ET.parse(URDF_PATH).findall("joint")}
_DOF_LIMITS = {
    name: tuple(float(j.find("limit").attrib[k]) for k in ("lower", "upper"))
    for name, j in _JOINTS.items() if j.get("type") != "fixed"
}
DOF_NAMES = tuple(_DOF_LIMITS)  # URDF traversal order only, never assumed at runtime


def _xyz(element: ET.Element, key: str = "xyz") -> np.ndarray:
    return np.array(element.attrib[key].split(), dtype=float)


def _validate_urdf() -> None:
    expected = set(ARM_NAMES + FINGER_NAMES + (TOP_JOINT_NAME,))
    if set(DOF_NAMES) != expected:
        raise ValueError(f"URDF DOF mismatch: {set(DOF_NAMES) ^ expected}")
    for i, name in enumerate(ARM_NAMES):
        j = _JOINTS[name]
        if (j.get("type") != "revolute" or not np.array_equal(_xyz(j.find("axis")), (0, 0, 1))
                or not np.array_equal(_DOF_LIMITS[name], LIMITS_16D[ARM_INDICES[i]])):
            raise ValueError(f"{name}: unexpected axis, type or teleop limits")
    for i, name in enumerate(FINGER_NAMES):
        j = _JOINTS[name]
        # Finger 2's local -Z and different origin rotation cancel. Both
        # positive joint coordinates translate along +Y of gripper_base.
        axis = rpy_to_rot(*_xyz(j.find("origin"), "rpy")) @ _xyz(j.find("axis"))
        limits = (0.0, 0.05) if i % 2 == 0 else (-0.05, 0.0)
        if (j.get("type") != "prismatic" or _DOF_LIMITS[name] != limits
                or j.find("parent").get("link") != f"{SIDES[i // 2]}_gripper_base"
                or not np.allclose(axis, (0, 1, 0), atol=1e-7, rtol=0)):
            raise ValueError(f"{name}: unexpected finger geometry or travel")


_validate_urdf()


def _vector(values: Sequence[float], size: int) -> np.ndarray:
    q = np.asarray(values, dtype=np.float64)
    if q.shape != (size,) or not np.isfinite(q).all():
        raise ValueError(f"expected a finite ({size},) joint vector, got {q.shape}")
    return q


def clamp_q16(q16: Sequence[float]) -> np.ndarray:
    """Absolute position limits only; no implicit rate limiter or smoothing."""
    return np.clip(_vector(q16, 16), *LIMITS_16D.T)


class DofMap:
    """Bind an articulation once by name, rejecting partial or ambiguous assets."""

    def __init__(self, dof_names: Sequence[str]):
        self.names = tuple(dof_names)
        index = {name: i for i, name in enumerate(self.names)}
        if len(index) != len(self.names) or index.keys() != _DOF_LIMITS.keys():
            raise ValueError(f"duplicate or mismatched DOFs: {self.names}; expected {DOF_NAMES}")
        self.arm = np.array([index[n] for n in ARM_NAMES])
        self.fingers = np.array([index[n] for n in FINGER_NAMES]).reshape(2, 2)
        self.top = index[TOP_JOINT_NAME]
        self.limits = np.array([_DOF_LIMITS[n] for n in self.names])

    def to_dofs(self, q16: Sequence[float]) -> np.ndarray:
        q = clamp_q16(q16)
        out = np.empty(len(self.names))
        out[self.arm] = q[ARM_INDICES]
        out[self.fingers] = q[GRIP_INDICES, None] * (0.5, -0.5)
        out[self.top] = TOP_JOINT_RAD
        return out

    def from_dofs(self, q: Sequence[float]) -> np.ndarray:
        """Read actual separation, including asymmetric contact; never clip measurements."""
        q = _vector(q, len(self.names))
        out = np.empty(16)
        out[ARM_INDICES] = q[self.arm]
        out[GRIP_INDICES] = q[self.fingers[:, 0]] - q[self.fingers[:, 1]]
        return out


@dataclass(frozen=True)
class CameraSpec:
    """Parent-from-USD-camera pose (-Z view, +Y up), native RGB pixels.

    Coefficients describe the recorded *inverse* Brown-Conrady lens, not
    forward OpenCV distortion. Pinhole rendering alone does not apply them.
    """
    parent_link: str
    xyz_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]
    serial: str
    resolution: tuple[int, int]  # width, height
    fx: float
    fy: float
    cx: float
    cy: float
    coeffs: tuple[float, float, float, float, float]
    provenance: str
    fps: int = 30
    distortion_model: str = "distortion.inverse_brown_conrady"


# Mechanically-constrained ep081 preview_only trial (not a full calibration):
# level-board pitch 38.90896126476573° with zero camera yaw and ~0.47° roll,
# keeping the D435 origin on the URDF stand hinge chain.
# Stand rotates about -Y: pitch = -0.5445 - q + 1.57, NOT -0.5445 alone.
TOP_PITCH_RAD = math.radians(38.90896126476573)
_TOP_PREVIEW_USD_QUAT_WXYZ = (
    0.6367383638136175,
    0.30751301768861317,
    -0.3023133456572818,
    -0.6392234672143231,
)
_stand = _JOINTS[TOP_JOINT_NAME]
_hinge = _stand.find("origin")
_mount = _JOINTS["top_camera_joint"].find("origin")
if not np.array_equal(_xyz(_stand.find("axis")), (0, -1, 0)):
    raise ValueError("unexpected top camera hinge axis")
TOP_JOINT_RAD = float(_xyz(_hinge, "rpy")[1] + _xyz(_mount, "rpy")[1] - TOP_PITCH_RAD)
if not _DOF_LIMITS[TOP_JOINT_NAME][0] <= TOP_JOINT_RAD <= _DOF_LIMITS[TOP_JOINT_NAME][1]:
    raise ValueError("nominal top camera tilt outside stand travel")


def _top_pose():
    # base→hinge (.067,0,.642), stand→screw (-.0124,0,-.04), screw→depth
    # (.0106,.0175,.0125), depth→RGB (0,.015,0) per bundled RealSense
    # _d435.urdf.xacro nominal color_joint at the ep081 preview_only hinge angle.
    stand_rot = rpy_to_rot(*_xyz(_hinge, "rpy")) @ rpy_to_rot(0, -TOP_JOINT_RAD, 0)
    rgb_offset = (_xyz(_JOINTS["camera_joint"].find("origin"))
                  + _xyz(_JOINTS["camera_link_joint"].find("origin")) + (0, .015, 0))
    xyz = (_xyz(_hinge) + stand_rot @ _xyz(_mount)
           + rpy_to_rot(0, TOP_PITCH_RAD, 0) @ rgb_offset)
    return tuple(map(float, xyz)), _TOP_PREVIEW_USD_QUAT_WXYZ


def _physical_wrist_mount(xyz, quat):
    """Rotate a CAD pose by +π around gripper_base Z (left composition)."""
    x, y, z = xyz
    qw, qx, qy, qz = quat
    return (-x, -y, z), (-qz, -qy, qx, qw)


_cad = json.loads((ROOT / "cad/extrinsics.json").read_text())["open_nero_gripper_base_relative_m"]
_bracket = _cad["bracket_origin_in_gripper_base"]
_wrist = _cad["d405_optical_center_in_gripper_base"]
# The mount photo and recorded f0/f390 views show the brackets on -X of
# both gripper bases. CAD's +X placement puts the right camera underneath
# the gripper at f390. Correct the assembly in sim without changing CAD.
BRACKET_XYZ_M, BRACKET_QUAT_WXYZ = _physical_wrist_mount(_bracket["xyz"], _bracket["quat_wxyz"])
# The CAD optical center already includes the bracket transform. Rotate it once
# in gripper space for the centered housing; shift only the RGB optical eye by
# +9 mm in gripper Y per the ep081 preview_only mechanically-constrained trial.
WRIST_RGB_EYE_Y_OFFSET_M = 0.009
_wrist_center_xyz, _wrist_quat = _physical_wrist_mount(_wrist["xyz"], _wrist["usd_cam_quat_wxyz"])
_wrist_pose = (
    (_wrist_center_xyz[0], _wrist_center_xyz[1] + WRIST_RGB_EYE_Y_OFFSET_M, _wrist_center_xyz[2]),
    _wrist_quat,
)

# Freeze the measured SDK profiles so deploying the simulator does not require
# mounting the training dataset. test_asset_spec checks the original sidecars.
_rgb = f"{DATASET.name}/provenance/rgbd/episode_000000/*.pairs.jsonl profile.native_rgb; "
_top_source = (
    _rgb
    + "ep081 preview_only mechanically-constrained trial (38.909 deg pitch, ~0.47 deg roll, URDF hinge chain); "
    "not a full hand-eye calibration"
)
_wrist_source = (
    _rgb
    + "nominal D405 CAD + photo/f0/f390 -X mount + ep081 preview_only +9 mm gripper-Y RGB eye trial; "
    "not a full hand-eye calibration"
)
CAMERAS = {
    "top": CameraSpec(
        "base_link", *_top_pose(), "238122071904", (848, 480),
        604.8414306640625, 604.208984375, 436.59747314453125, 247.4154815673828,
        (0., 0., 0., 0., 0.), _top_source,
    ),
    "left_wrist": CameraSpec(
        "left_gripper_base", *_wrist_pose, "260322275414", (640, 480),
        394.4026794433594, 393.97296142578125, 318.364501953125, 246.14190673828125,
        (-0.05498209968209267, 0.05955148860812187, 0.00039214317803271115,
         0.0005414170445874333, -0.01991060934960842), _wrist_source,
    ),
    "right_wrist": CameraSpec(
        "right_gripper_base", *_wrist_pose, "427622273766", (640, 480),
        393.6304931640625, 393.2008361816406, 316.3027648925781, 245.76937866210938,
        (-0.052501846104860306, 0.05500287190079689, 0.00046291807666420937,
         0.0001760251761879772, -0.017613835632801056), _wrist_source,
    ),
}


def _d405_housing_pose(center_xyz_m: Sequence[float], quat_wxyz: Sequence[float]):
    # USD looks along -Z. The vendor STL has +Z forward, +Y up and its
    # front plane at z=0. Compose a proper half-turn about local +Y from the
    # centered CAD optical proxy so the housing stays seated on the bracket.
    q = np.asarray(quat_wxyz, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    forward = -np.array([2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)])
    front = np.asarray(center_xyz_m) + .0038 * forward
    return tuple(front), (-y, -z, w, x)  # q_camera * (0, 0, 1, 0)


D405_BODY_XYZ_M, D405_BODY_QUAT_WXYZ = _d405_housing_pose(_wrist_center_xyz, _wrist_quat)

WORKCELL_CALIBRATION_PATH = ROOT / "sim/workcell_calibration.json"


def _finite_floats(values: Any, length: int) -> tuple[float, ...] | None:
    if not isinstance(values, (list, tuple)) or len(values) != length:
        return None
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (length,) or not np.isfinite(arr).all():
        return None
    return tuple(float(x) for x in arr)


def load_workcell_calibration(path: Path | None = None) -> dict[str, Any] | None:
    """Load an optional calibrated workcell JSON; return None if the file does not exist."""
    target = WORKCELL_CALIBRATION_PATH if path is None else Path(path)
    if not target.is_file():
        return None
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in workcell calibration: {target}")
    if "schema_version" in data and data["schema_version"] != 1:
        raise ValueError(f"Unsupported workcell calibration schema_version: {data['schema_version']!r}")
    return data


def calibrated_cameras(calibration: dict[str, Any] | None = None) -> dict[str, CameraSpec]:
    """Return CameraSpecs, applying overrides only where apply_recommended is True and fields are valid."""
    out = dict(CAMERAS)
    if not isinstance(calibration, dict):
        return out
    entries = calibration.get("cameras")
    if not isinstance(entries, dict):
        return out
    for name, base in CAMERAS.items():
        entry = entries.get(name)
        if not isinstance(entry, dict) or entry.get("apply_recommended") is not True:
            continue
        xyz = _finite_floats(entry.get("xyz_m"), 3)
        quat = _finite_floats(entry.get("quat_wxyz"), 4)
        if xyz is None or quat is None:
            continue
        norm = math.sqrt(sum(q * q for q in quat))
        if not math.isfinite(norm) or norm <= 1e-8:
            continue
        quat = tuple(q / norm for q in quat)
        updates: dict[str, Any] = {
            "xyz_m": xyz,
            "quat_wxyz": quat,
            "provenance": f"{base.provenance}; workcell_calibration override",
        }
        for key in ("fx", "fy", "cx", "cy"):
            val = entry.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0:
                updates[key] = float(val)
        out[name] = replace(base, **updates)
    return out


def _distort_normalized(xy: np.ndarray, coeffs: Sequence[float], model: str) -> np.ndarray:
    k1, k2, p1, p2, k3 = coeffs
    x = xy[..., 0]
    y = xy[..., 1]
    r2 = x * x + y * y
    s = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xf = x * s
    yf = y * s
    if "inverse_brown_conrady" in model or "modified_brown_conrady" in model:
        x_t, y_t = xf, yf
    else:
        x_t, y_t = x, y
    return np.stack(
        (
            xf + 2.0 * p1 * x_t * y_t + p2 * (r2 + 2.0 * x_t * x_t),
            yf + 2.0 * p2 * x_t * y_t + p1 * (r2 + 2.0 * y_t * y_t),
        ),
        axis=-1,
    )


def build_lens_distortion_lut(spec: CameraSpec) -> tuple[np.ndarray, np.ndarray] | None:
    """Build (map_x, map_y) float32 cv2.remap LUT mapping pinhole render -> real camera pixels."""
    if not any(abs(float(c)) > 0.0 for c in spec.coeffs):
        return None
    w, h = spec.resolution
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    focal = np.array([spec.fx, spec.fy], dtype=np.float64)
    principal = np.array([spec.cx, spec.cy], dtype=np.float64)
    u = (np.stack((xs, ys), axis=-1) - principal) / focal
    x = u.copy()
    for _ in range(10):
        x += u - _distort_normalized(x, spec.coeffs, spec.distortion_model)
    pinhole_uv = x * focal + principal
    return pinhole_uv[..., 0].astype(np.float32), pinhole_uv[..., 1].astype(np.float32)


def apply_camera_distortion(image: np.ndarray, lut: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Apply cached lens distortion LUT to an HxWx3 RGB uint8 image."""
    if lut is None:
        return image
    import cv2

    map_x, map_y = lut
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
