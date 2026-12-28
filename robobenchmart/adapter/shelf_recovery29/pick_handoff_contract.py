"""Verified standby state and one fresh traditional-vision retry after a grasp miss."""

import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation


ARCHIVE_SHA = "5c035e43296e5cdbb7f7dc38a80006f0e438389851dbe88ac1dd68a5e76ccbff"
MISS = "closure: Closing did not produce six consecutive physical holds"


def read_standby(path, case):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA:
        raise ValueError("handoff reference archive SHA256 mismatch")
    entry = json.loads(blob)["cases"][case]
    if entry["verified_success_samples"] != len(entry["samples"]):
        raise ValueError("handoff reference sample count changed")
    return entry


def standby_delta(reference, measured):
    def diff(field, length):
        a, b = np.asarray(reference[field], dtype=float), np.asarray(measured[field], dtype=float)
        if a.shape != (length,) or b.shape != a.shape or not np.isfinite([a, b]).all():
            raise ValueError(f"missing measured standby field: {field}")
        return b - a

    def angle(field):
        diff(field, 4)
        a = Rotation.from_quat(np.roll(reference[field], -1))
        b = Rotation.from_quat(np.roll(measured[field], -1))
        return float(np.rad2deg((a.inv() * b).magnitude()))

    jaw = np.asarray(measured["finger_joint_m"], dtype=float)
    if jaw.shape != (2,) or not np.isfinite(jaw).all():
        raise ValueError("missing independent jaw readback")
    dz = abs(float(reference["lift_m"]) - float(measured["lift_m"]))
    if not np.isfinite(dz):
        raise ValueError("missing measured lift")
    errors = dict(arm_max_rad=float(np.max(abs(diff("arm_rad", 7)))),
                  jaw_max_m=float(np.max(abs(jaw - reference["finger_joint_m"]))),
                  tcp_position_m=float(np.linalg.norm(diff("tcp_world_m", 3))),
                  tcp_orientation_deg=angle("tcp_world_quat_wxyz"),
                  base_position_m=float(np.linalg.norm(diff("base_world_m", 3))),
                  base_orientation_deg=angle("base_world_quat_wxyz"), lift_m=dz,
                  target_position_m=float(np.linalg.norm(diff("target_world_m", 3))))
    limits = dict(arm_max_rad=.006, jaw_max_m=.002, tcp_position_m=.005, tcp_orientation_deg=.75,
                  base_position_m=.00025, base_orientation_deg=.03, lift_m=.00025, target_position_m=.005)
    failed = [name for name, error in errors.items() if error > limits[name]]
    return dict(status="standby_verified" if not failed else "standby_not_matched",
                failed=failed, errors=errors, acceptance_limits=limits)


def confirmed_miss(result, trace):
    if not (result.get("error") == MISS and result.get("reached_grasp") is False
            and result.get("visual", {}).get("close_issued") is True and len(trace) >= 6):
        return False
    return all(row.get("phase") == 1 and row.get("event") is not None
               and row["event"].get("held") is False
               and row["event"].get("target_neighbor_contact") is False
               and not row.get("contacts") and row.get("command_gripper", 0.) < 0. for row in trace[-6:])


def fresh_pick_attempts(sense, execute, trace):
    """No saved joint path survives a miss. Run the original localizer/planner once more."""
    attempts = []
    for generation in (1, 2):
        offset = len(trace)
        observation, measured = sense(generation)
        result = execute(observation)
        emitted = trace[offset:]
        for row in emitted:
            row["plan_generation"] = generation
        miss = confirmed_miss(result, emitted)
        attempts.append(dict(plan_generation=generation, observed_before=measured, result=result,
                             confirmed_miss=miss, cancelled_remaining_motion=miss,
                             new_plan_requested=miss and generation == 1,
                             first_executed_command=emitted[0] if emitted else None))
        if not miss:
            break
    final_generation = attempts[-1]["plan_generation"]
    return attempts[-1]["result"], [r for r in trace if r["plan_generation"] == final_generation], attempts
