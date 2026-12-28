"""Causal joint motion features shared by recorded data and live rollouts."""

import numpy as np


JOINT_VELOCITY = "measured_arm_previous_control_step_v1"
FEATURES = 8
CONTROL_HZ = 20


def step_feature(current, previous=None):
    current = np.asarray(current, dtype=np.float32)
    if current.shape != (7,) or not np.isfinite(current).all():
        raise ValueError("Expected seven finite measured arm positions")
    result = np.zeros(FEATURES, dtype=np.float32)
    if previous is not None:
        previous = np.asarray(previous, dtype=np.float32)
        if previous.shape != current.shape or not np.isfinite(previous).all():
            raise ValueError("Expected seven previous measured arm positions")
        result[:7] = (current - previous) * CONTROL_HZ
        result[-1] = 1.
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite measured joint velocity")
    return result


def episode_features(data):
    state = np.asarray(data["state"], dtype=np.float32)
    stamps = np.asarray(data["stamp_s"], dtype=float)
    if (state.ndim != 2 or state.shape[1] != 8 or len(state) < 2
            or stamps.shape != (len(state),) or not np.isfinite(state).all()
            or not np.isfinite(stamps).all()
            or not np.allclose(np.diff(stamps), 1. / CONTROL_HZ, rtol=0, atol=1e-8)):
        raise ValueError("Joint velocity needs a contiguous measured 20 Hz episode")
    output = np.zeros((len(state), FEATURES), dtype=np.float32)
    output[1:, :7] = np.diff(state[:, :7], axis=0) * CONTROL_HZ
    output[1:, -1] = 1.
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite measured joint velocity")
    return output


def load_episode_features(root, records):
    output = {}
    for record in records:
        name = record["file"]
        if name in output:
            raise ValueError("Repeated episode file in joint velocity inputs")
        with np.load(root / name, allow_pickle=False) as data:
            output[name] = episode_features(data)
    return output


def frame_features(frame):
    values = np.asarray(frame["joint_velocity"], dtype=np.float32)
    if (values.shape != (1, FEATURES) or not np.isfinite(values).all()
            or values[0, -1] not in (0., 1.)
            or (values[0, -1] == 0. and np.any(values[0, :7]))):
        raise ValueError("Invalid live joint velocity and availability flag")
    return values[0]
