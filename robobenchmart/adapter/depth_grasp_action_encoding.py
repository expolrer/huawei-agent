"""Keep zero arm motion representable at every observed joint posture."""

import numpy as np

from depth_grasp_contract import ACTION_HORIZON


ABSOLUTE = "absolute_joint_target_v1"
OBSERVED_RELATIVE = "joint_target_from_observed_posture_v1"


def relative_targets(actions, state):
    result = actions.copy()
    result[..., :7] -= state[..., :7]
    return result


def relative_action_scale(episodes, normalized_clip):
    """Scale every horizon by observed-to-target travel, not absolute pose spread."""
    if not np.isfinite(normalized_clip) or normalized_clip <= 0:
        raise ValueError("Expected a positive normalized action bound")
    square = np.zeros(8, dtype=np.float64)
    peak = np.zeros_like(square)
    count = 0
    for state, action in episodes:
        state, action = np.asarray(state), np.asarray(action)
        if (state.ndim != 2 or state.shape != action.shape or state.shape[1] != 8 or not len(action)
                or not np.isfinite(state).all() or not np.isfinite(action).all()):
            raise ValueError("Invalid synchronized state/action array")
        index = np.arange(len(action))[:, None] + np.arange(ACTION_HORIZON)
        valid = index < len(action)
        delta = relative_targets(action[np.minimum(index, len(action) - 1)], state[:, None])[valid]
        square += np.square(delta, dtype=np.float64).sum(axis=0)
        peak = np.maximum(peak, np.abs(delta).max(axis=0))
        count += len(delta)
    if not count:
        raise ValueError("No real action labels to normalize")
    # The gripper keeps its absolute command; both endpoints must be representable.
    peak[-1] = max(1., peak[-1])
    return np.maximum.reduce([np.sqrt(square / count), 1.01 * peak / normalized_clip,
                              np.full(8, .02)]).astype(np.float32)
