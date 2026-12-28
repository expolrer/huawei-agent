"""Specify the one-variable, already-observed early-closure replay intervention."""

import math

import numpy as np


EARLY_TICKS = 7


def intervention_window(candidate, phases, actions):
    start, end = candidate["hypothetical_close_frame"], candidate["recorded_close_frame"]
    if (not candidate.get("requires_physical_replay") or end-start != EARLY_TICKS
            or not 12 <= start < end < len(actions) or phases.ndim != 1 or len(phases) != len(actions)
            or actions.shape[1:] != (8,) or not np.isfinite(actions).all()):
        raise ValueError("Invalid or unbounded early-closure replay request")
    maxima = dict(tcp_displacement_m=.0005,tcp_turn_deg=.02,target_displacement_m=.0001,max_arm_delta_rad=.003)
    for k, limit in maxima.items():
        if not math.isfinite(candidate[k]) or not 0. <= candidate[k] <= limit:
            raise ValueError("Candidate is not in the observed stationary close neighborhood")
    if (not np.all(phases[:end]==0) or phases[end]!=1
            or np.any(actions[start:end,7]<=0.)
            or np.max(np.abs(actions[start:end,:7]-actions[end,:7]))>.003):
        raise ValueError("Only the original stationary open wait may be replaced")
    close = np.flatnonzero(actions[end:min(end+21,len(actions)),7]==-1.)
    if not close.size:
        raise ValueError("Original closure has no bounded ramp to the closed position")
    full = end + int(close[0])
    curve = actions[end:full+1,7]
    if (not np.all(phases[end:full+1]==1) or np.any(np.diff(curve)>1e-7)
            or np.max(np.abs(actions[start:full+1,:7]-actions[end,:7]))>.003):
        raise ValueError("Cannot advance an opening or moving close sequence")
    # Preserve the actual gradual close, then hold the original fully closed command.
    return start, full, curve[np.minimum(np.arange(full-start),len(curve)-1)].copy()
