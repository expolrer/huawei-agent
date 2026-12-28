"""Explicit, second-row-only recovery diagnostic using an archived arrival state."""
import numpy as np


def successor_home(recovery, lane):
    case = recovery.get("successor_reacquire") if recovery else None
    if case is None:
        return None
    state = np.asarray(case["state"], dtype=float)
    if (len(lane) != 3 or lane[1]["row"] != 2 or case["actor"] != lane[1]["actor"]
            or state.shape != (8,) or not np.isfinite(state).all() or not .035 <= state[-1] <= .051):
        raise ValueError("Re-observation requires the verified second-row actor and open arrival state")
    return state


def head_pixels(cap):
    # This is an expert recording check, not an input to the traditional vision route.
    return int(np.count_nonzero(cap.read(np.zeros(8, dtype=np.float32))["head_mask"]))
