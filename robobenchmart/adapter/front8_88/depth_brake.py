"""Development only: check stopping distance before sending an approach command."""
import numpy as np


def stop_gap(fk, q, v, center):
    gap = np.inf
    for _ in range(9):
        gap = min(gap, center - fk(q)[0][0])
        if not np.any(v):
            return gap
        v = np.sign(v)*np.maximum(np.abs(v)-.125, 0.)
        q = q + v/20
    raise ValueError('unbounded approach speed')


def limit(fk, previous, velocity, candidate, center):
    if not (np.isfinite(center) and .96 < center < 1.04):
        raise ValueError('invalid RGBD depth')
    if stop_gap(fk, previous+candidate/20, candidate, center) >= .009:
        return candidate
    brake = np.sign(velocity)*np.maximum(np.abs(velocity)-.125, 0.)
    if stop_gap(fk, previous+brake/20, brake, center) < .009:
        raise ValueError('insufficient stopping distance')
    return brake
