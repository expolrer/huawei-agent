"""Retiming helpers for fixed seven-joint paths with a hard tick budget."""

from collections import deque

import numpy as np


def envelope(path, start, hz):
    speed = np.diff(np.vstack((start, path)), axis=0) * hz
    acceleration = np.diff(np.vstack((np.zeros((1, 7)), speed, np.zeros((1, 7)))), axis=0) * hz
    return float(np.abs(speed).max()), float(np.abs(acceleration).max())


def coarse_first_indices(count):
    """Bisect the index range so failed clearance checks can stop early."""
    pending = deque([(0, count)])
    while pending:
        low, high = pending.popleft()
        if low >= high:
            continue
        mid = (low + high) // 2
        yield mid
        pending.extend(((low, mid), (mid + 1, high)))


def bowed_waypoints(start, end, offset, count=9):
    """Return a smooth offset from the straight line, with fixed endpoints."""
    start, end, offset = (np.asarray(x, dtype=float) for x in (start, end, offset))
    if count < 3 or not all(x.shape == (3,) and np.isfinite(x).all() for x in (start, end, offset)):
        raise ValueError("Invalid Cartesian insertion curve")
    t = np.linspace(0., 1., count)[:, None]
    weight = 16. * t**2 * (1. - t)**2
    return start + t * (end - start) + weight * offset


def inputs(path, start, hz, velocity, acceleration, budget):
    p, q = np.asarray(path, dtype=np.float64), np.asarray(start, dtype=np.float64)
    if (p.ndim != 2 or p.shape[1] != 7 or not len(p) or q.shape != (7,) or
            not np.isfinite(p).all() or not np.isfinite(q).all() or
            not all(np.isfinite(x) and x > 0 for x in (hz, velocity, acceleration)) or budget < 1):
        raise ValueError("Invalid path, motion limits or time budget")
    return p, q


def resample_reference(path, start, hz, velocity, acceleration, budget):
    """Keep the supplied piecewise linear reference and stretch time."""
    p, q = inputs(path, start, hz, velocity, acceleration, budget)
    nodes = np.vstack((q, p))
    clock = np.arange(len(nodes), dtype=float)
    for ticks in range(len(p), budget + 1):
        t = np.linspace(0., len(p), ticks + 1)[1:]
        out = np.stack([np.interp(t, clock, nodes[:, j]) for j in range(7)], axis=1).astype(np.float32)
        vmax, amax = envelope(out, q, hz)
        if vmax <= velocity and amax <= acceleration:
            return out
    raise ValueError("Reference does not meet joint dynamics within the control-step budget")


def ease_waypoints(path, start, hz, velocity, acceleration, budget):
    """Traverse each existing segment with zero derivatives at branch knots."""
    p, q = inputs(path, start, hz, velocity, acceleration, budget)
    start_q = q.copy()
    out = []
    remaining = budget
    for goal in p:
        d = float(np.abs(goal - q).max())
        if d < 1e-10:
            continue
        # Peaks of the quintic ease's first and second derivatives.
        seconds = max(1.875 * d / velocity, np.sqrt((10 / np.sqrt(3.)) * d / acceleration))
        ticks = max(3, int(np.ceil(seconds * hz * 1.01)))
        if ticks > remaining:
            raise ValueError("Insertion does not meet joint dynamics within the control-step budget")
        u = np.arange(1, ticks + 1, dtype=float)[:, None] / ticks
        eased = u**3 * (10. - 15. * u + 6. * u**2)
        out.append(q + (goal - q) * eased)
        q = goal
        remaining -= ticks
    targets = np.concatenate(out).astype(np.float32) if out else p[-1:].astype(np.float32)
    vmax, amax = envelope(targets, start_q, hz)
    if vmax > velocity or amax > acceleration:
        raise ValueError("Discretized insertion exceeds joint dynamics")
    return targets
