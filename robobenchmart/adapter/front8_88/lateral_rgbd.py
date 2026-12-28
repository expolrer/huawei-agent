"""Offline lateral correction for the fixed, world-X shelf. No actor pose input."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def estimate(rgb, depth, K, C, seg):
    mask = seg(rgb, depth)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return
    j, i = np.where(labels == 1 + stats[1:, 4].argmax())
    if len(i) < 32:
        return
    p = np.stack([i + 0.5, j + 0.5, np.ones(len(i))])
    xyz = np.linalg.solve(K, p) * depth[j, i] * np.array([[1], [-1], [-1]])
    w = (C[:3, :3] @ xyz).T
    xy = w[:, :2]
    a, b, c = xy[np.random.default_rng(0).integers(len(i), size=(3, 1024))]
    m = np.stack([b - a, c - a], axis=1)
    ok = np.abs(np.linalg.det(m)) > 300
    m = m[ok]
    if not len(m):
        return
    centers = a[ok] + np.linalg.solve(m, (m * m).sum(2)[:, :, None] * 0.5)[:, :, 0]
    r = np.linalg.norm(centers - a[ok], axis=1)
    good = (r >= 20) & (r <= 55)
    if not good.any():
        return
    err = abs(np.linalg.norm(xy[None] - centers[good, None], axis=-1) - r[good, None])
    k = np.minimum(err, 2).sum(1).argmin()
    best = centers[good][k]
    sel = err[k] < 2
    if sel.sum() < 20:
        return
    x = xy[sel] - best
    v = np.linalg.lstsq(np.c_[x * 2, np.ones(len(x))], (x * x).sum(1), rcond=None)[0]
    return (
        best + v[:2] + C[:2, 3].astype(float) * 1000,
        sel.mean(),
        np.sqrt(v[2] + v[:2] @ v[:2]),
    )


def center_command(fk, q, torso, center_mm, step):
    point, rot = fk(q)
    world = torso[:3, :3] @ point + torso[:3, 3]
    residual = center_mm / 1000 - world[0]
    if not np.isfinite(residual) or abs(residual) > 0.014:
        raise ValueError("lateral correction out of range")
    t = np.clip(step / 70, 0.0, 1.0)
    goal = point + torso[0, :3] * residual * t * t * (3 - 2 * t)

    def error(candidate):
        p, r = fk(candidate)
        return np.r_[
            p - goal,
            0.2 * Rotation.from_matrix(r @ rot.T).as_rotvec(),
            0.0001 * (candidate - q),
        ]

    fit = least_squares(error, q, gtol=1e-12, max_nfev=35)
    if not fit.success or abs(fit.fun[:6]).max() > 1e-6:
        raise ValueError("lateral IK residual")
    return fit.x
