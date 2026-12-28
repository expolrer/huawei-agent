"""Track the catalog surface near a calibrated support face."""

import numpy as np


def fit_support_patch(samples, pose, face_origin, face_basis, half_extent, *, band_m=.0015, edge_m=.001):
    """Freeze the relevant samples in payload coordinates for the short move."""
    points, pose, origin, basis, half = (np.asarray(a, dtype=float) for a in
                                         (samples, pose, face_origin, face_basis, half_extent))
    if (points.ndim != 2 or points.shape[1] != 3 or pose.shape != (4, 4) or origin.shape != (3,)
            or basis.shape != (3, 3) or half.shape != (2,)
            or not all(np.isfinite(a).all() for a in (points, pose, origin, basis, half))
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5) or np.linalg.det(basis) < .9999
            or np.min(half) <= 0. or not 0. < band_m <= .003 or not 0. <= edge_m <= .003):
        raise ValueError("invalid calibrated support face or payload samples")
    local = (points @ pose[:3, :3].T + pose[:3, 3] - origin) @ basis
    visible_footprint = np.all(np.abs(local[:, :2]) <= half + edge_m, axis=1)
    near = visible_footprint & (np.abs(local[:, 2]) <= band_m)
    if np.count_nonzero(near) < 3:
        raise ValueError("too few payload samples resolve the calibrated guide patch")
    return points[near].copy()


def lowest_support_level(samples, pose, direction, origin):
    """Minimum separation along a selected face normal."""
    n = np.asarray(direction, dtype=float)
    return float(np.min(samples @ (pose[:3, :3].T @ n)) + (pose[:3, 3] - origin) @ n)
