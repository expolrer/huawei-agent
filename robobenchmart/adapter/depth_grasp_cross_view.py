"""Conservative head mask recovery from measured wrist and head depths, never hole filling."""
import cv2
import numpy as np


def projection(depth_source, selected, rays, target_depth, k, source_pose, target_pose):
    if (selected.shape != depth_source.shape or rays.shape != depth_source.shape + (3,)
            or selected.ndim != 2 or target_depth.ndim != 2 or not np.isin(selected, [0, 1]).all()):
        raise ValueError("Misaligned depth inputs")
    for pose in (source_pose, target_pose):
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4)
                or np.linalg.det(pose[:3,:3]) < .999):
            raise ValueError("Invalid rigid camera calibration")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or abs(k[0,1]) + abs(k[1,0]) > 1e-6):
        raise ValueError("Expected rectified pinhole camera")
    use = selected.astype(bool) & (depth_source > 0) & (depth_source < 4000)
    xyz = rays[use] * (depth_source[use, None] * .001)
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid camera rays")
    t = np.linalg.solve(target_pose, source_pose)
    xyz = xyz @ t[:3, :3].T + t[:3, 3]
    xyz = xyz[(xyz[:, 2] < -.001) & (xyz[:, 2] > -4)]
    z = -xyz[:, 2]
    u = np.rint(k[0,0] * xyz[:,0] / z + k[0,2]).astype(int)
    v = np.rint(-k[1,1] * xyz[:,1] / z + k[1,2]).astype(int)
    h, w = target_depth.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    nearest = np.full(h*w, np.inf)
    np.minimum.at(nearest, v[inside]*w + u[inside], z[inside]*1000)
    measured = target_depth.astype(float)
    keep = ((measured > 0) & (measured < 4000)
            & (np.abs(nearest.reshape(h,w) - measured) <= 5.))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    ids = 1 + np.flatnonzero(stats[1:,cv2.CC_STAT_AREA] >= 8)
    if len(ids) != 1:
        return np.zeros((h, w), np.uint8)
    return (labels == ids[0]).astype(np.uint8)
