"""Check measured held surfaces in the preceding and synchronized depth views."""

import numpy as np


CAMERAS = ("head", "right_head", "wrist")


def projected_depths(points, sensor, camera, slot_from_world, *, pixel_center=0.):
    """Read the four depth pixels around each calibrated subpixel projection."""
    depth = sensor[camera + "_depth_m"]
    k = sensor[camera + "_intrinsic_cv"]
    slot_from_camera = slot_from_world @ sensor[camera + "_world_from_camera_cv"]
    p = (points - slot_from_camera[:3, 3]) @ slot_from_camera[:3, :3]
    in_front = p[:, 2] > .08
    uv = (p @ k.T)[:, :2] / np.where(in_front, p[:, 2], 1.)[:, None]
    x, y = np.floor(uv - pixel_center).astype(int).T
    inside = in_front & (x >= 0) & (y >= 0) & (x + 1 < depth.shape[1]) & (y + 1 < depth.shape[0])
    depth_at_pixels = np.full((len(p), 4), np.nan)
    for i, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        measured = depth[y[inside] + dy, x[inside] + dx]
        depth_at_pixels[inside, i] = np.where(measured > .08, measured, np.nan)
    return p[:, 2], depth_at_pixels


def appears_in_front(z, surrounding, clearance=.0025):
    gap = surrounding - z[:, None]
    count = np.isfinite(gap).sum(1)
    return (count >= 3) & np.all(~np.isfinite(gap) | (gap >= clearance), axis=1)


def same_measured_surface(z, surrounding, tolerance=.003):
    residual = surrounding - z[:, None]
    # Do not count a background-depth hit at a true occluding foreground edge.
    return np.any(abs(residual) <= tolerance, axis=1) & ~np.any(residual < -.006, axis=1)


def neutral_support(points, source, before, closed, slot_from_world):
    z, raw = projected_depths(points, before, source, slot_from_world)
    appeared = appears_in_front(z, raw)
    corroborated = np.zeros(len(points), dtype=bool)
    origins = {c: closed[c + "_world_from_camera_cv"][:3, 3] for c in CAMERAS}
    matches = {}
    for camera in CAMERAS:
        if np.linalg.norm(origins[source] - origins[camera]) < .04:
            continue
        z, surrounding = projected_depths(points, closed, camera, slot_from_world)
        same = same_measured_surface(z, surrounding)
        corroborated |= same
        matches[camera] = int(same.sum())
    keep = appeared & corroborated
    return keep, dict(considered=int(len(points)), new_foreground=int(appeared.sum()),
                      same_depth_across_views=int(corroborated.sum()), both=int(keep.sum()),
                      cross_view_hits=matches)
