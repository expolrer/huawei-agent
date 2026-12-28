"""Recover dense target depth from a unique sparse RGB-D component."""

from collections import deque

import numpy as np

from radial_pose import DepthView, estimate
from recovery import Rejected, foreground


def connected_surface(points, pixels, seeds, *, max_edge_m=.014):
    """Return the foreground samples reachable without crossing a depth edge."""
    y, x = pixels
    index = {(int(row), int(col)): i for i, (row, col) in enumerate(zip(y, x))}
    matched = sorted(set(seeds).intersection(index))
    pending = deque(matched)
    visited = set(matched)
    while pending:
        row, col = pending.popleft()
        anchor = points[index[row, col]]
        for v, u in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            key = row + v, col + u
            hit = index.get(key)
            if hit is not None and key not in visited and np.linalg.norm(anchor - points[hit]) <= max_edge_m:
                visited.add(key)
                pending.append(key)
    return np.array(sorted(index[key] for key in visited), dtype=int)


def extend_lateral_bounds(box, seed_cloud, height):
    """Extend a search only where the measured unique component meets a crop edge."""
    expanded = np.asarray(box, dtype=float).copy()
    lateral = np.asarray(seed_cloud)[:, 0]
    for edge, sign in ((0, -1.), (1, 1.)):
        distances = sign * (expanded[edge, 0] - lateral)
        if np.count_nonzero((distances >= 0.) & (distances <= .010)) >= 8:
            expanded[edge, 0] += sign * min(.23, height)
    return expanded


def refit(before, after, box, deck_z, selected, model, *, include_unchanged=False):
    count = []
    points, selected_out = [], []
    origins, witnesses = [], []
    for name, (depth, _, k, transform) in after.items():
        seeds = {(y, x) for camera, y, x in selected if camera == name}
        if len(seeds) < 8:
            continue
        background = np.full_like(depth, depth.max() + .5) if include_unchanged else before[name][0]
        p, (y, x) = foreground(depth, background, k, transform, box, with_pixels=True)
        valid = p[:, 2] > deck_z + .003
        p, y, x = p[valid], y[valid], x[valid]
        take = connected_surface(p, (y, x), seeds)
        row = dict(view=name, seed_pixels=len(seeds), connected_pixels=len(take))
        count.append(row)
        if len(take) < 30:
            continue
        points.append(p[take])
        selected_out.append([(name, int(y[i]), int(x[i])) for i in take])
        origins.append(transform[:3, 3])
        witnesses.append(DepthView.measured(depth, k, np.linalg.inv(transform)))
    evidence = dict(status="connected_depth_refit_rejected", views=count, box_shelf_m=np.asarray(box).tolist())
    if include_unchanged:
        evidence["dense_current_front_lane"] = True
    if len(points) < 2:
        return dict(evidence, reason="insufficient connected surface in two seeded views"), [], None
    cloud = np.concatenate(points)
    try:
        origin, axis, fit = estimate(cloud, model, origins, views=witnesses)
    except Rejected as exc:
        return dict(evidence, reason=str(exc)), [], None
    for p, row in zip(points, (v for v in count if v["connected_pixels"] >= 30)):
        rel = p - origin
        h = rel @ axis
        r = np.linalg.norm(rel - h[:, None] * axis, axis=1)
        row["surface_inlier_fraction"] = float(np.mean(model.residual(np.column_stack((h, r))) < .005))
        if row["surface_inlier_fraction"] < .84:
            return dict(evidence, reason="surface fit not supported in each seeded view"), [], None
    return (dict(evidence, status="connected_depth_pose_confirmed", catalog_pose=fit),
            [pixel for camera in selected_out for pixel in camera], cloud)
