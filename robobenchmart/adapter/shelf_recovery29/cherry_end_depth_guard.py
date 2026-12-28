"""Shelf-conditioned metric depth evidence for a held can's end plane."""

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

from metric_depth_refit import camera_ray_lengths
from radial_pose import axes


CHERRY_ASSET_SHA = "a1b2712dd71e7b4b82539d90e560982d2de023f8ba15c95968a667592afbf689"
SHELF_ASSET_SHA = "490f8dcaf874adb26fbf55c27ec1dc28add40d1ad3ad2eca880ff2db3e90c76f"
FALLBACK_OFFSETS = (0., -.001, .001)


def optical_rays(image, slot_from_world, *, stride=1):
    depth = image["wrist_depth_m"]
    camera = slot_from_world @ image["wrist_world_from_camera_cv"]
    k = image["wrist_intrinsic_cv"]
    y, x = np.where(np.isfinite(depth) & (depth > .08) & (depth < 1.5))
    if stride > 1:
        keep = (x % stride == 0) & (y % stride == 0)
        x, y = x[keep], y[keep]
    rays = np.linalg.solve(k, np.stack((x + .5, y + .5, np.ones(len(x))))).T @ camera[:3, :3].T
    norm = np.linalg.norm(rays, axis=1)
    return camera[:3, 3], rays, norm, depth[y, x]


def inspect_shelf_depth(image, slot_from_world, shelf, deck_z, front_y):
    eye, rays, norm, measured = optical_rays(image, slot_from_world, stride=3)
    predicted = camera_ray_lengths(shelf, eye, rays / norm[:, None], np.eye(4)) / norm
    surface = eye + rays * predicted[:, None]
    errors = predicted - measured
    region = {
        "front": (surface[:, 1] < front_y + .010) & (abs(surface[:, 2] - deck_z) < .033),
        "deck": (surface[:, 1] >= front_y + .010) & (abs(surface[:, 2] - deck_z) < .005),
    }
    result = {}
    for name, mask in region.items():
        local = errors[mask & np.isfinite(errors)]
        # A wide exclusion band omits occupied rays; it is not the narrower calibration gate.
        matches = local[abs(local) <= .008]
        summary = dict(candidate_rays=len(local), matched_rays=len(matches), passed=False)
        if len(matches) >= 50 and len(matches) >= len(local) * .25:
            q05, med, q95 = np.quantile(matches, [.05, .50, .95])
            summary.update(q05_m=float(q05), median_m=float(med), q95_m=float(q95),
                           passed=bool(-.00025 <= q05 and .00020 <= med <= .00080 and q95 <= .00125))
        result[name] = summary
    return result


def metric_end_score(measured, predicted):
    valid = np.isfinite(predicted)
    if valid.sum() < 60 or valid.sum() < .90 * len(measured):
        return dict(status="insufficient_rays", matched=int(valid.sum()))
    residual = predicted[valid] - measured[valid]
    lo, med, hi = np.quantile(residual, [.10, .50, .90])
    # The comparison is against the 1 mm positive bin, not zero-mean floating point depth.
    admitted = (-.00035 <= lo and -.00015 <= med <= .00115 and hi <= .00135)
    return dict(status="bin_compatible" if admitted else "bin_incompatible", matched=int(valid.sum()),
                q10_m=float(lo), median_m=float(med), q90_m=float(hi))


def inspect_end_interval(image, slot_from_world, mesh, pose, radius, height, shelf_check):
    report = dict(status="depth_interval_unqualified", shelf=shelf_check, candidates=[])
    if not shelf_check or not all(row["passed"] for row in shelf_check.values()):
        return dict(report, reason="static shelf depth was not independently qualified")
    eye, rays, norm, measured = optical_rays(image, slot_from_world)
    axis = pose[:3, 2]
    middle = pose[:3, 3] + .5 * height * axis
    view = eye - middle
    if view @ axis <= .35 * np.linalg.norm(view):
        return dict(report, reason="camera does not face the designated can end")
    points = eye + rays * measured[:, None]
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    interior = (abs(local[:, 2] - height) < .002) & (np.linalg.norm(local[:, :2], axis=1) < .70 * radius)
    report["fixed_pixels"] = int(interior.sum())
    if interior.sum() < 60:
        return dict(report, reason="too few observed interior cap pixels")
    measured, norm = measured[interior], norm[interior]
    unit = rays[interior] / norm[:, None]
    u, v = axes(axis)
    rotvecs = np.deg2rad(.6) * np.stack((np.zeros(3), u, -u, v, -v))
    rotations = Rotation.from_rotvec(rotvecs).as_matrix()
    accepted, unresolved = [], []
    for delta in np.linspace(-.001, .001, 21):
        rows = []
        for tilt, matrix in enumerate(rotations):
            trial = pose.copy()
            trial[:3, :3] = matrix @ pose[:3, :3]
            trial[:3, 3] = middle + [delta, 0., 0.] - .5 * height * trial[:3, 2]
            pred = camera_ray_lengths(mesh, eye, unit, trial) / norm
            rows.append(dict(axis_variant=tilt, **metric_end_score(measured, pred)))
        report["candidates"].append(dict(shift_shelf_x_m=float(delta), checks=rows))
        if any(row["status"] == "bin_compatible" for row in rows):
            accepted.append(float(delta))
        elif any(row["status"] == "insufficient_rays" for row in rows):
            unresolved.append(float(delta))
    if not accepted:
        return dict(report, reason="CAD end depth contradicts every indexed pose")
    possible = accepted + unresolved
    interval = [max(-.001, min(possible) - .00005), min(.001, max(possible) + .00005)]
    return dict(report, status="archive_depth_interval", compatible_shelf_x_m=interval,
                missing_coverage_grid_m=unresolved,
                note="Archive evidence only; not a trajectory acceptance gate.")


def verified_shift_samples(before, after):
    if any(r.get("status") != "archive_depth_interval" or r.get("missing_coverage_grid_m")
           for r in (before, after)):
        return FALLBACK_OFFSETS, dict(status="fallback", reason="both close views must qualify all indexed poses")
    bounds = np.array([r["compatible_shelf_x_m"] for r in (before, after)])
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])
            or max(bounds[:, 0]) > min(bounds[:, 1])):
        return FALLBACK_OFFSETS, dict(status="fallback", reason="before and after depth intervals do not agree")
    # Keep the union with a model/calibration margin; intersecting would make the result overconfident.
    low, high = min(0., min(bounds[:, 0])) - .00015, max(0., max(bounds[:, 1])) + .00015
    if low <= -.001 or high >= .001:
        return FALLBACK_OFFSETS, dict(status="fallback", reason="depth interval does not improve on the original envelope")
    count = 1 + int(np.ceil((high - low) / .00015))
    samples = (0., *[float(x) for x in np.linspace(low, high, count) if abs(x) > 1e-10])
    return samples, dict(status="live_depth_samples", interval_m=[float(low), float(high)],
                         checked_shift_samples_m=list(samples), margin_m=.00015)


def current_can_end_shifts(out, slot_from_world, shelf_path, can_path, deck_z, front_y,
                           model, open_pose, held_pose, tracking, preclose_name):
    import trimesh

    info = dict(status="fallback")
    if (preclose_name != "recipe_after_open_center.npz" or tracking.get("status") != "pair_matched"
            or not 0. <= tracking["center_shift_m"] <= .0005 or tracking["inliers"] < 35
            or not 0. <= tracking["residual_p90_m"] <= .0015):
        return FALLBACK_OFFSETS, dict(info, reason="the measured closure did not preserve the close-view pose")
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != expected
           for path, expected in ((shelf_path, SHELF_ASSET_SHA), (can_path, CHERRY_ASSET_SHA))):
        return FALLBACK_OFFSETS, dict(info, reason="catalog or shelf is not the calibrated mesh")
    shelf = trimesh.load(shelf_path, force="scene").to_mesh()
    mesh = trimesh.load(can_path, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    shelf_rays = trimesh.ray.ray_triangle.RayMeshIntersector(shelf)
    can_rays = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    for label, pose, filename in (("open", open_pose, preclose_name), ("closed", held_pose, "recipe_after_close.npz")):
        with np.load(out / filename, allow_pickle=False) as image:
            shelf_check = inspect_shelf_depth(image, slot_from_world, shelf_rays, deck_z, front_y)
            observed = inspect_end_interval(image, slot_from_world, can_rays, pose, float(model.radius.max()),
                                            float(model.z[-1]), shelf_check)
        info[label] = observed
    samples, summary = verified_shift_samples(info["open"], info["closed"])
    return samples, dict(info, **summary)
