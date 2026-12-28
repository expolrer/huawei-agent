"""Add locally observed close-view depth to an existing, qualified catalog fit."""

import numpy as np

from radial_pose import DepthView, RadialProfile, estimate
from recovery import Rejected, color_signature


def depth_points(obs, camera, slot_from_world, *, pixel_center=0.):
    depth = obs[camera + "_depth_m"]
    k = obs[camera + "_intrinsic_cv"]
    t = slot_from_world @ obs[camera + "_world_from_camera_cv"]
    y, x = np.nonzero(np.isfinite(depth) & (depth > .08) & (depth < 2.))
    p = (np.linalg.solve(k, np.stack((x + pixel_center, y + pixel_center, np.ones_like(x)))) * depth[y, x]).T
    return p @ t[:3, :3].T + t[:3, 3], obs[camera + "_rgb"][y, x], t


def rgb_bins(rgb):
    import cv2

    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, 0].astype(int)
    bins = ((hsv[:, 0] + 7) % 180) // 15
    bins[(hsv[:, 1] < 45) | (hsv[:, 2] < 35)] = 12
    return bins


def template_colors(old, points, slot_from_world, *, pixel_center=0.):
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    rgb = []
    for camera in ("head", "wrist"):
        cloud, color, _ = depth_points(old, camera, slot_from_world, pixel_center=pixel_center)
        near = tree.query(cloud)[0] < .004
        rgb.append(color[near])
    return color_signature(np.concatenate(rgb))


def refine(out, frame, fit, asset, close_name, point_file=None, *, geometry=None):
    profile = RadialProfile.from_glb(asset)
    slot_from_world = np.linalg.inv(frame)
    old_view = fit["after"]
    origin = np.asarray(old_view["origin_m"])
    axis = np.asarray(old_view["upright"])
    with np.load(out / "visual_points.npz", allow_pickle=False) as points, \
            np.load(out / "after.npz", allow_pickle=False) as old, \
            np.load(out / close_name, allow_pickle=False) as close:
        prior = points["after"]
        palette = template_colors(old, prior, slot_from_world)
        measurements = [prior]
        cameras, views, counts = [], [], {}
        for source, obs in (("original", old), ("close", close)):
            for camera in ("head", "wrist"):
                cloud, rgb, t = depth_points(obs, camera, slot_from_world)
                cameras.append(t[:3, 3])
                views.append(DepthView.measured(obs[camera + "_depth_m"], obs[camera + "_intrinsic_cv"],
                                                np.linalg.inv(t)))
                if source == "original":
                    continue
                delta = cloud - origin
                h = delta @ axis
                radius = np.linalg.norm(delta - h[:, None] * axis, axis=1)
                shell = (profile.residual(np.c_[h, radius]) < .013) & (h > -.010) & (h < profile.z[-1] + .010)
                bins = rgb_bins(rgb)
                plausible = (palette[bins] > .045) & (bins != 12)
                measurements.append(cloud[shell & plausible])
                counts[camera] = int(np.count_nonzero(shell & plausible))
    if counts["wrist"] < 35:
        raise Rejected(f"close wrist pixels do not support a catalog refinement: {counts}")
    fused = np.concatenate(measurements)
    fused = fused[np.unique(np.floor(fused / .003).astype(int), axis=0, return_index=True)[1]]
    t, up, evidence = estimate(fused, profile, cameras, views=views)
    if np.linalg.norm(t - origin) > .025 or axis @ up < .97:
        raise Rejected("close view is inconsistent with the previously identified package")
    if point_file is not None:
        np.savez_compressed(point_file, points_slot_m=fused)
    result = dict(fit, after=evidence, close_view_support=counts, fused_surface_points=len(fused))
    if geometry is not None:
        from payload_geometry import refine_pose

        try:
            result["shelf_constrained_after"] = refine_pose(geometry, evidence, profile, fused, views)
        except Rejected as error:
            result["shelf_refit_rejected"] = str(error)
    return result
