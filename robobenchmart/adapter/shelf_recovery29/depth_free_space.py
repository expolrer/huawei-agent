"""Reject held-pose cells whose guaranteed occupied volume contradicts depth."""

from itertools import product

import numpy as np
from scipy.ndimage import minimum_filter


def cad_inner_spine(asset, center_z):
    import trimesh

    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if not mesh.is_volume:
        raise ValueError("a closed, oriented CAD mesh is required for free-space rejection")
    lo, hi = mesh.bounds[:, 2]
    z = np.linspace(lo + .10 * (hi - lo), hi - .10 * (hi - lo), 9)
    centers = np.c_[np.zeros((len(z), 2)), z]
    if not mesh.contains(centers).all():
        raise ValueError("CAD axis contains points outside the closed shell")
    _, radii, _ = trimesh.proximity.closest_point(mesh, centers)
    # Insetting the sphere avoids relying on a tangency to a mesh triangle.
    return np.c_[z - center_z, np.maximum(radii - .0005, 0.)]


def buried_surface_samples(points, centers, axes, spatial_halfwidth, angular_halfwidth, calibration_m, spine):
    """A measured target surface cannot be strictly inside a guaranteed solid."""
    buried = np.zeros((len(centers), len(points)), dtype=bool)
    uncertainty = np.linalg.norm(spatial_halfwidth) + calibration_m
    chord = 2. * np.sin(angular_halfwidth / 2.)
    for axial, size in spine:
        radius = size - uncertainty - abs(axial) * chord
        if radius > 0.:
            sphere = centers + axial * axes
            delta = points[None, :, :] - sphere[:, None, :]
            buried |= np.einsum("mni,mni->mn", delta, delta) < radius**2
    return buried


def free_space_rejector(depth, k, camera_from_slot, spine, *, pixel_center=.5, depth_margin_m=.003):
    depth = np.asarray(depth, float)
    k, camera_from_slot, spine = map(lambda a: np.asarray(a, float), (k, camera_from_slot, spine))
    if (depth.ndim != 2 or k.shape != (3, 3) or camera_from_slot.shape != (4, 4)
            or spine.ndim != 2 or spine.shape[1] != 2 or not np.isfinite(spine).all()):
        raise ValueError("invalid calibrated free-space inputs")
    # An invalid or nearer neighbor removes free-space evidence at that sample.
    verified = minimum_filter(np.where(np.isfinite(depth) & (depth > .08), depth, -np.inf),
                              size=3, mode="constant", cval=-np.inf)
    inverse_k = np.linalg.inv(k)
    sample_offsets = np.array(list(product((-2, 0, 2), repeat=2)))
    h, w = depth.shape

    def reject(centers, axes, spatial_halfwidth, angular_halfwidth, calibration_m):
        blocked = np.zeros(len(centers), dtype=bool)
        half_rotation_chord = 2. * np.sin(angular_halfwidth / 2.)
        center_uncertainty = np.linalg.norm(spatial_halfwidth) + calibration_m
        for axial, size in spine:
            # The eroded sphere is occupied under every center/axis/roll in the cell.
            radius = size - center_uncertainty - abs(axial) * half_rotation_chord
            if radius <= 0.:
                continue
            idx = np.flatnonzero(~blocked)
            loc = centers[idx] + axial * axes[idx]
            c = loc @ camera_from_slot[:3, :3].T + camera_from_slot[:3, 3]
            if not len(c):
                break
            valid_z = c[:, 2] > .08
            uv = (c @ k.T)[:, :2] / np.where(valid_z, c[:, 2], 1.)[:, None]
            xy = np.rint(uv - pixel_center).astype(int)[:, None, :] + sample_offsets
            x, y = xy[:, :, 0], xy[:, :, 1]
            inside = valid_z[:, None] & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            observed = verified[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
            rays = np.dstack((x + pixel_center, y + pixel_center, np.ones_like(x))) @ inverse_k.T
            a = np.sum(rays * rays, axis=-1)
            b = np.einsum("mni,mi->mn", rays, c)
            d = b * b - a * (np.sum(c * c, axis=1)[:, None] - radius**2)
            enter = (b - np.sqrt(np.maximum(d, 0.))) / a
            occupied_in_free_space = inside & (d > 0.) & (enter > .08) & (enter + depth_margin_m < observed)
            # Require multiple distinct pixels rather than a single rasterization hit.
            blocked[idx] = np.count_nonzero(occupied_in_free_space, axis=1) >= 3
        return blocked

    return reject


def multiview_free_space_rejector(obs, slot_from_world, spine, *, cameras=("head", "right_head", "wrist")):
    nonempty = []
    for camera in cameras:
        slot_from_camera = slot_from_world @ obs[camera + "_world_from_camera_cv"]
        nonempty.append(free_space_rejector(obs[camera + "_depth_m"], obs[camera + "_intrinsic_cv"],
                                           np.linalg.inv(slot_from_camera), spine))

    def reject(centers, axes, widths, angle, calibration):
        ruled_out = np.zeros(len(centers), dtype=bool)
        for camera in nonempty:
            keep = ~ruled_out
            ruled_out[keep] = camera(centers[keep], axes[keep], widths, angle, calibration)
        return ruled_out

    return reject
