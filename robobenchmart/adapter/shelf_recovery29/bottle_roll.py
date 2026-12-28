"""Estimate axial roll from RGB, with calibrated depth as a visibility guard."""

import numpy as np
from scipy.spatial.transform import Rotation

from close_refit import depth_points
from radial_pose import RadialProfile
from recovery import Rejected


def red_opponent(rgb):
    rgb = np.asarray(rgb, dtype=float)
    return (rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])) / np.maximum(rgb.sum(-1), 1.)


def surface_texture(mesh, texture, raytracer, pose, eye, rays, lengths):
    import trimesh

    rot = pose[:3, :3]
    origin = (eye - pose[:3, 3]) @ rot
    local = rays @ rot
    hits, indices, tri = raytracer.intersects_location(
        np.broadcast_to(origin, local.shape).copy(), local, multiple_hits=False)
    dist = np.einsum("ij,ij->i", hits - origin, local[indices])
    # Compare only raster-depth-consistent points; hand and shelf returns are not label evidence.
    good = abs(dist - lengths[indices]) <= .003
    hits, indices, tri = hits[good], indices[good], tri[good]
    values = np.full(len(lengths), np.nan)
    if len(indices):
        bary = trimesh.triangles.points_to_barycentric(mesh.triangles[tri], hits)
        uv = np.einsum("ij,ijk->ik", bary, np.asarray(mesh.visual.uv)[mesh.faces[tri]])
        x = np.floor(np.mod(uv[:, 0], 1.) * texture.shape[1]).astype(int)
        y = np.clip(np.floor((1. - np.mod(uv[:, 1], 1.)) * texture.shape[0]).astype(int), 0, texture.shape[0] - 1)
        values[indices] = red_opponent(texture[y, x])
    return values


def texture_correlation(observed, rendered, selection):
    paired = selection & np.isfinite(rendered)
    size = int(np.sum(paired))
    if size < 24 or size < .8 * int(selection.sum()):
        return dict(rays=size, correlation=None)
    a, b = observed[paired], rendered[paired]
    a, b = a - a.mean(), b - b.mean()
    if a.std() < .055 or b.std() < .055:
        return dict(rays=size, correlation=None)
    return dict(rays=size, correlation=float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))))


def estimate_texture_roll(out, frame, asset, fitted_pose, *, filenames=("after_close_rgbd.npz",),
                          head_only_after_first=False):
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    material = getattr(mesh.visual, "material", None)
    texture = getattr(material, "baseColorTexture", None)
    if texture is None or getattr(mesh.visual, "uv", None) is None:
        raise Rejected("no catalog label texture for the fitted bottle")
    texture = np.asarray(texture.convert("RGB"))
    raytracer = RayMeshIntersector(mesh)
    profile = RadialProfile.from_glb(asset)
    local = np.linalg.inv(frame)
    data = {}
    for index, filename in enumerate(filenames):
        with np.load(out / filename, allow_pickle=False) as obs:
            for camera in ("head", "right_head", "wrist"):
                if index and head_only_after_first and camera == "wrist":
                    continue
                if camera + "_depth_m" not in obs:
                    continue
                points, rgb, camera_pose = depth_points(obs, camera, local, pixel_center=.5)
                p = (points - fitted_pose[:3, 3]) @ fitted_pose[:3, :3]
                axial = p[:, 2]
                near = profile.residual(np.c_[axial, np.linalg.norm(p[:, :2], axis=1)]) <= .004
                band = (.050 <= axial) & (axial <= .215)
                good = near & band & (rgb.max(axis=1) >= 35)
                points, rgb = points[good], rgb[good]
                if len(points) > 1100:
                    take = np.linspace(0, len(points) - 1, 1100, dtype=int)
                    points, rgb = points[take], rgb[take]
                eye = camera_pose[:3, 3]
                directions = points - eye
                lengths = np.linalg.norm(directions, axis=1)
                # Alternate small image-order blocks; keep continuous strips held out.
                test = np.arange(len(points)) // 7 % 4 == 3
                data[(filename, camera)] = (eye, directions / lengths[:, None], lengths, red_opponent(rgb), test)
    counts = {f"{f}:{c}": len(facts[2]) for (f, c), facts in data.items()}
    views = [key for key, (_, _, length, value, _) in data.items() if len(length) >= 100 and value.std() >= .055]
    if not views:
        return dict(status="texture_roll_not_observed", image_rays=counts, motion_authorized=False)

    def score(angle):
        rotated = np.array(fitted_pose, copy=True)
        rotated[:3, :3] = rotated[:3, :3] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
        correlations = {}
        for key in views:
            eye, rays, lengths, seen, test = data[key]
            predicted = surface_texture(mesh, texture, raytracer, rotated, eye, rays, lengths)
            correlations[":".join(key)] = dict(train=texture_correlation(seen, predicted, ~test),
                                                holdout=texture_correlation(seen, predicted, test))
        chosen = [c["train"]["correlation"] for c in correlations.values()]
        score = float(np.mean(chosen)) if all(c is not None for c in chosen) else None
        return dict(degrees=angle, fit_score=score, views=correlations)

    coarse = [score(float(angle)) for angle in range(-180, 180, 5)]
    ordered = sorted([x for x in coarse if x["fit_score"] is not None], key=lambda x: -x["fit_score"])
    if not ordered:
        return dict(status="texture_roll_not_observed", image_rays=counts, coarse=coarse, motion_authorized=False)
    best = ordered[0]
    refined = [score(float((best["degrees"] + step + 180) % 360 - 180)) for step in range(-4, 5)]
    best = max((x for x in refined if x["fit_score"] is not None), key=lambda x: x["fit_score"])
    # Require the same relative roll to preserve agreement in separately mounted cameras.
    distinct = {c for _, c in views}
    held = [v["holdout"]["correlation"] for v in best["views"].values()]
    peers = [x for x in ordered if abs((x["degrees"] - best["degrees"] + 180) % 360 - 180) >= 15.]
    gap = best["fit_score"] - peers[0]["fit_score"] if peers else 0.
    qualified = len(distinct) >= 2 and all(c is not None and c >= .45 for c in held) and gap >= .08
    return dict(status="texture_roll_supported" if qualified else "texture_roll_diagnostic_only",
                image_rays=counts, best=best, competing_peak=peers[0] if peers else None,
                independent_camera_count=len(distinct), nonlocal_peak_margin=gap,
                coarse=coarse, refined=refined, motion_authorized=False)
