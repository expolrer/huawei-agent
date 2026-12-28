"""Refine a known held bottle by projecting metric camera rays onto its mesh."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from close_refit import depth_points, rgb_bins, template_colors
from payload_geometry import visual_matrix
from radial_pose import RadialProfile
from recovery import Rejected


def camera_ray_lengths(intersector, eye, unit_rays, pose):
    """Ray distances in metres; query the fixed CAD acceleration structure."""
    inv_r = pose[:3, :3]
    base = (eye - pose[:3, 3]) @ inv_r
    local_rays = unit_rays @ inv_r
    origins = np.broadcast_to(base, local_rays.shape).copy()
    points, index, _ = intersector.intersects_location(origins, local_rays, multiple_hits=False)
    predicted = np.full(len(local_rays), np.nan)
    predicted[index] = np.einsum("ij,ij->i", points - base, local_rays[index])
    return predicted


def delta_pose(seed, center, p):
    out = seed.copy()
    rot = Rotation.from_rotvec(p[3:]).as_matrix()
    out[:3, :3] = rot @ seed[:3, :3]
    out[:3, 3] = center + p[:3] + rot @ (seed[:3, 3] - center)
    return out


def depth_bin_midpoints(points, camera_pose, step_m):
    """Move measured points to the center of a known truncated depth bin."""
    if not np.isfinite(step_m) or not 0. <= step_m <= .005:
        raise ValueError("invalid verified depth quantization step")
    if step_m == 0.:
        return points
    camera_pose = np.asarray(camera_pose, dtype=float)
    points = np.asarray(points, dtype=float)
    ray = points - camera_pose[:3, 3]
    optical_depth = ray @ camera_pose[:3, 2]
    if not np.isfinite(optical_depth).all() or np.any(optical_depth <= 0.):
        raise ValueError("depth bin correction received invalid optical depths")
    return points + ray * (.5 * step_m / optical_depth[:, None])


def pixel_center_audit(out, frame, fit, asset, audit_pose):
    """Compare common raster center conventions at an independently known pose."""
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    profile = RadialProfile.from_glb(asset)
    seed = visual_matrix(fit["after"])
    local = np.linalg.inv(frame)
    with np.load(out / "visual_points.npz", allow_pickle=False) as cloud, \
            np.load(out / "after.npz", allow_pickle=False) as original:
        palette = template_colors(original, cloud["after"], local)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    intersector = RayMeshIntersector(mesh)
    report = {}
    with np.load(out / "after_close_rgbd.npz", allow_pickle=False) as obs:
        for name in ("head", "wrist"):
            points, rgb, cam = depth_points(obs, name, local)
            p = (points - seed[:3, 3]) @ seed[:3, :3]
            bins = rgb_bins(rgb)
            near = profile.residual(np.c_[p[:, 2], np.linalg.norm(p[:, :2], axis=1)]) < .013
            mask = near & (bins != 12) & (palette[bins] > .045)
            xyz = (points[mask] - cam[:3, 3]) @ cam[:3, :3]
            k = obs[name + "_intrinsic_cv"]
            rows = []
            for offset in (0., .5, -.5):
                ray_shift = np.linalg.solve(k, [offset, offset, 0.])
                shifted = (xyz + xyz[:, 2:3] * ray_shift) @ cam[:3, :3].T
                length = np.linalg.norm(shifted, axis=1)
                predicted = camera_ray_lengths(intersector, cam[:3, 3], shifted / length[:, None], audit_pose)
                error = predicted - length
                valid = np.isfinite(error)
                rows.append(dict(offset_px=offset, supported_rays=int(valid.sum()), candidate_rays=len(shifted),
                                 inlier_3mm=int(np.sum(abs(error) < .003)),
                                 abs_p50_m=float(np.median(abs(error[valid]))) if valid.any() else None))
            report[name] = rows
    return report


def cap_depth_ray_mask(points, pose, eye, radius, height):
    """Select the interior of a predicted cap only from an end-facing view."""
    local = (points-pose[:3, 3]) @ pose[:3, :3]
    cap = pose[:3, 3] + height*pose[:3, 2]
    direction = eye-cap
    facing = float(direction @ pose[:3, 2] / max(np.linalg.norm(direction), 1e-9))
    return ((facing >= .50) & (np.abs(local[:, 2]-height) <= .010)
            & (np.linalg.norm(local[:, :2], axis=1) <= radius*.70))


def robust_depth_refit(out, frame, fit, asset, frame_name="after_close_rgbd.npz", *,
                       pixel_center=0., truncated_depth_step_m=0., cameras=("head", "wrist"),
                       min_cameras=None, cap_views=(), cap_fit_weight=0.):
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    profile = RadialProfile.from_glb(asset)
    cameras = tuple(cameras)
    minimum = len(cameras) if min_cameras is None else min_cameras
    if (len(set(cameras)) != len(cameras) or not 2 <= minimum <= len(cameras) <= 3
            or not set(cameras) <= {"head", "right_head", "wrist", "side", "aisle", "cap_right", "cap_high"}
            or not set(cap_views) <= set(cameras) or not np.isfinite(cap_fit_weight)
            or not 0. <= cap_fit_weight <= 3. or cap_fit_weight and not cap_views):
        raise ValueError("held depth fit needs at least two distinct calibrated cameras")
    seed = np.asarray(fit["pose_slot"], dtype=float) if "pose_slot" in fit else visual_matrix(fit["after"])
    if (seed.shape != (4, 4) or not np.isfinite(seed).all()
            or not np.allclose(seed[3], [0., 0., 0., 1.], atol=1e-6)
            or not np.allclose(seed[:3, :3].T@seed[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(seed[:3, :3]) < .9999):
        raise ValueError("invalid rigid visual seed for held depth fit")
    local = np.linalg.inv(frame)
    center = seed[:3, 3] + .5 * profile.z[-1] * seed[:3, 2]
    with np.load(out / "visual_points.npz", allow_pickle=False) as cloud, \
            np.load(out / "after.npz", allow_pickle=False) as original:
        palette = template_colors(original, cloud["after"], local)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    intersector = RayMeshIntersector(mesh)
    data = {}
    rejected_views = {}
    candidate_cap_rays = {}
    cap_validation_points = {}
    cap_training = {}
    with np.load(out / frame_name, allow_pickle=False) as obs:
        for camera in cameras:
            points, rgb, t = depth_points(obs, camera, local, pixel_center=pixel_center)
            points = depth_bin_midpoints(points, t, truncated_depth_step_m)
            rel = (points - seed[:3, 3]) @ seed[:3, :3]
            h = rel[:, 2]
            r = np.linalg.norm(rel[:, :2], axis=1)
            bins = rgb_bins(rgb)
            usable = ((profile.residual(np.c_[h, r]) < .014) & (palette[bins] > .045)
                      & (bins != 12) & (h > -.010) & (h < profile.z[-1] + .010))
            if camera in cap_views:
                cap = cap_depth_ray_mask(points, seed, t[:3, 3], float(profile.radius.max()), float(profile.z[-1]))
                candidate_cap_rays[camera] = int(cap.sum())
                usable |= cap
            points = points[usable]
            if len(points):
                indices = np.unique(np.floor(points / .003).astype(int), axis=0, return_index=True)[1]
                points = points[np.sort(indices)]
            if len(points) < 30:
                rejected_views[camera] = int(len(points))
                continue
            splits = np.arange(len(points)) % 4 == 0
            if camera in cap_views:
                # Reserve validation before reducing the optimizer's ray count.
                cap_validation_points[camera] = (t[:3, 3], points[splits].copy())
            if len(points) > 220:
                if camera in cap_views:
                    reindex = []
                    for mask, count in ((~splits, 165), (splits, 55)):
                        index = np.flatnonzero(mask)
                        reindex.extend(index[np.linspace(0, len(index)-1, min(count, len(index)), dtype=int)])
                    indices = np.sort(reindex)
                    points, splits = points[indices], splits[indices]
                else:
                    points = points[np.linspace(0, len(points)-1, 220, dtype=int)]
                    splits = np.arange(len(points)) % 4 == 0
            ray = points - t[:3, 3]
            length = np.linalg.norm(ray, axis=1)
            data[camera] = (t[:3, 3], ray / length[:, None], length, splits)
            if camera in cap_views and cap_fit_weight:
                choice = ~splits & cap_depth_ray_mask(points, seed, t[:3, 3],
                                                      float(profile.radius.max()), float(profile.z[-1]))
                if np.count_nonzero(choice) >= 12:
                    cap_training[camera] = (t[:3, 3], ray[choice]/length[choice,None], length[choice])
    if len(data) < minimum:
        raise Rejected(f"too few closed-grasp mesh rays across cameras: rejected={rejected_views}")

    def residual(params, holdout=False):
        pose = delta_pose(seed, center, params)
        terms = []
        for eye, rays, length, split in data.values():
            selected = split if holdout else ~split
            prediction = camera_ray_lengths(intersector, eye, rays[selected], pose)
            errors = np.nan_to_num(prediction - length[selected], nan=.025)
            terms.append(np.clip(errors, -.03, .03) / np.sqrt(selected.sum()))
        if not holdout:
            for eye, rays, length in cap_training.values():
                prediction = camera_ray_lengths(intersector, eye, rays, pose)
                errors = np.nan_to_num(prediction-length, nan=.025)
                terms.append(cap_fit_weight*np.clip(errors, -.03, .03)/np.sqrt(len(length)))
        return np.concatenate(terms)

    eps = np.r_[[.00022] * 3, [np.deg2rad(.14)] * 3]

    def jacobian(params):
        offsets = np.diag(eps)
        return np.stack([(residual(params + e) - residual(params - e)) / (2. * s)
                         for e, s in zip(offsets, eps)], axis=1)

    lim = np.r_[[.012] * 3, [np.deg2rad(6.)] * 3]
    fit_result = least_squares(residual, np.zeros(6), jac=jacobian, bounds=(-lim, lim),
                              loss="soft_l1", f_scale=.001, max_nfev=40, x_scale=lim)
    candidate = delta_pose(seed, center, fit_result.x)

    def observations(pose):
        result = {}
        for c, (eye, rays, length, held) in data.items():
            predicted = camera_ray_lengths(intersector, eye, rays[held], pose)
            error = abs(predicted - length[held])
            available = np.isfinite(error)
            result[c] = dict(total=int(len(error)), visible_mesh_hits=int(available.sum()),
                             inliers_5mm=int(np.sum(error <= .005)),
                             p50_m=float(np.median(error[available])) if available.any() else None)
        return result

    old = observations(seed)
    new = observations(candidate)
    axis = candidate[:3, 2]
    axial = {}
    cap_holdout = {}
    for name, (eye, ray, length, _) in data.items():
        points = eye + ray * length[:, None]
        along = (points - candidate[:3, 3]) @ axis
        axial[name] = dict(p05_p95_m=np.quantile(along, [.05, .95]).tolist(),
                          base_points_8mm=int(np.sum(abs(along) < .008)),
                          cap_points_8mm=int(np.sum(abs(along - profile.z[-1]) < .008)))
        if name in cap_validation_points:
            v_eye, validation = cap_validation_points[name]
            keep = cap_depth_ray_mask(validation, candidate, v_eye, float(profile.radius.max()), float(profile.z[-1]))
            measured = validation[keep]-v_eye
            lengths = np.linalg.norm(measured, axis=1)
            if len(lengths):
                rays = measured/lengths[:, None]
                error = np.abs(camera_ray_lengths(intersector, v_eye, rays, candidate)-lengths)
            else:
                error = np.empty(0)
            cap_holdout[name] = dict(count=int(keep.sum()), inliers_3mm=int(np.sum(error <= .003)))
    shifts = []
    for shift in (-.008, -.004, 0., .004, .008):
        shifted = candidate.copy()
        shifted[:3, 3] += shift * axis
        shifts.append(dict(shift_m=shift, holdout=observations(shifted)))
    supported = all(row["visible_mesh_hits"] >= int(np.ceil(row["total"] * .8))
                    and row["inliers_5mm"] >= int(np.ceil(row["total"] * .7)) for row in new.values())
    return dict(status="mesh_depth_diagnostic_supported" if supported else "mesh_depth_diagnostic_rejected",
                old_holdout=old, new_holdout=new, slot_pose=candidate.tolist(),
                rejected_view_rays=rejected_views,
                candidate_cap_rays=candidate_cap_rays, cap_holdout=cap_holdout,
                cap_training_rays={name:len(row[-1]) for name, row in cap_training.items()},
                measured_axial_coverage=axial, axial_sensitivity=shifts,
                optimizer_success=bool(fit_result.success), evaluations=int(fit_result.nfev),
                measured_depth_pixel_center_offset_px=pixel_center,
                truncated_depth_step_m=truncated_depth_step_m,
                center_shift_m=fit_result.x[:3].tolist(),
                rotation_adjustment_deg=np.rad2deg(fit_result.x[3:]).tolist(),
                method="exact catalog ray depth, separate per-camera fit and held-out pixels",
                motion_authorized=False)
