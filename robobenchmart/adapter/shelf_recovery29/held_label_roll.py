"""Cross-check a held bottle's label angle using calibrated RGB-D only."""

import numpy as np
from scipy.spatial.transform import Rotation

from bottle_roll import red_opponent, surface_texture, texture_correlation
from close_refit import depth_points
from metric_depth_refit import depth_bin_midpoints
from radial_pose import RadialProfile
from recovery import Rejected


def agree_on_roll(angles, train, heldout, *, min_margin=.08, min_heldout=.45):
    angles, train, heldout = map(lambda x: np.asarray(x, dtype=float), (angles, train, heldout))
    if (angles.ndim != 1 or train.shape != heldout.shape or train.ndim != 2
            or train.shape[1] != len(angles) or len(train) < 2):
        raise ValueError("roll agreement requires at least two calibrated views")
    valid = np.isfinite(train).all(axis=0)
    if not valid.any():
        return dict(status="no_common_texture_candidate", motion_authorized=False)
    mean = np.where(valid, np.mean(train, axis=0), -np.inf)
    selected = int(np.argmax(mean))
    far = valid & (np.abs((angles - angles[selected] + 180.) % 360. - 180.) >= 15.)
    competing = int(np.argmax(np.where(far, mean, -np.inf))) if far.any() else None
    margin = float(mean[selected] - mean[competing]) if competing is not None else None
    accepted = (margin is not None and margin >= min_margin
                and np.isfinite(heldout[:, selected]).all() and np.min(heldout[:, selected]) >= min_heldout)
    independent = []
    for i in range(len(train)):
        m = np.mean(np.delete(train, i, axis=0), axis=0)
        other = int(np.argmax(np.where(np.isfinite(m), m, -np.inf)))
        delta = abs((angles[other] - angles[selected] + 180.) % 360. - 180.)
        independent.append(dict(omitted_view=i, angle_deg=float(angles[other]),
                                matches_global_mode=bool(delta <= 7.5),
                                scored_in_omitted_view=(float(heldout[i, other])
                                                        if np.isfinite(heldout[i, other]) else None)))
    accepted &= all(x["matches_global_mode"] and x["scored_in_omitted_view"] is not None
                    and x["scored_in_omitted_view"] >= min_heldout for x in independent)
    return dict(status="multi_view_label_roll_supported" if accepted else "label_roll_ambiguous",
                best_angle_deg=float(angles[selected]),
                competing_angle_deg=float(angles[competing]) if competing is not None else None,
                score_margin=margin,
                best_fit_score=float(mean[selected]),
                heldout_at_best=[float(x) if np.isfinite(x) else None for x in heldout[:, selected]],
                leave_one_view_out=independent, motion_authorized=False)


def analyze_stationary_label_views(out, files, frame, asset, fitted_pose, *, depth_bin_m=0., angle_step_deg=5):
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    material = getattr(mesh.visual, "material", None)
    texture = getattr(material, "baseColorTexture", None)
    if texture is None or getattr(mesh.visual, "uv", None) is None:
        raise Rejected("catalog asset has no mapped label texture")
    texture = np.asarray(texture.convert("RGB"))
    tracer = RayMeshIntersector(mesh)
    profile = RadialProfile.from_glb(asset)
    local = np.linalg.inv(frame)
    if not isinstance(angle_step_deg, int) or not 1 <= angle_step_deg <= 5 or 360 % angle_step_deg:
        raise ValueError("invalid axial rotation grid")
    angles = np.arange(0., 360., float(angle_step_deg))
    variants = []
    for angle in angles:
        pose = fitted_pose.copy()
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
        variants.append(pose)

    train, heldout, eyes, reports = [], [], [], []
    for filename in files:
        with np.load(out / filename, allow_pickle=False) as image:
            points, rgb, camera = depth_points(image, "wrist", local, pixel_center=.5)
        points = depth_bin_midpoints(points, camera, depth_bin_m)
        p = (points - fitted_pose[:3, 3]) @ fitted_pose[:3, :3]
        axial = p[:, 2]
        near = profile.residual(np.c_[axial, np.linalg.norm(p[:, :2], axis=1)]) <= .004
        good = near & (axial >= .045) & (axial <= .225) & (rgb.max(axis=1) >= 35)
        obs = points[good]
        colors = rgb[good]
        row = dict(file=filename, depth_supported_pixels=len(obs), included=False)
        reports.append(row)
        if len(obs) < 120:
            continue
        ids = np.linspace(0, len(obs) - 1, min(1600, len(obs)), dtype=int)
        ray = obs[ids] - camera[:3, 3]
        dist = np.linalg.norm(ray, axis=1)
        ray /= dist[:, None]
        candidates = np.stack([surface_texture(mesh, texture, tracer, p, camera[:3, 3], ray, dist)
                               for p in variants])
        # Match the same observed surface pixels at every angle; an angle cannot
        # win merely because occlusion removed its hard pixels from scoring.
        common = np.isfinite(candidates).mean(axis=0) >= .90
        hold = (np.arange(len(ray)) // 7 % 4) == 3
        photo = red_opponent(colors[ids])
        row["common_pixels"] = int(common.sum())
        if min(int(np.sum(common & hold)), int(np.sum(common & ~hold))) < 24 or photo[common].std() < .055:
            continue

        def scores(mask):
            return [texture_correlation(photo, x, common & mask)["correlation"] for x in candidates]

        a, b = np.asarray(scores(~hold), dtype=float), np.asarray(scores(hold), dtype=float)
        if not np.isfinite(a).any():
            continue
        best = int(np.nanargmax(a))
        row.update(included=True, independent_mode_deg=float(angles[best]),
                   independent_fit_score=float(a[best]),
                   independent_heldout_score=float(b[best]) if np.isfinite(b[best]) else None)
        train.append(a)
        heldout.append(b)
        eyes.append(camera[:3, 3])
    if len(eyes) < 2:
        return dict(status="not_enough_texture_views", views=reports, motion_authorized=False)
    sight = np.asarray(eyes) - (fitted_pose[:3, 3] + .14 * fitted_pose[:3, 2])
    sight /= np.linalg.norm(sight, axis=1)[:, None]
    spread = float(np.rad2deg(np.arccos(np.clip(np.min(sight @ sight.T), -1., 1.))))
    if spread < 15.:
        return dict(status="texture_views_not_independent", views=reports, view_span_deg=spread,
                    motion_authorized=False)
    def serialize(scores):
        return [[float(x) if np.isfinite(x) else None for x in row] for row in scores]

    return dict(agree_on_roll(angles, train, heldout), views=reports, view_span_deg=spread,
                train_curves=serialize(train), heldout_curves=serialize(heldout), roll_grid_deg=angles.tolist())
