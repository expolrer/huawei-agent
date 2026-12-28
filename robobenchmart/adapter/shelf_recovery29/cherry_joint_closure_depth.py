"""Cross-check a tracked closed-grasp pose with stationary heads and metric wrist depth."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_end_depth_guard import inspect_shelf_depth, metric_end_score, optical_rays
from close_refit import rgb_bins
from closure_tracking import match_pair, track_rigid_pair
from metric_depth_refit import camera_ray_lengths
from radial_pose import axes


def agreement_volume(rows):
    accepted = [row for row in rows if row["compatible"]]
    summary = dict(compatible_count=len(accepted), motion_authorized=False)
    if accepted:
        centers = np.array([row["center_m"] for row in accepted])
        moves = np.array([row["shift_m"] for row in accepted])
        tilts = np.array([row["axis_change_deg"] for row in accepted])
        summary.update(center_bounds_m=[centers.min(axis=0).tolist(), centers.max(axis=0).tolist()],
                       shift_bounds_m=[float(moves.min()), float(moves.max())],
                       axis_change_bounds_deg=[float(tilts.min()), float(tilts.max())],
                       all_inside_original_window=bool(moves.max() <= .0005 and tilts.max() <= 1.),
                       touches_search_boundary=any(row["search_boundary"] for row in accepted))
    return summary


def paired_surface_rays(before, after, camera, slot_from_world, pose, model, palette):
    """Compare the same visible surface pixels using each frame's measured camera pose."""
    cameras = [slot_from_world @ image[f"{camera}_world_from_camera_cv"] for image in (before, after)]
    camera_shift = np.linalg.norm(cameras[0][:3, 3] - cameras[1][:3, 3])
    camera_turn = Rotation.from_matrix(cameras[1][:3, :3] @ cameras[0][:3, :3].T).magnitude()
    result = dict(status="paired_surface_unresolved", translation_m=float(camera_shift),
                  rotation_deg=float(np.rad2deg(camera_turn)))
    if camera_shift > .001 or camera_turn > np.deg2rad(.25):
        return dict(result, reason="held camera did not revisit the same observation view"), None

    depths = [image[f"{camera}_depth_m"] for image in (before, after)]
    rgb = [rgb_bins(image[f"{camera}_rgb"]).reshape(depths[0].shape) for image in (before, after)]
    common = np.logical_and.reduce([np.isfinite(z) & (z > .08) & (z < 1.5) for z in depths]
                                   + [(bins != 12) & (palette[bins] > .075) for bins in rgb])
    rows, columns = np.nonzero(common)
    pixels = np.stack((columns + .5, rows + .5, np.ones(len(rows))))
    samples = []
    keep = np.ones(len(rows), dtype=bool)
    for image, t, depth in zip((before, after), cameras, depths):
        raw = np.linalg.solve(image[f"{camera}_intrinsic_cv"], pixels).T @ t[:3, :3].T
        z = depth[common]
        local = ((t[:3, 3] + raw * z[:, None]) - pose[:3, 3]) @ pose[:3, :3]
        axial, radial = local[:, 2], np.linalg.norm(local[:, :2], axis=1)
        keep &= ((axial > .012) & (axial < model.z[-1] - .012)
                 & (model.residual(np.c_[axial, radial]) < .003))
        samples.append((t[:3, 3], raw, z))
    count = int(keep.sum())
    result["common_body_pixels"] = count
    if count < 8:
        return dict(result, reason="too few shared body pixels in the revisited view"), None
    return dict(result, status="paired_surface_readable"), [(eye, raw[keep], z[keep]) for eye, raw, z in samples]


def differential_surface_score(mesh, rays, initial, candidate):
    predicted = []
    measured = []
    for (eye, raw, optical_depth), pose in zip(rays, (initial, candidate)):
        norm = np.linalg.norm(raw, axis=1)
        predicted.append(camera_ray_lengths(mesh, eye, raw / norm[:, None], pose) / norm)
        measured.append(optical_depth)
    errors = (predicted[1] - predicted[0]) - (measured[1] - measured[0])
    finite = np.isfinite(errors)
    n = int(finite.sum())
    p90 = float(np.quantile(abs(errors[finite]), .9)) if n else None
    coverage = n >= 8 and n >= .9 * len(errors)
    compatible = bool(coverage and p90 <= .001)
    status = ("insufficient_projected_body" if not coverage else
              "differential_compatible" if compatible else "differential_contradiction")
    return dict(status=status, valid=n, count=len(errors), p90_m=p90, compatible=compatible)


def inspect_joint_closure(before, held, slot_from_world, prior, model, palette, shelf, can, deck_z, front_y):
    result = dict(status="joint_depth_unresolved", motion_authorized=False, heads={})
    height, radius = float(model.z[-1]), float(model.radius.max())
    center = prior[:3, 3] + .5 * height * prior[:3, 2]
    original_axis = prior[:3, 2]
    by_view = {}
    for camera in ("head", "right_head"):
        matrix_name = f"{camera}_world_from_camera_cv"
        if not np.allclose(before[matrix_name], held[matrix_name], rtol=0., atol=1e-5):
            return dict(result, reason="fixed head camera moved during closure")
        x, y, counts = match_pair(before, held, camera, slot_from_world, model, center, original_axis,
                                  palette, dense=True, subpixel=True)
        result["heads"][camera] = counts
        by_view[camera] = (x, y)
    if len(by_view["head"][0]) < 8 or len(by_view["right_head"][0]) < 5:
        return dict(result, reason="too few labeled points on the tracked package in the two fixed heads")
    x, y = (np.concatenate(parts) for parts in zip(*by_view.values()))
    fit = track_rigid_pair(x, y, center)
    if fit.get("status") != "pair_matched":
        return dict(result, reason="independent head motion did not fit a rigid object", head_track=fit)
    rotation, translation = fit.pop("R"), fit.pop("t")
    result["head_track"] = fit
    head_center = rotation @ center + translation
    head_basis = rotation @ prior[:3, :3]
    result["head_seed_delta_m"] = (head_center - center).tolist()
    shelf_check = inspect_shelf_depth(held, slot_from_world, shelf, deck_z, front_y)
    result["shelf"] = shelf_check
    if not shelf_check or not all(row["passed"] for row in shelf_check.values()):
        return dict(result, reason="wrist depth not calibrated against the shelf in the closed frame")
    eye, raw, norm, measured = optical_rays(held, slot_from_world)
    if (eye - center) @ original_axis <= .35 * np.linalg.norm(eye - center):
        return dict(result, reason="wrist does not view the designated end")
    points = eye + raw * measured[:, None]
    local = (points - prior[:3, 3]) @ prior[:3, :3]
    mask = (abs(local[:, 2] - height) < .002) & (np.linalg.norm(local[:, :2], axis=1) < .70 * radius)
    result["fixed_cap_pixels"] = int(mask.sum())
    if mask.sum() < 60:
        return dict(result, reason="too few held wrist cap pixels")
    measured, norm = measured[mask], norm[mask]
    rays = raw[mask] / norm[:, None]

    transverse = .00035
    horizontal = .001
    u, v = axes(head_basis[:, 2])
    rotations = Rotation.from_rotvec(np.deg2rad(.35) * np.stack((np.zeros(3), u, -u, v, -v))).as_matrix()
    rows = []
    for dx, dy, dz, rotation_index in product(np.linspace(-horizontal, horizontal, 11),
                                                (-transverse, 0., transverse),
                                                (-transverse, 0., transverse), range(len(rotations))):
        target_center = head_center + [dx, dy, dz]
        basis = rotations[rotation_index] @ head_basis
        transform = basis @ prior[:3, :3].T
        head_p90 = {view: float(np.quantile(np.linalg.norm((p - center) @ transform.T + target_center - q,
                                                           axis=1), .9))
                    for view, (p, q) in by_view.items()}
        row = dict(center_m=target_center.tolist(), shift_m=float(np.linalg.norm(target_center - center)),
                   axis_change_deg=float(np.rad2deg(np.arccos(np.clip(basis[:, 2] @ original_axis, -1., 1.)))),
                   head_delta_m=[float(dx), dy, dz], tilt_index=rotation_index, head_p90_m=head_p90,
                   search_boundary=bool(abs(dx) >= horizontal or abs(dy) >= transverse or abs(dz) >= transverse
                                        or rotation_index != 0), compatible=False)
        rows.append(row)
        if max(head_p90.values()) > .0015:
            continue
        pose = np.eye(4)
        pose[:3, :3] = basis
        pose[:3, 3] = target_center - .5 * height * basis[:, 2]
        cap = metric_end_score(measured, camera_ray_lengths(can, eye, rays, pose) / norm)
        row["cap"] = cap
        row["compatible"] = cap["status"] == "bin_compatible"

    summary = agreement_volume(rows)
    return dict(result, status="joint_depth_family_observed" if summary["compatible_count"] else "joint_depth_unresolved",
                summary=summary, candidates=rows)
