"""Resolve can depth along a tracked, signed axis using two measured end views."""

import numpy as np
from scipy.optimize import least_squares

from close_refit import depth_points, rgb_bins
from radial_pose import axes
from recovery import Rejected


def verify_fixed_return(reference, returned, selected):
    """Confirm the already identified target at the pre-view fixed camera rays."""
    support = []
    for view in ("head", "right_head"):
        coords = sorted({(y, x) for name, y, x in selected if name == view})
        if len(coords) < 16 or view not in reference or view not in returned:
            continue
        initial, rgb0, k0, t0 = reference[view]
        current, rgb1, k1, t1 = returned[view]
        if np.max(abs(t1 - t0)) > .0001 or not np.allclose(k0, k1, atol=1e-6, rtol=0.):
            continue
        y, x = np.asarray(coords).T
        ray = np.linalg.solve(k0, np.stack((x, y, np.ones_like(x)))).T
        error = abs(current[y, x] - initial[y, x]) * np.linalg.norm(ray, axis=1)
        photometric = np.linalg.norm(rgb1[y, x].astype(float) - rgb0[y, x], axis=1)
        both = np.isfinite(error) & (initial[y, x] > .08) & (current[y, x] > .08)
        same = both & (photometric <= 25.) & (error <= .00075)
        count = int(same.sum())
        row = dict(camera=view, original_pixels=len(y), matching=count,
                   passed=bool(count >= 16 and count >= .75 * len(y)
                               and np.ptp(x[same]) >= 3 and np.ptp(y[same]) >= 3))
        if count:
            row["max_matching_motion_m"] = float(error[same].max())
        support.append(row)
    return dict(status="fixed_return_depth_confirmed" if len(support) == 2 and all(r["passed"] for r in support)
                else "fixed_return_depth_not_confirmed", views=support)


def measure_end(points, camera, origin, axis, height, radius, side, *, plane=False):
    if side not in (-1, 1):
        raise ValueError("end view must have a designated side")
    offset = camera - (origin + axis * height / 2.)
    alignment = side * float(offset @ axis) / max(np.linalg.norm(offset), 1e-9)
    if alignment <= .35:
        raise Rejected("camera does not face the designated can end")
    delta = points - origin
    axial = delta @ axis
    radial = delta - axial[:, None] * axis
    end = height if side > 0 else 0.
    select = (np.linalg.norm(radial, axis=1) <= .80 * radius) & (abs(axial - end) <= .004)
    values = axial[select] - end
    if len(values) < 12:
        raise Rejected("fewer than 12 measured can-end pixels")
    spread = np.linalg.svd(radial[select] - radial[select].mean(axis=0), compute_uv=False) / np.sqrt(len(values))
    low, shift, high = np.quantile(values, [.15, .50, .85])
    if spread[1] < .0025 or high - low > .0018:
        raise Rejected("can-end depth is not a well-observed planar patch")
    result = dict(side=side, pixels=len(values), view_cosine=alignment, axial_shift_m=float(shift),
                  q15_q85_m=[float(low), float(high)], smaller_disk_spread_m=float(spread[1]))
    if plane:
        basis = np.asarray(axes(axis))
        projected = radial[select] @ basis.T
        design = np.column_stack((np.ones(len(values)), projected))
        fit = least_squares(lambda x: design @ x - values, [shift, 0., 0.], loss="soft_l1", f_scale=.00025)
        p90 = float(np.quantile(abs(design @ fit.x - values), .9))
        if not fit.success or not np.isfinite(fit.x).all() or p90 > .0006:
            raise Rejected("can-end plane does not have adequate measured depth consistency")
        result["plane"] = dict(axial_intercept_m=float(fit.x[0]), slopes=fit.x[1:].tolist(), residual_p90_m=p90)
    return result


def paired_plane_axis(axis, rows):
    basis = np.asarray(axes(axis))
    rotations = np.stack([axis - np.asarray(row["plane"]["slopes"]) @ basis for row in rows])
    rotations /= np.linalg.norm(rotations, axis=1)[:, None]
    disagreement = float(np.rad2deg(np.arccos(np.clip(rotations[0] @ rotations[1], -1., 1.))))
    refined_axis = rotations.mean(axis=0)
    refined_axis /= np.linalg.norm(refined_axis)
    change = float(np.rad2deg(np.arccos(np.clip(refined_axis @ axis, -1., 1.))))
    if disagreement > 1.0 or change > 2.5:
        raise Rejected("paired end normals disagree or change the reference axis too far")
    return refined_axis, dict(end_normal_disagreement_deg=disagreement, axis_change_deg=change)


def paired_refit(fit, model, paths, slot_from_world, *, refine_axis=False):
    origin = np.asarray(fit["origin_m"], dtype=float)
    axis = np.asarray(fit["upright"], dtype=float)
    if set(paths) != {-1, 1} or not np.isclose(np.linalg.norm(axis), 1., atol=1e-5):
        raise Rejected("matching views of both ends and one signed reference axis are required")
    rows = []
    for side, path in sorted(paths.items()):
        with np.load(path, allow_pickle=False) as data:
            points, _, camera = depth_points(data, "wrist", slot_from_world, pixel_center=.5)
        rows.append(measure_end(points, camera[:3, 3], origin, axis,
                                float(model.z[-1]), float(model.radius.max()), side, plane=refine_axis))
    shifts = [(r["plane"]["axial_intercept_m"] if refine_axis else r["axial_shift_m"]) for r in rows]
    if abs(shifts[1] - shifts[0]) > .0008 or max(abs(s) for s in shifts) > .003:
        raise Rejected("opposite end views disagree or leave the observed neighborhood")
    shift = float(np.mean(shifts))
    receipt = dict(status="paired_end_axis_refined", shift_m=shift, views=rows)
    if not refine_axis:
        return dict(fit, origin_m=(origin + shift * axis).tolist(), paired_end_receipt=receipt)
    refined_axis, angles = paired_plane_axis(axis, rows)
    origin = origin + shift * axis + model.z[-1] / 2. * (axis - refined_axis)
    return dict(fit, origin_m=origin.tolist(), upright=refined_axis.tolist(),
                paired_end_receipt=dict(receipt, **angles))


def paired_wrist_body_points(fit, model, paths, slot_from_world, seeds, nominal_colors):
    """Use only visible colored surface; end faces do not count toward a grasp band."""
    color_bins = np.bincount(rgb_bins(nominal_colors), minlength=13)
    if not color_bins.sum():
        raise Rejected("no target appearance reference")
    signature = color_bins / color_bins.sum()
    origin, axis = [np.asarray(fit[key]) for key in ("origin_m", "upright")]
    groups = [np.asarray(seeds)]
    counts = {}
    for side, path in sorted(paths.items()):
        with np.load(path, allow_pickle=False) as data:
            points, rgb, _ = depth_points(data, "wrist", slot_from_world, pixel_center=.5)
        delta = points - origin
        h = delta @ axis
        radial = np.linalg.norm(delta - h[:, None] * axis, axis=1)
        radius = np.interp(h, model.z, model.radius)
        bins = rgb_bins(rgb)
        match = ((h >= .014) & (h <= model.z[-1] - .014) & (abs(radial - radius) <= .003)
                 & (bins != 12) & (signature[bins] >= .075))
        groups.append(points[match])
        counts[side] = int(match.sum())
    cloud = np.vstack(groups)
    unique = np.unique(np.floor(cloud / .0025).astype(int), axis=0, return_index=True)[1]
    return cloud[np.sort(unique)], counts
