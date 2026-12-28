"""Estimate an open-jaw centering correction from independent wrist RGB-D views."""

import numpy as np
from scipy.optimize import least_squares

from close_refit import depth_points, rgb_bins


def fit_lateral_samples(radial_dot, residual_m):
    dots, residual = np.asarray(radial_dot, dtype=float), np.asarray(residual_m, dtype=float)
    if dots.shape != residual.shape or dots.ndim != 1 or not (np.isfinite(dots).all() and np.isfinite(residual).all()):
        raise ValueError("invalid radial samples for lateral centering")
    result = dict(status="insufficient_radial_coverage", points=len(dots))
    if len(dots) < 64 or min((dots < -.25).sum(), (dots > .25).sum()) < 16:
        return result
    low, high = np.quantile(dots, [.1, .9])
    result["radial_projection_p10_p90"] = [float(low), float(high)]
    if high - low < .9:
        return result

    # A separate constant absorbs per-view range/CAD bias instead of turning it into a lateral shift.
    fit = least_squares(lambda x: (residual - dots * x[0] - x[1]) * 1000., [0., 0.],
                        loss="soft_l1", f_scale=.7)
    offset, bias = map(float, fit.x)
    p90 = float(np.quantile(abs(fit.fun), .9) * .001)
    ok = fit.success and abs(offset) <= .0015 and abs(bias) <= .002 and p90 <= .0007
    return dict(result, status="fitted" if ok else "radial_fit_rejected", lateral_offset_m=offset,
                uniform_bias_m=bias, radial_residual_p90_m=p90)


def fit_wrist_lateral(obs, slot_from_world, visual_pose, profile, reference_colors, jaw_axis_slot):
    origin, up = np.asarray(visual_pose["origin_m"]), np.asarray(visual_pose["upright"])
    jaw = np.asarray(jaw_axis_slot, dtype=float)
    if (jaw.shape != (3,) or not np.isclose(np.linalg.norm(jaw), 1., atol=1e-5)
            or abs(jaw @ up) > .10):
        raise ValueError("jaw direction must be a unit vector across the package axis")
    if not len(reference_colors):
        raise ValueError("missing reference package colors")
    colors = rgb_bins(reference_colors)
    palette = np.bincount(colors, minlength=13) / len(colors)
    points, rgb, camera = depth_points(obs, "wrist", slot_from_world, pixel_center=.5)
    relative = points - origin
    axial = relative @ up
    radial = relative - axial[:, None] * up
    radius = np.linalg.norm(radial, axis=1)
    error = radius - np.interp(axial, profile.z, profile.radius)
    bins = rgb_bins(rgb)
    usable = ((axial > .020) & (axial < profile.z[-1] - .020) & (abs(error) < .004)
              & (palette[bins] > .055) & (bins != 12))
    normal = radial[usable] / radius[usable, None]
    return dict(fit_lateral_samples(normal @ jaw, error[usable]), camera_origin_slot_m=camera[:3, 3].tolist())


def center_consensus(fits):
    """Require repeatability before proposing a correction; no motion is issued here."""
    report = dict(status="centering_not_admitted", proposed_m=0., frames=list(fits))
    if len(report["frames"]) < 3 or any(row["status"] != "fitted" for row in report["frames"]):
        return dict(report, reason="at least three qualified wrist frames are required")
    origins = np.asarray([row["camera_origin_slot_m"] for row in report["frames"]], dtype=float)
    if origins.shape != (len(report["frames"]), 3) or not np.isfinite(origins).all():
        return dict(report, reason="invalid wrist camera metadata")
    low, high = np.triu_indices(len(origins), k=1)
    baseline = float(np.min(np.linalg.norm(origins[low] - origins[high], axis=1)))
    report["min_camera_baseline_m"] = baseline
    if baseline < .020:
        return dict(report, reason="wrist frames do not provide distinct viewpoints")
    shifts = np.array([row["lateral_offset_m"] for row in report["frames"]])
    closest = float(abs(shifts).min())
    if (not np.isfinite(shifts).all() or closest < .00018 or np.ptp(shifts) > .0004
            or np.any(np.sign(shifts) != np.sign(shifts[-1]))):
        return dict(report, reason="frame-to-frame sign or magnitude is not decisive")
    proposed = float(np.copysign(min(.00015, closest / 2.), shifts[-1]))
    return dict(report, status="centering_proposed", proposed_m=proposed)
