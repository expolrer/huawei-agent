"""Fit a known round package's metric surface to partial RGB-D geometry."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from recovery import Rejected, cloud


def barrel_band(model):
    """Use the same measured sidewall for grasp planning and home localization."""
    band=model.z[-1]*np.array([.21,.76])
    z=np.r_[band,model.z[(model.z>=band[0]) & (model.z<=band[1])]]
    radii=np.interp(z,model.z,model.radius)
    if not np.isfinite(radii).all() or not np.all(radii>0):
        raise Rejected("invalid package midsection")
    return band,radii


def cylindrical_body(model):
    return bool(np.ptp(barrel_band(model)[1])<.0001)


@dataclass(frozen=True)
class RadialProfile:
    z: np.ndarray
    radius: np.ndarray
    visual_mesh: object = None

    @classmethod
    def from_glb(cls, path):
        import trimesh

        scene = trimesh.load(path, force="scene")
        mesh = scene.to_mesh()
        low, high = mesh.bounds[:, 2]
        if not .055 <= high - low <= .40:
            raise Rejected("round package CAD height is not metric")
        # Measure the collision-independent visual surface of the catalog asset.
        z = np.linspace(low + 1e-6, high - 1e-6, 65)
        radii = []
        for h in z:
            lines = trimesh.intersections.mesh_plane(mesh, [0., 0., 1.], [0., 0., h])
            if not len(lines):
                raise Rejected("catalog mesh has a broken axial profile")
            radii.append(float(np.linalg.norm(lines[..., :2], axis=-1).max()))
        z[[0, -1]] = low, high
        if not .015 < max(radii) < .075:
            raise Rejected("round package CAD radius is not metric")
        return cls(z - low, np.array(radii))

    def residual(self, lengths):
        # Distance in the radial/axial plane. Include both end disks; do not
        # penalize template surfaces that the camera could not have seen.
        h, r = lengths.T
        radius = np.interp(h, self.z, self.radius)
        side = np.hypot(r - radius, h - h.clip(self.z[0], self.z[-1]))
        bottom = np.hypot(np.maximum(0., r - self.radius[0]), h - self.z[0])
        top = np.hypot(np.maximum(0., r - self.radius[-1]), h - self.z[-1])
        return np.minimum(np.minimum(side, top), bottom)

    def support_points(self, radial_samples=24):
        angles = np.linspace(0., 2 * np.pi, radial_samples, endpoint=False)
        h = np.r_[self.z, np.repeat(self.z[[0, -1]], 7)]
        radius = np.r_[self.radius, (self.radius[[0, -1], None] * np.linspace(0., 1., 7)).ravel()]
        x = radius[:, None] * np.cos(angles)
        y = radius[:, None] * np.sin(angles)
        return np.stack((x, y, np.broadcast_to(h[:, None], x.shape)), axis=-1).reshape(-1, 3)


class AmbiguousFit(Rejected):
    def __init__(self, detail, hypotheses):
        super().__init__(detail)
        self.hypotheses = hypotheses


@dataclass(frozen=True)
class DepthView:
    depth: np.ndarray
    k: np.ndarray
    camera_from_slot: np.ndarray

    @classmethod
    def measured(cls, depth, k, camera_from_slot):
        depth = np.asarray(depth, dtype=float)
        if depth.ndim != 2 or np.shape(k) != (3, 3) or np.shape(camera_from_slot) != (4, 4):
            raise Rejected("malformed measured depth projection")
        # Ignore isolated discontinuities at a one-pixel rasterization boundary.
        depth = minimum_filter(np.where(np.isfinite(depth) & (depth > .08), depth, np.inf), size=3)
        return cls(depth, np.asarray(k, dtype=float), np.asarray(camera_from_slot, dtype=float))

    def conflict(self, points):
        t = self.camera_from_slot
        c = points @ t[:3, :3].T + t[:3, 3]
        c = c[c[:, 2] > .08]
        pix = c @ self.k.T
        x, y = np.rint(pix[:, :2] / pix[:, 2:]).astype(np.int64).T
        h, w = self.depth.shape
        mask = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        render = np.full(h * w, np.inf)
        np.minimum.at(render, y[mask] * w + x[mask], c[mask, 2])
        observed = self.depth.ravel()
        trusted = np.isfinite(render) & np.isfinite(observed)
        if trusted.sum() < 35:
            return None
        conflict = np.maximum(0., observed[trusted] - render[trusted] - .010)
        return dict(pixels=int(trusted.sum()), conflict_rate=float(np.mean(conflict > .003)),
                    front_residual_m=float(np.minimum(conflict, .05).mean()))


def axes(axis):
    seed = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis, seed)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def upright_to(axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    cross = np.cross([0., 0., 1.], axis)
    sin_angle = np.linalg.norm(cross)
    if sin_angle < 1e-10:
        return np.eye(3) if axis[2] > 0 else np.diag([1., -1., -1.])
    return Rotation.from_rotvec(cross * (np.arctan2(sin_angle, axis[2]) / sin_angle)).as_matrix()


def estimate_supported_upright(points, profile, lateral, views):
    """Fit the pre-contact reference using its calibrated upright support plane."""
    p = cloud(points, minimum=65)
    h = p[:, 2]
    radius = float(profile.radius.max())
    if np.ptp(np.quantile(h, [.02, .98])) < .43 * profile.z[-1]:
        raise Rejected("upright reference lacks vertical surface support")
    xlo, xhi = lateral
    if not -.01 <= xlo <= xhi <= .01:
        raise Rejected("invalid lateral range for upright reference")
    starts = np.median(p[:, :2], axis=0)
    lo = np.array([xlo - .003, p[:, 1].min() - radius])
    hi = np.array([xhi + .003, p[:, 1].max() + radius])
    surface = profile.support_points(128)

    def residual(xy):
        r = np.linalg.norm(p[:, :2] - xy, axis=1)
        return profile.residual(np.c_[h, r])

    fits = []
    for dy in (-radius / 2, 0., radius / 2):
        guess = np.clip(starts + [0., dy], lo + 1e-6, hi - 1e-6)
        fit = least_squares(residual, guess, bounds=(lo, hi), loss="soft_l1", f_scale=.0025)
        d = residual(fit.x)
        coverage = float(np.mean(d < .005))
        if coverage < .84 or d.mean() > .004:
            continue
        origin = np.r_[fit.x, 0.]
        evidence = [c for v in views if (c := v.conflict(surface + origin)) is not None]
        if not evidence or any(e["conflict_rate"] > .16 for e in evidence):
            continue
        error = float(np.sqrt(np.mean(np.minimum(d, .012) ** 2)))
        fits.append((error, origin, coverage, evidence))
    if not fits:
        raise Rejected("upright reference is not consistent with depth and the calibrated support plane")
    loss, origin, coverage, evidence = min(fits, key=lambda f: f[0])
    if any(np.linalg.norm(origin - o) > .008 and err < loss + .00065 for err, o, _, _ in fits):
        raise Rejected("upright support admits more than one return location")
    axis = np.array([0., 0., 1.])
    return origin, axis, dict(error_m=loss, coverage=coverage, origin_m=origin.tolist(),
                             upright=axis.tolist(), views=evidence, support_plane_z_m=0.)


def estimate(points, profile, camera_centers, must_start_upright=False, views=()):
    p = cloud(points, minimum=65)
    center = p.mean(0)
    view = np.asarray(camera_centers, dtype=float).mean(0) - center
    if view.shape != (3,) or not np.isfinite(view).all():
        raise Rejected("invalid RGB-D view origins")
    height = profile.z[-1]
    radius = profile.radius.max()
    _, values, basis = np.linalg.svd(p - center, full_matrices=False)
    if values[1] < .045:
        raise Rejected("too little surface geometry for a round package fit")
    vertical = np.array([0., 0., 1.])
    seeds = [vertical] if must_start_upright else [*basis[:2], vertical]
    if not must_start_upright:
        seeds.extend([-seed for seed in seeds.copy()])
    fits = []
    for seed in seeds:
        u, v = axes(seed)
        observed = (p - center) @ seed
        low, high = np.quantile(observed, [.02, .98])
        if high - low < .33 * height and abs(seed @ vertical) < .90:
            continue
        retreat = view - seed * (view @ seed)
        retreat /= max(np.linalg.norm(retreat), 1e-9)

        def observation(params):
            axis = seed + params[3] * u + params[4] * v
            axis /= np.linalg.norm(axis)
            rel = p - (center + params[:3])
            h = rel @ axis
            r = np.linalg.norm(rel - h[:, None] * axis, axis=1)
            return axis, np.column_stack((h, r))

        def residual(params):
            _, coords = observation(params)
            return profile.residual(coords)

        for gap in (0., .5, 1.):
            origin = seed * (low - gap * max(0., height - (high - low))) - .38 * radius * retreat
            bound = .14 if must_start_upright else .46
            fitted = least_squares(residual, np.r_[origin, 0., 0.],
                                   bounds=(np.r_[[-.46] * 3, -bound, -bound],
                                           np.r_[[.46] * 3, bound, bound]),
                                   loss="soft_l1", f_scale=.0025, max_nfev=85)
            axis, coords = observation(fitted.x)
            d = residual(fitted.x)
            coverage = float(np.mean(d < .005))
            h_span = float(np.quantile(coords[:, 0], .98) - np.quantile(coords[:, 0], .02))
            if h_span < .43 * height or coverage < .84 or d.mean() > .004:
                continue
            origin = center + fitted.x[:3]
            # Require the partial span to explain the asymmetric shoulder/neck
            # if both possible directions otherwise explain the visible points.
            loss = float(np.sqrt(np.mean(np.minimum(d, .012) ** 2)))
            fits.append((loss, coverage, origin, axis, h_span))
    if not fits:
        raise Rejected("catalog geometry cannot explain enough measured surface")
    val = min(f[0] for f in fits)
    plausible = [f for f in fits if f[0] < val + .0012]
    surface = profile.support_points(128)
    ranked = []
    debug = []
    for loss, coverage, origin, axis, span in plausible:
        u, v = axes(axis)
        xyz = surface @ np.column_stack((u, v, axis)).T + origin
        conflicts = [x for view in views if (x := view.conflict(xyz)) is not None]
        evidence = dict(error_m=loss, coverage=coverage, measured_axis_span_m=span,
                        origin_m=origin.tolist(), upright=axis.tolist(), views=conflicts)
        debug.append(evidence)
        if views and (not conflicts or any(x["conflict_rate"] > .16 for x in conflicts)):
            continue
        penalty = max((x["front_residual_m"] for x in conflicts), default=0.)
        ranked.append((loss + penalty, origin, axis, evidence))
    if not ranked:
        raise AmbiguousFit("catalog fit would protrude into measured free space", debug)
    score, origin, axis, evidence = min(ranked, key=lambda f: f[0])
    if any(axis @ a < .96 or np.linalg.norm(origin - t) > .013
           for s, t, a, _ in ranked if s < score + .00065):
        raise AmbiguousFit("partial CAD fit has ambiguous base or upright axis", debug)
    return origin, axis, dict(evidence, evaluated_hypotheses=len(fits))
