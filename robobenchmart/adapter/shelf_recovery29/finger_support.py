"""Static precheck for righting a tilted package around its own supported rim."""

import numpy as np


class GuideContactGuard:
    """Bound a single verified support contact during a short held turn."""

    def __init__(self, guide, initial, *, exit_mode=False):
        self.guide = guide
        self.initial = dict(initial)
        self.peak = 0.
        self.missing = 0
        self.max_missing = 0
        self.trace = []
        self.exit_mode = exit_mode
        self.released = False
        self.limit = None
        if set(initial) == {guide} and np.isfinite(initial[guide]) and .0005 <= initial[guide] <= .04:
            self.limit = min(1.25 * initial[guide], initial[guide] + .006)

    def check(self, current):
        if self.limit is None:
            return "expected an existing right-guide contact and no other payload contact"
        self.trace.append(dict(guide_impulse_ns=float(current.get(self.guide, 0.)),
                               other_contacts=sorted(set(current) - {self.guide})))
        extra = sorted(set(current) - {self.guide})
        if extra:
            return f"new payload contact during supported turn: {extra}"
        impulse = float(current.get(self.guide, 0.))
        if not np.isfinite(impulse) or impulse < 0.:
            return "invalid right-guide contact impulse"
        self.peak = max(self.peak, impulse)
        if impulse > self.limit:
            return "right-guide impulse exceeded the starting-contact limit"
        if self.released and impulse >= .0005:
            self.missing = 0
            return "right guide recontacted after separation"
        self.missing = 0 if impulse >= .0005 else self.missing + 1
        self.max_missing = max(self.max_missing, self.missing)
        if self.missing >= 3:
            if not self.exit_mode:
                return "right-guide support lost for three physics substeps"
            self.released = True
        return None

    def report(self):
        return dict(guide=self.guide, initial_impulses_ns=self.initial, impulse_limit_ns=self.limit,
                    observed_peak_ns=self.peak, max_missing_substeps=self.max_missing,
                    support_present_at_end=self.missing == 0 and self.peak >= .0005,
                    guide_released=self.released, free_hold_verified=self.released and self.missing >= 20,
                    physics_trace=self.trace)


class CarriedDepartureGuard:
    def __init__(self, initial, supports, *, trace=False, witnesses_required=()):
        self.initial = dict(initial)
        self.unsupported = sorted(set(initial) - supports)
        self.missing = dict.fromkeys(initial, 0)
        self.peak = {name: list(values) for name, values in initial.items()}
        self.detached = set()
        self.trace = [] if trace else None
        self.witnesses_required = set(witnesses_required)

    def check(self, current, separation_witnesses=None):
        if self.trace is not None:
            self.trace.append(dict(current))
        for name, (impulse, depth) in current.items():
            if name not in self.initial or name in self.detached:
                return f"new or renewed payload contact: {name}"
            base_impulse, base_depth = self.initial[name]
            peak = self.peak[name]
            peak[:] = max(peak[0], impulse), max(peak[1], depth)
            if depth > base_depth + .0001 or impulse > 1.25 * base_impulse + .0005:
                return f"existing payload contact intensified: {name}"
        for name in self.initial:
            clear = name not in current and (name not in self.witnesses_required
                                             or (separation_witnesses or {}).get(name, False))
            self.missing[name] = self.missing[name] + 1 if clear else 0
            if self.missing[name] >= 3:
                self.detached.add(name)
        return None

    def report(self):
        result = dict(starting_impulse_and_depth=self.initial, peaks_impulse_and_depth=self.peak,
                      separated=sorted(self.detached), starting_non_support_contacts=self.unsupported,
                      free_at_end=self.detached == set(self.initial),
                      witnesses_required=sorted(self.witnesses_required))
        if self.trace is not None:
            result["substep_contacts"] = self.trace
        return result


def bottom_rim_support(center, axis, height, radius, fixtures, *, uncertainty_m=.006):
    """Use the whole bottom disk when ruling out contact with an exact support box."""
    center, axis = np.asarray(center, float), np.asarray(axis, float)
    if (center.shape != (3,) or axis.shape != (3,) or not np.isfinite(center).all()
            or not np.isclose(np.linalg.norm(axis), 1., atol=.001) or min(height, radius, uncertainty_m) <= 0.):
        raise ValueError("invalid observed package shape or support uncertainty")
    base = center - .5 * height * axis
    rows = []
    for part in fixtures:
        if not part["name"].startswith(("feed_level_dock_", "feed_ramp_")):
            continue
        for box in part["boxes"]:
            basis, half, xyz = (np.asarray(box[k], float) for k in ("basis", "half", "center"))
            top = xyz + basis[:, 2] * half[2]
            local = (base - top) @ basis
            projected_axis = axis @ basis
            extent = radius * np.sqrt(np.maximum(0., 1. - projected_axis**2))
            lower_gap = float(local[2] - extent[2])
            footprint = np.maximum(abs(local[:2]) - extent[:2] - half[:2], 0.)
            plane_possible = abs(local[2]) <= extent[2] + uncertainty_m
            in_footprint = bool(np.all(footprint <= uncertainty_m))
            rows.append(dict(surface=part["name"], minimum_bottom_plane_gap_m=lower_gap,
                             footprint_distance_m=float(np.linalg.norm(footprint)),
                             support_not_excluded=bool(plane_possible and in_footprint)))
    if not rows:
        return dict(status="support_geometry_missing", motion_authorized=False)
    available = any(r["support_not_excluded"] for r in rows)
    return dict(status="bottom_rim_support_requires_verification" if available else "bottom_rim_support_excluded",
                bottom_center_slot_m=base.tolist(), visual_tolerance_m=uncertainty_m, support_boxes=rows,
                motion_authorized=False)


def top_faces(fixtures, prefixes):
    for part in fixtures:
        if part["name"].startswith(prefixes):
            for box in part["boxes"]:
                basis, half, xyz = (np.asarray(box[k], float) for k in ("basis", "half", "center"))
                if basis[2, 2] > .9:
                    yield part["name"], xyz + basis[:, 2] * half[2], basis, half[:2]


def low_rim(pose, radius, top, basis, half):
    up = pose[:3, 2]
    normal = basis[:, 2]
    radial = normal - up * (normal @ up)
    point = pose[:3, 3] - radius * radial / max(np.linalg.norm(radial), 1e-12)
    slot = (point - top) @ basis
    return float(slot[2]), bool(np.all(np.abs(slot[:2]) <= half + .001))


def guide_turn_prefix(scene, pose, model, fixtures, *, relief_slot_m=None, allow_outboard_relief=False,
                      prelift_m=0.):
    """Check a short righting rotation, optionally moving its pivot off the guide."""
    from scipy.spatial.transform import Rotation

    from payload_geometry import support_only

    relief = np.zeros(3) if relief_slot_m is None else np.asarray(relief_slot_m, dtype=float)
    if not 0. <= prelift_m <= .004:
        raise ValueError("guide lead lift is limited to four millimeters")
    x_limit = .0008 if allow_outboard_relief else 0.
    if (relief.shape != (3,) or not np.isfinite(relief).all() or np.linalg.norm(relief) > .0015
            or relief[0] > x_limit or relief[2] < 0. or relief[1] != 0.):
        raise ValueError("guide relief exceeds the bounded upward and cross-lane offsets")
    initial = scene.contacts(pose)
    if not support_only(initial):
        return dict(status="initial_non_support_overlap", contacts=initial, motion_authorized=False)
    up = pose[:3, 2]
    axis = np.cross(up, [0., 0., 1.])
    if np.linalg.norm(axis) < 1e-6:
        return dict(status="no_defined_righting_axis", motion_authorized=False)
    axis /= np.linalg.norm(axis)
    base = pose[:3, 3]
    center = base + .5 * model.z[-1] * up
    cloud = model.support_points(128) @ pose[:3, :3].T + base
    dock_faces = list(top_faces(fixtures, ("feed_level_dock_",)))
    faces = list(top_faces(fixtures, ("cola_guide_right_dock_",)))
    trials = []
    for guide, top, basis, half in faces:
        local = (cloud - top) @ basis
        footprint = np.all(abs(local[:, :2]) <= half + .001, axis=1)
        near = np.flatnonzero((abs(local[:, 2]) <= .0015) & footprint)
        if not len(near):
            gap = float(np.min(abs(local[footprint, 2]))) if footprint.any() else None
            trials.append(dict(status="no_visually_supported_pivot", guide=guide, nearest_surface_gap_m=gap))
            continue
        pick = [near[np.argmin(abs(local[near, 2]))], near[np.argmin(local[near, 1])],
                near[np.argmax(local[near, 1])]]
        for j in dict.fromkeys(pick):
            anchor = top + basis[:, :2] @ np.clip(local[j, :2], -half, half)
            report = dict(guide=guide, anchor_slot_m=anchor.tolist(), source_surface_gap_m=float(local[j, 2]),
                          initial_gravity_torque_per_kg=float(np.cross(center-anchor, [0., 0., -9.81]) @ axis))
            trials.append(report)
            active = {c["obstacle"]: c["depth_m"] for c in initial}
            lead = np.array([0., 0., prelift_m])
            lead_pose = pose.copy()
            if prelift_m:
                for height in np.linspace(0., prelift_m, int(np.ceil(prelift_m / .0005)) + 1)[1:]:
                    lead_pose[:3, 3] = base + [0., 0., height]
                    contacts = scene.contacts(lead_pose)
                    bad = [c for c in contacts if c["depth_m"] is None or c["obstacle"] not in active
                           or c["depth_m"] > active[c["obstacle"]] + .0001]
                    if bad:
                        report.update(status="guide_lead_blocked", lift_m=float(height), contacts=bad)
                        break
                    active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
                if "status" in report:
                    continue
                report["lead_pose_slot"] = lead_pose.tolist()
            samples = []
            for angle in np.arange(.5, 6.01, .5):
                rot = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
                moving_anchor = anchor + lead + relief * min(angle / 3., 1.)
                shifted = pose.copy()
                shifted[:3, :3] = rot @ pose[:3, :3]
                shifted[:3, 3] = moving_anchor + rot @ (base - anchor)
                contacts = scene.contacts(shifted)
                bad = [c for c in contacts if c["depth_m"] is None or c["obstacle"] not in active
                       or c["depth_m"] > active[c["obstacle"]] + .0001]
                if bad:
                    report.update(status="turn_prefix_blocked", angle_deg=float(angle), contacts=bad)
                    break
                active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
                rotated_center = moving_anchor + rot @ (center - anchor)
                rim = [dict(surface=name, gap_m=gap, within_face=onface)
                       for name, p, r, h in dock_faces
                       for gap, onface in [low_rim(shifted, float(model.radius[0]), p, r, h)]]
                samples.append(dict(angle_deg=float(angle), pose_slot=shifted.tolist(), dock_rim=rim,
                                    gravity_torque_per_kg=float(
                                        np.cross(rotated_center-moving_anchor, [0., 0., -9.81]) @ axis)))
            else:
                report.update(status="nominal_supported_turn_prefix", angle_deg=6.)
            report["samples"] = samples
    found = any(row["status"] == "nominal_supported_turn_prefix" for row in trials)
    return dict(status="nominal_supported_turn_found" if found else "no_nominal_supported_turn",
                initial=initial, relief_slot_m=relief.tolist(), prelift_m=prelift_m, trials=trials,
                motion_authorized=False)


def screen_side_to_bottom(scene, pose, model, fixtures):
    """Audit a short stationary side-contact transition, not an applied force."""
    from scipy.spatial.transform import Rotation

    from payload_geometry import support_only

    known_support = list(top_faces(fixtures, ("feed_level_dock_", "feed_ramp_")))
    usable_faces = list(top_faces(fixtures, ("cola_guide_right_dock_", "feed_level_dock_", "feed_ramp_")))
    if not known_support or not usable_faces:
        return dict(status="registered_support_missing", motion_authorized=False)
    initial = scene.contacts(pose)
    if not support_only(initial):
        return dict(status="initial_target_collision_unresolved", initial=initial, motion_authorized=False)

    cloud = model.support_points(96) @ pose[:3, :3].T + pose[:3, 3]
    axis = pose[:3, 2]
    cross = np.cross(axis, [0., 0., 1.])
    if np.linalg.norm(cross) <= 1e-7:
        return dict(status="no_short_righting_axis", motion_authorized=False)
    direction = cross / np.linalg.norm(cross)
    max_angle = min(24., float(np.rad2deg(np.arccos(np.clip(axis[2], -1., 1.)))))
    rim_radius = float(model.radius[0])
    checked = []
    for name, top, basis, half in usable_faces:
        pts = (cloud - top) @ basis
        in_patch = (abs(pts[:, 2]) <= .006) & np.all(abs(pts[:, :2]) <= half + .001, axis=1)
        ids = np.flatnonzero(in_patch)
        if not len(ids):
            checked.append(dict(side_surface=name, status="no_visual_body_patch_at_face"))
            continue
        # Choose the closest point and the two ends of the visible support patch.
        ids = list(dict.fromkeys([ids[np.argmin(abs(pts[ids, 2]))],
                                  ids[np.argmin(pts[ids, 1])], ids[np.argmax(pts[ids, 1])]]))
        for pick in ids:
            anchor = top + basis[:, :2] @ np.clip(pts[pick, :2], -half, half)
            row = dict(side_surface=name, body_patch_gap_m=float(pts[pick, 2]), anchor_slot_m=anchor.tolist())
            active = {c["obstacle"]: c["depth_m"] for c in initial}
            best = None
            steps = int(np.ceil(max_angle / .5))
            for angle in np.linspace(0., max_angle, steps + 1)[1:]:
                rot = Rotation.from_rotvec(direction * np.deg2rad(angle)).as_matrix()
                current = pose.copy()
                current[:3, :3] = rot @ pose[:3, :3]
                current[:3, 3] = anchor + rot @ (pose[:3, 3] - anchor)
                gaps = [(name, *low_rim(current, rim_radius, top, basis, half))
                        for name, top, basis, half in known_support]
                near = [r for r in gaps if r[2] and -.0005 <= r[1] <= .0015]
                on_face = [r for r in gaps if r[2]]
                if on_face:
                    gap = min(on_face, key=lambda r: abs(r[1]))
                    if best is None or abs(gap[1]) < abs(best[1]):
                        best = gap
                collisions = scene.contacts(current)
                forbidden = [c for c in collisions if not (
                    c["depth_m"] is not None and (
                        (c["obstacle"] in active and c["depth_m"] <= active[c["obstacle"]] + .0001)
                        or (any(c["obstacle"] == candidate[0] for candidate in near) and c["depth_m"] <= .0005)))]
                if forbidden:
                    row.update(status="new_or_increased_contact", rotation_deg=float(angle), contacts=forbidden)
                    break
                active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in collisions
                          if c["obstacle"] in active}
                if near:
                    row.update(status="nominal_toe_transition", rotation_deg=float(angle),
                               approach_to_support=near, nominal_pose_slot=current.tolist())
                    break
            else:
                row.update(status="toe_not_at_support", rotation_deg=max_angle)
            row["nearest_registered_bottom_gap"] = best
            checked.append(row)
    possible = any(r["status"] == "nominal_toe_transition" for r in checked)
    return dict(status="sampled_toe_transition_found" if possible else "no_sampled_toe_transition",
                initial_collisions=initial, trials=checked, robot_path_checked=False,
                friction_and_load_checked=False, motion_authorized=False)
