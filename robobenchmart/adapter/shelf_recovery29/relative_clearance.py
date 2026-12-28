"""Same-frame visibility and a nominal simultaneous-separation screen."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from clearance_audit import pivot_contact_audit
from payload_geometry import support_only


def staged_translation_audit(scene, pose, lane_shifts, lifts, *, retreat_m=.03):
    """Screen the ordered slot-axis translations without resetting contact allowances."""
    initial = scene.contacts(pose)
    if not support_only(initial):
        return dict(status="initial_overlap", initial=initial, routes=[], motion_authorized=False)
    support = {c["obstacle"]: c["depth_m"] for c in initial}
    routes = []
    for dy, dz in product(lane_shifts, lifts):
        route = dict(lane_shift_m=dy, lift_m=dz, retreat_m=retreat_m)
        routes.append(route)
        segments = (
            ("lane_shift", [0., 0., 0.], [0., dy, 0.]),
            ("lift", [0., dy, 0.], [0., dy, dz]),
            ("retreat", [0., dy, dz], [0., dy - retreat_m, dz]),
        )
        active = support.copy()
        samples = 0
        for phase, start, stop in segments:
            start, stop = np.asarray(start), np.asarray(stop)
            count = max(2, int(np.ceil(np.linalg.norm(stop - start) / .0005)))
            for step in range(1, count + 1):
                delta = start + (stop - start) * (step / count)
                candidate = pose.copy()
                candidate[:3, 3] += delta
                samples += 1
                contacts = scene.contacts(candidate)
                bad = [c for c in contacts
                       if (c["obstacle"] not in active or c["depth_m"] is None
                           or c["depth_m"] > active[c["obstacle"]] + .0001
                           or phase == "retreat" or (phase == "lift" and 2 * step >= count))]
                if bad:
                    route.update(status="rejected", phase=phase, offset_slot_m=delta.tolist(),
                                 contacts=bad, samples=samples)
                    break
                active = {c["obstacle"]: min(active[c["obstacle"]], c["depth_m"]) for c in contacts}
            if "status" in route:
                break
        else:
            route.update(status="geometry_clear", samples=samples)
    return dict(status="sampled_payload_only", initial=initial, routes=routes, motion_authorized=False)


def nearest_witnesses(scene, pose, labels=None):
    import mplib
    from mplib.collision_detection.fcl import DistanceRequest, FCLObject, distance

    matrix = scene.plan_from_slot @ pose
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]]
    body = FCLObject(scene.label, mplib.Pose(p=matrix[:3, 3], q=q), scene.shapes, scene.offsets)
    request = DistanceRequest(enable_nearest_points=True)
    slot_from_plan = np.linalg.inv(scene.plan_from_slot)
    witnesses = []
    for name, obstacle in scene.obstacles:
        if labels is None:
            if "food." not in name and "cola_gate_" not in name:
                continue
        elif name not in labels:
            continue
        result = distance(body, obstacle, request)
        gap = float(result.min_distance)
        first = np.asarray(result.nearest_points, dtype=float)
        if first.shape == (3,):
            reverse = distance(obstacle, body, request)
            second = np.asarray(reverse.nearest_points, dtype=float)
            points = np.stack((first, second)) if second.shape == (3,) else np.empty((0, 3))
        else:
            points = first
        usable = (np.isfinite(gap) and gap > 0. and points.shape == (2, 3) and np.isfinite(points).all()
                  and abs(np.linalg.norm(points[0] - points[1]) - gap) <= .00003)
        slot_points = points @ slot_from_plan[:3, :3].T + slot_from_plan[:3, 3] if usable else None
        witnesses.append(dict(obstacle=name, gap_m=gap if np.isfinite(gap) else None,
                              closest_slot_m=slot_points.tolist() if usable else None))
    return sorted(witnesses, key=lambda r: -np.inf if r["gap_m"] is None else r["gap_m"])


def depth_visibility(points, camera_from_slot, k, depth):
    p = points @ camera_from_slot[:3, :3].T + camera_from_slot[:3, 3]
    status = []
    pixels = []
    for xyz in p:
        if xyz[2] <= .08:
            status.append(dict(status="behind_or_too_near"))
            pixels.append(None)
            continue
        exact = (k @ xyz)[:2] / xyz[2]
        x, y = np.floor(exact).astype(int)
        pixels.append(exact)
        if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
            status.append(dict(status="outside"))
            continue
        measured = float(depth[y, x])
        if not np.isfinite(measured) or measured <= .08:
            status.append(dict(status="depth_missing"))
            continue
        ahead = xyz[2] - measured
        kind = "occluded" if ahead > .003 else "depth_consistent" if abs(ahead) <= .003 else "unmatched"
        status.append(dict(status=kind, pixel_xy=[int(x), int(y)], predicted_m=float(xyz[2]),
                           measured_m=measured, predicted_minus_measured_m=float(ahead)))
    separation = float(np.linalg.norm(np.subtract(*pixels))) if all(x is not None for x in pixels) else None
    return dict(surfaces=status, separation_px=separation,
                two_surface_rays_resolved=bool(separation is not None and separation >= 2.
                                               and all(s["status"] == "depth_consistent" for s in status)))


def sprite_front_lane_pixels(points, rgb, tolerance):
    """Select the green front neighbor in the calibrated aisle-side region, not actor IDs."""
    import cv2

    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lower = np.array([.090, .015, .025]) - tolerance
    upper = np.array([.258, .132, .275]) + tolerance
    in_lane = np.all((points >= lower) & (points <= upper), axis=1)
    return in_lane & (hsv[:, 0] >= 32) & (hsv[:, 0] <= 99) & (hsv[:, 1] >= 65) & (hsv[:, 2] >= 30)


def static_head_pair_motion(before, after, frame, payload_start, model, palette):
    """Measure both objects with same-time pairs from the fixed head views."""
    from closure_tracking import match_pair, match_region_pair, track_rigid_pair

    local = np.linalg.inv(frame)
    up = payload_start[:3, 2]
    center = payload_start[:3, 3] + .5 * model.z[-1] * up
    cameras = ("head", "right_head")
    own = [match_pair(before, after, cam, local, model, center, up, palette,
                      dense=True, subpixel=True) for cam in cameras]
    other = [match_region_pair(before, after, cam, local, sprite_front_lane_pixels,
                               dense=True, subpixel=True) for cam in cameras]

    def estimate(parts, nominal_center=None):
        source, dest = (np.concatenate([part[i] for part in parts]) for i in (0, 1))
        support = {cam: part[2] for cam, part in zip(cameras, parts)}
        center_of_interest = nominal_center if nominal_center is not None else (
            np.median(source, axis=0) if len(source) else np.zeros(3))
        report = track_rigid_pair(source, dest, center_of_interest)
        report["view_support"] = support
        if report["status"] == "pair_matched":
            r, t = report.pop("R"), report.pop("t")
            report.update(rotation=r.tolist(), translation_m=t.tolist(),
                          center_before_m=center_of_interest.tolist(),
                          center_shift_slot_m=(r @ center_of_interest + t - center_of_interest).tolist(),
                          independent_head_views=sum(row["matched"] >= 6 for row in support.values()))
        return report

    return dict(target=estimate(own, center), front_neighbor=estimate(other), used_simulator_pose=False)


def separating_twist(witnesses, center, radius, budget=.003):
    rows = []
    for w in witnesses:
        own, other = np.asarray(w["closest_slot_m"])
        normal = (own - other) / w["gap_m"]
        rows.append(np.r_[normal, np.cross(own - center, normal) / radius])
    jac = np.asarray(rows)
    # Motion coordinates are metres; angular coordinates are scaled by the
    # furthest point, so the L1 budget also bounds point displacement.
    inequalities = np.vstack((np.c_[-jac, jac, np.ones(len(jac))], np.r_[np.ones(12), 0.]))
    bounds = [(0., None)] * 12 + [(None, None)]
    bounds[8] = (0., 0.)  # No downward translation.
    solved = linprog(np.r_[np.zeros(12), -1.], A_ub=inequalities, b_ub=np.r_[np.zeros(len(jac)), budget],
                     bounds=bounds, method="highs")
    if not solved.success:
        return None
    motion = solved.x[:6] - solved.x[6:12]
    return motion[:3], motion[3:] / radius, float(solved.x[-1])


def inspect_relative_clearance(scene, frame, fit_pose, model, texture, out, resting_gates):
    best = texture.get("best")
    if best is None:
        return dict(status="texture_pose_not_observed", motion_authorized=False)
    pose = np.asarray(fit_pose).copy()
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", best["degrees"], degrees=True).as_matrix()
    witnesses = nearest_witnesses(scene, pose)
    close = [w for w in witnesses if w["gap_m"] is None or w["gap_m"] < .0045]
    with np.load(out / "relative_gap_rgbd.npz", allow_pickle=False) as obs:
        for witness in close:
            if witness["closest_slot_m"] is None:
                continue
            points = np.asarray(witness["closest_slot_m"], dtype=float)
            witness["raw_depth"] = {}
            for c in ("head", "right_head", "wrist"):
                mount = obs[c + "_world_from_camera_cv"]
                witness["raw_depth"][c] = depth_visibility(
                    points, np.linalg.solve(mount, frame), obs[c + "_intrinsic_cv"], obs[c + "_depth_m"])
    staged = staged_translation_audit(scene, pose, (-.003, -.002, -.001, .001, .002, .003),
                                      (.005, .01, .02, .03))
    report = dict(fitted_roll_deg=best["degrees"], nearest_witnesses=close, motion_authorized=False,
                  staged_translation=staged)
    if not close or any(w["closest_slot_m"] is None for w in close):
        return dict(report, status="unresolved_collision_witnesses")
    center = pose[:3, 3] + .5 * model.z[-1] * pose[:3, 2]
    radius = float(np.hypot(model.radius.max(), model.z[-1] / 2.))
    result = separating_twist(close, center, radius)
    if result is None:
        return dict(report, status="no_nominal_common_separation")
    movement, rotation_vector, slope = result
    angle = float(np.linalg.norm(rotation_vector))
    axis = rotation_vector / angle if angle > 1e-8 else np.array([0., 1., 0.])
    request = dict(move_slot_m=movement.tolist(), axis_slot=axis.tolist(), degrees=float(np.rad2deg(angle)))
    sweep = pivot_contact_audit(scene, pose, center, [request], resting_gates)
    end = pose.copy()
    rotate = Rotation.from_rotvec(rotation_vector)
    end[:3, :3] = rotate.as_matrix() @ pose[:3, :3]
    end[:3, 3] = center + movement + rotate.apply(pose[:3, 3] - center)
    final = {r["obstacle"]: r["gap_m"] for r in nearest_witnesses(scene, end, {c["obstacle"] for c in close})}
    gains = {w["obstacle"]: (None if final[w["obstacle"]] is None else final[w["obstacle"]] - w["gap_m"])
             for w in close}
    clear = (sweep.get("trials", [{}])[0].get("status") == "geometry_clear"
             and all(g is not None and g > 0. for g in gains.values()))
    return dict(report, status="nominal_common_separation_found" if clear else "nominal_separation_rejected",
                predicted_min_gain_m=slope, candidate=request, exact_endpoint_gains_m=gains,
                nominal_payload_sweep=sweep, co_visible_witness_pairs=[
                    w["obstacle"] for w in close if any(v["two_surface_rays_resolved"]
                                                        for v in w["raw_depth"].values())])
