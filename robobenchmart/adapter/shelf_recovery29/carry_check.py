"""Check lift and extraction of the visual catalog proxy in the original shelf."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import as_array
from pregrasp_check import load_planner, stretch
from radial_pose import DepthView, RadialProfile, upright_to
from recovery import Rejected


FINGERS = ["l_gripper_finger_link", "r_gripper_finger_link"]


def contact_depths(world):
    from mplib.collision_detection.fcl import CollisionRequest

    found = {}
    for result in world.check_collision(CollisionRequest(num_max_contacts=16, enable_contact=True)):
        pair = tuple(sorted((result.link_name1, result.link_name2)))
        depths = [float(c.penetration_depth) for c in result.res.get_contacts()]
        if not depths or not np.isfinite(depths).all() or min(depths) < 0.:
            raise Rejected("indeterminate payload contact")
        found[pair] = max(found.get(pair, 0.), max(depths))
    return found


def verify_sweep(world, start, path, initial, *, strict_departures=(), persistent_support=(),
                 terminal_departures=(), evidence=None):
    terminal_departures = set(terminal_departures)
    if (terminal_departures - initial.keys() or terminal_departures - set(strict_departures)
            or terminal_departures & set(persistent_support)):
        raise ValueError("terminal departures must be named initial supports with strict depth checking")
    previous = np.vstack((start, path[:-1]))
    probes = np.stack(((previous + path) * .5, path), axis=1).reshape(-1, 7)
    limits = dict(initial)
    if evidence is not None:
        evidence.update(probes=len(probes), initial_contacts=[
            dict(pair=pair, depth_m=depth) for pair, depth in sorted(initial.items())
        ], failure=None, sampled=0)
    for i, q in enumerate(probes):
        world.set_qpos_all(q)
        current = contact_depths(world)
        for pair, depth in current.items():
            tolerance = 1e-6 if pair in strict_departures else .0001
            if pair not in limits:
                reason = "renewed_contact" if pair in initial else "new_contact"
            elif depth > limits[pair] + tolerance:
                reason = "support_contact_increased"
            elif i >= len(probes) // 2 and pair not in persistent_support and pair not in terminal_departures:
                reason = "support_not_clear_by_midpoint"
            else:
                reason = None
            if evidence is not None:
                evidence["sampled"] = i + 1
            if reason:
                if evidence is not None:
                    evidence["failure"] = dict(
                        reason=reason, sample=i, pair=pair, depth_m=depth,
                        previous_limit_m=limits.get(pair), initial_depth_m=initial.get(pair),
                    )
                raise Rejected(f"payload sweep step {i}: new or non-separating contact {pair} ({depth:.4f} m)")
        limits = {pair: min(depth, current[pair]) for pair, depth in limits.items() if pair in current}
        if evidence is not None:
            evidence["sampled"] = i + 1
    if terminal_departures & limits.keys():
        pair = sorted(terminal_departures & limits.keys())[0]
        if evidence is not None:
            evidence["failure"] = dict(reason="support_not_clear_at_end", sample=len(probes) - 1,
                                       pair=pair, depth_m=current[pair], previous_limit_m=limits[pair],
                                       initial_depth_m=initial[pair])
        raise Rejected(f"payload sweep reached end still touching initial support {pair}")
    return len(probes)


def pivot_samples(nodes, angles, axis, lever):
    """Interpolate object-center translations and rotate the wrist about that center."""
    if len(angles) != len(nodes):
        raise ValueError("pitch schedule does not match the carry waypoints")
    axis, lever = np.asarray(axis, dtype=float), np.asarray(lever, dtype=float)
    if (not np.isfinite(lever).all() or not np.isclose(np.linalg.norm(axis), 1., atol=.001)
            or not np.isfinite(angles).all() or np.max(np.abs(angles), initial=0.) > np.deg2rad(24.)):
        raise ValueError("invalid or unbounded carry pitch")
    start = np.zeros(3)
    a0 = 0.
    for end, a1 in zip(nodes, angles):
        a_arc = abs(a1 - a0)
        travel = np.linalg.norm(end - start) + a_arc * np.linalg.norm(lever)
        n = max(2, int(np.ceil(travel / .008)), int(np.ceil(a_arc / np.deg2rad(3.))))
        for t in np.linspace(0., 1., n + 1)[1:]:
            r = Rotation.from_rotvec(axis * (a0 + (a1 - a0) * t))
            yield start + (end - start) * t + r.apply(lever) - lever, r
        start, a0 = end, a1


def retime_carry_edges(nodes, start, dt, budget):
    """Rest-to-rest timing on each joint edge without rounding the bends."""
    nodes = np.asarray(nodes, dtype=float)
    start = np.asarray(start, dtype=float)
    if (nodes.ndim != 2 or not len(nodes) or nodes.shape[1] != 7 or start.shape != (7,)
            or not np.isfinite(nodes).all() or not np.isfinite(start).all()
            or not np.isfinite(dt) or dt <= 0. or not isinstance(budget, int) or budget < 1):
        raise ValueError("invalid fixed-edge carry timing request")
    points = [start]
    for endpoint in nodes:
        base = points[-1]
        delta = endpoint - base
        span = float(np.max(abs(delta)))
        if span < 1e-12:
            continue
        seconds = max(1.875 * span / .895, np.sqrt(5.774 * span / 2.49))
        count = max(2, int(np.ceil(seconds / dt)))
        if len(points) + count - 1 > budget:
            raise Rejected("fixed-edge carry timing exceeds the tick budget")
        t = np.linspace(0., 1., count + 1)[1:]
        blend = t**3 * (10. - 15. * t + 6. * t**2)
        points.extend(base + blend[:, None] * delta)
        points[-1] = endpoint
    if len(points) < 2:
        raise Rejected("fixed-edge carry does not move")
    return np.asarray(points[1:])


def smooth_carry_timing(nodes, start, dt, budget, *, accept_path=None):
    """Retime an IK path with bounded joint interpolation and zero end speeds."""
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

    q = np.vstack((start, nodes))
    lengths = np.maximum(np.max(abs(np.diff(q, axis=0)), axis=1), .001)
    diagnostics = []
    for exponent in (1., .75, .5):
        knots = np.r_[0., np.cumsum(lengths**exponent)]
        knots /= knots[-1]
        slopes = PchipInterpolator(knots, q, axis=0).derivative()(knots)
        slopes[[0, -1]] = 0.
        spline = CubicHermiteSpline(knots, q, slopes, axis=0)
        a, b, c, _ = spline.c
        h = np.diff(knots)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = np.where(abs(a) > 1e-14, -b / (3. * a), 0.)
        local = np.clip(roots, 0., h)
        peak_speed = max(np.max(abs(c)), np.max(abs(3. * a * h**2 + 2. * b * h + c)),
                         np.max(abs(3. * a * local**2 + 2. * b * local + c)))
        peak_accel = max(np.max(abs(2. * b)), np.max(abs(6. * a * h + 2. * b)))
        ticks = max(2, int(np.ceil(max(peak_speed / .895, np.sqrt(peak_accel / 2.49)) / dt)))
        diagnostics.append(ticks)
        if ticks > budget:
            continue
        t = np.linspace(0., 1., ticks + 1)
        path = spline(t)
        linear = np.stack([np.interp(t, knots, joint) for joint in q.T], axis=1)
        if np.max(abs(path - linear)) > .012:
            continue
        padded = np.vstack((path[:1], path, path[-1:]))
        if (np.max(abs(np.diff(padded, axis=0))) / dt <= .9
                and np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 <= 2.5):
            if accept_path is None or accept_path(path[1:], f"cubic_{exponent}"):
                return path[1:]
    # Keep the exact IK polyline when its corners cannot be smoothed within
    # the deviation limit. The quintic ends every subsegment at rest.
    stopped = []
    for a, b in zip(q[:-1], q[1:]):
        delta = np.max(abs(b - a))
        if delta <= 1e-10:
            continue
        ticks = max(2, int(np.ceil(max(1.875 * delta / .895, np.sqrt(5.78 * delta / 2.49)) / dt)))
        t = np.arange(1, ticks + 1, dtype=float) / ticks
        blend = t**3 * (10. - 15. * t + 6. * t**2)
        stopped.extend(a + blend[:, None] * (b - a))
    if 1 <= len(stopped) <= budget:
        path = np.asarray(stopped)
        padded = np.vstack((start, start, path, path[-1:]))
        if (np.max(abs(np.diff(padded, axis=0))) / dt <= .9
                and np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 <= 2.5):
            if accept_path is None or accept_path(path, "exact_polyline"):
                return path
    raise Rejected(f"smoothed carry needs cubic ticks {diagnostics} or {len(stopped)} exact-polyline ticks "
                   f"within budget {budget} at dt={dt:.4f}; max IK joint step {lengths.max():.4f} rad")


def point_segment(b, planner, full, pose, displacement, initial, via=(), *, pivot=None):
    import mplib

    pp = planner.planner
    world = pp.planning_world
    indices = pp.move_group_joint_indices
    mask = np.ones(len(full), dtype=bool)
    mask[indices] = False
    nodes = (*via, displacement)
    pitched = pivot is not None
    if pivot is None:
        pivot = (np.zeros(len(nodes)), np.array([1., 0., 0.]), np.zeros(3))
    offsets = list(pivot_samples(nodes, *pivot))
    start_rotation = Rotation.from_quat(np.asarray(pose.q)[[1, 2, 3, 0]])
    current = full.copy()
    positions = []
    acm = world.get_allowed_collision_matrix()
    for pair in initial:
        acm.set_entry(*pair, True)
    try:
        for i, (offset, rotation) in enumerate(offsets, 1):
            p = np.asarray(pose.p) + offset
            q_goal = (rotation * start_rotation).as_quat()[[3, 0, 1, 2]]
            goal = mplib.Pose(p=p, q=q_goal)
            diagnostics = StringIO()
            with redirect_stdout(diagnostics):
                status, q = pp.IK(goal, current.copy(), mask, n_init_qpos=8, return_closest=True, verbose=True)
            if status != "Success" or np.max(np.abs(q[indices] - current[indices])) > .23:
                collisions = sorted({s for s in diagnostics.getvalue().splitlines() if s.startswith("Collision between")})
                raise Rejected(f"carry IK {i}/{len(offsets)}: {status}; {collisions}")
            current = np.asarray(q, dtype=float)
            pp.pinocchio_model.compute_forward_kinematics(current)
            verified = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
            if goal.distance(verified) > .003:
                raise Rejected(f"carry pose error at point {i}/{len(offsets)}")
            positions.append(current[indices])
    finally:
        for pair in initial:
            acm.set_entry(*pair, False)
    dt = float(b.control_timestep)
    path = (smooth_carry_timing(np.asarray(positions), full[indices], dt, 300) if pitched else
            stretch(np.asarray(positions), full[indices], dt, budget=300))
    samples = verify_sweep(world, full[indices], path, initial)
    return current, path, samples


def admit_payload(world, planner, frame, label, item, full, model, fit, payload_surface, close_frame,
                  resting_gates):
    import mplib
    from mplib.collision_detection.fcl import FCLObject

    pp = planner.planner
    fit_pose = np.eye(4)
    fit_pose[:3, :3] = upright_to(fit["after"]["upright"])
    origin = np.asarray(fit["after"]["origin_m"])
    axis = fit_pose[:3, 2]
    with np.load(payload_surface, allow_pickle=False) as data:
        points = data["points_slot_m"]
    with np.load(close_frame, allow_pickle=False) as obs:
        views = [
            DepthView.measured(obs[c + "_depth_m"], obs[c + "_intrinsic_cv"],
                               np.linalg.solve(obs[c + "_world_from_camera_cv"], frame))
            for c in ("head", "wrist")
        ]
    surface = model.support_points(96) @ fit_pose[:3, :3].T
    choices = []
    for delta in product((0., -.002, .002, -.004, .004), repeat=3):
        distance = np.linalg.norm(delta)
        if distance > .005:
            continue
        position = origin + delta
        rel = points - position
        h = rel @ axis
        r = np.linalg.norm(rel - h[:, None] * axis, axis=1)
        d = model.residual(np.c_[h, r])
        loss = float(np.sqrt(np.mean(np.minimum(d, .012) ** 2)))
        if loss > fit["after"]["error_m"] + .0008 or np.mean(d < .005) < .92:
            continue
        conflicts = [v.conflict(surface + position) for v in views]
        if any(report is not None and report["conflict_rate"] > .16 for report in conflicts):
            continue
        choices.append((loss + .1 * distance, loss, position, delta))
    q = Rotation.from_matrix(frame[:3, :3] @ fit_pose[:3, :3]).as_quat()
    blocked = []
    shapes, offsets = item.shapes, item.shape_poses
    for _, loss, position, delta in sorted(choices, key=lambda choice: choice[0]):
        p = frame[:3, :3] @ position + frame[:3, 3]
        vision_pose = planner.world_from_plan.inv() * mplib.Pose(p=p, q=q[[3, 0, 1, 2]])
        if world.is_object_attached(label):
            world.detach_object(label, False)
        # The catalog supplies geometry. The observed shape is registered without
        # reading the simulator actor's ground-truth transform.
        world.add_object(FCLObject(label, vision_pose, shapes, offsets))
        world.set_qpos_all(full[pp.move_group_joint_indices])
        world.attach_object(label, pp.robot.get_name(), pp.move_group_link_id, FINGERS)
        initial = contact_depths(world)
        bad = []
        for pair, depth in initial.items():
            others = [name for name in pair if name != label]
            other = others[0] if len(others) == 1 else ""
            face = any(key in other for key in ("mixed_shelf", "feed_", "cola_guide_"))
            confirmed_gate = other.rpartition("_")[0] in resting_gates
            if label not in pair or not other or depth > .003 or not (face or confirmed_gate):
                bad.append(dict(pair=pair, depth_m=depth))
        if bad:
            blocked.append(dict(delta_m=delta, contacts=bad))
            continue
        fit_pose[:3, 3] = position
        return fit_pose, initial, dict(delta_m=delta, error_m=loss, tested=len(blocked) + 1)
    raise Rejected(f"no RGB-D-consistent nonpenetrating payload pose (blocked {len(blocked)}): {blocked[:4]}")


def build_extraction(env, target, frame, fit, asset, frozen_file, payload_surface, close_frame,
                     resting_gates=(), virtual_grasp_q=None, *, cola_pivot_preview=False, calibrated_mesh=None):
    from dsynth.planning.utils import get_fcl_object_name

    if fit["method"] != "partial_catalog_surface_with_free_space":
        raise Rejected("carry requires a depth-verified catalog pose")
    b = env.unwrapped
    planner = load_planner(env, frozen_file)
    pp = planner.planner
    world = pp.planning_world
    label = get_fcl_object_name(target)
    item = world.get_object(label)
    if item is None:
        raise Rejected("target catalog collision geometry is missing")
    full = as_array(b.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    model = RadialProfile.from_glb(asset)
    if virtual_grasp_q is not None:
        closed = np.asarray(virtual_grasp_q, dtype=float).copy()
        if closed.shape != full.shape or not np.isfinite(closed).all():
            raise Rejected("predicted terminal grasp configuration is invalid")
        names = [joint.name for joint in b.agent.robot.get_active_joints()][4:]
        fingers = [names.index(name) for name in ("l_gripper_finger_joint", "r_gripper_finger_joint")]
        # Conservative initial jaw sweep: retain a small margin above the
        # measured catalog radius until real finger position is available.
        closed[fingers] = np.minimum(full[fingers], fit["radius_m"] + .002)
        full = closed
        pp.robot.set_qpos(full, True)
    if calibrated_mesh is not None:
        if not cola_pivot_preview or virtual_grasp_q is not None:
            raise Rejected("calibrated mesh path is limited to the measured-grasp cola preview")
        fit_pose, initial, admission = attach_calibrated_bottle(
            planner, frame, label, item, full, calibrated_mesh, resting_gates)
    else:
        fit_pose, initial, admission = admit_payload(world, planner, frame, label, item, full, model,
                                                    fit, payload_surface, close_frame, resting_gates)
    if cola_pivot_preview:
        if virtual_grasp_q is not None:
            raise Rejected("cola pivot preview needs the measured closed grasp")
        uncertainty = None
        if calibrated_mesh is not None:
            def uncertainty(path):
                return verify_prefix_envelope(planner, frame, label, item, full, fit_pose, model, path, resting_gates)

        return preview_cola_pivot(b, planner, frame, full, model, fit_pose, initial, admission,
                                  verify_prefix=uncertainty)
    return plan_egress(b, planner, frame, full, model, fit_pose, initial, admission, fit["landing_origin_m"][0])


def attach_calibrated_bottle(planner, frame, label, item, full, report, resting_gates):
    if (report["status"] != "mesh_depth_diagnostic_supported" or not report["optimizer_success"]
            or report["measured_depth_pixel_center_offset_px"] != .5):
        raise Rejected("calibrated held mesh did not pass independent image-ray holdouts")
    for name in ("head", "wrist"):
        row = report["new_holdout"][name]
        if (row["total"] < 10 or row["inliers_5mm"] < .85 * row["total"]
                or row["p50_m"] is None or row["p50_m"] > .0015):
            raise Rejected(f"insufficient calibrated held rays in {name}")
    pose = np.asarray(report["slot_pose"], dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0., 0., 0., 1.])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
            or np.linalg.det(pose[:3, :3]) < .999999):
        raise Rejected("invalid calibrated pose transform")
    initial = bind_visual_pose(planner, frame, label, item, full, pose, resting_gates)
    return pose, initial, dict(method="calibrated_raw_depth_mesh", tested=1, delta_m=[0., 0., 0.],
                               heldout=report["new_holdout"],
                               measured_initial_contacts=[dict(pair=p, depth_m=d) for p, d in initial.items()])


def bind_visual_pose(planner, frame, label, item, full, pose, resting_gates):
    import mplib
    from mplib.collision_detection.fcl import FCLObject

    local = np.linalg.solve(planner.world_from_plan.to_transformation_matrix(), frame) @ pose
    q = Rotation.from_matrix(local[:3, :3]).as_quat()[[3, 0, 1, 2]]
    pp = planner.planner
    world = pp.planning_world
    if world.is_object_attached(label):
        world.detach_object(label, False)
    world.add_object(FCLObject(label, mplib.Pose(p=local[:3, 3], q=q), item.shapes, item.shape_poses))
    pp.robot.set_qpos(full, True)
    world.set_qpos_all(full[pp.move_group_joint_indices])
    world.attach_object(label, pp.robot.get_name(), pp.move_group_link_id, FINGERS)
    initial = contact_depths(world)
    for pair, depth in initial.items():
        other = next((name for name in pair if name != label), "")
        if (label not in pair or depth > .003 or not (any(k in other for k in ("mixed_shelf", "feed_", "cola_guide_"))
                or other.rpartition("_")[0] in resting_gates)):
            raise Rejected(f"calibrated pose starts in unadmitted contact: {pair} at {depth:.6f} m")
    return initial


def verify_prefix_envelope(planner, frame, label, item, full, pose, model, path, resting_gates):
    """Sample vision-pose perturbations, not simulator actor poses."""
    pp = planner.planner
    center = pose[:3, 3] + .5 * model.z[-1] * pose[:3, 2]
    offsets = []
    for dim in range(3):
        for sign in (-1., 1.):
            offsets.append((sign * .0008 * np.eye(3)[dim], np.zeros(3)))
    for dim in (1, 2):
        for sign in (-1., 1.):
            offsets.append((np.zeros(3), sign * np.deg2rad(.3) * np.eye(3)[dim]))
    checks = []
    try:
        for shift, tilt in offsets:
            r = Rotation.from_rotvec(tilt)
            other = pose.copy()
            other[:3, :3] = r.as_matrix() @ pose[:3, :3]
            other[:3, 3] = center + shift + r.apply(pose[:3, 3] - center)
            probe = dict(translation_slot_m=shift.tolist(), turn_slot_deg=np.rad2deg(tilt).tolist())
            checks.append(probe)
            try:
                contacts = bind_visual_pose(planner, frame, label, item, full, other, resting_gates)
                count = verify_sweep(pp.planning_world, full[pp.move_group_joint_indices], path, contacts)
            except Rejected as error:
                probe.update(status="rejected", reason=str(error))
            else:
                probe.update(status="passed", swept_samples=count)
    finally:
        bind_visual_pose(planner, frame, label, item, full, pose, resting_gates)
    return dict(passed=all(p["status"] == "passed" for p in checks), samples=checks)


def preview_cola_pivot(b, planner, frame, full, model, fit_pose, initial, admission, *, verify_prefix=None):
    """Dry-run rotation during the first separating motion, not after it."""
    pp = planner.planner
    plan_from_slot = np.linalg.solve(planner.world_from_plan.to_transformation_matrix(), frame)
    basis = plan_from_slot[:3, :3]
    pp.pinocchio_model.compute_forward_kinematics(full)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    start_center = fit_pose[:3, 3] + fit_pose[:3, 2] * model.z[-1] / 2.
    center = basis @ start_center + plan_from_slot[:3, 3]
    initial_lever = np.asarray(palm.p) - center
    y_and_z = ((0., 0.), (-.0015, 0.), (0., -.0015))
    rotations = ((2, -4.), (2, 4.), (1, -4.), (1, 4.))
    prefix = []
    for (dx, dy), (dim, angle) in product(y_and_z, rotations):
        first = np.array([dx, dy, np.sqrt(.006**2 - dx**2 - dy**2)])
        trial = dict(move_slot_m=first.tolist(), axis_slot=np.eye(3)[dim].tolist(), degrees=angle)
        prefix.append(trial)
        try:
            clear_q, clear_path, clear_count = point_segment(
                b, planner, full, palm, basis @ first, initial,
                pivot=([np.deg2rad(angle)], basis[:, dim], initial_lever))
        except Rejected as error:
            trial.update(status="rejected", reason=str(error))
            continue
        if verify_prefix is not None:
            envelope = verify_prefix(clear_path)
            trial["uncertainty_envelope"] = envelope
            if not envelope["passed"]:
                trial.update(status="nominal_only", reason="pose perturbation introduced contact")
                continue
        trial.update(status="verified", swept_samples=clear_count)
        prefix_rot = Rotation.from_rotvec(np.eye(3)[dim] * np.deg2rad(angle))
        break
    else:
        return dict(status="cola_pivot_preview_rejected", failed_phase="six_mm_rotating_support_escape",
                    visual_start_center_slot_m=start_center.tolist(), visual_start_pose_slot=fit_pose.tolist(),
                    prefix_trials=prefix,
                    collision_consistent_pose=admission, trials=[])
    pp.pinocchio_model.compute_forward_kinematics(clear_q)
    cleared = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    center = basis @ (start_center + first) + plan_from_slot[:3, 3]
    lever = np.asarray(cleared.p) - center
    shifts = ([-.005, 0., .006], [-.015, -.009, .021], [-.032, -.020, .049])
    via = tuple(basis @ knot for knot in shifts[:-1])
    requested = basis @ shifts[-1]
    trials = []
    for kind, dim, angle in (("keep_attitude", 2, 0.), ("yaw", 2, -9.), ("yaw", 2, 9.),
                             ("pitch_ends", 1, -12.), ("pitch_ends", 1, 12.)):
        r = dict(rotation=kind, degrees=angle)
        trials.append(r)
        try:
            lifted, path, samples = point_segment(
                b, planner, clear_q, cleared, requested, {}, via,
                pivot=(np.deg2rad([angle * .4, angle, angle]), basis[:, dim], lever))
        except Rejected as error:
            r.update(status="rejected", failed_phase="turn_and_lane_correction", reason=str(error))
            continue
        pp.pinocchio_model.compute_forward_kinematics(lifted)
        raised = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
        rotation = Rotation.from_rotvec(np.eye(3)[dim] * np.deg2rad(angle))
        surface = model.support_points() @ fit_pose[:3, :3].T + fit_pose[:3, 3]
        last = (rotation * prefix_rot).apply(surface - start_center) + start_center + first + shifts[-1]
        dist = max(.12, float(last[:, 1].max()) + .025)
        if dist > .30:
            r.update(status="rejected", failed_phase="withdrawal", reason="withdrawal travel exceeds bound")
            continue
        try:
            _, exit_path, exit_samples = point_segment(b, planner, lifted, raised, basis @ [0., -dist, 0.], {})
        except Rejected as error:
            r.update(status="rejected", failed_phase="withdrawal", reason=str(error))
            continue
        r.update(status="preview_verified", pivot_samples=samples, exit_samples=exit_samples,
                 withdraw_m=dist, turn_path=path.tolist(), withdraw_path=exit_path.tolist())
        break
    return dict(status="cola_pivot_preview_verified" if any(r["status"] == "preview_verified" for r in trials)
                else "cola_pivot_preview_rejected", first_six_mm_sweep=clear_count,
                first_six_mm_path=clear_path.tolist(), prefix_trials=prefix,
                visual_start_center_slot_m=start_center.tolist(), visual_start_pose_slot=fit_pose.tolist(),
                collision_consistent_pose=admission, trials=trials,
                scope="measured visual payload and joints; no held motion was executed")


def plan_egress(b, planner, frame, full, model, fit_pose, initial, admission, landing_x, *, shifts=None,
                reverse_slot=None, avoid_gate=False, high_clearance=False, pitched_clearance=False):
    pp = planner.planner
    pp.pinocchio_model.compute_forward_kinematics(full)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    slot_from_plan = np.linalg.inv(frame) @ planner.world_from_plan.to_transformation_matrix()
    plan_from_slot_rot = slot_from_plan[:3, :3].T
    points = model.support_points() @ fit_pose[:3, :3].T + fit_pose[:3, 3]
    rejected = []
    # When the bottle falls across columns, move its center toward the original
    # lane before lifting or withdrawing across the neighboring stock.
    center_x = fit_pose[0, 3] + .5 * model.z[-1] * fit_pose[0, 2]
    toward_lane = np.sign(landing_x - center_x)
    # Initial contact is checked over the complete egress, including its
    # corners. No exception is granted to the neighboring bottle or the hand.
    clearances = (
        ((.008, .001, .004), (.008, .001, .025)),
        ((.006, .002, .007), (.006, .002, .032)),
        ((.010, .003, .004), (.010, .003, .030)),
        ((.005, .000, .009), (.012, .000, .027)),
    )
    # Do not cross the neighboring lane diagonally on the way out. Clear it
    # laterally at the raised height, before the independently checked exit.
    candidates = [
        (.052, .001, .035, clearances[0]),
        (.066, .002, .037, clearances[1]),
        (.075, .000, .044, clearances[3]),
    ]
    if shifts is not None:
        candidates = [(shift, depth, height, tuple((x * shift / .052, y, z) for x, y, z in knots))
                      for shift, (depth, height, knots) in zip(shifts, [c[1:] for c in candidates])]
    retreats = [np.zeros(3)]
    if reverse_slot is not None:
        direction = np.asarray(reverse_slot, dtype=float)
        if (direction.shape != (3,) or not np.isfinite(direction).all()
                or not np.isclose(np.linalg.norm(direction), 1., atol=.001)
                or direction[1] >= -.20 or direction[2] <= .15):
            raise Rejected("reverse entry must move outward and up")
        retreats = [direction * d for d in (.006, .012, .018)]
    if avoid_gate:
        if reverse_slot is None:
            raise Rejected("gate bypass requires the verified short reverse-entry direction")
        retreats = retreats[:1]
        # Break the lateral move before the left pad reaches the stop. Start
        # moving toward the aisle only after shifting away from the adjacent can.
        candidates = [
            (.030, -.028, .038, ((.005, .001, .006), (.005, .001, .026),
                                  (.012, -.006, .030), (.012, -.028, .033))),
            (.030, -.025, .037, ((.005, .001, .006), (.005, .001, .026),
                                  (.016, .001, .030), (.016, -.025, .034))),
            (.034, -.036, .039, ((.005, .001, .006), (.005, .001, .026),
                                  (.014, -.004, .028), (.014, -.036, .036))),
        ]
        if high_clearance:
            candidates = [
                (.030, -.036, h, ((.005, .001, .006), (.005, .001, .026),
                                  (.016, .001, .030), (.016, .001, h), (.016, -.036, h)))
                for h in (.055, .080, .105)
            ]
    pitches = [0.]
    if pitched_clearance:
        if not avoid_gate or not high_clearance:
            raise Rejected("pitched clearance requires the short reverse and high clearance route")
        candidates = [
            (.030, -.036, h, ((.005, .001, .006), (.005, .001, .026),
                              (.016, .001, .030), (.016, .001, .030), (.016, .001, h), (.016, -.036, h)))
            for h in (.102, .110)
        ]
        pitches = [12., 18., 23.]
    for retreat, (shift_m, backward, up, knots), pitch in product(retreats, candidates, pitches):
        lateral = float(toward_lane * shift_m)
        displacement_slot = retreat + [lateral, backward, up]
        via_slot = ([retreat] if reverse_slot is not None else []) + [
            retreat + [toward_lane * x, y, z] for x, y, z in knots
        ]
        displacement = plan_from_slot_rot @ displacement_slot
        via = tuple(plan_from_slot_rot @ point for point in via_slot)
        pivot = None
        held_y_max = float(points[:, 1].max())
        if pitch:
            center_slot = fit_pose[:3, 3] + model.z[-1] / 2. * fit_pose[:3, 2]
            center_plan = plan_from_slot_rot @ (center_slot - slot_from_plan[:3, 3])
            # The existing short reverse, rise and lane correction remain
            # unchanged. Pitch in place at the duplicate knot that follows them.
            angles = np.deg2rad([0.] * 4 + [pitch] * (len(via) + 1 - 4))
            pivot = (angles, plan_from_slot_rot[:, 0], np.asarray(palm.p) - center_plan)
            rotated = Rotation.from_euler("x", pitch, degrees=True).apply(points - center_slot) + center_slot
            held_y_max = float(rotated[:, 1].max())
        try:
            lift_q, lift_path, lift_samples = point_segment(b, planner, full, palm, displacement, initial, via,
                                                          pivot=pivot)
            pp.pinocchio_model.compute_forward_kinematics(lift_q)
            shifted = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
            extra = max(0., .035 - up)
            if extra > 0.:
                lift_q, rise_path, rise_samples = point_segment(
                    b, planner, lift_q, shifted, plan_from_slot_rot @ [0., 0., extra], {})
                # Both segments are timed from rest. Preserve that boundary in
                # the sent control sequence as well.
                lift_path = np.vstack((lift_path, lift_path[-1:], rise_path))
                lift_samples += rise_samples + 2
            raised = pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
            withdraw_dist = max(.12, held_y_max + displacement_slot[1] + .025)
            if withdraw_dist > .30:
                raise Rejected("payload cannot clear the shelf within the verified travel")
            _, withdraw, withdraw_samples = point_segment(
                b, planner, lift_q, raised, plan_from_slot_rot @ [0., -withdraw_dist, 0.], {})
        except (Rejected, ValueError) as error:
            rejected.append(dict(lift_m=up, lateral_m=lateral, outward_before_withdraw_m=-float(displacement_slot[1]),
                                 reverse_entry_m=retreat.tolist(), pitch_about_payload_deg=pitch,
                                 waypoints_slot_m=[p.tolist() for p in via_slot],
                                 detail=str(error)))
            continue
        return dict(status="extraction_path_validated", lift_path=lift_path.tolist(),
                    withdraw_path=withdraw.tolist(), lift_m=float(displacement_slot[2]) + extra,
                    lateral_m=float(displacement_slot[0]),
                    outward_before_withdraw_m=-float(displacement_slot[1]),
                    gate_bypass=avoid_gate,
                    high_clearance=high_clearance,
                    pitch_about_payload_deg=pitch,
                    reverse_entry_m=retreat.tolist(), waypoints_slot_m=[p.tolist() for p in via_slot],
                    withdraw_m=withdraw_dist, lift_samples=lift_samples, withdraw_samples=withdraw_samples,
                    collision_consistent_pose=admission,
                    initial_contacts=[dict(pair=p, depth_m=d) for p, d in initial.items()],
                    rejected=rejected)
    return dict(status="extraction_rejected", collision_consistent_pose=admission, rejected=rejected)
