"""Screen an open-finger end contact for a can still supported by the deck."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths, smooth_carry_timing, verify_sweep
from cherry_dense_connector29 import EDGE_STEP_RAD, JointEdgeValidator, bidirectional_joint_path, edge_samples
from dataset_station import as_array
from full_shelf_recipe_close96 import solve_palm_translation
from full_shelf_supported_transfer import staged_insertion_paths
from recovery import Rejected


def outer_end(package, height, home_x):
    axis = package[:3, 2]
    base = package[:3, 3]
    center = base + .5 * height * axis
    if abs(axis[2]) > .15 or abs(axis[0]) < .80 or abs(center[0] - home_x) < .02:
        raise Rejected("can must lie across the shelf with a distinct column correction")
    positive = (center[0] > home_x) == (axis[0] > 0.)
    return (base + height * axis, axis) if positive else (base.copy(), -axis)


def open_tip_pose(face, outward, jaw, side, yaw_deg, lift_m, *, front_m=0., downward_deg=0., roll_deg=0.,
                  standoff_m=.005):
    if not .005 <= standoff_m <= .012:
        raise ValueError("end contact stand-off is limited to five through twelve millimeters")
    towards = Rotation.from_euler("z", yaw_deg, degrees=True).apply(-outward)
    up = np.array([0., 0., 1.])
    tangent = np.cross(outward, up)
    tangent /= np.linalg.norm(tangent)
    if tangent[1] > 0.:
        tangent = -tangent
    if downward_deg:
        towards = Rotation.from_rotvec(np.deg2rad(downward_deg) * np.cross(towards, -up)).apply(towards)
    closing = np.cross(towards, up)
    closing /= np.linalg.norm(closing)
    axes = np.column_stack((np.cross(closing, towards), closing, towards))
    axes = Rotation.from_rotvec(np.deg2rad(roll_deg) * towards).as_matrix() @ axes
    # Collision STL is 110 mm from its origin; the URDF cancels 101.425
    # mm and adds 15.425 mm at the joint. The tip is 31 mm forward.
    tip = np.array([0., side * (jaw + .00685), .031])
    palm = np.eye(4)
    palm[:3, :3] = axes
    palm[:3, 3] = face + front_m * tangent + lift_m * up - standoff_m * towards - axes @ tip
    return palm, towards


class ContactGateRejected(Rejected):
    def __init__(self, reason, witness):
        super().__init__(reason)
        self.witness = witness


def check_touch(collisions, label, finger, palm_from_plan, direction_plan, *, cap=None):
    depths = []
    for collision in collisions:
        pair = {collision.link_name1, collision.link_name2}
        if pair != {label, finger}:
            raise Rejected(f"unexpected touch {sorted(pair)}")
        for c in collision.res.get_contacts():
            depth = float(c.penetration_depth)
            position = np.asarray(c.pos)
            point = palm_from_plan[:3, :3] @ position + palm_from_plan[:3, 3]
            normal = np.asarray(c.normal, dtype=float)
            alignment = abs(float(normal @ direction_plan))
            if not np.isfinite(np.r_[position, point, normal, depth]).all():
                raise Rejected("non-finite fingertip contact witness")
            witness = dict(position_plan_m=position.tolist(), position_palm_m=point.tolist(),
                           normal_plan=normal.tolist(), drive_alignment=alignment, depth_m=depth)
            if cap is not None:
                center, axis, radius = cap
                offset = position - center
                axial = float(offset @ axis)
                radial = float(np.linalg.norm(offset - axial * axis))
                witness.update(cap_axial_m=axial, cap_radius_m=radial, cap_normal_alignment=abs(float(normal @ axis)))
            if not 0. <= depth <= .00065 or not .028 <= point[2] <= .032 or alignment < .55:
                raise ContactGateRejected(f"contact outside shallow fingertip front-face gate: depth={depth * 1000:.2f} mm, "
                                          f"tip-axis coordinate={point[2] * 1000:.2f} mm, alignment={alignment:.3f}", witness)
            if cap is not None and (abs(axial) > .0025 or radial > .82 * radius):
                raise ContactGateRejected(f"first contact is outside the end disk: axial={axial * 1000:.2f} mm, "
                                          f"radius={radial * 1000:.2f} mm", witness)
            depths.append(depth)
    if collisions and not depths:
        raise Rejected("contact has no collision witness")
    return depths


def first_touches(checker, family, prefix, expected_finger, direction_plan, request, *,
                  cap_geometry=None, precontact_samples=0):
    fk = checker.pp.pinocchio_model
    frames = []
    for q in prefix:
        fk.compute_forward_kinematics(q)
        frames.append(fk.get_link_pose(checker.pp.move_group_link_id).inv().to_transformation_matrix())
    hits = []
    for pose_index, pose in enumerate(family):
        cap = None
        if cap_geometry is not None:
            height, radius, side = cap_geometry
            package = checker.scene.plan_from_slot @ pose
            axis = package[:3, 2]
            cap = package[:3, 3] + (height * axis if side > 0 else 0.), side * axis, radius
        for j, (q, palm) in enumerate(zip(prefix, frames)):
            checker.place(pose, q)
            try:
                depths = check_touch(checker.world.check_collision(request), checker.label, expected_finger,
                                     palm, direction_plan, cap=cap)
            except Rejected as exc:
                raise Rejected(f"hypothesis {pose_index}, contact sample {j}: {exc}") from exc
            if depths:
                if j <= precontact_samples:
                    raise Rejected(f"precontact adjustment already touches hypothesis {pose_index}, sample {j}")
                hits.append(dict(hypothesis=pose_index, sample=j, max_depth_m=max(depths)))
                break
        else:
            raise Rejected(f"no end contact within the approach budget for hypothesis {pose_index}")
    return hits


def check_open_route(checker, family, path, dt, entry):
    start = checker.start[checker.indices]
    padded = np.vstack((start, path, path[-1]))
    if (np.max(abs(np.diff(padded, axis=0))) / dt > .9
            or np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 > 2.5):
        raise Rejected("stitched open route exceeds joint dynamics")
    entry["approach_hypotheses"] = 0
    for pose in family:
        checker.place(pose, checker.start)
        if checker.world.check_collision():
            raise Rejected("open approach start is not clear")
        verify_sweep(checker.world, start, path, {})
        entry["approach_hypotheses"] += 1
    return path


def slow_exact_polyline(start, nodes, dt, *, budget=1200):
    """Dilate time without dropping an original waypoint or smoothing a corner."""
    knots = np.vstack((start, nodes))

    def inside_dynamics(path):
        padded = np.vstack((start, path, path[-1]))
        return (np.max(abs(np.diff(padded, axis=0))) / dt <= .9
                and np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 <= 2.5)

    for subdivisions in (1, 2, 3, 4, 6, 8, 12, 16):
        if subdivisions * len(nodes) + 1 > budget:
            break
        fraction = np.arange(1, subdivisions + 1, dtype=float) / subdivisions
        steps = knots[:-1, None] + np.diff(knots, axis=0)[:, None] * fraction[None, :, None]
        steps[:, -1] = knots[1:]
        path = np.vstack((start, steps.reshape(-1, len(start))))
        if inside_dynamics(path):
            return path, subdivisions
    # Stop at the planner's actual corners instead of blending through them.
    segments = [start[None]]
    samples = 1
    for a, b in zip(knots[:-1], knots[1:]):
        delta = float(np.max(abs(b - a)))
        ticks = max(2, int(np.ceil(max(1.875 * delta / .895, np.sqrt(5.78 * delta / 2.49)) / dt)))
        samples += ticks
        if samples > budget:
            break
        phase = np.arange(1, ticks + 1, dtype=float) / ticks
        fraction = phase**3 * (10. - 15. * phase + 6. * phase**2)
        segment = a + fraction[:, None] * (b - a)
        segment[-1] = b
        segments.append(segment)
    else:
        path = np.vstack(segments)
        if inside_dynamics(path):
            return path, "stop_at_knots"
    raise Rejected("planner polyline exceeds the checked dynamics or motion budget without corner cutting")


def exact_goal_nodes(position, goal):
    nodes = np.asarray(position, dtype=float)
    if (nodes.ndim != 2 or nodes.shape[1] != len(goal) or not len(nodes) or not np.isfinite(nodes).all()
            or np.max(abs(nodes[-1] - goal)) > .0001):
        raise Rejected("exact connector missed the measured stand-off")
    return np.vstack((nodes, goal)) if np.max(abs(nodes[-1] - goal)) > 1e-9 else nodes


def exact_joint_connector(checker, pose, target, dt, entry, *, raw=False):
    start = checker.start
    checker.place(pose, start)
    joints = checker.indices
    goal = target[joints]
    if raw:
        status, nodes = checker.pp.planner.plan(start[joints].copy(), [goal.copy()], time=3., range=.08,
                                                fixed_joints=set(), simplify=True, constraint_function=None,
                                                constraint_jacobian=None, constraint_tolerance=1e-3, verbose=False)
        entry["planner_status"] = str(status)
        if status != "Exact solution":
            raise Rejected(f"raw connector planner: {status}")
        raw_nodes = exact_goal_nodes(nodes, goal)
        entry["raw_nodes"] = raw_nodes.tolist()
        if np.max(abs(raw_nodes[0] - start[joints])) > .0001:
            raise Rejected("raw connector did not start at the measured arm configuration")
        try:
            _, samples, _, _, _ = checker.pp.TOPP(raw_nodes, dt)
            samples = exact_goal_nodes(samples, goal)
            topp_entry = entry["same_solution_topp"] = dict(samples=len(samples))
            checker.place(pose, start)
            verify_sweep(checker.world, start[joints], samples, {}, evidence=topp_entry)
        except (Rejected, RuntimeError) as exc:
            entry.setdefault("same_solution_topp", {})["reason"] = str(exc)
        else:
            topp_entry["nominal_sweep_clear"] = True
        path, subdivisions = slow_exact_polyline(start[joints], raw_nodes, dt)
        entry.update(planner_samples=len(raw_nodes), time_subdivisions=subdivisions, checked_path_samples=len(path))
        return path
    route = checker.pp.plan_qpos([target.copy()], start.copy(), time_step=dt, planning_time=3.,
                                 rrt_range=.08, simplify=True)
    entry["planner_status"] = route["status"]
    if route["status"] != "Success":
        raise Rejected(f"direct connector planner: {route['status']}")
    nodes = exact_goal_nodes(route["position"], goal)
    # Preserve the adapter's time-parameterized samples without an extra spline.
    path, subdivisions = slow_exact_polyline(start[checker.indices], nodes, dt)
    entry.update(planner_samples=len(nodes), time_subdivisions=subdivisions, checked_path_samples=len(path))
    return path


def rolled_open_route(checker, initial, family, q, dt, row, *, raw=False):
    row["open_route_attempts"] = []
    methods = ("raw_rrt_polyline",) if raw else ("joint_interpolation", "direct_exact_rrt")
    for method in methods:
        entry = dict(connector=method)
        row["open_route_attempts"].append(entry)
        try:
            if method == "joint_interpolation":
                path = smooth_carry_timing(q[checker.indices][None, :], checker.start[checker.indices], dt, 299)
            else:
                path = exact_joint_connector(checker, initial, q, dt, entry, raw=raw)
            path = check_open_route(checker, family, path, dt, entry)
        except Rejected as exc:
            entry["reason"] = str(exc)
            continue
        row["approach_hypotheses"] = entry["approach_hypotheses"]
        row["selected_connector"] = method
        return path
    raise Rejected("no checked direct connector across the pose family")


def dense_open_route(checker, initial, family, q, dt, row, limits, *, publish=None):
    start = checker.start
    joints = checker.indices
    checker.place(initial, start)
    entry = row["dense_connector"] = dict(max_joint_sample_rad=EDGE_STEP_RAD, approach_hypotheses=0,
                                          state_budget=24000, seed=29)

    def clear(arm):
        checker.world.set_qpos_all(arm)
        return not contact_depths(checker.world)

    validator = JointEdgeValidator(clear, max_queries=entry["state_budget"], seconds=180.)
    try:
        nodes = bidirectional_joint_path(start[joints], q[joints], limits, validator, seed=entry["seed"])
    finally:
        entry.update(state_checks=validator.states, edge_checks=validator.edges, blocked_edges=validator.blocked_edges)
    entry["joint_nodes_rad"] = nodes.tolist()
    timed, subdivisions = slow_exact_polyline(nodes[0], nodes[1:], dt)
    entry.update(timed_samples=len(timed), timing=subdivisions)
    probes = np.vstack([nodes[0][None], *(edge_samples(a, b) for a, b in zip(nodes[:-1], nodes[1:]))])
    entry["geometric_samples_per_hypothesis"] = len(probes)
    if publish:
        publish()
    for i, pose in enumerate(family):
        checker.place(pose, start)
        for j, arm in enumerate(probes):
            checker.world.set_qpos_all(arm)
            contacts = contact_depths(checker.world)
            if contacts:
                entry["failure"] = dict(hypothesis=i, sample=j, pairs=[dict(pair=key, depth_m=value)
                                                                       for key, value in sorted(contacts.items())])
                raise Rejected(f"dense connector blocked in pose hypothesis {i}, sample {j}")
        entry["approach_hypotheses"] += 1
        if publish and (i + 1) % 12 == 0:
            publish()
    return timed


def screen_axial_pusher(checker, initial, family, height, home, dt, *, front_arc=False,
                        staged_connector=False, rolled_connector=False, rolled_clearance=False,
                        clearance_recheck=None, compare_raw_rrt=False, dense_connector=False, progress=None):
    import mplib
    from mplib.collision_detection.fcl import CollisionRequest

    face, outward = outer_end(initial, height, home[0])
    start = checker.start.copy()
    mask = np.ones(len(start), dtype=bool)
    mask[checker.indices] = False
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
    results = dict(status="no_checked_open_finger_end_contact", candidates=[], contact_candidates=[],
                   hypotheses=len(family), end_face_shelf_m=face.tolist(), outward=outward.tolist(),
                   closure_commands=0, push_commands=0, front_arc=front_arc, staged_connector=staged_connector,
                   rolled_connector=rolled_connector, rolled_clearance=rolled_clearance,
                   clearance_recheck=clearance_recheck, compare_raw_rrt=compare_raw_rrt,
                   dense_connector=dense_connector)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    if rolled_connector:
        aisle_sign = 1. if outward[0] < 0. else -1.
        reference = [(35. * aisle_sign, 1, .008, offset, 0., 0.) for offset in (.012, .020)]
        rolled = [(35. * aisle_sign, side, .008, offset, 0., side * roll)
                  for side, offset, roll in product((1, -1), (.012, .020), (55., 85.))]
        options = rolled if rolled_clearance else reference + rolled
        if clearance_recheck is not None:
            if not rolled_clearance or not 0 <= clearance_recheck < 4:
                raise ValueError("only the four right-finger clearance stand-offs may be replayed independently")
            options = (rolled[clearance_recheck],)
    elif staged_connector:
        aisle_sign = 1. if outward[0] < 0. else -1.
        options = ((35. * aisle_sign, 1, .008, offset, 0., 0.) for offset in (.012, .020))
    elif front_arc:
        aisle_sign = 1. if outward[0] < 0. else -1.
        options = ((yaw * aisle_sign, side, .008, offset, downward, 0.)
                   for yaw, side, offset, downward in product((35., 50.), (-1, 1), (.012, .020), (0., 18.)))
    else:
        options = ((yaw, side, lift, 0., 0., 0.) for yaw, side, lift in
                   product((0., -22.5, 22.5, -45., 45.), (-1, 1), (0., .008)))
    for yaw, side, lift, front, downward, roll in options:
        finger = ("l" if side < 0 else "r") + "_gripper_finger_link"
        standoff = .012 if rolled_clearance else .005
        tip, direction = open_tip_pose(face, outward, start[checker.jaws[0 if side < 0 else 1]], side, yaw, lift,
                                       front_m=front, downward_deg=downward, roll_deg=roll, standoff_m=standoff)
        target = checker.scene.plan_from_slot @ tip
        plan_direction = checker.scene.plan_from_slot[:3, :3] @ direction
        quat = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        row = dict(finger=finger, yaw_deg=yaw, height_offset_m=lift, front_offset_m=front,
                   downward_deg=downward, roll_deg=roll, standoff_m=standoff, push_direction_shelf=direction.tolist())
        results["candidates"].append(row)
        try:
            checker.place(initial, start)
            messages = StringIO()
            with redirect_stdout(messages):
                status, q = checker.pp.IK(mplib.Pose(p=target[:3, 3], q=quat), start.copy(), mask,
                                           n_init_qpos=14, return_closest=True, verbose=True)
            row["ik"] = str(status)
            if status != "Success":
                row["collision_pairs"] = sorted({line for line in messages.getvalue().splitlines()
                                                  if line.startswith("Collision between")})[:16]
                continue
            q = np.asarray(q, dtype=float).copy()
            if np.max(abs(q[mask] - start[mask])) > .0001:
                raise Rejected("stand-off IK moved a locked joint")
            if dense_connector:
                path = dense_open_route(checker, initial, family, q, dt, row, limits,
                                        publish=(lambda: progress(results)) if progress else None)
            elif rolled_connector:
                path = rolled_open_route(checker, initial, family, q, dt, row, raw=compare_raw_rrt)
            elif staged_connector:
                row["staged_attempts"] = []
                for route, entry in staged_insertion_paths(checker, initial, q, start[checker.indices][None, :],
                                                           dt, row["staged_attempts"]):
                    try:
                        path = check_open_route(checker, family, route, dt, entry)
                    except Rejected as exc:
                        entry["reason"] = str(exc)
                        continue
                    row["approach_hypotheses"] = entry["approach_hypotheses"]
                    break
                else:
                    raise Rejected("no staged connector reaches the stand-off across the full pose family")
            else:
                path = smooth_carry_timing(q[checker.indices][None, :], start[checker.indices], dt, 299)
                path = check_open_route(checker, family, path, dt, row)
            row["approach_arm_rad"] = path.tolist()
            if progress:
                progress(results)
            prefix = [q]
            for _ in range(75 if rolled_clearance else 40):
                checker.start = q
                delta = solve_palm_translation(checker, .0002 * plan_direction, joint_step_max=.01)
                q = q.copy()
                q[checker.indices] += delta
                if np.any((q[checker.indices] < limits[:, 0]) | (q[checker.indices] > limits[:, 1])):
                    raise Rejected("short contact search exceeds arm joint limits")
                prefix.append(q)
            row["first_touches"] = first_touches(checker, family, prefix, finger, plan_direction, request)
            row["contact_search_arm_rad"] = [q[checker.indices].tolist() for q in prefix]
            results["contact_candidates"].append(len(results["candidates"]) - 1)
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(initial, start)
            if progress:
                progress(results)
    if results["contact_candidates"]:
        results["status"] = "dry_open_finger_first_contact_checked"
    if progress:
        progress(results)
    return results


def dense_standoff_route(screen):
    count = screen.get("hypotheses", 0)
    if not screen.get("dense_connector") or count <= 0:
        raise Rejected("stand-off replay requires a checked dense connector")
    eligible = [row for row in screen["candidates"]
                if row.get("dense_connector", {}).get("approach_hypotheses") == count
                and row.get("approach_arm_rad")]
    if len(eligible) != 1:
        raise Rejected("stand-off replay requires one complete all-hypothesis approach")
    path = np.asarray(eligible[0]["approach_arm_rad"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or not np.isfinite(path).all():
        raise Rejected("stand-off replay has an invalid approach path")
    # Additional time margin for the simulator's tracking, with the same geometry.
    slower = np.empty((2 * len(path) - 1, 7), dtype=float)
    slower[::2] = path
    slower[1::2] = .5 * (path[1:] + path[:-1])
    return slower
