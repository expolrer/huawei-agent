"""Check a soda-bottle righting sweep, then optionally try its first supported turn."""

import json
from heapq import heappop, heappush
from itertools import islice, product

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_supported_roll29 import (screen_support_rise, supported_roll_commands, track_through_closure,
                                      tracked_package, upright_angle)
from dataset_station import capture
from full_shelf_contact_bump96 import detect_grasp_target
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import points_and_pixels, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_supported_roll_arm96 import check_support_envelope, lateral_pose_variant, roll_arm_path, slot_geometry
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from supported_can_roll96 import supported_poses


def righting_path(package, surface, floor):
    path = np.asarray([q for q, _ in supported_poses(package, surface, floor, 1, rolling_contact=True,
                                                    max_step_deg=.20)])
    if not 5 <= len(path) <= 501 or upright_angle(path[-1]) > .05:
        raise Rejected("rolling support did not reach an upright bottle pose")
    return path


def shelf_yaw_pose(package, height, x_mm, yaw_half_degrees, outward_mm=0):
    rot = Rotation.from_euler("z", .5 * yaw_half_degrees, degrees=True).as_matrix()
    pivot = package[:3, 3] + .40 * height * package[:3, 2]
    pose = package.copy()
    pose[:3, :3] = rot @ package[:3, :3]
    pose[:3, 3] = pivot + rot @ (package[:3, 3] - pivot) + np.array([.001 * x_mm, -.001 * outward_mm, 0.])
    return pose


def aisle_yaw_path(package, height):
    if not np.isfinite(height) or not .20 <= height <= .35 or not 80. <= upright_angle(package) <= 100.:
        raise Rejected("aisle staging requires a catalog soda bottle lying close to horizontal")
    return np.array([shelf_yaw_pose(package, height, 0, step) for step in range(71)])


def aisle_route(clear, report, *, max_outward_mm=0, goal_test=None, clearance_budget=2600):
    """Search the support plane with at most 40 mm of inboard travel."""
    start = (0, 0, 0) if max_outward_mm else (0, 0)
    states = {start: (0., None)}
    tested = {}
    blocked = []
    queue = [(0., start)]
    goal = None
    moves = ((4, 0), (0, 5), (-4, 0), (0, -5))
    if max_outward_mm:
        moves = tuple((*d, 0) for d in moves) + ((0, 0, 4), (0, 0, -4))
    goal_test = goal_test or (lambda node: node[1] == 70)

    def edge(a, b):
        length = max(abs(x - y) for x, y in zip(a, b))
        return [tuple(map(int, x)) for x in np.rint(np.linspace(a, b, length + 1))[1:]]

    def available(node):
        if node not in tested:
            if len(tested) >= clearance_budget:
                return False
            verdict = clear(node)
            tested[node] = verdict is None
            if verdict is not None and len(blocked) < 12:
                blocked.append(dict(x_mm=node[0], yaw_deg=node[1] * .5, reason=verdict,
                                    outward_mm=node[2] if max_outward_mm else 0))
        return tested[node]

    if not available(start):
        report.update(states_checked=1, first_rejected=blocked)
        return None
    while queue:
        cost, node = heappop(queue)
        if cost != states[node][0]:
            continue
        if goal_test(node):
            goal = node
            break
        for step in moves:
            dx, da = step[:2]
            nxt = tuple(x + d for x, d in zip(node, step))
            if not 0 <= nxt[0] <= 40 or not 0 <= nxt[1] <= 70:
                continue
            if max_outward_mm and not 0 <= nxt[2] <= max_outward_mm:
                continue
            candidate_cost = cost + abs(dx) + .18 * np.deg2rad(.5 * abs(da)) * 1000 + abs(sum(step[2:]))
            if candidate_cost >= states.get(nxt, (np.inf, None))[0] or not all(available(k) for k in edge(node, nxt)):
                continue
            states[nxt] = (candidate_cost, node)
            heappush(queue, (candidate_cost, nxt))
    report.update(states_checked=len(tested), states_blocked=sum(not x for x in tested.values()),
                  first_rejected=blocked, reached_search_budget=len(tested) >= clearance_budget)
    if goal is None:
        return None
    coarse = [goal]
    while states[coarse[-1]][1] is not None:
        coarse.append(states[coarse[-1]][1])
    coarse.reverse()
    report["selected_nodes_x_mm_yaw_deg_outward_mm"] = [
        [n[0], n[1] * .5, n[2] if max_outward_mm else 0] for n in coarse]
    path = [start]
    for a, b in zip(coarse[:-1], coarse[1:]):
        path.extend(edge(a, b))
    return path


def refit_support_plane(path, surface, floor):
    initial = path[0]
    error = float(floor - (surface @ initial[2, :3] + initial[2, 3]).min())
    if not 0. <= error <= .002:
        raise Rejected("support plane refit requires a measured undershoot no larger than 2 mm")
    fraction = np.linspace(0., 1., len(path))
    corrected = path.copy()
    corrected[:, 2, 3] += error * fraction**3 * (10. - 15. * fraction + 6. * fraction**2)
    return corrected, error


def collision_support_points(scene):
    points = []
    for shape, offset in zip(scene.shapes, scene.offsets, strict=True):
        if hasattr(shape, "get_collision_geometry"):
            shape = shape.get_collision_geometry()
        if hasattr(shape, "get_vertices"):
            vertices = np.asarray(shape.get_vertices(), dtype=float)
        elif type(shape).__name__ == "Box":
            vertices = np.asarray(list(product((-.5, .5), repeat=3))) * np.asarray(shape.side)
        else:
            raise Rejected(f"unsupported collision support geometry: {type(shape).__name__}")
        pose = offset.to_transformation_matrix()
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
            raise Rejected("collision hull has no finite support points")
        points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
    if not points:
        raise Rejected("no collision hulls for shelf support")
    return np.vstack(points)


def local_righting_paths(pose, hull, floor, height):
    # Keep the measured start and lift only enough to preserve its deck clearance.
    prefix = list(islice(supported_poses(pose, hull, floor, 1, rolling_contact=True, max_step_deg=.25), 13))
    for yaw in (0., 2., -2.):
        path = [pose.copy()]
        for i, (pitch, _) in enumerate(prefix[1:], 1):
            turn = shelf_yaw_pose(pitch, height, 0, 2. * yaw * i / 12.)
            dz = float((hull @ pitch[2, :3]).min() - (hull @ turn[2, :3]).min())
            turn[2, 3] += dz
            path.append(turn)
        yield yaw, np.asarray(path)


def reviewed_contact_prefix(path):
    rotation = Rotation.from_matrix(path[:, :3, :3] @ path[0, :3, :3].T).magnitude()
    travel = np.linalg.norm(path[:, :3, 3] - path[0, :3, 3], axis=1)
    exceeds = np.flatnonzero((rotation > np.deg2rad(1.25)) | (travel > .009))
    return path[:exceeds[0]] if len(exceeds) else path


def screen_measured_righting(checker, pose, model, cell):
    hull = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    bounds = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    result = dict(status="no_checked_local_righting_path", arm_commands=0, candidates=[])
    for yaw, path in local_righting_paths(pose, hull, cell.floor, model.z[-1]):
        row = dict(yaw_deg=yaw, pitch_change_deg=upright_angle(pose) - upright_angle(path[-1]),
                   payload={}, geometry_checked=False)
        result["candidates"].append(row)
        if len(path) != 13 or not check_payload_path(checker, pose, path, hull, bounds, row["payload"],
                                                     independently_check=catalog, take_witness=True,
                                                     deck_faces_only=True, deck_plane_uncertainty=True):
            continue
        def screen(candidate, proxy, record):
            checker.place(pose, checker.start)
            arm = roll_arm_path(checker, pose, candidate, checker.start.copy(), hull, bounds,
                                transport=True, samples_per_segment=16, smooth_segments=True,
                                local_ik=True, contact_proxy_m=proxy)
            record["arm"] = arm
            if arm["status"] == "roll_arm_geometry_checked":
                joints = np.asarray(arm["arm_path_rad"], dtype=float)
                require_arm_frames(checker, joints[0], joints[1:], record)
                record["geometry_checked"] = True

        try:
            screen(path[[0, 4, 8, 12]], 0., row)
            if row["geometry_checked"]:
                result["status"] = "dry_local_righting_paths_checked"
        except Rejected as exc:
            row["reason"] = str(exc)
        prefix = reviewed_contact_prefix(path)
        if not row["geometry_checked"] and len(prefix) > 1:
            short = row["reviewed_contact_prefix"] = dict(geometry_checked=False, samples=len(prefix),
                                                         pitch_deg=upright_angle(pose) - upright_angle(prefix[-1]))
            try:
                screen(prefix[[0, len(prefix) // 2, len(prefix) - 1]], .00030, short)
            except Rejected as exc:
                short["reason"] = str(exc)
            if short["geometry_checked"] and result["status"] == "no_checked_local_righting_path":
                result["status"] = "only_reviewed_short_contact_prefix_checked"
    return result


def reproduce_third_advance(pose, height, advance, proof):
    ref = np.asarray(proof["pose_shelf"])
    center = (pose - ref)[:3, 3] + .5 * height * (pose - ref)[:3, 2]
    angle = Rotation.from_matrix(pose[:3, :3] @ ref[:3, :3].T).magnitude()
    if (np.linalg.norm(advance - proof["advance_m"]) > .00025 or np.linalg.norm(center) > .0004
            or angle > np.deg2rad(.5)):
        raise Rejected("the freshly observed third advance and bottle pose did not reproduce the dry receipt")


def recertify_first_righting(checker, pose, model, cell, advance, proof, report):
    reproduce_third_advance(pose, model.z[-1], advance, proof)
    hull = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    bounds = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    _, path = next(local_righting_paths(pose, hull, cell.floor, model.z[-1]))
    path = path[:5]
    pitch = upright_angle(pose) - upright_angle(path[-1])
    report["planned_righting_deg"] = pitch
    if len(path) != 5 or not .9 <= pitch <= 1.05:
        raise Rejected("first righting pulse is outside the reviewed one-degree window")
    if not check_payload_path(checker, pose, path, hull, bounds, report["payload"],
                              independently_check=catalog, take_witness=True, deck_faces_only=True,
                              deck_plane_uncertainty=True):
        raise Rejected(report["payload"]["reason"])
    checker.place(pose, checker.start)
    checked = roll_arm_path(checker, pose, path[[0, 4]], checker.start.copy(), hull, bounds,
                            transport=True, samples_per_segment=16, smooth_segments=True,
                            local_ik=True, contact_proxy_m=0.)
    report["arm"] = checked
    if checked["status"] != "roll_arm_geometry_checked" or checked["proxy_samples"]:
        raise Rejected(checked.get("reason", "first righting arm did not meet strict geometry"))
    arm = np.asarray(checked["arm_path_rad"], dtype=float)
    if arm.shape != (2, 7) or np.max(abs(arm - proof["first_two_arms"])) > .002:
        raise Rejected("the new first righting arm branch is outside the reviewed joint neighborhood")
    require_arm_frames(checker, arm[0], arm[1:], report)
    return checked, pitch, path[2]


def blocked_contacts(scene, pose, *, sample_limit=12):
    import mplib
    from mplib.collision_detection.fcl import FCLObject, collide

    plan = scene.plan_from_slot @ pose
    rotation = Rotation.from_matrix(plan[:3, :3]).as_quat()[[3, 0, 1, 2]]
    proxy = FCLObject(scene.label, mplib.Pose(p=plan[:3, 3], q=rotation), scene.shapes, scene.offsets)
    shelf_from_plan = np.linalg.inv(scene.plan_from_slot)
    out = []
    for name, obstacle in scene.obstacles:
        result = collide(proxy, obstacle, scene.request)
        for hit in result.get_contacts() if result.is_collision() else ():
            point = shelf_from_plan[:3, :3] @ np.asarray(hit.pos) + shelf_from_plan[:3, 3]
            normal = shelf_from_plan[:3, :3] @ np.asarray(hit.normal)
            depth = float(hit.penetration_depth)
            if np.isfinite(depth) and np.isfinite(point).all() and np.isfinite(normal).all():
                out.append(dict(obstacle=name, depth_m=depth, point_shelf_m=point.tolist(),
                                normal_shelf=normal.tolist()))
    return sorted(out, key=lambda hit: -hit["depth_m"])[:sample_limit]


def verify_deck_faces(contacts, floor, *, flat_mesh_witness=None):
    for hit in contacts:
        if hit["depth_m"] <= 1e-6:
            continue
        if (abs(hit["normal_shelf"][2]) < .85 or abs(hit["point_shelf_m"][2] - floor) > .003):
            if flat_mesh_witness is not None and flat_mesh_witness(hit):
                continue
            raise Rejected("shelf contact is outside the permitted load-bearing deck face")


def check_payload_path(checker, package, path, surface, limits, report, *, independently_check=None,
                       take_witness=False, deck_faces_only=False, flat_mesh_witness=None,
                       deck_plane_uncertainty=False, support_check=None):
    report.setdefault("payload_hypotheses_checked", 0)
    if deck_plane_uncertainty and not deck_faces_only:
        raise ValueError("planar uncertainty requires independent load-bearing face checks")
    offsets = ((0., 0.), (-.001, 0.), (.001, 0.))
    if deck_plane_uncertainty:
        offsets += ((0., -.001), (0., .001))
    support_check = support_check or (lambda pose, skin: check_support_envelope(pose, skin, limits))
    for i, nominal in enumerate(path):
        for delta, depth in offsets:
            try:
                pose = lateral_pose_variant(nominal, package, delta, transport=not deck_plane_uncertainty)
                pose[1, 3] += depth
                margin = support_check(pose, surface)
                if independently_check is not None:
                    margin = min(margin, support_check(pose, independently_check))
                hits = slot_geometry(checker, pose)
                if deck_faces_only and hits:
                    witnesses = blocked_contacts(checker.scene, pose, sample_limit=None)
                    if not witnesses:
                        raise Rejected("shelf support has no readable contact location or normal")
                    verify_deck_faces(witnesses, limits[0], flat_mesh_witness=flat_mesh_witness)
            except Rejected as exc:
                report.update(blocked_pose=i, blocked_offset_m=delta, reason=str(exc))
                if deck_plane_uncertainty:
                    report["blocked_offset_xy_m"] = [delta, depth]
                if take_witness:
                    report["blocked_fcl_contacts"] = blocked_contacts(checker.scene, pose)
                return False
            report["payload_hypotheses_checked"] += 1
            report["min_support_to_edge_m"] = min(report.get("min_support_to_edge_m", np.inf), margin)
    return True


def plan_tilted_aisle(checker, package, surface, height, limits, report):
    floor, low, _ = limits
    phases = report["tilt_branches"] = []
    prefix = []
    checked_prefix = 0
    for pos, _ in islice(supported_poses(package, surface, floor, 1, rolling_contact=True, max_step_deg=.25), 37):
        row = dict(payload_hypotheses_checked=0)
        if not check_payload_path(checker, package, [pos], surface, limits, row, deck_faces_only=True,
                                  take_witness=True):
            report["first_rejected_pitch_pose"] = dict(row, path_index=len(prefix))
            break
        prefix.append(pos)
        checked_prefix += row["payload_hypotheses_checked"]
        if len(prefix) - 1 not in (12, 24, 36):
            continue
        base = prefix[-1]
        branch = dict(pitch_change_deg=upright_angle(package) - upright_angle(base))
        phases.append(branch)

        def clear(node):
            candidate = shelf_yaw_pose(base, height, *node)
            trial = dict(payload_hypotheses_checked=0)
            return None if check_payload_path(checker, package, [candidate], surface, limits, trial,
                                              deck_faces_only=True) else trial["reason"]

        def goal(node):
            if node[1] < 20:
                return False
            candidate = shelf_yaw_pose(base, height, *node)
            shoulder_y = candidate[1, 3] + .90 * height * candidate[1, 2]
            return bool(low[1] - shoulder_y >= .012)

        result = aisle_route(clear, branch, max_outward_mm=16, goal_test=goal)
        if result is not None:
            report.update(pitch_prefix_hypotheses_checked=checked_prefix, planned_aisle_yaw_deg=result[-1][1] * .5,
                          selected_aisle_pitch_deg=branch["pitch_change_deg"])
            return np.array([*prefix, *(shelf_yaw_pose(base, height, *node) for node in result[1:])])
    report["pitch_prefix_hypotheses_checked"] = checked_prefix
    raise Rejected("no clearance-checked aisle staging route from the tested supported pitch bands")


def refresh_trimmed_grasp(guard, checker, frame, model, held, colors, held_grip, out, report):
    from full_shelf_recipe_close96 import measure_stationary_trim

    variants = np.array([held.copy() for _ in range(3)])
    variants[:, 0, 3] += [0., -.001, .001]
    evidence = {}
    report["trim_evidence"] = evidence
    measure_stationary_trim(guard, checker, held, guard.hold.joints_now()[4:11].copy(), held_grip, out, evidence,
                            pose_family=variants, cola_grasp=True)
    measured = evidence["stationary_trim"]
    if measured["status"] != "stationary_trim_response_measured":
        raise Rejected("the stationary width trim did not retain both finger contacts")
    track = track_through_closure(out, frame, model, held, colors,
                                  first_name="recipe_before_stationary_trim.npz",
                                  last_name="recipe_after_stationary_trim.npz")
    report["trim_pose_tracking"] = track
    pose = tracked_package(track, model.z[-1])
    if track["center_shift_m"] > .0005 or track["angle_deg"] > 1.:
        raise Rejected("RGB-D could not confirm the width trim preserved the bottle pose")
    return pose, (measured["requested_command_m"] - .02) / .03


def execute_supported_prefix(guard, shelf, target, model, out, *, checker, held_pose, held_grip, checked,
                             planned_tilt, colors, pivot, check_visual=None, wrist_slide=None):
    hold, env = guard.hold, guard.hold.env
    frame = matrix(shelf)
    pivot["arm_geometry"] = checked
    route = np.asarray(checked["arm_path_rad"])
    commands = supported_roll_commands(route)
    start = hold.joints_now()[4:11]
    lead = getattr(wrist_slide, "lead_waypoint", 0)
    lead_k = lead * (len(commands) // (len(route) - 1)) if lead else 0
    if lead and (len(commands) % (len(route) - 1) or not 0 < lead_k < len(commands)):
        raise Rejected("staged motion has no interior, prechecked lead boundary")
    preview = (np.vstack((commands[:lead_k], commands[[lead_k - 1] * 2], commands[lead_k:]))
               if lead else commands)
    padded = np.vstack((start, start, preview, preview[-1]))
    dt = float(env.control_timestep)
    if (np.max(abs(start - route[0])) > .00001 or np.max(abs(np.diff(padded, axis=0))) / dt > .09
            or np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 > .25):
        raise Rejected("first supported turn exceeds the reviewed start, speed or acceleration limits")
    require_arm_frames(checker, start, commands, pivot)
    guard.shelf_arm_frames = checker.shelf_arm_frames
    guard.begin_lift(frame[:3, 2])
    if not guard.lift_support or not guard.held():
        raise Rejected("physical deck support did not qualify")
    guard.phase = "supported_roll"
    guard.require_bilateral_roll = True
    pivot.update(status="pivot_prefix_guarded_stop", force_samples=[], planned_tilt_change_deg=planned_tilt)
    capture(env.get_obs(), out / "cola_pivot_before.npz", include_right_head=True)
    initial_physics = np.linalg.solve(frame, matrix(target))
    palm_start = matrix(guard.palm)[:3, 3].copy()
    if wrist_slide is not None:
        pivot["wrist_tracking"] = dict(goal_m=wrist_slide.target.tolist(), samples=wrist_slide.samples,
                                      endpoint_hold_commands=0, endpoint_reached=False)

    def step(q):
        pivot["arm_commands"] += 1
        guard.step(q, held_grip)
        reads = guard.finger_readback()
        pivot["force_samples"].append(reads)
        if (any(not item["passes_grasp_check"] or not .35 <= item["force_n"] <= 1.5
                for item in reads.values()) or np.max(abs(hold.joints_now()[4:11] - q)) > .025):
            raise Rejected("supported turn lost the verified finger or tracking window")
        if wrist_slide is not None:
            measured = frame[:3, :3].T @ (matrix(guard.palm)[:3, 3] - palm_start)
            pivot["wrist_tracking"]["endpoint_reached"] = wrist_slide.observe(measured)

    try:
        for i, q in enumerate(commands):
            if lead_k and i == lead_k:
                tracked = pivot["wrist_tracking"]
                tracked["lead_hold_commands"] = 0
                for _ in range(wrist_slide.lead_hold_budget):
                    if wrist_slide.lead_reached:
                        break
                    tracked["lead_hold_commands"] += 1
                    step(commands[i - 1])
                tracked["lead_reached"] = wrist_slide.lead_reached
                if not wrist_slide.lead_reached:
                    raise Rejected("measured lateral lead did not clear 0.4 mm before any aisle command")
                tracked["lead_measurement_m"] = wrist_slide.samples[-1]["displacement_m"]
            step(q)
        if wrist_slide is not None:
            tracked = pivot["wrist_tracking"]
            for _ in range(wrist_slide.hold_budget):
                if tracked["endpoint_reached"]:
                    break
                tracked["endpoint_hold_commands"] += 1
                step(commands[-1])
        if guard.deck_clear_substeps or not guard.held():
            raise Rejected("end of first turn lacked confirmed support or bilateral grasp")
    finally:
        capture(env.get_obs(), out / "cola_pivot_after.npz", include_right_head=True)
        physical = np.linalg.solve(frame, matrix(target))
        pivot.update(offline_physics_tilt_change_deg=upright_angle(initial_physics) - upright_angle(physical),
                     last_support_substep=guard.lift_measurement,
                     first_deck_clear_substep=guard.first_clear_substep)
        if check_visual is None:
            try:
                follow = track_through_closure(out, frame, model, held_pose, colors,
                                               first_name="cola_pivot_before.npz", last_name="cola_pivot_after.npz")
                pivot["rgbd_after_turn"] = follow
                end = tracked_package(follow, model.z[-1])
                pivot["visual_tilt_change_deg"] = upright_angle(held_pose) - upright_angle(end)
            except (OSError, Rejected, ValueError) as exc:
                pivot["rgbd_after_turn_error"] = str(exc)
        else:
            pivot["offline_physics_translation_m"] = (physical[:3, 3] - initial_physics[:3, 3]).tolist()
    if check_visual is not None:
        check_visual()
        return
    if not .12 <= pivot.get("visual_tilt_change_deg", -np.inf) <= 1.5:
        raise Rejected("RGB-D did not verify the expected first supported rotation")
    pivot["status"] = "pivot_prefix_visual_follow_confirmed"


def supported_pivot(guard, shelf, target, before, nominal, search, model, out, *, package, held_grip,
                    planner, published, mode, report, plane_refit=False, collision_surface=False,
                    independent_held_fit=None, after_inboard_fit=None, followup_receipt=None):
    hold, env = guard.hold, guard.hold.env
    frame = matrix(shelf)
    pivot = dict(mode=mode, status="pivot_geometry_not_admitted", arm_commands=0, release_commands=0,
                 payload_hypotheses_checked=0)
    report["cola_supported_pivot"] = pivot
    try:
        _, colors, _ = points_and_pixels(before, nominal)
        if independent_held_fit is not None:
            if independent_held_fit.get("status") != "signed_held_refit":
                raise Rejected("independent held observation did not qualify")
            up = np.asarray(independent_held_fit["signed_axis_slot"], dtype=float)
            center = np.asarray(independent_held_fit["center_slot_m"], dtype=float)
            held_pose = visual_matrix(dict(origin_m=center - .5 * model.z[-1] * up, upright=up))
            pivot["independent_held_fit"] = independent_held_fit
        else:
            refit, _, _ = detect_grasp_target(before, sensor_views(env.get_obs(), np.linalg.inv(frame)),
                                             nominal, search, model, connected_depth_refit=True)
            pivot["post_close_refit"] = refit
            if "catalog_pose" in refit:
                held_pose = visual_matrix(refit["catalog_pose"])
            else:
                tracking = track_through_closure(out, frame, model, package, colors)
                pivot["post_close_pair_track"] = tracking
                held_pose = tracked_package(tracking, model.z[-1])
        center = (held_pose - package)[:3, 3] + .5 * model.z[-1] * (held_pose - package)[:3, 2]
        angle = float(np.rad2deg(np.arccos(np.clip(held_pose[:3, 2] @ package[:3, 2], -1., 1.))))
        if np.linalg.norm(center) > .0015 or angle > 1.5:
            raise Rejected("fresh held-bottle pose exceeds the checked approach neighborhood")

        cell = cell_from_verified_shelf(published, nominal)
        limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
        checker = SharedExitCheck(env, target, frame, planner)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
        if mode == "support-trim-first":
            held_pose, held_grip = refresh_trimmed_grasp(guard, checker, frame, model, held_pose, colors,
                                                         held_grip, out, pivot)
            checker = SharedExitCheck(env, target, frame, planner)
            checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
        visual_surface = model.support_points(144)
        surface, swept = visual_surface, False
        stage_aisle = mode in ("aisle-yaw-check", "aisle-route-check", "aisle-depth-route", "aisle-tilt-route")
        local_rise = mode in ("support-rise-first", "support-trim-first")
        if mode in ("inboard-nudge", "inboard-feedback", "inboard-2mm-feedback"):
            surface = collision_support_points(checker.scene)
            center = held_pose[0, 3] + .5 * model.z[-1] * held_pose[0, 2]
            direction = -1. if center > .5 * (cell.x_min + cell.x_max) else 1.
            prefix = np.repeat(held_pose[None], 5, axis=0)
            longer = mode == "inboard-2mm-feedback"
            compare = mode in ("inboard-feedback", "inboard-2mm-feedback")
            distance = .0012 if mode == "inboard-feedback" else .002
            prefix[:, 0, 3] += direction * np.linspace(0., distance, len(prefix))
            sweep = pivot["prefix_payload_sweep"] = {}
            if not check_payload_path(checker, held_pose, prefix, surface, limits, sweep,
                                      independently_check=visual_surface, take_witness=True, deck_faces_only=True,
                                      deck_plane_uncertainty=True):
                raise Rejected(sweep["reason"])
            checked = roll_arm_path(checker, held_pose, prefix, checker.start.copy(), surface, limits,
                                    transport=True, samples_per_segment=16, smooth_segments=True,
                                    local_ik=True, contact_proxy_m=.00030)
            if checked["status"] != "roll_arm_geometry_checked":
                pivot["arm_geometry"] = checked
                raise Rejected(checked["reason"])
            pivot["planned_inboard_m"] = distance
            pivot["inboard_sign"] = direction
            wrist_slide = None
            if compare:
                from cola_supported_slide import MeasuredWristSlide

                if after_inboard_fit is None:
                    raise Rejected("feedback translation requires a fresh post-motion pose measurement")
                wrist_slide = MeasuredWristSlide([direction * distance, 0., 0.], reviewed_distance_m=distance)

            def confirmed_slide(phase, start_pose, tracking, phase_out=None):
                end = (after_inboard_fit(start_pose) if phase_out is None else
                       after_inboard_fit(start_pose, capture_root=phase_out, phase_report=phase))
                movement = (end - start_pose)[:3, 3] + .5 * model.z[-1] * (end - start_pose)[:3, 2]
                phase["visual_target_translation_m"] = movement.tolist()
                along = float(tracking.axis @ movement)
                side_error = np.linalg.norm(movement - along * tracking.axis)
                if hasattr(tracking, "project"):
                    along, side_error = tracking.project(movement)
                if not .0004 <= along <= tracking.length_m + .00025 or side_error > .001:
                    raise Rejected("RGB-D did not verify the intended supported translation")
                displacement = np.asarray(tracking.samples[-1]["displacement_m"])
                if np.linalg.norm(displacement - movement) > .0005 or tracking.axis @ displacement < .00035:
                    raise Rejected("visual bottle advance and measured wrist advance do not establish a new start")
                return end, movement

            def checked_slide_from(start_pose, length, trial, *, delta=None, contact_proxy=.00030, points=None):
                # Replan from what moved, not from the unachieved commanded endpoint.
                active = SharedExitCheck(env, target, frame, planner)
                active.shelf_arm_frames = ShelfArmFrames(active, cell)
                if points is None:
                    delta = np.array([direction * length, 0., 0.]) if delta is None else np.asarray(delta)
                    points = np.linspace(np.zeros(3), delta, 1 + int(round(length / .0005)))
                poses = np.repeat(start_pose[None], len(points), axis=0)
                poses[:, :3, 3] += points
                if check_payload_path(active, start_pose, poses, surface, limits, trial["payload"],
                                      independently_check=visual_surface, take_witness=True, deck_faces_only=True,
                                      deck_plane_uncertainty=True):
                    result = roll_arm_path(active, start_pose, poses, active.start.copy(), surface, limits,
                                           transport=True, samples_per_segment=16, smooth_segments=True,
                                           local_ik=True, contact_proxy_m=contact_proxy)
                    trial["arm"] = result
                    if result["status"] == "roll_arm_geometry_checked":
                        joints = np.asarray(result["arm_path_rad"], dtype=float)
                        require_arm_frames(active, joints[0], joints[1:], trial)
                        trial["geometry_checked"] = True
                return active

            def run_rebased_aisle(reached, aisle, proof):
                from cola_supported_slide import checked_tangent_delta

                aisle["rebased_source_sha256"] = proof
                stage_out = out / "rebased_aisle"
                stage_out.mkdir()
                lead = aisle["lateral_lead"] = dict(status="lead_not_admitted", arm_commands=0, release_commands=0,
                                                     payload={})
                active = checked_slide_from(reached, .002, lead, contact_proxy=0.)
                if not lead.get("geometry_checked"):
                    raise Rejected("strict independent lateral repositioning did not pass")
                lead_out = stage_out / "lateral_lead"
                lead_out.mkdir()
                lead_tracker = MeasuredWristSlide([direction * .002, 0., 0.], reviewed_distance_m=.002)

                def after_lateral():
                    new_pose, moved = confirmed_slide(lead, reached, lead_tracker, lead_out)
                    lead["reached_pose_shelf"] = new_pose.tolist()
                    lead["status"] = "lateral_lead_confirmed"
                    if followup_receipt.get("stop_after_calibrated_lead"):
                        aisle.update(status="calibration_stopped_after_lateral_lead",
                                     verified_lateral_translation_m=moved.tolist())
                        return
                    raw = guard.finger_readback()
                    _, evidence = checked_tangent_delta(frame, raw, direction)
                    yaw = np.deg2rad(12.)
                    heading = np.array([direction * np.cos(yaw), -np.sin(yaw), 0.])
                    projection = abs(np.asarray(evidence["jaw_axis_shelf"]) @ heading)
                    if projection > .35:
                        raise Rejected("the re-observed grasp cannot accept the new aisle heading")
                    delta = .002 * heading
                    aisle.update(direction_evidence=dict(evidence, new_heading=heading.tolist(),
                                                          new_projection=float(projection)), before_aisle_forces=raw,
                                 verified_lateral_translation_m=moved.tolist())
                    trial = dict(goal_shelf_m=delta.tolist(), from_reobserved_pose_shelf=new_pose.tolist(),
                                 payload={})
                    aisle["candidates"].append(trial)
                    checker = checked_slide_from(new_pose, .002, trial, delta=delta, contact_proxy=0.)
                    if not trial.get("geometry_checked"):
                        raise Rejected("strict second-stage sweep failed at the new measured pose")
                    aisle["selected"] = 0
                    blend_out = stage_out / "second_stage"
                    blend_out.mkdir()
                    tracked = MeasuredWristSlide(delta, reviewed_distance_m=.002)

                    def after_blend():
                        end, blend = confirmed_slide(aisle, new_pose, tracked, blend_out)
                        aisle.update(reached_pose_shelf=end.tolist(),
                                     cumulative_verified_translation_m=(moved + blend).tolist())
                        if -blend[1] < .00030:
                            raise Rejected("the second stage did not measure sufficient aisle progress")
                        aisle["status"] = "rebased_aisle_visual_follow_confirmed"

                    execute_supported_prefix(guard, shelf, target, model, blend_out, checker=checker,
                                             held_pose=new_pose, held_grip=held_grip, checked=trial["arm"], colors=colors,
                                             pivot=aisle, planned_tilt=0., check_visual=after_blend, wrist_slide=tracked)

                execute_supported_prefix(guard, shelf, target, model, lead_out, checker=active,
                                         held_pose=reached, held_grip=held_grip, checked=lead["arm"], colors=colors,
                                         pivot=lead, planned_tilt=0., check_visual=after_lateral, wrist_slide=lead_tracker)

            def verify_nudge():
                if longer:
                    end, measured = confirmed_slide(pivot, held_pose, wrist_slide)
                elif after_inboard_fit is None:
                    follow = track_through_closure(out, frame, model, held_pose, colors,
                                                   first_name="cola_pivot_before.npz", last_name="cola_pivot_after.npz")
                    pivot["rgbd_after_nudge"] = follow
                    end = tracked_package(follow, model.z[-1])
                else:
                    end = after_inboard_fit(held_pose)
                if longer:
                    trial = pivot["replanned_followup"] = dict(commands=0, pose_shelf=end.tolist(), payload={})
                    new_checker = checked_slide_from(end, distance, trial)
                    pivot["status"] = "inboard_measured_advance_confirmed"
                    if followup_receipt is not None:
                        trial["prior_stage_sha256"] = followup_receipt["sha256"]
                        if (not trial.get("geometry_checked")
                                or np.linalg.norm(measured - followup_receipt["translation_m"]) > .00025):
                            trial["followup_execution_rejected"] = "first physical advance or next sweep did not reproduce"
                            return
                        phase_out = out / "inboard_followup"
                        phase_out.mkdir()
                        physical = trial["physical"] = dict(arm_commands=0, release_commands=0)
                        second_feedback = MeasuredWristSlide([direction * distance, 0., 0.], reviewed_distance_m=distance)

                        def verify_followup():
                            newer, moved = confirmed_slide(physical, end, second_feedback, phase_out)
                            physical["status"] = "inboard_measured_advance_confirmed"
                            pivot["cumulative_visual_translation_m"] = (measured + moved).tolist()
                            pivot["status"] = "two_inboard_advances_confirmed"
                            if "second_translation_m" not in followup_receipt:
                                return
                            third = pivot["reviewed_third_stage"] = dict(commands=0, pose_shelf=newer.tolist(), payload={})
                            if np.linalg.norm(moved - followup_receipt["second_translation_m"]) > .00025:
                                third["reason"] = "second measured displacement did not reproduce the prior proof"
                                return
                            length = .003
                            third_checker = checked_slide_from(newer, length, third)
                            if not third.get("geometry_checked"):
                                return
                            third_out = out / "inboard_third"
                            third_out.mkdir()
                            third_record = third["physical"] = dict(arm_commands=0, release_commands=0)
                            track = MeasuredWristSlide([direction * length, 0., 0.], reviewed_distance_m=length)

                            def verify_third():
                                reached, advance = confirmed_slide(third_record, newer, track, third_out)
                                third_record["status"] = "inboard_measured_advance_confirmed"
                                pivot["cumulative_visual_translation_m"] = (measured + moved + advance).tolist()
                                pivot["status"] = "three_inboard_advances_confirmed"
                                third_record["reached_pose_shelf"] = reached.tolist()
                                relocation = followup_receipt.get("relocation")
                                if relocation is not None:
                                    aisle = pivot["first_aisle_relocation"] = dict(
                                        status="relocation_not_admitted", arm_commands=0, release_commands=0,
                                        prior_physical_sha256=relocation["sha256"], candidates=[])
                                    try:
                                        reproduce_third_advance(reached, model.z[-1], advance, relocation)
                                        if "rebased_source_sha256" in relocation:
                                            run_rebased_aisle(reached, aisle, relocation["rebased_source_sha256"])
                                            return
                                        tangent_proof = relocation.get("tangent_source_sha256")
                                        staged = None
                                        if tangent_proof:
                                            from cola_supported_slide import MeasuredWristPath, checked_tangent_delta

                                            length = .003
                                            baseline_force = guard.finger_readback()
                                            delta, force_axis = checked_tangent_delta(frame, baseline_force, direction)
                                            aisle.update(tangent_source_sha256=tangent_proof, direction_evidence=force_axis,
                                                         before_tangent_forces=baseline_force)
                                            if "staged_source_sha256" in relocation:
                                                staged = MeasuredWristPath(direction, np.asarray(force_axis["jaw_axis_shelf"]))
                                                delta = staged.target
                                                aisle["staged_source_sha256"] = relocation["staged_source_sha256"]
                                                aisle["reviewed_path_shelf_m"] = staged.points.tolist()
                                            moves = [delta]
                                        else:
                                            length = .002
                                            moves = [length * np.array([direction * u, -np.sqrt(1. - u**2), 0.])
                                                     for u in (0., .5)]
                                        for delta in moves:
                                            trial = dict(goal_shelf_m=delta.tolist(), payload={})
                                            aisle["candidates"].append(trial)
                                            try:
                                                active = checked_slide_from(reached, length, trial, delta=delta, contact_proxy=0.,
                                                                            points=staged.points if staged else None)
                                            except Rejected as exc:
                                                trial["reason"] = str(exc)
                                                continue
                                            if not trial.get("geometry_checked"):
                                                continue
                                            aisle["selected"] = len(aisle["candidates"]) - 1
                                            stage_out = out / "aisle_relocation"
                                            stage_out.mkdir()
                                            tracked = staged if staged else MeasuredWristSlide(delta, reviewed_distance_m=length)

                                            def verify_aisle():
                                                new_pose, movement = confirmed_slide(aisle, reached, tracked, stage_out)
                                                aisle["reached_pose_shelf"] = new_pose.tolist()
                                                if -movement[1] < .00030:
                                                    raise Rejected("the confirmed motion did not make sufficient aisle progress")
                                                aisle["status"] = "aisle_relocation_visual_follow_confirmed"

                                            execute_supported_prefix(guard, shelf, target, model, stage_out,
                                                                     checker=active, held_pose=reached,
                                                                     held_grip=held_grip, checked=trial["arm"], colors=colors,
                                                                     pivot=aisle, planned_tilt=0., check_visual=verify_aisle,
                                                                     wrist_slide=tracked)
                                            break
                                    except Rejected as exc:
                                        aisle["reason"] = str(exc)
                                    return
                                next_checker = SharedExitCheck(env, target, frame, planner)
                                next_checker.shelf_arm_frames = ShelfArmFrames(next_checker, cell)
                                proof = followup_receipt.get("righting")
                                if proof is not None:
                                    pulse = pivot["first_righting_pulse"] = dict(
                                        status="righting_not_admitted", arm_commands=0, release_commands=0,
                                        prior_geometry_sha256=proof["sha256"], payload={})
                                    try:
                                        checked, pitch, midpoint = recertify_first_righting(
                                            next_checker, reached, model, cell, advance, proof, pulse)
                                        pulse_out = out / "first_righting"
                                        pulse_out.mkdir()
                                        palm_start = matrix(guard.palm)[:3, :3].copy()

                                        def verify_pulse():
                                            palm_end = matrix(guard.palm)[:3, :3]
                                            pulse["measured_wrist_rotation_deg"] = float(np.rad2deg(
                                                Rotation.from_matrix(palm_end @ palm_start.T).magnitude()))
                                            # Midpoint keeps both stationary and following observations inside the refit window.
                                            after = after_inboard_fit(midpoint, capture_root=pulse_out, phase_report=pulse)
                                            change = upright_angle(reached) - upright_angle(after)
                                            pulse["visual_righting_deg"] = change
                                            pulse["status"] = ("first_righting_visual_follow_confirmed"
                                                               if .12 <= change <= 1.25 else
                                                               "first_righting_visual_follow_not_confirmed")

                                        execute_supported_prefix(guard, shelf, target, model, pulse_out,
                                                                 checker=next_checker, held_pose=reached,
                                                                 held_grip=held_grip, checked=checked, colors=colors,
                                                                 pivot=pulse, planned_tilt=pitch, check_visual=verify_pulse)
                                    except Rejected as exc:
                                        pulse["reason"] = str(exc)
                                    return
                                try:
                                    pivot["dry_from_third"] = screen_measured_righting(next_checker, reached, model, cell)
                                except Rejected as exc:
                                    pivot["dry_from_third"] = dict(status="not_admitted", reason=str(exc), arm_commands=0)

                            execute_supported_prefix(guard, shelf, target, model, third_out, checker=third_checker,
                                                     held_pose=newer, held_grip=held_grip, checked=third["arm"],
                                                     colors=colors, pivot=third_record, planned_tilt=0.,
                                                     check_visual=verify_third, wrist_slide=track)

                        execute_supported_prefix(guard, shelf, target, model, phase_out, checker=new_checker,
                                                 held_pose=end, held_grip=held_grip, checked=trial["arm"], colors=colors,
                                                 pivot=physical, planned_tilt=0., check_visual=verify_followup,
                                                 wrist_slide=second_feedback)
                    return
                measured = (end - held_pose)[:3, 3] + .5 * model.z[-1] * (end - held_pose)[:3, 2]
                pivot["visual_target_translation_m"] = measured.tolist()
                if not .0004 <= direction * measured[0] <= .003 or np.linalg.norm(measured[1:]) > .001:
                    raise Rejected("RGB-D did not verify the intended supported inboard translation")
                if wrist_slide is not None and not pivot["wrist_tracking"]["endpoint_reached"]:
                    raise Rejected("checked TCP endpoint was not reached within the stationary hold budget")
                pivot["status"] = "inboard_nudge_visual_follow_confirmed"

            execute_supported_prefix(guard, shelf, target, model, out, checker=checker, held_pose=held_pose,
                                     held_grip=held_grip, checked=checked, colors=colors, pivot=pivot,
                                     planned_tilt=0., check_visual=verify_nudge, wrist_slide=wrist_slide)
            return
        surface_modes = ("rgbd_catalog", "rgbd_collision_hulls") if collision_surface else ("rgbd_catalog",)
        for surface_mode in () if local_rise else surface_modes:
            if surface_mode == "rgbd_collision_hulls":
                surface = collision_support_points(checker.scene)
                if np.max(abs(np.vstack((surface.min(axis=0), surface.max(axis=0)))
                              - np.vstack((visual_surface.min(axis=0), visual_surface.max(axis=0))))) > .012:
                    raise Rejected("collision hull bounds do not align with the RGB-D catalog")
            if mode in ("aisle-route-check", "aisle-depth-route"):
                aisle_yaw_path(held_pose, model.z[-1])  # Check the input bottle regime before searching.
                route_evidence = {}
                pivot["plane_route"] = route_evidence

                def clear(node):
                    geometry = shelf_yaw_pose(held_pose, model.z[-1], *node)
                    trial = dict(payload_hypotheses_checked=0)
                    return None if check_payload_path(checker, held_pose, [geometry], surface, limits, trial,
                                                      deck_faces_only=True) else trial["reason"]

                def aisle_goal(node):
                    if node[1] < 20:
                        return False
                    end = shelf_yaw_pose(held_pose, model.z[-1], *node)
                    shoulder = end[:3, 3] + .90 * model.z[-1] * end[:3, 2]
                    return bool(cell.front - shoulder[1] >= .012)

                use_depth = mode == "aisle-depth-route"
                nodes = aisle_route(clear, route_evidence, max_outward_mm=16 if use_depth else 0,
                                    goal_test=aisle_goal if use_depth else None)
                if nodes is None:
                    if route_evidence.get("reached_search_budget"):
                        raise Rejected("aisle payload clearance search hit its fixed query budget")
                    raise Rejected("no supported inboard-to-aisle payload route within the reviewed shift window")
                path = np.array([shelf_yaw_pose(held_pose, model.z[-1], *node) for node in nodes])
                pivot["planned_aisle_yaw_deg"] = nodes[-1][1] * .5
            elif mode == "aisle-tilt-route":
                path = plan_tilted_aisle(checker, held_pose, surface, model.z[-1], limits, pivot)
            else:
                path = aisle_yaw_path(held_pose, model.z[-1]) if stage_aisle else righting_path(
                    held_pose, surface, cell.floor)
            if stage_aisle:
                shoulder = path[-1, :3, 3] + .90 * model.z[-1] * path[-1, :3, 2]
                pivot.setdefault("planned_aisle_yaw_deg", 35.)
                pivot["final_shoulder_outside_front_m"] = float(cell.front - shoulder[1])
                if pivot["final_shoulder_outside_front_m"] < .012:
                    raise Rejected("staged shoulder does not clear the calibrated shelf front")
            if plane_refit:
                path, correction = refit_support_plane(path, surface, cell.floor)
                pivot["continuous_support_plane_refit_m"] = correction
            sweep = dict(surface_mode=surface_mode, planned_payload_poses=len(path), payload_hypotheses_checked=0,
                         initial_lowest_above_floor_m=float((surface @ held_pose[2, :3]
                                                              + held_pose[2, 3]).min() - cell.floor),
                         terminal_xy_error_m=(path[-1, :2, 3] - np.mean(nominal[:, :2], axis=0)).tolist(),
                         terminal_pose_shelf=path[-1].tolist())
            pivot.setdefault("payload_sweeps", []).append(sweep)
            independent = visual_surface if surface_mode == "rgbd_collision_hulls" else None
            swept = check_payload_path(checker, held_pose, path, surface, limits, sweep,
                                       independently_check=independent, take_witness=True,
                                       deck_faces_only=mode in ("aisle-route-check", "aisle-depth-route",
                                                                "aisle-tilt-route"))
            if swept:
                break
        pivot["start_tilt_deg"] = upright_angle(held_pose)
        pivot["full_payload_sweep_passed"] = swept

        if mode == "full-check" or stage_aisle:
            if not swept:
                raise Rejected(sweep["reason"])
            pivot["status"] = "pivot_payload_sweep_checked"
            (out / "cola_pivot_payload.json").write_text(json.dumps(pivot, allow_nan=False) + "\n", encoding="utf-8")
            sampled = path[::2] if len(path) % 2 else np.concatenate((path[::2], path[-1:]))
            sweep = roll_arm_path(checker, held_pose, sampled,
                                  checker.start.copy(), surface, limits, transport=True, samples_per_segment=2,
                                  local_ik=True)
            pivot["arm_geometry"] = sweep
            if sweep["status"] != "roll_arm_geometry_checked":
                raise Rejected(sweep["reason"])
            route = np.asarray(sweep["arm_path_rad"])
            require_arm_frames(checker, route[0], route[1:], pivot)
            pivot["status"] = "aisle_yaw_geometry_checked" if stage_aisle else "pivot_full_arm_geometry_checked"
            return

        if mode not in ("first-segment", "support-rise-first", "support-trim-first"):
            raise ValueError("unknown supported-pivot mode")
        if not guard.held() or not all(.35 <= item["force_n"] <= 1.2 and item["passes_grasp_check"]
                                       for item in guard.finger_readback().values()):
            raise Rejected("first supported turn requires two confirmed finger contacts")
        prefix_report = dict(payload_hypotheses_checked=0)
        pivot["prefix_payload_sweep"] = prefix_report
        if local_rise:
            prefix, checked, attempts = screen_support_rise(checker, held_pose, surface, limits, model.z[-1],
                                                            .00030, coupled_lateral=True)
            pivot["coupled_support_rise_trials"] = attempts
            if checked is None:
                raise Rejected("no checked jaw-parallel rise preserves the supported contact envelope")
            if not check_payload_path(checker, held_pose, prefix, surface, limits, prefix_report,
                                      take_witness=True, deck_faces_only=True):
                raise Rejected(prefix_report["reason"])
        else:
            prefix = path[:4]
            if not check_payload_path(checker, held_pose, prefix, surface, limits, prefix_report,
                                      independently_check=independent, take_witness=True):
                raise Rejected(prefix_report["reason"])
            checked = roll_arm_path(checker, held_pose, prefix, checker.start.copy(), surface, limits,
                                    transport=True, samples_per_segment=16, smooth_segments=True,
                                    local_ik=True, contact_proxy_m=.00030)
            if checked["status"] != "roll_arm_geometry_checked":
                pivot["arm_geometry"] = checked
                raise Rejected(checked["reason"])
        execute_supported_prefix(guard, shelf, target, model, out, checker=checker, held_pose=held_pose,
                                 held_grip=held_grip, checked=checked, colors=colors, pivot=pivot,
                                 planned_tilt=upright_angle(held_pose) - upright_angle(prefix[-1]))
    except Rejected as exc:
        pivot["reason"] = str(exc)
    finally:
        report["status"] = pivot["status"]
