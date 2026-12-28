"""Check low open-finger recentering for a displaced, still-upright bottle."""

from itertools import product
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

from cherry_visual_retarget29 import connected_wrist_branch, palm_matrix, tip_pose_segment, translated_prefix, wrist_ik_goals
from cola_supported_pivot import check_payload_path, collision_support_points
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import sensor_views
from radial_pose import upright_to
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from short_bottle_supported import verified_flat_deck_witness
from short_bottle_upright_audit import compare_upright


def lateral_recenter(measured, height, *, water_dry=False, tip_screen=False):
    if measured["status"] != "upright_geometry_consistent":
        raise Rejected("upright displacement does not have independent depth agreement")
    x, y, z = measured["median_origin_delta_m"]
    height_window, depth_window = ((.229, .233), .003) if water_dry else ((.125, .165), .0015)
    if not np.isfinite([x, y, z, height]).all() or not height_window[0] <= height <= height_window[1]:
        raise Rejected("invalid catalog height or measured lateral displacement")
    if not .0025 <= abs(x) <= .005 or abs(y) > depth_window or abs(z) > .0015:
        raise Rejected("outside the verified lateral correction window")
    if measured["absolute_tilt_deg_range"][1] > (6. if water_dry and tip_screen else 3.):
        raise Rejected("requires a tipped-object recovery rather than lateral correction")
    fit = [view["post"] for view in measured["views"].values() if "post" in view]
    pose = np.eye(4)
    pose[:3, :3] = upright_to(np.mean([f["upright"] for f in fit], axis=0))
    pose[:3, 3] = np.median([f["origin_m"] for f in fit], axis=0)
    return pose, np.array([-x, 0., 0.])


def screen_water_supported_recenter(checker, pose, delta, target, model, cell, floor_witness):
    from supported_can_roll96 import supported_poses

    hull = collision_support_points(checker.scene)
    tip = np.asarray([p for p, _ in supported_poses(pose, hull, cell.floor, 1, rolling_contact=True,
                                                    max_step_deg=.20, shallow_geometry=True)])
    fractions = np.linspace(0., 1., 1 + int(np.ceil(np.linalg.norm(delta) / .00025)))
    shift = np.repeat(tip[-1:], len(fractions), axis=0)
    # The lateral stage keeps the depth reached after the bottom-supported rotation.
    shift[:, :3, 3] += fractions[:, None] * delta
    route = np.concatenate((tip, shift[1:]))
    evidence = inspect_clipped_support(checker, target, model, cell, route, floor_witness)
    evidence.update(pivot_samples=len(tip), nominal_endpoint_shelf_m=route[-1][:3, 3].tolist(),
                    start_tilt_deg=float(np.degrees(np.arccos(np.clip(route[0][2, 2], -1., 1.)))),
                    end_tilt_deg=float(np.degrees(np.arccos(np.clip(route[-1][2, 2], -1., 1.)))),
                    arm_commands=0)
    return evidence


def screen_water_landing_grid(checker, target, model, cell, nominal, witness):
    hull = collision_support_points(checker.scene)
    result = dict(status="water_landing_no_checked_candidate", motion_authorized=False, candidates=[])
    center = nominal.mean(axis=0)[:2]
    for x, forward in product((0., -.0015, .0015, -.003, .003), (.00534, .006)):
        landed = np.eye(4)
        landed[:2, 3] = center + [x, -forward]
        landed[2, 3] = cell.floor - hull[:, 2].min()
        airborne = dict(checked=0)
        for dz, dx, dy in product(np.linspace(.004, .00025, 16), (-.001, 0., .001), (-.001, 0., .001)):
            pose = landed.copy()
            pose[:3, 3] += [dx, dy, dz]
            contacts = checker.scene.contacts(pose)
            if contacts:
                airborne["blocked_at"] = dict(clearance_m=dz, offset_xy_m=[dx, dy], contacts=contacts)
                break
            airborne["checked"] += 1
        support = inspect_clipped_support(checker, target, model, cell, landed[None], witness)
        settled = "blocked_at" not in airborne and support["checked_nodes"] == support["expected_nodes"]
        row = dict(x_offset_m=x, aisle_offset_m=forward, qualified=settled, support=support,
                   nominal_landing_shelf=landed.tolist(), airborne=airborne)
        result["candidates"].append(row)
        if settled:
            result.update(status="water_landing_geometry_checked", best=len(result["candidates"]) - 1)
            break
    return result


def preview_water_setdown(checker, fit, result, target, model, cell, witness, evidence, *, check_exit):
    from carry_check import contact_depths, verify_sweep
    from cola_supported_pivot import blocked_contacts, verify_deck_faces
    from payload_geometry import support_only, visual_matrix
    from screen_supported_roll_arm96 import bounded_local_ik

    evidence["stage"] = "lower"
    route = result["candidates"][-1]["carry_preview"]
    home = np.eye(4)
    home[:3, 3] = result["home_hypothesis_shelf_m"]
    arm, jaws = checker.indices, checker.jaws
    frame = checker.scene.plan_from_slot
    q = checker.start.copy()
    open_end = q[jaws].copy()
    q[arm] = result["joint_goal_rad"]
    q[jaws] = route["dry_closed_jaws_m"]
    package = visual_matrix(fit)
    checker.place(package, q, attach=True)
    palm = lambda joints: palm_matrix(checker, joints)
    relative = np.linalg.solve(frame @ package, palm(q))
    q[arm] = route["dry_arm_paths_rad"][-1][-1]
    path = [q[arm].copy()]
    for dz in np.linspace(.00375, 0., 16):
        desired = home.copy()
        desired[2, 3] += dz
        q, info = bounded_local_ik(palm, frame @ desired @ relative, q, arm, checker.pp.joint_limits)
        if q is None:
            evidence["ik_failure"] = info
            raise Rejected("setdown local IK failed")
        path.append(q[arm].copy())
    path = np.asarray(path)
    evidence["lower_arm_rad"] = path.tolist()
    require_arm_frames(checker, path[0], path[1:], evidence)
    actual = np.linalg.solve(frame, palm(q)) @ np.linalg.inv(relative)
    error = float(np.max(abs(actual - home)))
    evidence["final_transform_max_error"] = error
    if not np.isfinite(error) or error > .0001:
        raise Rejected("final FK outside the seated transform tolerance")
    evidence["support"] = inspect_clipped_support(checker, target, model, cell, actual[None], witness)
    if evidence["support"]["checked_nodes"] != 1:
        raise Rejected("actual FK missed the support envelope")
    contacts = checker.scene.contacts(actual)
    if not support_only(contacts):
        raise Rejected("seated bottle contacts stock")
    verify_deck_faces(blocked_contacts(checker.scene, actual), cell.floor, flat_mesh_witness=witness)
    checker.world.set_qpos_all(q[arm])
    hits = contact_depths(checker.world)
    permitted = {tuple(sorted((checker.label, hit["obstacle"]))): hit["depth_m"] for hit in contacts}
    if any(pair not in permitted or depth > permitted[pair] + .0001 for pair, depth in hits.items()):
        raise Rejected("seated robot contact outside the checked deck")
    # Reverse the identical sweep so the existing departure guard only admits final support.
    verify_sweep(checker.world, path[-1], path[-2::-1], hits, strict_departures=hits,
                 evidence=evidence.setdefault("reverse_sweep", {}))
    evidence["stage"] = "lower_checked"
    if not check_exit:
        return
    from grounded_release_fixture29 import check_live_opening
    evidence["stage"] = "open_and_withdraw"
    opened = q.copy()
    opened[jaws] = open_end
    limits = np.asarray(checker.pp.joint_limits)[arm]
    retreat = np.asarray([node[arm] for node in translated_prefix(
        checker, opened, -.080 * frame[:3, 1], limits, .001)])
    require_arm_frames(checker, q[arm], retreat, evidence.setdefault("exit", {}))
    check_live_opening(checker, actual, q, q[arm], np.linspace(q[jaws], open_end, 33),
                       open_end, retreat, evidence.setdefault("opening", {}))
    evidence.update(stage="withdraw_checked", retreat_arm_rad=retreat.tolist())


def screen_water_bilateral(hold, shelf, target, pose, nominal, model, cell, planner, views, mode, *,
                           depth, floor_witness):
    from full_shelf_supported_transfer import screen_grasps
    from full_shelf_visual_probe import points_and_pixels

    crop = nominal.copy()
    crop[0, 2] += .015
    crop[1, 1] = nominal[:, 1].mean()
    points, _, _ = points_and_pixels(views, crop)
    relative = points - pose[:3, 3]
    axial = relative @ pose[:3, 2]
    radial = np.linalg.norm(relative - axial[:, None] * pose[:3, 2], axis=1)
    selected = points[(model.residual(np.c_[axial, radial]) < .005) & (axial >= .018)
                      & (axial <= model.z[-1] - .018)]
    if len(selected) < 65:
        raise Rejected("not enough visible target surface for a bilateral water grasp")
    fit = dict(origin_m=pose[:3, 3].tolist(), upright=pose[:3, 2].tolist())
    grid = None
    if mode in ("water_setdown", "water_release_exit"):
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        grid = screen_water_landing_grid(checker, target, model, cell, nominal, floor_witness)
        if "best" not in grid:
            return grid
    staged = grid is not None or mode == "water_staged_hover"
    shorter_lift = staged or mode in ("water_local_hover", "body_local_hover")
    approach_mode = {"water_local_hover": "water_front_depth", "body_local_hover": "body",
                     "water_staged_hover": "water_front_depth"}.get(mode, mode)
    result = screen_grasps(hold, shelf, target, fit, selected, nominal, model, planner, check_approach=True,
                           approach_mode="water_front_depth" if staged else approach_mode, recenter=True,
                           staged_insertion=True, shelf_cell=cell,
                           return_forward_offset_m=float(np.clip(-depth, 0., .003)), full_xy_pose_grid=True,
                           candidate_limit=16 if staged else 24 if shorter_lift else 36,
                           local_hover_geometry=shorter_lift, staged_local_hover=staged, landing_grid=grid)
    result["visual_surface_points"] = len(selected)
    if grid is not None:
        from payload_geometry import visual_matrix
        result["visual_pose_shelf"] = visual_matrix(fit).tolist()
        result["landing_grid"] = grid
        if result["status"] == "grasp_and_hover_geometry_checked":
            evidence = result["setdown"] = dict(physical_release_verified=False, arm_commands=0)
            checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
            try:
                preview_water_setdown(checker, fit, result, target, model, cell, floor_witness, evidence,
                                      check_exit=mode == "water_release_exit")
                result["status"] = "dry_water_exit_checked" if mode == "water_release_exit" else "dry_water_setdown_checked"
            except Rejected as exc:
                result.update(status="dry_water_setdown_blocked", reason=str(exc))
    if mode == "water_staged_hover" and result["status"] == "grasp_and_hover_geometry_checked":
        hover = np.asarray(result["candidates"][-1]["carry_preview"]["hover_pose_shelf"])
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        hull = collision_support_points(checker.scene)
        landed = hover.copy()
        landed[2, 3] = cell.floor - float((hull @ landed[2, :3]).min())
        lowering = hover[2, 3] - landed[2, 3]
        if not 0. <= lowering <= .008:
            raise Rejected("hover pose is outside the reviewed short set-down range")
        result["seated_pose_audit"] = dict(
            physical_release_verified=False, arm_commands=0, lowering_m=float(lowering), pose_shelf=landed.tolist(),
            offset_from_nominal_xy_m=(landed[:2, 3] - nominal.mean(axis=0)[:2]).tolist(),
            support=inspect_clipped_support(checker, target, model, cell, landed[None], floor_witness))
    return result


def read_side_touch(checker, body, q, name, inward, band_m, request):
    checker.world.set_qpos_all(q[checker.indices])
    hits = checker.world.check_collision(request)
    if not hits:
        return dict(status="no_touch")
    if any({h.link_name1, h.link_name2} != {name, checker.label} for h in hits):
        return dict(status="unexpected_contact", pairs=[[h.link_name1, h.link_name2] for h in hits])
    frame = np.linalg.inv(checker.scene.plan_from_slot)
    palm = np.linalg.inv(palm_matrix(checker, q))
    evidence = []
    for h in hits:
        for contact in h.res.get_contacts():
            pos = np.asarray(contact.pos, dtype=float)
            n = np.asarray(contact.normal, dtype=float)
            if not np.isfinite(np.r_[pos, n, contact.penetration_depth]).all() or np.linalg.norm(n) < 1e-8:
                return dict(status="unreadable_contact")
            point = frame[:3, :3] @ pos + frame[:3, 3]
            radial = point - body[:3, 3]
            h_m = float(radial @ body[:3, 2])
            radial -= h_m * body[:3, 2]
            normal = frame[:3, :3] @ (n / np.linalg.norm(n))
            normal *= -1. if normal @ radial > 0. else 1.
            z = float((palm[:3, :3] @ pos + palm[:3, 3])[2])
            evidence.append(dict(pad_z_m=z, height_m=h_m, depth_m=float(contact.penetration_depth),
                                 radial_xy_m=radial[:2].tolist(),normal_xyz=normal.tolist(),
                                 normal_alignment=float(normal @ inward)))
    qualified = evidence and all(.020 <= r["pad_z_m"] <= .033 and abs(r["height_m"] - band_m) <= .010
                                 and 0. <= r["depth_m"] <= .00065 and r["normal_alignment"] >= .70
                                 for r in evidence)
    return dict(status="lateral_pad_touch" if qualified else "lateral_pad_touch_unqualified", witnesses=evidence)


def side_touch(checker, body, path, name, inward, band_m, request):
    checker.place(body, path[0])
    for index, q in enumerate(path):
        result = read_side_touch(checker, body, q, name, inward, band_m, request)
        if result["status"] != "no_touch":
            return dict(result, index=index) if index else dict(result, index=index, status="unexpected_contact")
    return dict(status="no_touch")


def stable_pair(previous, current, *, check_axis=False):
    if any(row["status"] != "upright_geometry_consistent" for row in (previous, current)):
        return False
    change = np.asarray(current["median_origin_delta_m"]) - previous["median_origin_delta_m"]
    tilt = np.asarray(current["absolute_tilt_deg_range"]) - previous["absolute_tilt_deg_range"]
    if check_axis:
        # Equal tilt magnitudes can occur on opposite sides of a rocking cycle.
        for camera in ("head", "right_head", "wrist"):
            axes = [np.asarray(row.get("views", {}).get(camera, {}).get("post", {}).get("upright", []))
                    for row in (previous, current)]
            if any(a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8 for a in axes):
                return False
            a, b = axes
            if a @ b < np.cos(np.deg2rad(.75)) * np.linalg.norm(a) * np.linalg.norm(b):
                return False
    return np.linalg.norm(change) <= .0008 and np.max(abs(tilt)) <= .75


def inspect_clipped_support(checker, target, model, cell, path, witness):
    import trimesh
    from scipy.spatial import ConvexHull

    from scene_alignment_audit import mesh_in_actor_frame
    from short_bottle_placement import audit_clipped_support

    hull = collision_support_points(checker.scene)
    if len(hull) < 4:
        raise Rejected("not enough collision vertices for an independent support footprint")
    collision = trimesh.Trimesh(vertices=hull, faces=ConvexHull(hull).simplices, process=False)
    mesh, _ = mesh_in_actor_frame(target)
    centers = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * model.z[-1]]
    report = dict(motion_authorized=False, diagnostics_only=True, checked_nodes=0,
                  expected_nodes=2 * len(path) - 1)
    sweep = [path[0]]
    for a, b in zip(path, path[1:]):
        sweep.extend(((a + b) * .5, b))
    nodes = report["nodes"] = []
    for i, pose in enumerate(sweep):
        check = audit_clipped_support(checker, pose, cell, (collision, mesh), centers, witness)
        nodes.append(dict(sample=i, **check))
        if not check["qualified"]:
            break
        report["checked_nodes"] += 1
    return report


def planar_return_hypotheses(pose, correction):
    dx, dy = map(float, correction)
    origin = np.zeros(2)
    end = np.array([dx, dy])
    if not np.isfinite(end).all() or not .0025 <= abs(dx) <= .005 or not 0. < abs(dy) <= .0015:
        raise Rejected("two-axis route requires a settled displacement in the original local window")
    for key, knots in (("straight", (origin, end)),
                       ("lateral_then_depth", (origin, np.array([dx, 0.]), end)),
                       ("depth_then_lateral", (origin, np.array([0., dy]), end))):
        positions = [origin]
        for a, b in zip(knots, knots[1:]):
            count = 1 + int(np.ceil(np.linalg.norm(b - a) / .00025))
            positions.extend(np.linspace(a, b, count)[1:])
        path = np.repeat(pose[None], len(positions), axis=0)
        path[:, :2, 3] += positions
        yield key, path


def first_pad_anchor(hull, basis, travel, body_axis):
    projections = (hull @ basis.T) @ travel
    leading = hull[projections >= projections.max() - .00015]
    heights = (leading @ basis.T) @ body_axis
    if np.any(leading[:, 2] < .020) or np.any(leading[:, 2] > .033):
        raise Rejected("the leading collision mesh is not entirely on the permitted pad")
    if np.ptp(heights) > .020:
        raise Rejected("the leading collision mesh exceeds the original height band")
    # Anchor at the middle of the footprint's height extremities, not the nominal wrist offset.
    return (leading[heights.argmin()] + leading[heights.argmax()]) / 2., float(np.ptp(heights))


def refine_reviewed_standoff(checker, package, original, archived, tip_goal, orientation, pad, limits, evidence):
    seed = original.copy()
    seed[checker.indices] = archived
    checker.place(package, seed)
    first = palm_matrix(checker, seed)
    correction = np.linalg.norm(first[:3, :3] @ pad + first[:3, 3] - tip_goal)
    tilt = Rotation.from_matrix(orientation @ first[:3, :3].T).magnitude()
    evidence["reviewed_seed_goal_error"] = dict(translation_m=float(correction), rotation_deg=float(np.degrees(tilt)))
    if correction > .0015 or tilt > np.deg2rad(.5):
        raise Rejected("reviewed seed is outside the bounded local stand-off adjustment")
    try:
        q = seed
        for q in tip_pose_segment(checker, seed, tip_goal, orientation, pad, limits):
            if np.max(abs(q[checker.indices] - archived)) > .020:
                raise Rejected("local stand-off adjustment left the reviewed joint branch")
        final = palm_matrix(checker, q)
        error = float(np.linalg.norm(final[:3, :3] @ pad + final[:3, 3] - tip_goal))
        angle = float(Rotation.from_matrix(orientation @ final[:3, :3].T).magnitude())
        evidence["reviewed_standoff_fit"] = dict(translation_error_m=error,
                                                  rotation_error_deg=float(np.degrees(angle)),
                                                  joint_adjustment_rad=float(np.max(abs(q[checker.indices] - archived))))
        if error > .00005 or angle > .0007:
            raise Rejected("local stand-off adjustment did not reach the measured target")
        checker.place(package, q)
        if _collides(checker, q):
            raise Rejected("adjusted stand-off already has forbidden contact")
        return q
    finally:
        checker.start = original


def audit_small_follow(checker, pose, approach, touches, limits, direction, name, band, request, *, floor, witness,
                       distances=(.00025, .00050)):
    from cola_supported_pivot import blocked_contacts, verify_deck_faces
    from screen_supported_roll_arm96 import slot_geometry

    checked = []
    previous = checker.start.copy()
    plan_from_slot = checker.scene.plan_from_slot[:3, :3]
    try:
        for distance in distances:
            summary = dict(distance_m=distance, tested=0, motion_authorized=False, peak_pad_depth_m=0.,
                           no_touch_checks=0)
            checked.append(summary)
            try:
                for offset, index in touches:
                    base = pose.copy()
                    base[:2, 3] += offset
                    start = approach[index]
                    checker.start = start.copy()
                    commands = np.asarray([start, *translated_prefix(checker, start, plan_from_slot @ direction * distance,
                                                                     limits, .00009)])
                    extended = np.empty((2 * len(commands) - 1, len(start)))
                    extended[::2] = commands
                    extended[1::2] = (commands[1:] + commands[:-1]) * .5
                    palm = np.linalg.inv(checker.scene.plan_from_slot) @ palm_matrix(checker, start)
                    for k, q in enumerate(extended):
                        now = np.linalg.inv(checker.scene.plan_from_slot) @ palm_matrix(checker, q)
                        displacement = np.clip((now[:3, 3] - palm[:3, 3]) @ direction, 0., distance)
                        for follow in (0., .5, 1.):
                            body = base.copy()
                            body[:3, 3] += follow * displacement * direction
                            try:
                                if slot_geometry(checker, body):
                                    faces = blocked_contacts(checker.scene, body, sample_limit=None)
                                    if not faces:
                                        raise Rejected("follow support has no readable contact faces")
                                    verify_deck_faces(faces, floor, flat_mesh_witness=witness)
                            except Rejected as exc:
                                summary["first_failure"] = dict(offset_xy_m=offset, sample=k, follow=follow,
                                                                status="payload_collision", reason=str(exc))
                                raise
                            checker.place(body, q)
                            touch = read_side_touch(checker, body, q, name, direction, band, request)
                            if touch["status"] not in ("lateral_pad_touch", "no_touch"):
                                summary["first_failure"] = dict(offset_xy_m=offset, sample=k, follow=follow, **touch)
                                raise Rejected("small follow may create a contact outside the qualified pad")
                            if touch["status"] == "no_touch" and follow != 1.:
                                summary["first_failure"] = dict(offset_xy_m=offset, sample=k, follow=follow, **touch)
                                raise Rejected("the push loses its intended low pad before the target has moved")
                            summary["tested"] += 1
                            summary["no_touch_checks"] += touch["status"] == "no_touch"
                            summary["peak_pad_depth_m"] = max([summary["peak_pad_depth_m"],
                                                              *(w["depth_m"] for w in touch.get("witnesses", []))])
                    require_arm_frames(checker, start[checker.indices], extended[1:, checker.indices], {})
                summary["status"] = "dry_sample_and_midpoint_geometry_checked"
            except Rejected as exc:
                summary.update(status="dry_follow_rejected", reason=str(exc))
    finally:
        checker.start = previous
        checker.place(pose, previous)
    return checked


def yogurt_stock_bodies(hold, target):
    from sapien.physx import PhysxRigidDynamicComponent

    stock = hold.env.actors["products"]
    key, = (name for name, actor in stock.items() if actor is target)
    if not key.endswith("YogurtDrinkBottle:0:3:11:0"):
        raise Rejected("contact witness is restricted to the original short-bottle lane")
    actors = {role: stock[key[:-1] + str(i)] for i, role in enumerate(("front", "second", "third"))}
    bodies = {role: actor._objs[0].find_component_by_type(PhysxRigidDynamicComponent) for role, actor in actors.items()}
    if any(rigid is None or rigid.kinematic for rigid in bodies.values()):
        raise Rejected("contact witness needs the original three dynamic bottles")
    return actors, bodies


def trace_entry(guard, shelf, target, remaining):
    from cola_near_contact_audit96 import capture
    from full_shelf_active_view import entity_names
    from grounded_release_fixture29 import trigger_geometry

    actors, bodies = yogurt_stock_bodies(guard.hold, target)
    stock = set().union(*(entity_names(actor) for actor in actors.values()))
    links = {link.name: link._objs[0] for link in guard.hold.robot.get_links()
             if link.name in guard.fingers | {"gripper_link", "wrist_roll_link", "wrist_flex_link", "forearm_roll_link"}}
    rows, errors = [], []
    previous = guard.previous
    tick = 0

    def witness():
        nonlocal tick
        previous()
        tick += 1
        cmd = guard.guard_commands
        if cmd != 1 and cmd < remaining - 35:
            return
        try:
            row = capture(guard, shelf, actors, stock, bodies, matrix, tick)
            hit = any(guard.target_names.intersection(p["body_order"]) and
                      guard.traced_names.intersection(p["body_order"]) and
                      any(np.linalg.norm(s["impulse_on_first_ns"]) > 1.e-5 for s in p["points"])
                      for p in row["contacts"])
            if (cmd in (1, remaining - 35, remaining - 12, remaining - 2, remaining) and
                    (not rows or rows[-1]["command"] != cmd)) or hit:
                row["shape_gaps"] = trigger_geometry(bodies, links)
                second = trigger_geometry(dict(front=bodies["second"], second=bodies["front"]), links)
                row["shape_gaps"]["links_to_second"] = second["links_to_front"]
            rows.append(row)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            errors.append(dict(command=cmd, substep=tick, reason=str(exc)))

    guard.previous = witness
    return dict(offline_truth_only=True, original_contact_policy=True, rows=rows, errors=errors), previous


def empty_entry(hold, shelf, target, checker, pose, start, connector, approach, first_touch, report, *, connector_nodes,
                slow=False, trace=None, prequiet_guard=None, progress=False,probe_last=None,touch_views=None):
    from dataset_station import capture
    from cola_side_guide import time_guide_segment
    from full_shelf_recipe_close96 import LiveGuard
    from grounded_release_fixture29 import retime_entry_by_joint_motion

    arm = checker.indices
    report.update(status="upright_empty_approach_geometry_check", arm_commands=0, contact_commands=0)
    safe = first_touch - 5
    if safe < 1:
        raise Rejected("cannot retain five sampled increments before any possible first contact")
    path = np.vstack((start, *connector, *approach[:safe + 1]))[:, arm]
    keep = np.r_[True, np.max(np.abs(np.diff(path, axis=0)), axis=1) > 1.e-9]
    nodes = path[keep]
    dt = float(hold.env.control_timestep)
    scale = .5 if slow else 1.
    report["command_time_scale"] = scale
    try:
        forward = retime_entry_by_joint_motion(nodes, dt, max_step=.09 * dt * scale, max_acceleration=.25 * scale**2)
    except Rejected as exc:
        report["continuous_retime_rejected"] = str(exc)
        # Preserve every RRT corner, then recheck the coarser final envelope after timing.
        sparse = np.vstack((connector_nodes, np.asarray(approach[8:safe:8])[:, arm], approach[safe][arm])
                           if safe > 8 else (connector_nodes, approach[safe][arm]))
        sparse = sparse[np.r_[True, np.max(abs(np.diff(sparse, axis=0)), axis=1) > 1.e-9]]
        if np.max(abs(sparse[0] - nodes[0])) > .000001:
            raise Rejected("retiming fallback does not start from the actual arm")
        forward = np.vstack([
            time_guide_segment(np.r_[a, 0.], np.r_[b, 0.], np.arange(7), [7], dt * scale)[:, :7]
            for a, b in zip(sparse[:-1], sparse[1:])])
    if not len(forward) or len(forward) > 2400:
        raise Rejected("checked empty-entry timing exceeds the single-round-trip budget")
    motion = np.vstack((nodes[0], nodes[0], forward, forward[-1]))
    report.update(max_speed_rad_s=float(np.max(abs(np.diff(motion, axis=0))) / dt),
                  max_acceleration_rad_s2=float(np.max(abs(np.diff(motion, n=2, axis=0))) / dt**2))
    if report["max_speed_rad_s"] > .09 * scale or report["max_acceleration_rad_s2"] > .25 * scale**2:
        raise Rejected("empty-entry timing exceeds the selected dynamic limits")
    if trace:
        if len(forward) != trace["expected_forward"] or first_touch != trace["earliest_touch_sample"]:
            raise Rejected("the reconstructed guarded route does not match the original command budget and first touch")
        forward = forward[:trace["ticks"]]
        report["bounded_trace_receipt_sha256"] = trace["sha256"]
    backward = forward[-2::-1]
    backward = np.vstack((backward, nodes[0]))
    report.update(status="upright_empty_approach_geometry_check", arm_commands=0, contact_commands=0,
                  forward_commands=len(forward), earliest_touch_sample=first_touch, precontact_sample=safe)
    if progress:
        print(f"empty_entry_retimed commands={len(forward)} precontact_sample={safe}", flush=True)
    require_arm_frames(checker, nodes[0], forward, report)
    phases = np.vstack((nodes[0], forward))
    probes = np.vstack((phases, (phases[:-1] + phases[1:]) * .5))
    report["empty_sweep_hypotheses"] = 0
    for dx, dy in product((-.001, 0., .001), repeat=2):
        variant = pose.copy()
        variant[:2, 3] += [dx, dy]
        checker.place(variant, start)
        for i, probe in enumerate(probes):
            checker.world.set_qpos_all(probe)
            hits = checker.world.check_collision()
            if hits:
                report["empty_sweep_failure"] = dict(sample=i, offset_xy_m=[dx, dy],
                                                     pairs=[sorted((h.link_name1,h.link_name2)) for h in hits][:8])
                raise Rejected("retimed precontact route is not collision free across the full pose grid")
        report["empty_sweep_hypotheses"] += 1
    report["probes_per_hypothesis"] = len(probes)
    checker.place(pose, start)
    if np.max(abs(hold.joints_now()[4:11] - nodes[0])) > .0001:
        raise Rejected("actual arm is no longer at the checked empty-entry start")
    if np.max(abs(hold.joints_now()[11:13] - start[checker.jaws])) > .0001:
        raise Rejected("actual jaws no longer match the checked empty-entry aperture")
    if progress:
        print(f"empty_entry_geometry_checked hypotheses=9 probes_per_hypothesis={len(probes)}", flush=True)
    guard = prequiet_guard or LiveGuard(hold, shelf, target, trace_neighbor_id=(
        "YogurtDrinkBottle:0:3:11:1" if trace or progress else None))
    guard.shelf_arm_frames = checker.shelf_arm_frames
    report["status"] = "upright_empty_approach_guarded_stop"
    report["tracking_max_abs_rad"] = [0.] * 7
    report["tracking_samples"] = []
    observe = report.pop("capture_dir")
    if trace:
        evidence, previous = trace_entry(guard, shelf, target, trace["ticks"])
        try:
            with guard:
                report["stage"] = "approach_trace"
                for cmd in forward:
                    report["arm_commands"] += 1
                    guard.step(cmd)
                    error = np.abs(hold.joints_now()[4:11] - cmd)
                    report["tracking_max_abs_rad"] = np.maximum(report["tracking_max_abs_rad"], error).tolist()
                    if error.max() > .005:
                        raise Rejected("measured arm deviates from the bounded empty approach by more than 5 mrad")
            report["status"] = "upright_empty_trace_prefix_completed"
        finally:
            hold.env._after_simulation_step = previous
            artifact = observe / "upright_neighbor_trigger_trace.json"
            blob = json.dumps(evidence, allow_nan=False, separators=(",", ":")).encode("ascii")
            artifact.write_bytes(blob)
            report["substep_trace"] = dict(file=artifact.name, sha256=hashlib.sha256(blob).hexdigest(),
                                           rows=len(evidence["rows"]), errors=evidence["errors"])
            report["station"] = hold.report()
            capture(hold.env.get_obs(), observe / "upright_neighbor_trigger_last.npz", include_right_head=True)
        return
    try:
        with guard:
            for stage, series in (("approach", forward), ("retreat", backward)):
                report["stage"] = stage
                if progress:
                    print(f"empty_entry_{stage}_started commands={len(series)}", flush=True)
                for cmd in np.vstack((series, np.repeat(series[-1:], 12, axis=0))):
                    report["arm_commands"] += 1
                    guard.step(cmd)
                    measured_arm = hold.joints_now()[4:11].copy()
                    error = measured_arm - cmd
                    report["tracking_max_abs_rad"] = np.maximum(report["tracking_max_abs_rad"], abs(error)).tolist()
                    if report["arm_commands"] % 20 == 1:
                        report["tracking_samples"].append(dict(tick=report["arm_commands"], error_rad=error.tolist()))
                    if np.max(abs(error)) > .005:
                        report["tracking_stop"] = dict(command_index=report["arm_commands"],
                                                       measured_rad=measured_arm.tolist(), commanded_rad=cmd.tolist(),
                                                       error_rad=error.tolist())
                        raise Rejected("measured arm deviates from the bounded empty approach by more than 5 mrad")
                end_error = float(np.max(abs(hold.joints_now()[4:11] - series[-1])))
                report[f"{stage}_end_error_rad"] = end_error
                if end_error > .001:
                    raise Rejected("empty approach does not settle at the checked phase endpoint")
                filename = f"upright_empty_{stage}.npz"
                capture(hold.env.get_obs(), observe / filename, include_right_head=True)
                report[f"{stage}_capture"] = filename
                if stage=="approach" and probe_last is not None:
                    shoulder_probe(guard,np.asarray(approach[safe:probe_last+1])[:,arm],report,observe,touch_views)
        if probe_last is None:
            report["status"] = "upright_empty_approach_and_retreat_verified"
        else:
            report["status"] = ("shoulder_touch_and_return_verified" if report["touch"]["loaded"]
                                else "shoulder_no_touch_returned")
    finally:
        report.update(peak_neighbor_m=guard.peak_neighbor_m, station=hold.report())
        if prequiet_guard:
            report["prequiet_stock_reference_preserved"] = True
        if prequiet_guard or progress:
            report["last_contact_trace"] = list(guard.trace_tail)[-8:]
        if progress and report["status"] == "upright_empty_approach_guarded_stop":
            if hasattr(guard,"target_motion_stop"):
                report["target_motion_stop_audit_only"]=guard.target_motion_stop
            filename = "upright_empty_stop.npz"
            capture(hold.env.get_obs(), observe / filename, include_right_head=True)
            report["guard_stop_capture"] = filename
            report["measured_stop_arm_rad"] = hold.joints_now()[4:11].tolist()


def audit_frozen_lateral_stop(hold, shelf, target, out, filename, nominal, model, published):
    from grounded_release_fixture29 import trigger_geometry
    from yogurt_lane_visual_gap import audit_visual_lane

    frame = matrix(shelf)
    actors, bodies = yogurt_stock_bodies(hold, target)
    links = {link.name: link._objs[0] for link in hold.robot.get_links()
             if link.name in {"l_gripper_finger_link", "r_gripper_finger_link", "gripper_link",
                              "wrist_roll_link", "wrist_flex_link", "forearm_roll_link"}}
    truth = {k: np.linalg.solve(frame, matrix(item)).tolist() for k, item in actors.items()}
    result = dict(motion_authorized=False, arm_commands_after_stop=0, strongest_action="freeze",
                  frozen_capture=filename, physical_pose_shelf_audit_only=truth,
                  physical_gaps_audit_only=trigger_geometry(bodies, links))
    try:
        result["rgbd_fit"] = audit_visual_lane(
            {"offline_stock_pose_by_capture": {filename: truth}}, frame, out, nominal, model, published,
            bodies, (-1., 0.), frozen_frame=filename)
    except Rejected as exc:
        result["rgbd_fit"] = dict(status="frozen_view_rejected", reason=str(exc))
    return result


def matched_station_hold(hold, shelf, target, out, ticks, receipt, wake=None):
    from cola_near_contact_audit96 import rigid_readback
    from dataset_station import capture
    from full_shelf_recipe_close96 import LiveGuard

    arm = hold.joints_now()[4:11].copy()
    guard = LiveGuard(hold, shelf, target, trace_neighbor_id="YogurtDrinkBottle:0:3:11:1")
    report = dict(status="upright_matched_static_guard_stop", matched_receipt_sha256=receipt,
                  planned_holds=ticks, hold_commands=0, arm_motion_commands=0, push_commands=0)
    wake_tick = 439 if wake == "all" else 420
    with guard:
        try:
            for index in range(ticks):
                if wake and (index + 1 == wake_tick or (wake == "staged" and index + 1 == 439)):
                    _, bodies = yogurt_stock_bodies(hold, target)
                    before = {role: rigid_readback(rigid) for role, rigid in bodies.items()}
                    if wake == "staged":
                        selected = (("front",) if index + 1 == wake_tick
                                    else tuple(role for role in bodies if before[role]["sleeping"]))
                    else:
                        selected = tuple(bodies) if wake == "all" else (wake,)
                    if not all(before[role]["sleeping"] for role in selected):
                        raise Rejected("selected target was already awake when the stationary control reached the wake point")
                    for role in selected:
                        bodies[role].wake_up()
                    event = dict(role=wake, selected=list(selected), command=index + 1, before=before,
                                 after={role: rigid_readback(rigid) for role, rigid in bodies.items()})
                    if wake == "staged":
                        report.setdefault("stationary_wake_sequence", []).append(event)
                    else:
                        report["stationary_wake"] = event
                report["hold_commands"] += 1
                guard.step(arm)
                if np.max(abs(hold.joints_now()[4:11] - arm)) > .005:
                    raise Rejected("arm moved away from the matched stationary baseline")
        except Rejected as exc:
            report["reason"] = str(exc)
        else:
            report["status"] = "upright_matched_static_no_guard_stop"
    capture(hold.env.get_obs(), out / "upright_matched_static_last.npz", include_right_head=True)
    report.update(raw_contact_trace=list(guard.trace_tail)[-30:], peak_neighbor_m=guard.peak_neighbor_m,
                  station=hold.report())
    return report


def prequiet_stock(hold, shelf, target, before, nominal, model, inverse, out, *, mode):
    from cola_near_contact_audit96 import rigid_readback
    from dataset_station import capture
    from full_shelf_recipe_close96 import LiveGuard

    guard = LiveGuard(hold, shelf, target, trace_neighbor_id="YogurtDrinkBottle:0:3:11:1")
    _, bodies = yogurt_stock_bodies(hold, target)
    initial = {role: rigid_readback(body) for role, body in bodies.items()}
    report = dict(status="upright_prequiet_not_admitted", identity_verified=True, simulation_only=True, mode=mode,
                  watch=initial, hold_commands=0, observations=[])
    if not all(state["sleeping"] for state in initial.values()):
        return report, guard, None
    arm = hold.joints_now()[4:11].copy()
    measure = None
    with guard:
        try:
            selected = tuple(bodies) if mode == "all" else ("front",)
            for role in selected:
                bodies[role].wake_up()
            report["explicitly_awakened"] = list(selected)
            for window in range(8):
                for _ in range(12):
                    report["hold_commands"] += 1
                    guard.step(arm)
                    if np.max(abs(hold.joints_now()[4:11] - arm)) > .005:
                        raise Rejected("arm drift violates the stationary prequiet control")
                measure = compare_upright(before, sensor_views(hold.env.get_obs(), inverse), nominal, model)
                report["observations"].append(measure)
                reads = {role: rigid_readback(body) for role, body in bodies.items()}
                quiet = all(np.linalg.norm(s["linear_velocity_world_m_s"]) <= .001
                            and np.linalg.norm(s["angular_velocity_world_rad_s"]) <= .015 for s in reads.values())
                if window >= 3 and quiet and stable_pair(*report["observations"][-2:]):
                    report.update(status="upright_prequiet_vision_confirmed", last_dynamics=reads)
                    break
        except Rejected as exc:
            report["reason"] = str(exc)
    report.update(peak_neighbor_m=guard.peak_neighbor_m, last_contact_trace=list(guard.trace_tail)[-8:])
    capture(hold.env.get_obs(), out / "upright_prequiet_last.npz", include_right_head=True)
    return report, guard, measure


def rear_slot_rgbd(measured_views, model, published):
    from full_shelf_recovery_probe import checked
    from short_bottle_upright_audit import local_pose
    from verified_shelf_variant import SHA

    manifest = json.loads(checked(published / "manifest.json", SHA["manifest.json"]))
    item, = (r for r in manifest["placement_records"] if [r[k] for k in ("level", "column", "row")] == [4, 12, 2])
    crop = np.asarray([item["collision_min_m"], item["collision_max_m"]], dtype=float)
    crop[0, 2] += .015
    estimates = {}
    for key, view in measured_views.items():
        try:
            estimates[key] = local_pose({key: view}, crop, model)
        except Rejected as exc:
            from full_shelf_visual_probe import points_and_pixels
            points, _, _ = points_and_pixels({key: view}, crop)
            estimates[key] = dict(unresolved=str(exc), raw_crop_points=len(points))
    return estimates


def audit_lane_gap(hold, frame, target, visual_pose, nominal, model, measured_views, planner, published):
    import mplib
    from dsynth.planning.utils import SapienPlanningWorldV2
    from mplib.collision_detection.fcl import FCLObject

    from cherry_contact_audit29 import pair_gap

    actors, bodies = yogurt_stock_bodies(hold, target)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(published, nominal)
    shapes = collision_support_points(checker.scene)
    pose = visual_pose.copy()
    pose[2, 3] += cell.floor - (shapes @ pose[2, :3] + pose[2, 3]).min()
    plan = checker.scene.plan_from_slot
    from_plan = np.linalg.inv(plan)
    truth = np.linalg.solve(frame, matrix(target))
    rear, = (o for name, o in checker.scene.obstacles if "YogurtDrinkBottle:0:3:11:1_" in name)
    physical = {role: SapienPlanningWorldV2.convert_physx_component(bodies[role]) for role in ("front", "second")}
    if any(obj is None for obj in physical.values()):
        raise Rejected("rear-gap audit requires both original physical collision hulls")
    rows = []
    for label, candidate in (("rgbd", pose), ("truth_orientation_only", np.column_stack((truth[:, :3], pose[:, 3]))),
                              ("truth", truth)):
        for dx, dy in product((-.001, 0., .001), repeat=2):
            varied = candidate.copy()
            varied[:2, 3] += [dx, dy]
            transform = plan @ varied
            quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
            proxy = FCLObject(checker.label, mplib.Pose(p=transform[:3, 3], q=quaternion),
                              checker.scene.shapes, checker.scene.offsets)
            result = pair_gap(proxy, rear, from_plan)
            rows.append(dict(source=label, offset_xy_m=[dx, dy], **result))
    rear_rgbd = rear_slot_rgbd(measured_views, model, published)
    return dict(offline_truth_only=True, motion_authorized=False, planning_hypotheses=rows, rear_rgbd=rear_rgbd,
                shelf_pose_rgbd_front=pose.tolist(),
                shelf_pose_truth={role: np.linalg.solve(frame, matrix(actor)).tolist() for role, actor in actors.items()},
                physical_front_second=pair_gap(physical["front"], physical["second"], np.linalg.inv(frame)),
                offsets={role: [[float(s.contact_offset), float(s.rest_offset)] for s in body.collision_shapes]
                         for role, body in bodies.items()})


def audit_rear_head_scan(hold, frame, pose, guard, out, planner, model, published, *, stage="rear_gap",
                        goals=((-0.34, .24), (.34, .24))):
    from cherry_head_acquisition import sample_head_views
    from short_bottle_upright_audit import read_views

    report = {}
    arm = hold.joints_now()[4:11].copy()
    actors, _ = yogurt_stock_bodies(hold, guard.target)
    truth = report["offline_stock_pose_by_capture"] = {}

    def record_stock(name):
        truth[name] = {role: np.linalg.solve(frame, matrix(actor)).tolist() for role, actor in actors.items()}

    try:
        with guard:
            sample_head_views(guard, frame, planner, pose, arm, None, out, stage, report,
                              goals=goals, attached=False, on_capture=record_stock)
    except Rejected as exc:
        report.update(status="rear_head_scan_guarded_stop", reason=str(exc))
    report["arm_motion_commands"] = 0
    report["neighbor_peak_m_from_prequiet_start"] = guard.peak_neighbor_m
    inverse = np.linalg.inv(frame)
    report["rear_fits"] = {r["file"]: rear_slot_rgbd(read_views(out / r["file"], inverse), model, published)
                           for r in report.get("accepted", [])}
    return report


def audit_weak_front(report, measured, hold, shelf, target, frame, out, nominal, model, published, before,
                     planner, head_angles):
    from full_shelf_recipe_close96 import LiveGuard
    from payload_geometry import visual_matrix
    from yogurt_front_head_refit import refit_front

    seed = measured.get("views", {}).get("wrist", {}).get("post")
    if seed is None:
        return dict(report, reason="wrist cannot supply a bounded visual seed", motion_authorized=False)
    guard = LiveGuard(hold, shelf, target)
    evidence = audit_rear_head_scan(hold, frame, visual_matrix(seed), guard, out, planner, model, published,
                                   stage="weak_station_front", goals=head_angles)
    report["weak_front_scan"] = evidence
    try:
        report["front_active_fit"] = refit_front(evidence, frame, out, nominal, model, published, before)
    except Rejected as exc:
        return dict(report, status="front_active_fit_rejected", reason=str(exc), motion_authorized=False)
    if report["front_active_fit"]["status"] == "head_and_wrist_confirm_same_front_geometry":
        offset = np.asarray(report["front_active_fit"]["median_origin_delta_m"][:2])
        if np.linalg.norm(offset) > 0.:
            audit_scan_lane(report, "weak_front_scan", hold, target, frame, out, nominal, model, published,
                            direction=-offset / np.linalg.norm(offset))
    return dict(report, status="front_active_fit_audited", motion_authorized=False)


def audit_scan_lane(report, key, hold, target, frame, out, nominal, model, published,
                    direction=(-.92329, .38410)):
    from yogurt_lane_visual_gap import audit_visual_lane

    _, bodies = yogurt_stock_bodies(hold, target)
    try:
        report[key]["paired_rgbd_gap"] = audit_visual_lane(
            report[key], frame, out, nominal, model, published, bodies, direction)
    except Rejected as exc:
        report[key]["paired_rgbd_gap"] = dict(status="paired_gap_rejected", reason=str(exc), motion_authorized=False)


def screen_upright_push(hold, shelf, target, before, after, nominal, model, *, planner, published, aisle_side=False,
                        rolled_pad=False, mesh_pad=False, reviewed_entry=None, out=None, slow_entry=False,
                        audit_return_2d=False, audit_return_contact=False, audit_return_follow=False, matched_hold=None,
                        trace_motion=None, wake_control=None, prequiet=None, prequiet_mode="all", gap_audit=False,
                        rear_head_scan=False, rear_head_baseline=False, weak_head_audit=None,
                        weak_head_first_touch=False, lateral_entry=None, lateral_wake_study=None,
                        water_dry=False, water_grasp_mode=None):
    import trimesh
    from mplib.collision_detection.fcl import CollisionRequest

    frame = matrix(shelf)
    inv = np.linalg.inv(frame)
    sequence = [compare_upright(before, after, nominal, model)]
    report = dict(status="upright_recenter_not_admitted", commands=0, candidates=[], passive_observations=sequence,
                  aisle_side=aisle_side, rolled_pad=rolled_pad, mesh_pad=mesh_pad)
    for _ in range(12 if water_dry else 4):
        for _ in range(12):
            hold.step()
        measured = compare_upright(before, sensor_views(hold.env.get_obs(), inv), nominal, model)
        sequence.append(measured)
        if stable_pair(sequence[-2], measured, check_axis=water_dry):
            break
    report["observation"] = measured
    water_tip_screen = False
    if weak_head_audit:
        report = audit_weak_front(report, measured, hold, shelf, target, frame, out, nominal, model, published,
                                 before, planner, weak_head_audit)
        if lateral_wake_study:
            pair = report.get("weak_front_scan", {}).get("paired_rgbd_gap", {})
            if pair.get("status") != "paired_collision_geometry_audited":
                return dict(report, reason="stationary control requires the matched paired RGB-D scan")
            rest = matched_station_hold(hold, shelf, target, out, 500, None, wake=lateral_wake_study)
            report["matched_hold"] = rest
            from cherry_contact_audit29 import pair_gap
            from dsynth.planning.utils import SapienPlanningWorldV2

            _, stock = yogurt_stock_bodies(hold, target)
            geometry = [SapienPlanningWorldV2.convert_physx_component(stock[role]) for role in ("front", "second")]
            if all(item is not None for item in geometry):
                rest["final_physical_gap_audit_only"] = pair_gap(*geometry, inv)
            return dict(report, status=rest["status"], motion_authorized=False)
        if not weak_head_first_touch:
            return report
        active = report.get("front_active_fit", {})
        pair = report.get("weak_front_scan", {}).get("paired_rgbd_gap", {})
        stages = pair.get("swept", {})
        if (active.get("status") != "head_and_wrist_confirm_same_front_geometry"
                or any(stages.get(k, {}).get("independent", {}).get("unsafe", 1)
                       for k in ("at_rest", "existing_inward_025"))):
            return dict(report, reason="active fit or paired first-stroke geometry not admitted")
        if lateral_entry:
            consistency = {}
            for role, source in lateral_entry["shelf_poses"].items():
                reference = np.asarray(source)
                current = np.asarray(pair["shelf_pose_rgbd"][role])
                error = float(np.linalg.norm(current[:3, 3] - reference[:3, 3]))
                angle = float(Rotation.from_matrix(current[:3, :3] @ reference[:3, :3].T).magnitude())
                consistency[role] = dict(position_error_m=error, rotation_error_deg=float(np.degrees(angle)))
                if error > .0005 or angle > np.deg2rad(.5):
                    return dict(report, reason="local shelf depth does not reproduce the reviewed stock geometry",
                                source_agreement=consistency)
            report["lateral_entry_check"] = dict(receipt_sha256=lateral_entry["sha256"], source_agreement=consistency)
        offset = np.asarray(active["median_origin_delta_m"], dtype=float)
        if (not .0025 <= abs(offset[0]) <= .005 or abs(offset[1]) > .002
                or abs(offset[2]) > .0015 or max(active["tilt_range_deg"]) > 3.):
            return dict(report, reason="active observation lies outside the dry near-upright portfolio")
        pose = np.asarray(pair["shelf_pose_rgbd"]["front"])
        # Test the original travel window; the remaining depth error is retained for later verification.
        bounded = np.array([-offset[0], np.clip(-offset[1], -.0015, .0015)])
        delta = np.r_[bounded, 0.]
        measured = dict(median_origin_delta_m=(-delta).tolist())
        report["unrecovered_depth_m"] = float(offset[1] + bounded[1])
        audit_return_2d = audit_return_contact = audit_return_follow = True
        rear_head_baseline = rear_head_scan = gap_audit = False
    else:
        if not stable_pair(sequence[-2], measured, check_axis=water_dry):
            return dict(report, reason="consecutive calibrated views did not establish a settled displacement")
        try:
            pose, delta = lateral_recenter(measured, float(model.z[-1]), water_dry=water_dry)
        except Rejected as exc:
            if not water_dry or measured["absolute_tilt_deg_range"][1] <= 3.:
                return dict(report, reason=str(exc))
            try:
                pose, delta = lateral_recenter(measured, float(model.z[-1]), water_dry=True, tip_screen=True)
            except Rejected as rejected:
                return dict(report, reason=str(rejected))
            water_tip_screen = True
    if water_dry:
        audit_return_contact = audit_return_follow = True
        aisle_side = mesh_pad = True
        report["selected_phase"] = "water_dry_lateral_prefix_only"
        report["unrecovered_depth_m"] = float(measured["median_origin_delta_m"][1])
    if matched_hold:
        if not np.allclose(measured["median_origin_delta_m"], matched_hold["observed_delta"], rtol=0., atol=.0001):
            return dict(report, reason="matched hold did not reproduce the original visual displacement")
        hold_control = matched_station_hold(hold, shelf, target, out, matched_hold["ticks"], matched_hold["sha256"])
        return dict(report, status=hold_control["status"], matched_hold=hold_control)
    if wake_control:
        hold_control = matched_station_hold(hold, shelf, target, out, 450, None, wake=wake_control)
        return dict(report, status=hold_control["status"], matched_hold=hold_control)
    prequiet_guard = None
    if gap_audit:
        report["gap_before"] = audit_lane_gap(hold, frame, target, pose, nominal, model,
                                              sensor_views(hold.env.get_obs(), inv), planner, published)
        if rear_head_baseline:
            from full_shelf_recipe_close96 import LiveGuard

            baseline_guard = LiveGuard(hold, shelf, target)
            report["rear_head_baseline"] = audit_rear_head_scan(
                hold, frame, np.asarray(report["gap_before"]["shelf_pose_rgbd_front"]), baseline_guard, out,
                planner, model, published, stage="rear_gap_before")
            if report["rear_head_baseline"]["status"] != "head_acquisition_complete":
                return dict(report, status="upright_rear_baseline_scan_stopped", motion_authorized=False)
            audit_scan_lane(report, "rear_head_baseline", hold, target, frame, out, nominal, model, published)
    if (prequiet or gap_audit) and not weak_head_first_touch:
        quiet_report, prequiet_guard, fresh = prequiet_stock(hold, shelf, target, before, nominal, model, inv, out,
                                                            mode=prequiet_mode)
        quiet_report["receipt_sha256"] = prequiet
        report["prequiet"] = quiet_report
        if quiet_report["status"] != "upright_prequiet_vision_confirmed":
            return dict(report, status=quiet_report["status"])
        report["observation"] = measured = fresh
        try:
            pose, delta = lateral_recenter(fresh, float(model.z[-1]))
        except Rejected as exc:
            return dict(report, reason=f"after prequiet: {exc}")
        if gap_audit:
            report["gap_after"] = audit_lane_gap(hold, frame, target, pose, nominal, model,
                                                 sensor_views(hold.env.get_obs(), inv), planner, published)
            if rear_head_scan:
                report["rear_head_scan"] = audit_rear_head_scan(hold, frame,
                    np.asarray(report["gap_after"]["shelf_pose_rgbd_front"]), prequiet_guard, out, planner, model,
                    published)
                audit_scan_lane(report, "rear_head_scan", hold, target, frame, out, nominal, model, published)
            return dict(report, status="upright_front_and_rear_gap_audited", motion_authorized=False)
    cell = cell_from_verified_shelf(published, nominal)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    hull = collision_support_points(checker.scene)
    h = float(cell.floor - (hull @ pose[2, :3] + pose[2, 3]).min())
    if abs(h) > .0015:
        return dict(report, reason="depth pose and deck do not agree in height", contact_height_error_m=h)
    pose[2, 3] += h
    shelf_limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    deck = trimesh.load(published / "scene/shelf_metal_lateral_gap2.glb", force="scene").to_mesh()
    flat, _ = verified_flat_deck_witness(deck, cell)
    if water_grasp_mode == "water_landing_grid":
        try:
            landing = screen_water_landing_grid(checker, target, model, cell, nominal, flat)
        except Rejected as exc:
            return dict(report, status="water_landing_not_admitted", reason=str(exc), motion_authorized=False)
        return dict(report, status=landing["status"], water_landing_grid=landing, motion_authorized=False)
    if water_grasp_mode:
        try:
            result = screen_water_bilateral(hold, shelf, target, pose, nominal, model, cell, planner,
                                            sensor_views(hold.env.get_obs(), inv), water_grasp_mode,
                                            depth=report["unrecovered_depth_m"], floor_witness=flat)
        except Rejected as exc:
            return dict(report, status="water_bilateral_not_admitted", reason=str(exc), motion_authorized=False)
        return dict(report, status=result["status"], water_bilateral=result, motion_authorized=False)
    if water_tip_screen:
        try:
            support = screen_water_supported_recenter(checker, pose, delta, target, model, cell, flat)
        except Rejected as exc:
            return dict(report, status="water_supported_righting_not_admitted", reason=str(exc),
                        motion_authorized=False)
        report["water_supported_righting"] = support
        supported = support["checked_nodes"] == support["expected_nodes"]
        return dict(report, status="water_supported_righting_geometry_checked" if supported
                    else "water_supported_righting_not_admitted", motion_authorized=False)
    selected_support = None
    if audit_return_2d:
        try:
            correction = -np.asarray(measured["median_origin_delta_m"][:2])
            routes = []
            for label, samples in planar_return_hypotheses(pose, correction):
                result = inspect_clipped_support(checker, target, model, cell, samples, flat)
                routes.append(dict(order=label, target_xy_m=samples[-1, :2, 3].tolist(), **result))
            report.update(status="upright_two_axis_footprint_audit", correction_xy_m=correction.tolist(),
                          motion_authorized=False, routes=routes)
            straight = routes[0]
            if not audit_return_contact:
                return report
            if weak_head_first_touch:
                nodes = 1 + int(np.ceil(abs(correction[0]) / .00025))
                bridge_count = 2 * nodes - 1
                lateral = routes[1]
                if (lateral["checked_nodes"] < bridge_count
                        or stages.get("lateral_025", {}).get("independent", {}).get("unsafe", 1)):
                    return dict(report, reason="no independently clear first lateral phase")
                selected_support = dict(lateral, checked_nodes=bridge_count, expected_nodes=bridge_count,
                                        nodes=lateral["nodes"][:bridge_count])
                delta = np.array([correction[0], 0., 0.])
                report["selected_phase"] = "lateral_prefix_only"
                report["unrecovered_depth_m"] = float(offset[1])
            else:
                if straight["checked_nodes"] != straight["expected_nodes"]:
                    return report
                selected_support = straight
                delta = np.r_[correction, 0.]
            aisle_side = mesh_pad = True
        except (Rejected, ValueError) as exc:
            return dict(report, reason=str(exc), motion_authorized=False)
    pose_path = np.repeat(pose[None], 1 + int(np.ceil(np.linalg.norm(delta) / .00025)), axis=0)
    pose_path[:, :3, 3] += np.linspace(0., 1., len(pose_path))[:, None] * delta
    report.update(proposed_delta_shelf_m=delta.tolist(), measured_pose_shelf=pose.tolist(), payload={})
    footprint_only = False
    if not check_payload_path(checker, pose, pose_path, hull, shelf_limits, report["payload"],
                              independently_check=model.support_points(144), take_witness=True,
                              deck_faces_only=True, flat_mesh_witness=flat, deck_plane_uncertainty=True):
        if aisle_side and "deck margin" in report["payload"].get("reason", ""):
            try:
                result = (selected_support if selected_support is not None
                          else inspect_clipped_support(checker, target, model, cell, pose_path, flat))
                report["clipped_footprint_diagnostic"] = result
                footprint_only = result["checked_nodes"] == result["expected_nodes"]
            except (Rejected, ValueError) as exc:
                report["clipped_footprint_diagnostic"] = dict(reason=str(exc), motion_authorized=False)
        if not footprint_only:
            return report
    report.update(status=("upright_two_axis_contact_not_admitted" if audit_return_contact
                          else "upright_recenter_footprint_diagnostic_only" if footprint_only
                          else "upright_recenter_payload_geometry_checked"), motion_authorized=False)
    start = checker.start.copy()
    plan = checker.scene.plan_from_slot
    rot = plan[:3, :3]
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    inward = delta / np.linalg.norm(delta)
    request = CollisionRequest(num_max_contacts=16, enable_contact=True)
    if mesh_pad:
        from cola_underbody_support import link_collision_points
        fingerprints = {side: link_collision_points(checker, pose, start,
                                                     f"{side}_gripper_finger_link") for side in ("l", "r")}
        approach_angles = (0., -12., 12.) if audit_return_contact else (0., 12.)
        candidates = product((.22, .30, .38), (0., -12., 12.), (1., -1.), approach_angles, (-8., -4., 4., 8.))
    elif rolled_pad:
        candidates = product((.22, .30, .38), (12.,), (1.,), (0., 12.), (-16., -8., 8., 16.))
    else:
        candidates = product((.22, .30, .38), (0., -12., 12.), (1., -1.),
                             (0., 12., 24.) if aisle_side else (0.,), (0.,))
    for fraction, degrees, side, contact_angle, roll in candidates:
        band = float(fraction * model.z[-1])
        angle = np.deg2rad(contact_angle) * np.sign(inward[0])
        approach_dir = Rotation.from_rotvec([0., 0., angle]).apply(inward)
        radial = -approach_dir + pose[:3, 2] * (approach_dir @ pose[:3, 2])
        radial /= np.linalg.norm(radial)
        contact = pose[:3, 3] + band * pose[:3, 2] + np.interp(band, model.z, model.radius) * radial
        stand = contact - .007 * approach_dir
        forward = Rotation.from_euler("z", degrees, degrees=True).apply([0., 1., 0.])
        closing = np.cross(forward, [0., 0., 1.])
        basis = np.column_stack((np.cross(closing, forward), closing, forward))
        if roll:
            basis = Rotation.from_rotvec(np.deg2rad(roll) * forward).as_matrix() @ basis
        jaw = checker.jaws[1 if side > 0. else 0]
        tip = np.array([0., side * (start[jaw] + .00685), .031])
        finger = "r_gripper_finger_link" if side > 0. else "l_gripper_finger_link"
        row = dict(contact_height_fraction=fraction, yaw_deg=degrees, finger=finger, branches=[],
                   contact_from_aisle_deg=contact_angle, finger_roll_deg=roll)
        if trace_motion and not all(row[key] == value for key, value in trace_motion["candidate"].items()):
            continue
        if lateral_entry and not all(row[key] == value for key, value in lateral_entry["candidate"].items()):
            continue
        report["candidates"].append(row)
        try:
            if mesh_pad:
                tip, span = first_pad_anchor(fingerprints["r" if side > 0 else "l"], basis,
                                             approach_dir, pose[:3, 2])
                row.update(mesh_pad_anchor_m=tip.tolist(), predicted_axial_span_m=span)
            if trace_motion:
                fixed = start.copy()
                fixed[checker.indices] = trace_motion["nodes"][-1]
                goals = [fixed]
            elif lateral_entry:
                goals = [refine_reviewed_standoff(checker, pose, start, np.asarray(lateral_entry["endpoint_rad"]),
                                                  rot @ stand + plan[:3, 3], rot @ basis, tip, limits, row)]
            else:
                goals = wrist_ik_goals(checker, pose, start, rot @ stand + plan[:3, 3], rot @ basis,
                                      tip, limits, row, seeds=8)
            for index, q in enumerate(goals[:2]):
                branch = dict(branch=1 if lateral_entry else index)
                row["branches"].append(branch)
                try:
                    approach = [q, *translated_prefix(checker, q, rot @ approach_dir * .009, limits, .00015)]
                    touch = branch["contact"] = side_touch(checker, pose, approach, finger, inward, band, request)
                    if touch["status"] != "lateral_pad_touch":
                        continue
                    if trace_motion:
                        from cherry_dense_connector29 import edge_samples
                        nodes = np.asarray(trace_motion["nodes"])
                        if np.max(abs(nodes[0] - start[checker.indices])) > .000001:
                            raise Rejected("traced connector no longer starts at the same measured arm pose")
                        sampled = np.vstack([edge_samples(a, b) for a, b in zip(nodes[:-1], nodes[1:])])
                        connector = np.repeat(start[None], len(sampled), axis=0)
                        connector[:, checker.indices] = sampled
                        connector = list(connector)
                        branch["nodes_rad"] = nodes.tolist()
                    else:
                        connector = connected_wrist_branch(checker, pose, start, q, limits, branch)
                    last = touch["index"]
                    first = last
                    touches = [([0., 0.], first)]
                    if aisle_side:
                        offsets = (tuple((a, b) for a, b in product((-.001, 0., .001), repeat=2) if a or b)
                                   if (reviewed_entry or audit_return_contact)
                                   else ((-.001, 0.), (.001, 0.), (0., -.001), (0., .001)))
                        connector_samples = [*connector, *((a + b) * .5 for a, b in
                                                          zip([start, *connector[:-1]], connector))]
                        for dx, dy in offsets:
                            variant = pose.copy()
                            variant[:2, 3] += [dx, dy]
                            check = side_touch(checker, variant, approach, finger, inward, band, request)
                            branch.setdefault("contact_pose_family", []).append(dict(offset_xy_m=[dx, dy], **check))
                            if check["status"] != "lateral_pad_touch":
                                raise Rejected("contact fails the original one-millimetre pose family")
                            last = max(last, check["index"])
                            first = min(first, check["index"])
                            touches.append(([dx, dy], check["index"]))
                            checker.place(variant, start)
                            if any(_collides(checker, q) for q in connector_samples):
                                raise Rejected("empty entry fails the one-millimetre pose family")
                    path = np.asarray([*connector, *approach[:1 + last]])[:, checker.indices]
                    require_arm_frames(checker, start[checker.indices], path, branch)
                    if audit_return_contact:
                        report["candidate_contact"] = dict(hypotheses=9, earliest_sample=first, latest_sample=last,
                                                           finger=finger, yaw_deg=degrees, roll_deg=roll,
                                                           direction_shelf=approach_dir.tolist(),
                                                           bands=[float(band) - .010, float(band) + .010])
                        if audit_return_follow:
                            report["follow_checks"] = audit_small_follow(checker, pose, approach, touches, limits,
                                                                         inward, finger, band, request,
                                                                         floor=cell.floor, witness=flat,
                                                                         distances=(.00025,) if weak_head_first_touch
                                                                         else (.00025, .00050))
                        if water_dry:
                            return dict(report, status="water_lateral_first_touch_geometry_checked")
                        if weak_head_first_touch:
                            outcomes = report.setdefault("lateral_stroke_candidates", [])
                            outcomes.append(dict(contact=report["candidate_contact"], branch=index,
                                                 follow_checks=report["follow_checks"]))
                            stroke = report["follow_checks"][0]
                            print("lateral_stroke_checked", json.dumps(dict(
                                candidate=report["candidate_contact"], branch=index, status=stroke["status"],
                                tested=stroke["tested"], reason=stroke.get("reason")), allow_nan=False),
                                flush=True)
                            if stroke["status"] == "dry_sample_and_midpoint_geometry_checked":
                                if lateral_entry:
                                    trial = report["guarded_empty_entry"] = dict(
                                        status="upright_empty_approach_not_admitted",
                                        receipt_sha256=lateral_entry["sha256"], capture_dir=out,
                                        arm_commands=0, contact_commands=0)
                                    try:
                                        empty_entry(hold, shelf, target, checker, pose, start, connector, approach,
                                                    first, trial, connector_nodes=branch["nodes_rad"], slow=True,
                                                    progress=True)
                                    except Rejected as exc:
                                        trial.update(reason=str(exc))
                                    finally:
                                        trial.pop("capture_dir", None)
                                    if "guard_stop_capture" in trial:
                                        try:
                                            report["frozen_stop_analysis"] = audit_frozen_lateral_stop(
                                                hold, shelf, target, out, trial["guard_stop_capture"],
                                                nominal, model, published)
                                        except (Rejected, ValueError, RuntimeError) as exc:
                                            report["frozen_stop_analysis"] = dict(
                                                status="frozen_stop_observation_rejected", reason=str(exc),
                                                arm_commands_after_stop=0, motion_authorized=False)
                                    return dict(report, status=trial["status"], commands=trial["arm_commands"])
                                return dict(report, status="upright_lateral_first_stroke_geometry_checked")
                            if len(outcomes) >= 6:
                                return dict(report, status="upright_lateral_first_stroke_candidates_rejected")
                            continue
                        return dict(report, status="upright_two_axis_first_touch_geometry_checked")
                    if reviewed_entry:
                        trial = report["guarded_empty_entry"] = dict(status="upright_empty_approach_not_admitted",
                                                                     receipt_sha256=reviewed_entry, capture_dir=out)
                        try:
                            empty_entry(hold, shelf, target, checker, pose, start, connector, approach, first, trial,
                                        connector_nodes=branch["nodes_rad"], slow=slow_entry, trace=trace_motion,
                                        prequiet_guard=prequiet_guard)
                        except Rejected as exc:
                            trial.update(reason=str(exc))
                        finally:
                            trial.pop("capture_dir", None)
                        return dict(report, status=trial["status"], commands=trial.get("arm_commands", 0))
                    return dict(report, status=("upright_recenter_footprint_and_touch_diagnostic_only" if footprint_only
                                                else "upright_recenter_nominal_touch_checked"))
                except Rejected as exc:
                    branch["reason"] = str(exc)
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(pose, start)
    return report


def shoulder_reference(measured):
    if measured["status"]!="upright_geometry_consistent" or measured["absolute_tilt_deg_range"][1]>3.:
        raise Rejected("no consistent upright reference")
    fits = [v["post"] for v in measured["views"].values() if "post" in v]
    origins = np.array([f["origin_m"] for f in fits])
    if (len(fits)<2 or not np.isfinite(origins).all()
            or np.max(np.linalg.norm(origins[:,None]-origins,axis=2))>.003
            or not np.linalg.norm(measured["median_origin_delta_m"])<=.0015):
        raise Rejected("unstable or inconsistent shoulder origin")
    pose = np.eye(4)
    pose[:3,:3] = upright_to(np.mean([f["upright"] for f in fits],axis=0))
    pose[:3,3] = np.median(origins,axis=0)
    return pose


def reversible_touch_path(nodes,dt):
    """Check every possible first-touch reversal, including the turn-around acceleration."""
    from cola_side_guide import time_guide_segment
    nodes = np.asarray(nodes,dtype=float)
    if (nodes.ndim!=2 or nodes.shape[1]!=7 or not 2<=len(nodes)<=32
            or not np.isfinite(nodes).all() or not .001<=dt<=.05):
        raise Rejected("invalid fingertip probe nodes")
    parts = []
    for a,b in zip(nodes,nodes[1:]):
        if np.max(abs(a-b))>.001:
            raise Rejected("fingertip probe increment too large")
        parts.append(time_guide_segment(np.r_[a,0.],np.r_[b,0.],np.arange(7),[7],dt*.5)[:,:7])
    path = np.vstack([nodes[0],*parts])
    steps = np.diff(path,axis=0)
    if len(path)>321 or np.max(abs(steps))>min(.045*dt,.25*dt**2/2):
        raise Rejected("probe cannot reverse within the acceleration limit")
    return path


def continuous_touch_path(nodes,dt):
    """Keep the original nodes and check every possible immediate reversal."""
    q=np.asarray(nodes,float)
    if (q.ndim!=2 or q.shape[1]!=7 or not 2<=len(q)<=32
            or not np.isfinite(q).all() or not .001<=dt<=.05):
        raise Rejected("invalid continuous touch geometry")
    spacing=np.max(abs(np.diff(q,axis=0)))
    if not 0<spacing<=.001:
        raise Rejected("unverified touch spacing")
    n=max(1,int(np.ceil(spacing/min(.045*dt,.25*dt**2/2))))
    if n*(len(q)-1)>320:
        raise Rejected("continuous probe exceeds command budget")
    path=np.vstack([q[0],*(np.linspace(a,b,n+1)[1:] for a,b in zip(q,q[1:]))])
    for i in range(1,len(path)):
        cycle=np.vstack((path[0],path[:i+1],path[:i][::-1],path[0]))
        if (np.max(abs(np.diff(cycle,axis=0)))>.045*dt or
                np.max(abs(np.diff(cycle,n=2,axis=0)))>.25*dt**2):
            raise Rejected("continuous touch would exceed braking bounds")
    return path


def contact_command_count(samples):
    """A command can include multiple physics substeps in contact."""
    return len({row["command"] for row in samples if row["contacts"]})


def shoulder_probe(guard,nodes,report,observe,touch_views=None):
    """Simulation only. Stop advancing on the first loaded pad sample."""
    from dataset_station import capture
    dt = float(guard.env.control_timestep)
    continuous="reviewed_touch_baseline" in report
    path = continuous_touch_path(nodes,dt) if continuous else reversible_touch_path(nodes,dt)
    hold = guard.hold
    if not np.max(abs(hold.joints_now()[4:11]-path[0]))<=.0002:
        raise Rejected("precontact tracking outside the probe window")
    require_arm = guard.shelf_arm_frames.audit(path[0],path[1:])
    if require_arm["status"]!="shelf_arm_frames_passed":
        raise Rejected("probe path leaves the shelf lane")
    log = report["touch"] = dict(samples=[],peak_n=0.,first_command=None)
    if continuous:
        log["continuous_commands"]=len(path)-1
        log["encoder_trace"]=[]
        previous=hold.joints_now()[4:11].copy()
    def check(g,contacts):
        nonlocal previous
        readings = g.finger_readback()
        left,right = (float(readings[k]["force_n"]) for k in ("left","right"))
        active = {f for pair in contacts if g.target_names.intersection(pair) for f in g.fingers.intersection(pair)}
        log["samples"].append(dict(command=g.guard_commands,left_n=left,right_n=right,contacts=sorted(active)))
        if continuous:
            current=hold.joints_now()[4:11].copy()
            log["encoder_trace"].append(dict(command=g.guard_commands,arm_rad=current.tolist(),
                speed_rad_s=((current-previous)*g.env.sim_freq).tolist()))
            previous=current
        if not (0<=left<=50 and 0<=right<=50) or right>.001 or active-{"l_gripper_finger_link"}:
            raise Rejected("unexpected shoulder contact load")
        log["peak_n"] = max(log["peak_n"],left)
        if (active or left>.001) and log["first_command"] is None:
            log["first_command"] = g.guard_commands

    def step(cmd):
        report["arm_commands"] += 1
        guard.step(cmd)
        if not np.max(abs(hold.joints_now()[4:11]-cmd))<=.001:
            raise Rejected("probe tracking exceeded 1 mrad")

    if guard.phase!="open_approach" or hasattr(guard,"row_observer"):
        raise Rejected("probe requires the unmodified empty entry")
    guard.phase = "close"
    guard.row_observer = check
    try:
        report["stage"] = "first_touch"
        for i,cmd in enumerate(path[1:],1):
            step(cmd)
            if log["first_command"] is not None:
                capture(hold.env.get_obs(),observe/"shoulder_touch.npz",include_right_head=True)
                break
        report["stage"] = "back_off"
        log["backoff_frames"]=[]
        # Observe existing retreat commands; do not extend contact or add a hold.
        window=log["observation_window"]=10 if touch_views is not None else 5
        if touch_views is not None:
            from fallen_transfer import touch_watcher
            before,nominal,inverse=touch_views
            watch=touch_watcher(before,nominal,window)
        def withdraw(cmd):
            step(cmd)
            if log["first_command"] is not None and len(log["backoff_frames"])<window:
                name=f"after_touch_{len(log['backoff_frames'])+1:03}.npz"
                obs=hold.env.get_obs()
                if touch_views is not None:
                    watch(log,guard.guard_commands,sensor_views(obs,inverse))
                capture(obs,observe/name,include_right_head=True)
                log["backoff_frames"].append(dict(file=name,command=guard.guard_commands))
        for cmd in path[:i][::-1]:
            withdraw(cmd)
        for _ in range(12):
            withdraw(path[0])
        if any(t["contacts"] or max(t["left_n"],t["right_n"])>.001 for t in log["samples"][-20:]):
            raise Rejected("incomplete separation after fingertip probe")
        log["loaded"] = any(t["contacts"] and t["left_n"]>.001 for t in log["samples"])
    finally:
        del guard.row_observer
        guard.phase = "open_approach"
        report["contact_commands"] = contact_command_count(log["samples"])


def check_shoulder_prefix(proof,report):
    if proof["status"]!="shoulder_offset_geometry_only" or proof["arm_commands"]!=0:
        raise Rejected("not a shoulder geometry receipt")
    for key in ("first_touch_index","last_touch_index","empty_entry_rad","route_rad","visual_pose"):
        planned = np.asarray(report[key])
        archived = np.asarray(proof[key])
        if planned.shape!=archived.shape or not np.allclose(planned,archived,atol=1e-8,rtol=0):
            raise Rejected("shoulder reference changed: "+key)


def stationary_can_reference(before,after,nominal,model,report,*,ring=None):
    from supported_center import can_home
    from short_bottle_upright_audit import local_pose
    from full_shelf_visual_probe import fixed_view_pairs
    pre,post,_=fixed_view_pairs(before,after)
    crop=nominal.copy()
    crop[0,2]+=.015
    crop[1,1]=nominal[:,1].mean()
    centers=[]
    for label,views in (("pre",pre),("post",post)):
        record=report[label]=dict(compound_transfer=True)
        center=np.mean(can_home(views,nominal,model,record),axis=1)
        cameras=("head","right_head") if ring is None else ("head","right_head","wrist")
        if any(c not in views for c in cameras):
            raise Rejected("missing fixed can reference camera")
        if ring is not None and any(np.linalg.norm(views[c][3][:3,3]-views["wrist"][3][:3,3])<.02
                                    for c in cameras[:2]):
            raise Rejected("duplicate can reference camera")
        fit=record["combined"]=local_pose({c:views[c] for c in cameras},crop,model if ring is None else ring)
        if (not fit["upright"][2]>=np.cos(np.deg2rad(1.))
                or not np.linalg.norm(center-fit["origin_m"][:2])<=.0015
                or not abs(fit["origin_m"][2]-nominal[0,2]-.004)<=.0015):
            raise Rejected("stereo fit inconsistent with a seated can")
        centers.append(center)
    if not np.linalg.norm(centers[0]-centers[1])<=.001:
        raise Rejected("can shifted before stationary approach")
    # A cylinder standing on a flat deck has its base at the deck plane.
    pose=np.eye(4)
    pose[:3,3]=np.r_[centers[-1],nominal[0,2]+.004]
    return pose


def stationary_ring(published,nominal,assets,model):
    import trimesh
    from review_fallen_neighbors import verified_layout
    from full_shelf_visual_probe import package_asset
    from fallen_transfer import side_depth_profile
    slot,records=verified_layout(published,nominal)
    mesh=trimesh.load(package_asset(assets,records[slot[:2]]),force="mesh")
    ring=side_depth_profile(mesh,model)
    if ring is model:
        raise Rejected("catalog lacks independent rim geometry")
    return ring


def shoulder_contact_window(proof):
    """Recover the first-contact envelope from a verified stationary geometry receipt."""
    chosen=proof["candidates"][-1]
    branch=chosen["branches"][-1]
    rows=branch["offset_checks"]
    offsets={(x,y) for x,y in product((-.001,0.,.001),repeat=2)}
    if (chosen["finger"]!="l_gripper_finger_link" or len(rows)!=9
            or {(r["x_m"],r["y_m"]) for r in rows}!=offsets
            or any(r["status"]!="lateral_pad_touch" or not r["witnesses"]
                   or type(r["index"]) is not int for r in [*rows,branch["contact"]])):
        raise Rejected("incomplete lateral contact witnesses")
    indices={(r["x_m"],r["y_m"]):r["index"] for r in rows}
    first,last=min(indices.values()),max(indices.values())
    center=indices[0.,0.]
    if (not 5<first<=center<=last<=60 or last-first+6>32
            or (first,center,last)!=(proof["first_touch_index"],branch["contact"]["index"],proof["last_touch_index"])):
        raise Rejected("inconsistent offset contact window")
    return first,center,last


def pad_rear_snapshot(hold, frame):
    """Collect a co-located native right view only for the terminal pad diagnostic."""
    import os
    from probe_simulation import level_observation, pad_wrist_observation
    observe = pad_wrist_observation if os.environ.get("SIM_PAD_WRIST_DETAIL")=="1" else level_observation
    obs = observe(hold.env.get_obs())
    views = sensor_views(obs, np.linalg.inv(frame))
    if views["right_head"][0].shape != (512,512) or views["head"][0].shape != (256,256):
        raise Rejected("native rear review camera pair missing")
    return views


def reviewed_contact_baseline(raw,source,digest,touch_sha):
    from shared_wall_batch import clean_contact_history
    expected={"MilkCoffeeCan":"d8159bd6833ad34745fb58b66fd826cde3ce5692b2e9a22706fd52e5782d14d1",
              "GrapefruitSodaCan":"f9dd72530b17743d1bed8c39e1c6904aa1847258f850d1aac7eeb94f17e68348"}
    baseline=hashlib.sha256(raw).hexdigest()
    if expected.get(source["case"])!=baseline:
        raise Rejected("unknown first touch baseline")
    t,=json.loads(raw)["trials"]
    v=t["active_view"]
    if (t["slot"]!=source["slot"] or t["case"]!=source["case"] or t["imposed_disturbance"]
            or t["arm_sequence_evidence"]!="no_tip_from_upright" or not clean_contact_history(v)
            or v["status"]!="shoulder_touch_and_return_verified" or v["source_sha256"]!=digest
            or v["empty_trial"]["empty_sha256"]!=touch_sha or not v["empty_trial"]["touch"]["loaded"]):
        raise Rejected("inconsistent first touch baseline")
    return baseline


def stopped_probe_review(touch):
    samples=touch["samples"]
    loaded=[i for i,s in enumerate(samples) if s["contacts"] and s["left_n"]>.001]
    quiet=bool(loaded and len(samples)-loaded[-1]>5 and all(
        not s["contacts"] and 0<=s["left_n"]<=.001 and 0<=s["right_n"]<=.001
        for s in samples[-5:]))
    return dict(loaded_contact_observed=bool(loaded),last_five_unloaded_after_contact=quiet,
                last_sample=samples[-1] if samples else None,retreat_completed=False,
                motion_authorized=False)


def empty_shoulder_replay(hold,shelf,target,before,settled,nominal,search,model,out,*,planner,published,
                          source,digest,touch_sha=None,assets=None):
    import os
    from full_shelf_recipe_close96 import LiveGuard
    frame=matrix(shelf)
    proof=source["active_view"]
    result=dict(status="empty_replay_rejected",arm_commands=0,source_sha256=digest)
    trial=result["empty_trial"]=dict(arm_commands=0,capture_dir=out)
    try:
        if (not np.allclose(source["shelf_from_world"],np.linalg.inv(frame),rtol=0,atol=1e-5)
                or not np.allclose(source["nominal_box_shelf_m"],nominal,rtol=0,atol=1e-5)):
            raise Rejected("wrong shelf for empty replay")
        views=sensor_views(settled,np.linalg.inv(frame))
        if "stereo" in proof:
            ring=stationary_ring(published,nominal,assets,model) if proof.get("ring_reference") else None
            pose=stationary_can_reference(before,views,nominal,model,result.setdefault("stereo",{}),ring=ring)
        else:
            pose=shoulder_reference(compare_upright(before,views,nominal,model))
        checker=SharedExitCheck(hold.env,target,frame,planner)
        cell=cell_from_verified_shelf(published,nominal)
        checker.shelf_arm_frames=ShelfArmFrames(checker,cell)
        dz=float(cell.floor-(collision_support_points(checker.scene)@pose[2,:3]+pose[2,3]).min())
        if not abs(dz)<=.0015:
            raise Rejected("inconsistent visual support")
        pose[2,3]+=dz
        if not np.allclose(pose,proof["visual_pose"],rtol=0,atol=1e-6):
            raise Rejected("stationary visual pose changed")
        start=checker.start.copy()
        branch=proof["candidates"][-1]["branches"][-1]
        first,center,last=shoulder_contact_window(proof)
        trial["geometry_touch_window"]=[first,center,last]
        route=np.asarray(proof["empty_entry_rad"])
        nodes=np.asarray(branch["nodes_rad"])
        if (not 5<first<len(route) or not np.allclose(nodes[0],start[checker.indices],rtol=0,atol=1e-6)
                or not np.allclose(nodes[-1],route[-first],rtol=0,atol=1e-6)
                or not np.allclose(route,proof["route_rad"][:len(route)],rtol=0,atol=1e-7)):
            raise Rejected("inconsistent approach prefix")
        cut=len(route)-first
        probe_last=None
        if touch_sha:
            from mplib.collision_detection.fcl import CollisionRequest
            chosen=proof["candidates"][-1]
            from shared_wall_batch import reviewed_touch_window
            if not reviewed_touch_window(source,digest,touch_sha):
                raise Rejected("unmatched probe window")
            route=np.asarray(proof["route_rad"])
            probe_last=center
            trial["empty_sha256"]=touch_sha
            if baseline:=os.getenv("SIM_CONTINUOUS_TOUCH_RECEIPT"):
                from pathlib import Path
                if os.getenv("CONTACT_PAD_CYCLE")=="1":
                    raise Rejected("cannot combine simulated arm contact with pad clone")
                trial["reviewed_touch_baseline"]=reviewed_contact_baseline(
                    Path(baseline).read_bytes(),source,digest,touch_sha)
        path=np.tile(start,(len(route),1))
        path[:,checker.indices]=route
        if touch_sha:
            inward=np.array([1.,.08,0.])
            inward/=np.linalg.norm(inward)
            band=chosen["height_fraction"]*model.z[-1]
            req=CollisionRequest(num_max_contacts=16,enable_contact=True)
            hit=side_touch(checker,pose,path[cut:],"l_gripper_finger_link",inward,band,req)
            if hit["status"]!="lateral_pad_touch" or hit["index"]!=probe_last:
                raise Rejected("first pad contact no longer reproducible")
            trial["dry_contact"]=hit
            # The archive stores only the nominal prefix. Rebuild the exact same
            # translation up to the latest independently witnessed first touch.
            limits=np.asarray(checker.pp.joint_limits)[checker.indices]
            delta=checker.scene.plan_from_slot[:3,:3]@inward*.009
            saved=checker.start.copy()
            try:
                extended=np.asarray([path[cut],*translated_prefix(checker,path[cut],delta,limits,.00015)])
            finally:
                checker.start=saved
            if (len(extended)<=last or len(path)-cut!=center+1
                    or not np.allclose(extended[:center+1],path[cut:],atol=1e-7,rtol=0)):
                raise Rejected("shoulder approach reconstruction mismatch")
            verified=trial["offset_touch_indices"]=[]
            for dx,dy in product((-.001,0.,.001),repeat=2):
                variant=pose.copy()
                variant[:2,3]+=[dx,dy]
                witness=side_touch(checker,variant,extended[:last+1],chosen["finger"],inward,band,req)
                expected=[v["index"] for v in branch["offset_checks"] if v["x_m"]==dx and v["y_m"]==dy]
                if witness["status"]!="lateral_pad_touch" or expected!=[witness["index"]]:
                    raise Rejected("side contact offset no longer matches archive")
                verified.append(witness["index"])
            if min(verified)!=first or max(verified)!=last:
                raise Rejected("side contact bounds changed")
            probe_last=last
            path=np.vstack((path[:cut],extended[:last+1]))
            checker.place(pose,start)
        if os.environ.get("CONTACT_PAD_CYCLE")=="1":
            if not touch_sha:
                raise Rejected("isolated pad preview requires the empty trajectory receipt")
            from cola_support_shape_clone import pivot_clone
            result.update(status="isolated_pad_preview",motion_authorized=False)
            audit=result["pad_cycle"]=dict(status="not_admitted")
            if os.getenv("SIM_PAD_GEOMETRY")=="1":
                audit["audit_pad_geometry"]=True
            continuous=os.environ.get("CONTACT_PAD_CONTINUOUS")=="1"
            seed=path[cut if continuous else cut+first-5]
            profile=None
            if os.getenv("SIM_PAD_PROFILE")=="1":
                from support_tip_screen import brush_preview
                if not continuous or os.getenv("SIM_PAD_AISLE_EXIT")!="1" or os.getenv("CONTACT_PAD_HIGH")!="1":
                    raise Rejected("profile requires a terminal aisle preview")
                profile=audit["brush_profile"]=brush_preview(source["case"],model,band)
            if continuous:
                rise_m=profile["rise_m"] if profile else .019
                if os.environ.get("CONTACT_PAD_HIGH")=="1" and rise_m>1e-8:
                    rise=checker.scene.plan_from_slot[:3,:3]@np.array([0.,0.,rise_m])
                    lift=np.asarray([seed,*translated_prefix(checker,seed,rise,limits,.00015)])
                    require_arm_frames(checker,seed[checker.indices],lift[1:,checker.indices],
                                       audit.setdefault("height_checks",{}))
                    for dx,dy in product((-.001,0.,.001),repeat=2):
                        variant=pose.copy()
                        variant[:2,3]+=[dx,dy]
                        checker.place(variant,seed)
                        if any(_collides(checker,node) for node in lift):
                            raise Rejected("higher contact entry obstructed")
                    seed=lift[-1]
                    audit["preview_rise_m"]=rise_m
                displacement=delta*5
                if profile:
                    lead=np.asarray([seed,*translated_prefix(checker,seed,delta*1.4,limits,.00015)])
                    contact=side_touch(checker,pose,lead,chosen["finger"],inward,profile["height_m"],req)
                    audit["raised_contact"]=contact
                    if contact["status"]!="lateral_pad_touch":
                        raise Rejected("unverified preview contact")
                    displacement=delta*(1.4*contact["index"]/(len(lead)-1)+profile["travel_m"]/.009)
                guide=np.asarray([seed,*translated_prefix(checker,seed,displacement,limits,.00015)])
                route=continuous_pad_preview(guide,checker.indices,hold.env.control_timestep,audit)
            else:
                route=pivot_commands(checker,seed,delta/.009,limits,hold.env.control_timestep,distance=.045)
            require_arm_frames(checker,seed[checker.indices],route[1:,checker.indices],audit)
            rear_detail = os.environ.get("SIM_PAD_REAR_DETAIL") == "1"
            if rear_detail:
                if (os.environ.get("CONTACT_PAD_RECENTER")=="1"
                        or os.environ.get("SIM_LEVEL_STEREO_DETAIL")!="1"
                        or os.environ.get("SIM_LANDING_DETAIL")!="1"):
                    raise Rejected("rear camera review requires terminal paired simulation")
                detail_before = pad_rear_snapshot(hold,frame)
            withdraw=None
            if os.getenv("SIM_PAD_AISLE_EXIT")=="1":
                if not continuous or os.getenv("CONTACT_PAD_HIGH")!="1" or os.getenv("CONTACT_PAD_RECENTER")=="1":
                    raise Rejected("aisle exit requires an isolated high pad preview")
                exit_audit=audit["aisle_exit"]={}
                outward=checker.scene.plan_from_slot[:3,:3]@np.array([0.,-.100,0.])
                if os.getenv("SIM_PAD_CURVE")=="1":
                    late=os.getenv("SIM_PAD_LATE_BEND")=="1"
                    if late and (not profile or os.getenv("SIM_PAD_PIVOT_ARC")!="1"):
                        raise Rejected("late bend needs a profiled pivot")
                    offsets=rounded_pad_offsets(displacement,outward,late=late)
                    exit_audit["straight_fraction"]=.8 if late else .4
                    if os.getenv("SIM_PAD_PIVOT_ARC")=="1":
                        from support_tip_screen import pivot_pad_offsets
                        if not profile:
                            raise Rejected("missing terminal pivot profile")
                        up=checker.scene.plan_from_slot[:3,2]
                        offsets=pivot_pad_offsets(offsets,displacement,up,profile)
                        exit_audit["pivot_rise_m"]=float(np.max(offsets@up))
                    guide=[seed]
                    for step in np.diff(offsets,axis=0):
                        guide.extend(translated_prefix(checker,guide[-1],step,limits,.001))
                    timed=continuous_pad_preview(np.asarray(guide),checker.indices,
                                                 hold.env.control_timestep,exit_audit)
                    cut_at=int(np.floor((len(timed)-1)*.45))
                    route,withdraw=timed[:cut_at+1],timed[cut_at:]
                    exit_audit["continuous_arc"]=True
                    require_arm_frames(checker,seed[checker.indices],route[1:,checker.indices],audit)
                else:
                    guide=np.asarray([route[-1],*translated_prefix(checker,route[-1],outward,limits,.0005)])
                    withdraw=continuous_pad_preview(guide,checker.indices,hold.env.control_timestep,exit_audit)
                require_arm_frames(checker,route[-1,checker.indices],withdraw[1:,checker.indices],exit_audit)
                check_pad_join(route,withdraw,checker.indices,hold.env.control_timestep,exit_audit)
            pivot_clone(hold,shelf,target,checker,route,audit,withdraw=withdraw)
            from supported_center import shifted_front_can
            from pathlib import Path
            post=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
            with (Path(out)/"shift_views.npz").open("xb") as f:
                np.savez_compressed(f,nominal=nominal,search=search,z=model.z,radius=model.radius,
                    **{f"{stage}_{key}_{i}": v for stage,views in (("pre",before),("post",post))
                       for key,values in views.items() for i,v in enumerate(values)})
            vision=result["shift_fit"]=dict(status="unresolved")
            if rear_detail:
                from short_bottle_upright_audit import displaced_upright, recenter_precheck
                detail_after = pad_rear_snapshot(hold,frame)
                with (Path(out)/"rear_detail_views.npz").open("xb") as f:
                    np.savez_compressed(f,nominal=nominal,search=search,z=model.z,radius=model.radius,
                        **{f"{stage}_{key}_{i}": v for stage,views in (("pre",detail_before),("post",detail_after))
                           for key,values in views.items() for i,v in enumerate(values)})
                review=result["rear_detail"]=dict(motion_authorized=False,arm_commands=0)
                try:
                    assessment=displaced_upright(detail_before,detail_after,nominal,search,model)
                    review.update(assessment=assessment,plan=recenter_precheck(assessment))
                    if os.environ.get("SIM_PAD_WRIST_DETAIL")=="1":
                        from short_bottle_upright_audit import rear_sidewall_review
                        review["independent_views"]=rear_sidewall_review(detail_after,nominal,model,assessment)
                except Rejected as exc:
                    review["reason"]=str(exc)
            try:
                shifted_front_can(before,post,nominal,search,model,vision)
            except Rejected as exc:
                vision["reason"]=str(exc)
            if profile and os.getenv("SIM_SLIDE_SCREEN")=="1":
                from short_bottle_upright_audit import stereo_slide,slide_return_screen
                slide=result["slide_screen"]=dict(status="unresolved",motion_authorized=False,arm_commands=0)
                try:
                    observation=slide["observation"]=stereo_slide(before,post,nominal,search,model)
                    plan=slide["plan"]=slide_return_screen(post,nominal,model,observation)
                    if plan["status"]=="slide_requires_arm_sweep":
                        slide_standoff(checker,start,model,cell,observation,plan,req,slide)
                except (Rejected,ValueError) as exc:
                    slide["reason"]=str(exc)
                return result
            if profile and vision["status"]!="two_view_barrel_fit":
                from short_bottle_upright_audit import sliding_profile
                try:
                    result["profile_slide"]=sliding_profile(before,post,nominal,search,model)
                except Rejected as exc:
                    result["profile_slide"]=dict(status="unresolved",reason=str(exc),motion_authorized=False)
                    from short_bottle_upright_audit import stereo_slide
                    try:
                        result["stereo_slide"]=stereo_slide(before,post,nominal,search,model)
                    except (Rejected,ValueError) as error:
                        result["stereo_slide"]=dict(status="unresolved",reason=str(error),motion_authorized=False)
            if os.environ.get("CONTACT_PAD_RECENTER")=="1" and vision["status"]=="two_view_barrel_fit":
                correction=result["return_cycle"]=dict(status="not_admitted")
                reverse=shifted_pad_route(checker,seed,pose,vision,limits,req,band,hold.env.control_timestep,
                                          correction)
                pivot_clone(hold,shelf,target,checker,reverse,correction,reverse=True)
                final=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
                final_fit=result["return_fit"]=dict(status="unresolved")
                shifted_front_can(before,final,nominal,search,model,final_fit)
            return result
        empty_entry(hold,shelf,target,checker,pose,start,list(path[:cut]),path[cut:],first,trial,
                    connector_nodes=nodes,slow=True,progress=True,prequiet_guard=LiveGuard(hold,shelf,target),
                    probe_last=probe_last,touch_views=(before,nominal,np.linalg.inv(frame)))
        result["status"]=trial["status"]
        if touch_sha:
            from short_bottle_upright_audit import assess_after_contact
            after=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
            touch=trial["touch"]
            warning=touch.get("warning") or {}
            quiet=(touch.get("loaded") and type(touch.get("first_command")) is int
                   and warning.get("status")=="unconfirmed" and warning.get("frame")==10
                   and warning.get("motion_authorized") is False
                   and warning.get("command")==touch["first_command"]+10)
            assessment=result["post_contact_vision"]=assess_after_contact(
                before,after,nominal,search,model,stereo_reference="stereo" in proof,
                quiet_retreat=quiet)
            if trial["touch"]["loaded"] and assessment["status"] not in (
                    "upright_no_visible_displacement","upright_outside_slot"):
                from fallen_transfer import after_touch_entry
                try:
                    fit,pixels=after_touch_entry(before,after,nominal,model,out,np.linalg.inv(frame),trial["touch"])
                    assessment["side_fall"]=dict(fit=fit,pixels=len(pixels),motion_authorized=False)
                except Rejected as exc:
                    assessment["side_fall"]=dict(reason=str(exc),motion_authorized=False)
    except Rejected as exc:
        result["reason"]=str(exc)
        if touch_sha and "touch" in trial and trial.get("guard_stop_capture"):
            from short_bottle_upright_audit import read_views, assess_after_contact
            review=result["stopped_probe_review"]=stopped_probe_review(trial["touch"])
            try:
                after=read_views(out/trial["guard_stop_capture"],np.linalg.inv(frame))
                review["stop_frame"]=assess_after_contact(
                    before,after,nominal,search,model,stereo_reference="stereo" in proof)
            except (Rejected,OSError,ValueError,KeyError) as error:
                review["review_error"]=str(error)
    finally:
        trial.pop("capture_dir",None)
        result["arm_commands"]=trial["arm_commands"]
    return result


def preview_shoulder_entry(hold,shelf,target,before,settled,nominal,search,model,out,*,planner,published,
                           empty_proof=None,touch_proof=None,pivot_screen=None,stationary_can=False,ring_assets=None):
    """Default to a dry side approach. Only replay a pinned path in the simulation."""
    import os
    from mplib.collision_detection.fcl import CollisionRequest
    from cola_underbody_support import link_collision_points
    frame = matrix(shelf)
    measured = compare_upright(before,sensor_views(settled,np.linalg.inv(frame)),nominal,model)
    report = dict(status="shoulder_entry_unresolved",observation=measured,candidates=[],
                  motion_authorized=False,arm_commands=0)
    try:
        if stationary_can and ring_assets is not None:
            shoulder_reference(measured)
            ring=stationary_ring(published,nominal,ring_assets,model)
            report["ring_reference"]=True
            pose=stationary_can_reference(before,sensor_views(settled,np.linalg.inv(frame)),nominal,model,
                                          report.setdefault("stereo",{}),ring=ring)
        elif stationary_can and measured["status"]=="upright_identity_or_pose_unresolved":
            pose=stationary_can_reference(before,sensor_views(settled,np.linalg.inv(frame)),
                                          nominal,model,report.setdefault("stereo",{}))
        else:
            pose = shoulder_reference(measured)
    except Rejected as exc:
        return dict(report,reason=str(exc))
    cell = cell_from_verified_shelf(published,nominal)
    checker = SharedExitCheck(hold.env,target,frame,planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker,cell)
    hull = collision_support_points(checker.scene)
    dz = float(cell.floor-(hull @ pose[2,:3]+pose[2,3]).min())
    if not abs(dz)<=.0015:
        return dict(report,reason="upright height disagrees with shelf",height_error_m=dz)
    pose[2,3] += dz
    report["visual_pose"] = pose.tolist()
    start = checker.start.copy()
    plan = checker.scene.plan_from_slot
    rot = plan[:3,:3]
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    request = CollisionRequest(num_max_contacts=16,enable_contact=True)
    axis = pose[:3,2]
    inward = np.array([1.,.08,0.])
    inward /= np.linalg.norm(inward)
    radial = -inward+axis*(inward@axis)
    radial /= np.linalg.norm(radial)
    # The shoulder slopes inward. Screen the upper cylindrical wall first.
    # The stationary replay checker only admits the left finger.
    sides=("l",) if stationary_can else ("r","l")
    bands=(.68,.74,.84)
    if stationary_can and os.getenv("SIM_UPPER_WALL_SCREEN")=="1":
        from shape_skill import upper_wall_bands
        bands=upper_wall_bands(model.z,model.radius)
        report["upper_wall_bands"]=bands
        if not bands:
            return dict(report,reason="no full-width upper wall")
    for fraction,yaw,roll,side in product(bands,(0.,-12.,12.),(-8.,8.),sides):
        finger = side+"_gripper_finger_link"
        row = dict(finger=finger,yaw_deg=yaw,roll_deg=roll,branches=[],height_fraction=fraction)
        report["candidates"].append(row)
        try:
            forward = Rotation.from_euler("z",yaw,degrees=True).apply([0.,1.,0.])
            closing = np.cross(forward,[0.,0.,1.])
            basis = Rotation.from_rotvec(np.deg2rad(roll)*forward).as_matrix() @ np.column_stack(
                (np.cross(closing,forward),closing,forward))
            tip,_ = first_pad_anchor(link_collision_points(checker,pose,start,finger),basis,inward,axis)
            band = float(fraction*model.z[-1])
            contact = pose[:3,3]+axis*band+radial*np.interp(band,model.z,model.radius)
            stand = contact-.007*inward
            goals = wrist_ik_goals(checker,pose,start,rot@stand+plan[:3,3],rot@basis,tip,limits,row,seeds=8)
            for index,q in enumerate(goals[:2]):
                branch = dict(branch=index)
                row["branches"].append(branch)
                try:
                    path = [q,*translated_prefix(checker,q,rot@inward*.009,limits,.00015)]
                    touch = branch["contact"] = side_touch(checker,pose,path,finger,inward,band,request)
                    if touch["status"]!="lateral_pad_touch":
                        continue
                    if stationary_can:
                        # Reject unusable contact windows before solving a full arm connector.
                        checks=branch["offset_checks"]=[]
                        for x,y in product((-.001,0.,.001),repeat=2):
                            variant=pose.copy()
                            variant[:2,3]+=[x,y]
                            hit=side_touch(checker,variant,path,finger,inward,band,request)
                            checks.append(dict(x_m=x,y_m=y,**hit))
                            if hit["status"]!="lateral_pad_touch":
                                raise Rejected("blocked offset approach")
                        first=min(t["index"] for t in checks)
                        last=max(t["index"] for t in checks)
                        shoulder_contact_window(dict(candidates=[row],first_touch_index=first,last_touch_index=last))
                    connector = connected_wrist_branch(checker,pose,start,q,limits,branch)
                    route = np.asarray([*connector,*path[:touch["index"]+1]])[:,checker.indices]
                    require_arm_frames(checker,start[checker.indices],route,branch)
                    if not stationary_can:
                        checks = branch["offset_checks"] = []
                    samples = [start,*connector,q]
                    samples += [(a+b)/2 for a,b in zip(samples,samples[1:])]
                    for x,y in product((-.001,0.,.001),repeat=2):
                        variant = pose.copy()
                        variant[:2,3] += [x,y]
                        checker.place(variant,start)
                        if any(_collides(checker,state) for state in samples):
                            result = dict(status="blocked_connector")
                        elif stationary_can:
                            continue
                        else:
                            result = side_touch(checker,variant,path,finger,inward,band,request)
                        if stationary_can:
                            branch["blocked_offset_m"]=[x,y]
                            raise Rejected("blocked offset connector")
                        checks.append(dict(x_m=x,y_m=y,**result))
                    if not all(t["status"]=="lateral_pad_touch" for t in checks):
                        continue
                    first = min(t["index"] for t in checks)
                    last = max(t["index"] for t in checks)
                    envelope = np.asarray([*connector,*path[:last+1]])[:,checker.indices]
                    require_arm_frames(checker,start[checker.indices],envelope,branch)
                    report.update(status="shoulder_offset_geometry_only",
                                first_touch_index=first,last_touch_index=last,route_rad=route.tolist(),
                                empty_entry_rad=np.asarray([*connector,*path[:first]])[:,checker.indices].tolist())
                    if empty_proof is None:
                        return report
                    if pivot_screen:
                        from cola_support_shape_clone import pivot_clone
                        check_shoulder_prefix(empty_proof,report)
                        report.update(status="isolated_pivot_screen",touch_source=pivot_screen)
                        result = report["pivot"] = dict(status="not_admitted")
                        try:
                            if finger!="l_gripper_finger_link" or first!=44 or last!=58:
                                raise Rejected("unmatched contact for isolated pivot")
                            seed = path[first-5]
                            route = pivot_commands(checker,seed,rot@inward,limits,hold.env.control_timestep)
                            require_arm_frames(checker,seed[checker.indices],route[1:,checker.indices],result)
                            pivot_clone(hold,shelf,target,checker,route,result)
                            now = sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
                            from pathlib import Path
                            archive = Path(out)/"pivot_views.npz"
                            archive.parent.mkdir(parents=True,exist_ok=True)
                            with archive.open("xb") as f:
                                np.savez_compressed(f,nominal=nominal,search=search,z=model.z,radius=model.radius,
                                    **{f"{phase}_{name}_{i}": v for phase,views in (("pre",before),("post",now))
                                       for name,values in views.items() for i,v in enumerate(values)})
                            result["rgbd"] = compare_upright(before,now,nominal,model)
                            result["lane_rgbd"] = compare_upright(before,now,nominal,model,lane=search)
                            correction = result["reverse_screen"] = dict(status="not_admitted")
                            try:
                                from wine_landing29 import home_from_views
                                limits_xy = np.asarray(home_from_views(before,nominal,model,return_bounds=True))
                                correction["slot_bounds_m"] = limits_xy.tolist()
                                from depth_bin_audit29 import measure
                                wall = correction["wall"] = {k:measure(views,nominal,.028,48)
                                                              for k,views in (("pre",before),("post",now))}
                                measured,bias = wall_return_input(result["lane_rgbd"],limits_xy,wall,correction)
                                reverse = visual_return_route(checker,seed,measured,limits,
                                                              hold.env.control_timestep,request,band,correction,bias=bias)
                                require_arm_frames(checker,seed[checker.indices],reverse[1:,checker.indices],correction)
                                pivot_clone(hold,shelf,target,checker,reverse,correction,reverse=True)
                                post = sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
                                with (Path(out)/"return_views.npz").open("xb") as f:
                                    np.savez_compressed(f,**{f"post_{key}_{i}": v for key,values in post.items()
                                                            for i,v in enumerate(values)})
                                correction["final_rgbd"] = compare_upright(before,post,nominal,model,lane=search)
                                correction["front_rgbd"] = compare_upright(before,post,nominal,model,
                                                                          lane=search,front_depth_margin=.005)
                                wall["returned"] = measure(post,nominal,.028,48)
                            except Rejected as exc:
                                correction["reason"] = str(exc)
                        except Rejected as exc:
                            result["reason"] = str(exc)
                        return report
                    trial = report["empty_trial"] = dict(status="empty_entry_not_admitted",capture_dir=out,
                                                          arm_commands=0,sha256=empty_proof["sha256"])
                    try:
                        check_shoulder_prefix(empty_proof,report)
                        if touch_proof:
                            if finger!="l_gripper_finger_link" or first!=44 or last!=58:
                                raise Rejected("unexpected shoulder contact window")
                            trial.update(status="shoulder_probe_guarded_stop",empty_sha256=touch_proof)
                        empty_entry(hold,shelf,target,checker,pose,start,connector,path,first,trial,
                                    connector_nodes=branch["nodes_rad"],progress=True,slow=True,
                                    probe_last=last if touch_proof else None,
                                    touch_views=(before,nominal,np.linalg.inv(frame)))
                    except Rejected as exc:
                        trial["reason"] = str(exc)
                    finally:
                        trial.pop("capture_dir",None)
                    if trial["status"] in ("shoulder_touch_and_return_verified","shoulder_no_touch_returned"):
                        from short_bottle_upright_audit import assess_after_contact
                        report["post_contact_vision"] = assess_after_contact(
                            before,sensor_views(hold.env.get_obs(),np.linalg.inv(frame)),nominal,search,model)
                    return dict(report,status=trial["status"],arm_commands=trial["arm_commands"],
                                motion_authorized=True)
                except Rejected as exc:
                    branch["reason"] = str(exc)
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(pose,start)
    return report


def wall_return_input(measured,bounds,wall,report):
    """Calibrated depth response of this upright yogurt fixture, diagnostic only."""
    if measured["status"]!="upright_geometry_consistent" or measured["absolute_tilt_deg_range"][1]>1.:
        raise Rejected("wall fit requires upright agreement")
    boxes = np.array([wall[k]["outer_xy_m"] for k in ("pre","post")])
    if (boxes.shape!=(2,2,2) or not np.isfinite(boxes).all() or np.any(np.diff(boxes)<=0)
            or np.max(np.diff(boxes))>.00015):
        raise Rejected("ambiguous depth bins")
    pre,post = boxes.mean(axis=2)
    delta = np.array(measured["median_origin_delta_m"],dtype=float)
    if (not np.linalg.norm(delta[:2]-(post-pre))<.00025
            or not np.linalg.norm(post-pre-[.009625,.00129297])<.00025
            or abs(pre[0]-bounds[0].mean())>.0005 or abs(pre[1]-bounds[1].mean())>.0005):
        raise Rejected("wall motion outside paired visual reference")
    # pivotSlot: commanded displacement minus the two image-only wall midpoints.
    response_error = .001705612448673982 - .001359375
    delta[1] = post[1]-pre[1]
    bias = np.array([0.,response_error+pre[1]-bounds[1].mean(),0.])
    if not np.linalg.norm(bias)<.0006:
        raise Rejected("visual compensation outside calibration")
    report.update(visual_calibration="a20d7f5677c0bc563c91806155666b6f29db8d6ea5f9d5a5c6ac6e68e759a0ca",
                  bias_m=bias.tolist(),goal_y_m=float(bounds[1].mean()),wall_delta_m=delta.tolist())
    return dict(measured,median_origin_delta_m=delta.tolist()),bias


def pivot_visual_bias(measured,bounds,report,*,catalog_y):
    # Single-fixture paired RGB-D residual. Refuse reuse outside the measured start.
    source = "e17cd0d7da6445ff59e97d28c354fbf4f8d7d91c20fbce1e901fb4a345e40e7e"
    reference = np.array([.009697837073538551,.0012200519389091724])
    if measured["status"]!="upright_geometry_consistent":
        raise Rejected("no post-impact visual consensus")
    delta = np.asarray(measured["median_origin_delta_m"])[:2]
    if not np.linalg.norm(delta-reference)<.00025:
        raise Rejected("different visual displacement from calibration")
    pre = np.asarray([v["pre"]["origin_m"] for v in measured["views"].values() if "pre" in v])
    if pre.shape!=(3,3) or not np.isfinite(pre).all():
        raise Rejected("incomplete initial visual references")
    bias = np.array([.0002821363144362987,.00024900317377599124,0.])
    # The paired shift is relative to the catalog start, not to the measured band.
    # Aim at the middle of the pre-contact interval, keeping both boundaries fixed.
    if (not np.isfinite(catalog_y) or abs(catalog_y-np.median(pre[:,1]))>.0005
            or not np.allclose(bounds[1],[pre[:,1].min(),pre[:,1].max()],rtol=0,atol=1e-8)):
        raise Rejected("catalog and visual reference disagree")
    bias[1] += catalog_y-bounds[1].mean()
    report.update(catalog_y_m=catalog_y,goal_y_m=float(bounds[1].mean()))
    if not np.linalg.norm(bias)<.0006:
        raise Rejected("visual compensation outside calibration")
    report.update(visual_calibration=source,bias_m=bias.tolist())
    return bias


def visual_return_route(checker,seed,measured,limits,dt,request,band,report,*,bias=None):
    """Independent FK-pad diagnostic for the opposite finger; never dispatch arm commands."""
    if measured["status"]!="upright_geometry_consistent" or measured["absolute_tilt_deg_range"][1]>3:
        raise Rejected("no agreed upright post-contact pose")
    views = [measured["views"].get(k,{}) for k in ("head","right_head","wrist")]
    if any("post" not in v for v in views):
        raise Rejected("missing independent view")
    origins = np.array([v["post"]["origin_m"] for v in views])
    delta = np.array(measured["median_origin_delta_m"])
    if (not np.isfinite(origins).all() or not np.isfinite(delta).all()
            or np.max(np.linalg.norm(origins[:,None]-origins,axis=2))>.003
            or not .0025<=delta[0]<=.012 or max(abs(delta[1:]))>.0015):
        raise Rejected("outside the isolated lateral screen")
    pose = np.eye(4)
    pose[:3,:3] = upright_to(np.mean([v["post"]["upright"] for v in views],axis=0))
    pose[:3,3] = np.median(origins,axis=0)
    inward = -delta.copy()
    if bias is not None:
        inward -= bias
    inward[2] = 0.
    travel = np.linalg.norm(inward)
    inward /= travel
    direction = checker.scene.plan_from_slot[:3,:3] @ inward
    lower = -checker.scene.plan_from_slot[:3,2]
    report.update(heights=[],travel_m=float(travel))
    for descent in (.016,.020,.024,.028,.032,.036):
        row = dict(drop_m=descent)
        report["heights"].append(row)
        prelude = [seed,*translated_prefix(checker,seed,lower*descent,limits,.00015)]
        row["descent"] = side_touch(checker,pose,prelude,"r_gripper_finger_link",inward,band,request)
        if row["descent"]["status"]!="no_touch":
            break
        guide = [prelude[-1],*translated_prefix(checker,prelude[-1],direction*.045,limits,.00015)]
        touch = row["touch"] = side_touch(checker,pose,guide,"r_gripper_finger_link",inward,band,request)
        if touch["status"]=="lateral_pad_touch":
            report.update(contact=touch,drop_m=descent)
            break
    if "contact" not in report:
        raise Rejected("no qualified opposing finger contact")
    # Shift the approach across the push direction, not the goal. The contact ray
    # must pass through the visually fitted axis instead of grazing the bottle.
    cross = np.array([inward[1],-inward[0],0.])
    frame = checker.scene.plan_from_slot
    yaw = np.arctan2(-inward[1],-inward[0])
    if abs(yaw)>np.deg2rad(12.):
        raise Rejected("excessive pivot yaw")
    palm = palm_matrix(checker,seed)
    center = frame[:3,:3]@(pose[:3,3]+band*pose[:3,2])+frame[:3,3]
    local = palm[:3,:3].T@(center-palm[:3,3])
    rotation = Rotation.from_rotvec(frame[:3,2]*yaw).as_matrix() @ palm[:3,:3]
    report["yaw_deg"] = float(np.rad2deg(yaw))
    # Seed the solver at the last visually centered pad position (pivotSlot).
    # The new yaw still needs its own collision and contact verification.
    shift = .003635496131670129
    report["alignment"] = []
    for _ in range(4):
        row = dict(shift_m=shift,offset_m=None,normal=None)
        report["alignment"].append(row)
        if abs(shift)>.016:
            raise Rejected("contact centering outside the approach corridor")
        goal = center+lower*descent+frame[:3,:3]@cross*shift
        prelude = [seed,*tip_pose_segment(checker,seed,goal,rotation,local,limits)]
        if side_touch(checker,pose,prelude,"r_gripper_finger_link",inward,band,request)["status"]!="no_touch":
            raise Rejected("obstructed centering approach")
        guide = [prelude[-1],*translated_prefix(checker,prelude[-1],direction*.045,limits,.00015)]
        touch = row["shifted"] = side_touch(checker,pose,guide,"r_gripper_finger_link",inward,band,request)
        if touch["status"]!="lateral_pad_touch":
            raise Rejected("shifted contact rejected")
        witnesses = touch["witnesses"]
        offset = float(np.median([w["radial_xy_m"] @ cross[:2] for w in witnesses]))
        row.update(offset_m=offset,normal=np.mean([w["normal_xyz"] for w in witnesses],axis=0).tolist())
        if abs(offset)<.0006:
            break
        shift -= offset
    else:
        raise Rejected("unable to center push line")
    report["centered_touch"] = touch
    depth = max(w["depth_m"] for w in touch["witnesses"])
    advance = touch["index"]*.045/(len(guide)-1)+travel-depth
    down = paced_pivot(checker,np.asarray(prelude),dt)
    push = pivot_commands(checker,down[-1],direction,limits,dt,advance)
    return np.vstack((down,push))


def slide_standoff(checker,start,model,cell,observation,plan,req,report):
    """Dry connector from the original arm pose to the opposite side of the displaced item."""
    from cola_underbody_support import link_collision_points
    if plan["motion_authorized"] is not False or not plan["gap_m"]>.004 or plan["translation_m"][0]>=0:
        raise Rejected("unverified reverse approach")
    pose=np.eye(4)
    pose[:3,3]=observation["fits"][1]["origin_m"]
    pose[:3,:3]=upright_to(np.asarray(observation["fits"][1]["upright"]))
    dz=cell.floor-(collision_support_points(checker.scene)@pose[2,:3]+pose[2,3]).min()
    if not abs(dz)<=.002:
        raise Rejected("slide support mismatch")
    pose[2,3]+=dz
    travel=np.r_[plan["translation_m"],0.]
    travel/=np.linalg.norm(travel)
    axis=pose[:3,2]
    radial=axis*(travel@axis)-travel
    radial/=np.linalg.norm(radial)
    rot=checker.scene.plan_from_slot[:3,:3]
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    finger="r_gripper_finger_link"
    hull=link_collision_points(checker,pose,start,finger)
    report.update(candidates=[],pose=pose.tolist(),direction=travel.tolist())
    for fraction,yaw,roll in product((.5,.6,.42),(0.,12.,-12.),(8.,-8.)):
        row=dict(fraction=fraction,yaw=yaw,roll=roll,branches=[])
        report["candidates"].append(row)
        forward=Rotation.from_euler("z",yaw,degrees=True).apply([0.,1.,0.])
        closing=np.cross(forward,[0.,0.,1.])
        basis=Rotation.from_rotvec(np.deg2rad(roll)*forward).as_matrix()@np.column_stack(
            (np.cross(closing,forward),closing,forward))
        band=float(fraction*model.z[-1])
        try:
            tip,_=first_pad_anchor(hull,basis,travel,axis)
            stand=pose[:3,3]+axis*band+radial*np.interp(band,model.z,model.radius)-.007*travel
            goals=wrist_ik_goals(checker,pose,start,rot@stand+checker.scene.plan_from_slot[:3,3],
                                 rot@basis,tip,limits,row,seeds=8)
        except Rejected as exc:
            row["reason"]=str(exc)
            continue
        for i,q in enumerate(goals[:2]):
            branch=dict(branch=i,checks=[])
            row["branches"].append(branch)
            try:
                path=[q,*translated_prefix(checker,q,rot@travel*.010,limits,.00015)]
                for dx,dy in product((0.,-.001,.001),repeat=2):
                    variant=pose.copy()
                    variant[:2,3]+=[dx,dy]
                    hit=side_touch(checker,variant,path,finger,travel,band,req)
                    branch["checks"].append(dict(hit,dx=dx,dy=dy))
                    if hit["status"]!="lateral_pad_touch":
                        raise Rejected("unverified opposing pad")
                connector=connected_wrist_branch(checker,pose,start,q,limits,branch)
                first=min(h["index"] for h in branch["checks"])
                if first<=5:
                    raise Rejected("short free approach")
                route=np.asarray([*connector,*path[1:first-4]])[:,checker.indices]
                require_arm_frames(checker,start[checker.indices],route,branch)
                report.update(status="nominal_slide_connector_only",route_rad=route.tolist())
                return
            except Rejected as exc:
                branch["reason"]=str(exc)
    raise Rejected("no checked opposing pad connector")


def shifted_pad_route(checker,seed,home,vision,limits,req,band,dt,audit):
    """Isolated preview: use only the change in measured barrel centers."""
    shift=np.r_[vision["delta_m"],0.]
    travel=float(np.linalg.norm(shift))
    if not (.020<travel<=.050 and shift[0]>.020 and abs(shift[1])<.010):
        raise Rejected("displacement outside opposing-pad test corridor")
    pose=home.copy()
    pose[:3,3]+=shift
    normal=-shift/travel
    rot=checker.scene.plan_from_slot[:3,:3]
    audit["candidates"]=[]
    # The opposite pad sits higher than the entry pad at this wrist roll.
    # Aim below the rim; validate the actual witness height against the body band.
    for drop in (.054,.049,.059):
        item=dict(drop_m=drop)
        audit["candidates"].append(item)
        approach=[seed]
        for offset in ([0.,0.,.012],[.020,.023,0.]):
            approach.extend(translated_prefix(checker,approach[-1],rot@offset,limits,.00015))
        # Turn about the predicted barrel axis at stand-off, keeping the pad over the shelf.
        palm=palm_matrix(checker,approach[-1])
        anchor=pose[:3,3]+np.array([.004,0.,band+.012+drop])
        pivot=rot@anchor+checker.scene.plan_from_slot[:3,3]
        local=palm[:3,:3].T@(pivot-palm[:3,3])
        yaw=np.arctan2(shift[1],shift[0])+np.arctan2(.00628,.02615)
        item["yaw_deg"]=float(np.rad2deg(yaw))
        target_axes=Rotation.from_rotvec(rot[:,2]*yaw).as_matrix()@palm[:3,:3]
        approach.extend(tip_pose_segment(checker,approach[-1],pivot,target_axes,local,limits))
        approach.extend(translated_prefix(checker,approach[-1],-rot[:,2]*(.012+drop),limits,.00015))
        item["entry"]=side_touch(checker,pose,approach,"r_gripper_finger_link",normal,band,req)
        if item["entry"]["status"]!="no_touch":
            continue
        origin=approach[-1]
        start=np.asarray([origin,*translated_prefix(checker,origin,rot@normal*.020,limits,.00015)])
        contact=item["contact"]=side_touch(checker,pose,start,"r_gripper_finger_link",normal,band,req)
        if contact["status"]!="lateral_pad_touch":
            continue
        require_arm_frames(checker,seed[checker.indices],np.asarray(approach[1:])[:,checker.indices],item)
        # Leave room for the non-pushing pad on the reverse stroke.
        distance=.020*contact["index"]/(len(start)-1)+travel-.015
        audit["distance_m"]=distance
        guide=np.asarray([origin,*translated_prefix(checker,origin,rot@normal*distance,limits,.00015)])
        path=continuous_pad_preview(guide,checker.indices,dt,audit)
        require_arm_frames(checker,origin[checker.indices],path[1:,checker.indices],audit)
        return path
    raise Rejected("no unoccupied approach to the shifted barrel")


def rounded_pad_offsets(advance,exit_vector,*,late=False):
    """Round the exit corner without changing the proxy's total lateral travel."""
    a,b=np.asarray(advance,float),np.asarray(exit_vector,float)
    if (a.shape!=(3,) or b.shape!=(3,) or not .03<=np.linalg.norm(a)<=.07
            or not .099<=np.linalg.norm(b)<=.101 or not abs(a@b)<.001):
        raise Rejected("unexpected pad curve geometry")
    t=np.linspace(0.,1.,401)[:,None]
    bend=(.8*a+(2*t-t*t)*.2*a+t*t*.4*b if late else
          .4*a+(2*t-t*t)*.6*a+t*t*.4*b)
    knots=np.vstack((np.zeros(3),bend,a+b))
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(knots,axis=0),axis=1))]
    along=np.linspace(0,length[-1],int(np.ceil(length[-1]/.0004))+1)
    return np.column_stack([np.interp(along,length,x) for x in knots.T])


def check_pad_join(route,withdraw,arm,dt,audit):
    if (not .001<=dt<=.05 or len(route)<2 or len(withdraw)<2
            or not np.array_equal(route[-1],withdraw[0])):
        raise Rejected("invalid pad junction")
    q=np.vstack((route[0],route,withdraw[1:],withdraw[-1]))[:,arm]
    speed=float(np.max(abs(np.diff(q,axis=0)))/dt)
    accel=float(np.max(abs(np.diff(q,n=2,axis=0)))/dt**2)
    if not (speed<=.9 and accel<=2.5):
        raise Rejected("joined pad path exceeds joint budgets")
    audit.update(joined_speed_rad_s=speed,joined_accel_rad_s2=accel)


def continuous_pad_preview(guide,arm,dt,audit):
    """Time a terminal proxy experiment, including reversal and both endpoint holds."""
    if not (.001<=dt<=.05 and np.isfinite(guide).all() and len(guide)>=2):
        raise Rejected("invalid preview guide")
    knots=np.arange(len(guide))
    for n in range(8,401):
        t=np.linspace(0.,1.,n+1)
        phase=(len(guide)-1)*t**3*(10.-15.*t+6.*t*t)
        q=np.column_stack([np.interp(phase,knots,x) for x in guide[:,arm].T])
        cycle=np.vstack((q[0],q,q[::-1],q[0]))
        speed=float(np.max(abs(np.diff(cycle,axis=0)))/dt)
        accel=float(np.max(abs(np.diff(cycle,n=2,axis=0)))/dt**2)
        if speed<=.9 and accel<=2.5:
            audit.update(max_speed_rad_s=speed,max_accel_rad_s2=accel)
            route=np.repeat(guide[:1],len(q),axis=0)
            route[:,arm]=q
            return route
    raise Rejected("continuous pad guide exceeds joint budgets")


def pivot_commands(checker,seed,direction,limits,dt,distance=.012):
    # Simulated preflight only. Keep the original aperture and the full arm lane checks.
    guide = np.asarray([seed,*translated_prefix(checker,seed,direction*distance,limits,.00015)])
    return paced_pivot(checker,guide,dt)


def paced_pivot(checker,guide,dt):
    from grounded_release_fixture29 import retime_entry_by_joint_motion
    seed = guide[0]
    arm = guide[:,checker.indices]
    try:
        commands = retime_entry_by_joint_motion(arm,dt,max_step=.045*dt,max_acceleration=.0625)
    except Rejected:
        commands = pivot_eased_commands(arm,dt)
    route = np.repeat(seed[None],1+len(commands),axis=0)
    route[1:,checker.indices] = commands
    if not np.allclose(commands[-1],arm[-1],rtol=0,atol=1e-8):
        raise Rejected("incomplete pivot command path")
    return route


def pivot_eased_commands(arm,dt):
    """Stretch time along the same polyline, with zero endpoint velocity and acceleration."""
    if (arm.ndim!=2 or arm.shape[1]!=7 or len(arm)<2 or not np.isfinite(arm).all()
            or not .001<=dt<=.05):
        raise Rejected("invalid pivot retiming input")
    count = len(arm)-1
    knots = np.arange(len(arm))
    for factor in (2,3,4,6,8,12,16):
        if count*factor>4800:
            break
        t = np.linspace(0.,1.,count*factor+1)
        sample = count*t**3*(10.-15.*t+6.*t*t)
        paced = np.column_stack([np.interp(sample,knots,x) for x in arm.T])
        cycle = np.vstack((paced[0],paced,paced[::-1],paced[0]))
        if (abs(np.diff(cycle,axis=0)).max()<=.045*dt
                and abs(np.diff(cycle,n=2,axis=0)).max()<=.0625*dt**2):
            return paced[1:]
    raise Rejected("pivot cannot be paced within the command budget")


def _collides(checker, q):
    checker.world.set_qpos_all(q[checker.indices])
    return bool(checker.world.check_collision())
