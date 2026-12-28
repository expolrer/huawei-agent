"""Move a supported bottle toward a better shelf footprint without releasing it."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths
from dataset_station import as_array, capture
from full_shelf_active_view import entity_names
from full_shelf_inward_support import inward_pitch_deg, probe_inward_roll, verify_supported_motion
from full_shelf_recovery_probe import matrix
from full_shelf_recipe_close96 import solve_palm_translation
from full_shelf_supported_departure import front_support_margin
from full_shelf_supported_grasp import catalog_palm_anchor, palm_hypotheses
from full_shelf_supported_pivot import checked_plan, execute_checked, test_pivot
from full_shelf_supported_wrist import slow_segments
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import run, sensor_views
from payload_geometry import support_only, visual_matrix
from recovery import Rejected
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from shared_exit import SharedExitCheck
from wine_deck_support29 import footprint, support_region


STATIONS_SHA = "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"
BOTTLE_SHA = "e2ef6973f97b99ec892e6b623688bd3e1fbe08f8a2142778c5d67cd8f1f1a88d"
RETURN_SHA = "f20c7144afa38ccadc890a3b16b862609b29122d8164db206f10dd43f0269d1b"
INWARD_ROUTE_SHA = "11db53626bd7ba9d04da6a5a1e129a71f8d6921dd32702eb8f4917d2279d3537"


def lowest_on_deck(mesh, pose, front):
    vertices = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    z, _ = support_region(vertices, mesh.edges_unique, front, .001)
    if z is None:
        raise Rejected("observed bottle has no supporting material over the deck")
    return z


def pose_on_deck(mesh, origin, front, slide, tilt_deg, fraction):
    if not 0. <= fraction <= 1. or not 0. < slide <= .003 or abs(tilt_deg) > .4:
        raise ValueError("requested deck step exceeds the reviewed local motion window")
    pose = origin.copy()
    pose[:3, :3] = Rotation.from_euler("x", -fraction * tilt_deg, degrees=True).as_matrix() @ origin[:3, :3]
    pose[1, 3] += fraction * slide
    adjust = lowest_on_deck(mesh, origin, front) - lowest_on_deck(mesh, pose, front)
    if abs(adjust) > .001:
        raise Rejected("contact-height compensation exceeds 1 mm")
    pose[2, 3] += adjust
    return pose


def margin(mesh, pose, front, deck_z, mass):
    margins = footprint(mesh, pose, front, deck_z, .001, mass).get("com_margin_m", [])
    if not margins or any(x is None for x in margins):
        raise Rejected("load patch does not span a support polygon")
    return min(margins)


def candidates(mesh, visual, front, deck_z, mass):
    # Treat a small RGB-D depth error as an alternative, not as an adjustable planning input.
    variants = [visual.copy() for _ in range(3)]
    for p, shift in zip(variants, (0., -.0005, .0005)):
        p[1, 3] += shift
    baseline = [margin(mesh, p, front, deck_z, mass) for p in variants]
    rows = []
    for slide in (.0015, .002, .0025):
        straight = [margin(mesh, pose_on_deck(mesh, p, front, slide, 0., 1.), front, deck_z, mass) for p in variants]
        for tilt in (-.4, -.2, .2, .4):
            row = dict(advance_m=slide, pitch_change_deg=tilt)
            rows.append(row)
            try:
                curve = [[margin(mesh, pose_on_deck(mesh, p, front, slide, tilt, u), front, deck_z, mass)
                          for u in (.25, .5, .75, 1.)] for p in variants]
                gain = min(values[-1] - before for values, before in zip(curve, baseline))
                over_straight = min(values[-1] - st for values, st in zip(curve, straight))
                min_during = min(min(values) - before for values, before in zip(curve, baseline))
                row.update(min_relative_margin_gain_m=gain, min_gain_over_straight_slide_m=over_straight,
                           min_relative_margin_along_m=min_during, margin_paths_m=curve)
                if min_during < -.0002 or gain < .0008 or over_straight < .00015:
                    row["reason"] = "combined step does not improve the support margin consistently over straight translation"
            except Rejected as exc:
                row["reason"] = str(exc)
    ranked = sorted((r for r in rows if "reason" not in r),
                    key=lambda row: row["min_relative_margin_gain_m"], reverse=True)
    return baseline, rows, ranked


def sweep(checker, arm, pose_at):
    if arm.shape != (25, 7):
        raise Rejected("missing the checked 25-sample arm route")
    path = np.repeat(arm, 2, axis=0)[:-1]
    path[1::2] = (arm[:-1] + arm[1:]) / 2.
    t = np.linspace(0., 1., len(path))
    values = t**3 * (10. - 15. * t + 6. * t**2)
    poses = np.asarray([pose_at(u) for u in values])
    return verify_supported_motion(checker, path, poses)


def return_pose(mesh, initial, front, advance, u, *, final_pitch_deg=0.):
    if not 0. <= u <= 1. or not 0. < advance <= .035:
        raise ValueError("return path must be inside the reviewed 35 mm shelf window")
    start_pitch = np.arctan2(initial[1, 2], initial[2, 2])
    if not 0. <= start_pitch <= np.deg2rad(7.):
        raise Rejected("return path starts outside the supported inward stance")
    final_pitch = np.deg2rad(final_pitch_deg)
    if not 0. <= final_pitch <= min(start_pitch, np.deg2rad(2.)):
        raise ValueError("return target must be close to vertical and reduce the starting tilt")
    target = initial.copy()
    target[:3, :3] = Rotation.from_rotvec([u * (start_pitch - final_pitch), 0., 0.]).as_matrix() @ initial[:3, :3]
    target[1, 3] += u * advance
    target[2, 3] += lowest_on_deck(mesh, initial, front) - lowest_on_deck(mesh, target, front)
    if abs(target[2, 3] - initial[2, 3]) > .006:
        raise Rejected("support height drift exceeds the return path budget")
    return target


def depth_motion_at_anchor(route, object_point):
    y = np.asarray([p[1, :3] @ object_point + p[1, 3] for p in route])
    return y - y[0]


def return_route_preview(checker, mesh, visual, front, deck_z, mass, advance, *, inward_palm=False):
    import mplib

    nodes = np.linspace(0., 1., 31)
    terminal_pitch = 0.
    geometry = []
    if inward_palm:
        pair = tuple(sorted((checker.label, "gripper_link")))
        anchor = catalog_palm_anchor(checker, visual, pair)
        object_point = np.linalg.solve(checker.scene.plan_from_slot @ visual, np.r_[anchor, 1.])[:3]
        for pitch in (0., 1., 1.5, 2.):
            path = [return_pose(mesh, visual, front, advance, t, final_pitch_deg=pitch) for t in nodes]
            inward = depth_motion_at_anchor(path, object_point)
            geometry.append(dict(terminal_pitch_deg=pitch, anchor_height_m=float(object_point[2]),
                                 anchor_inward_first_two_m=float(inward[2]), anchor_inward_end_m=float(inward[-1]),
                                 min_node_inward_m=float(np.diff(inward).min())))
        approved = [entry for entry in geometry if entry["min_node_inward_m"] >= .00004]
        if not approved:
            return dict(status="return_route_not_admitted", reason="no route pushes the supported surface inward",
                        anchor_candidate_geometry=geometry, completed_nodes=0, arm_commands=0)
        terminal_pitch = approved[0]["terminal_pitch_deg"]

    route_at = partial(return_pose, mesh, visual, front, advance, final_pitch_deg=terminal_pitch)
    route = [route_at(t) for t in nodes]
    margins = []
    for dy in (-.0005, 0., .0005):
        variation = visual.copy()
        variation[1, 3] += dy
        margins.append([margin(mesh, return_pose(mesh, variation, front, advance, t, final_pitch_deg=terminal_pitch),
                               front, deck_z, mass) for t in nodes])
    row = dict(status="return_route_not_admitted", advance_m=advance, support_margin_paths_m=margins,
               completed_nodes=0, arm_commands=0, closure_commands=0, independent_standing=False,
               final_pitch_deg=terminal_pitch, anchor_candidate_geometry=geometry)
    if min(p[-1] for p in margins) < .002 or min(min(p) - p[0] for p in margins) < -.0002:
        return dict(row, reason="return does not restore the deck projection without an intermediate loss of margin")

    try:
        pair, variants = palm_hypotheses(checker, visual)
    except Rejected as exc:
        return dict(row, reason=str(exc))
    robot = checker.pp
    seed = checker.start.copy()
    ik_mask = np.ones(len(seed), dtype=bool)
    ik_mask[checker.indices] = False
    robot.pinocchio_model.compute_forward_kinematics(seed)
    palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    plan_from_shelf = checker.scene.plan_from_slot
    object_from_palm = np.linalg.solve(plan_from_shelf @ visual, palm)
    acm = checker.world.get_allowed_collision_matrix()
    start_contacts = []
    for variant, _ in variants:
        hits = checker.scene.contacts(variant)
        if not support_only(hits):
            return dict(row, reason="start payload has contact outside the reviewed supporting surface")
        start_contacts.append({v["obstacle"]: v["depth_m"] for v in hits})

    previous = seed.copy()
    joints = [seed[checker.indices].tolist()]
    if inward_palm:
        row["verified_prefix_arm_rad"] = joints
    for i, (u, package) in enumerate(zip(nodes[1:], route[1:]), 1):
        target = plan_from_shelf @ package @ object_from_palm
        quat = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        checker.place(package, previous)
        acm.set_entry(*pair, True)
        try:
            ik_status, q = robot.IK(mplib.Pose(p=target[:3, 3], q=quat), previous.copy(), ik_mask,
                                    n_init_qpos=6, return_closest=True)
        finally:
            acm.set_entry(*pair, False)
        row["first_unverified_node"] = i
        if ik_status != "Success":
            return dict(row, reason=str(ik_status))
        if np.max(abs(q[checker.indices] - previous[checker.indices])) > .045:
            return dict(row, reason="IK switches joint branch between 1 mm route samples")
        for fraction in (.5, 1.):
            intermediate = route_at(u - (1. - fraction) / 30.)
            joint = previous + fraction * (q - previous)
            for number, ((variant, cap), allowed) in enumerate(zip(variants, start_contacts)):
                displaced = intermediate.copy()
                displaced[0, 3] += variant[0, 3] - visual[0, 3]
                hits = checker.scene.contacts(displaced)
                if not support_only(hits) or any(v["obstacle"] not in allowed or
                                                v["depth_m"] > allowed[v["obstacle"]] + .00025 for v in hits):
                    return dict(row, reason="payload adds or presses into fixture or nearby stock",
                                rejection=dict(hypothesis=number, fraction=fraction, contacts=hits))
                checker.place(displaced, joint)
                arm_contacts = contact_depths(checker.world)
                if set(arm_contacts) != {pair} or not 0. < arm_contacts[pair] <= cap:
                    return dict(row, reason="arm does not retain the verified shallow palm contact",
                                rejection=dict(hypothesis=number, fraction=fraction, cap_m=cap,
                                               contacts=[dict(pair=k, depth_m=v) for k, v in arm_contacts.items()]))
        previous = q
        joints.append(q[checker.indices].tolist())
        row["completed_nodes"] = i
        row["last_verified_arm_rad"] = joints[-1]
    row.pop("first_unverified_node")
    return dict(row, status="supported_return_geometry_checked", arm_path_rad=joints,
                package_path_shelf=[m.tolist() for m in route])


def checked_return_recipe(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RETURN_SHA:
        raise ValueError("return recipe hash does not match the independently checked route")
    doc = json.loads(raw)
    trial, = doc["trials"]
    route = trial["active_view"]["deck_step"]
    arm = np.asarray(route["arm_path_rad"], dtype=float)
    poses = np.asarray(route["package_path_shelf"], dtype=float)
    if (doc["aligned_stations_sha256"] != STATIONS_SHA or trial["slot"] != [4, 1, 1]
            or trial["impulse"] != "nudge" or trial["case"] != "GenericRedWineBottle"
            or route["status"] != "supported_return_geometry_checked" or route["completed_nodes"] != 30
            or route["arm_commands"] != 0 or arm.shape != (31, 7) or poses.shape != (31, 4, 4)
            or not np.isfinite(arm).all() or not np.isfinite(poses).all()):
        raise ValueError("return recipe does not contain the required checked wine shelf route")
    return arm[:3], poses[0], float(route["advance_m"]), 0., RETURN_SHA


def checked_inward_reference(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INWARD_ROUTE_SHA:
        raise ValueError("inward route reference differs from the independent preview")
    doc = json.loads(raw)
    trial, = doc["trials"]
    route = trial["active_view"]["deck_step"]
    if (doc["aligned_stations_sha256"] != STATIONS_SHA or trial["slot"] != [4, 1, 1]
            or trial["impulse"] != "nudge" or trial["case"] != "GenericRedWineBottle"
            or route["completed_nodes"] != 26 or route["first_unverified_node"] != 27
            or route["arm_commands"] != 0 or route["final_pitch_deg"] != 1.):
        raise ValueError("inward route reference does not document the expected safe prefix and later conflict")
    return route


def reproduce_inward_route(live, reference):
    if (live.get("completed_nodes") != reference["completed_nodes"]
            or live.get("first_unverified_node") != reference["first_unverified_node"]
            or live.get("final_pitch_deg") != reference["final_pitch_deg"]
            or abs(live.get("advance_m", 0.) - reference["advance_m"]) > 1e-7):
        return False
    poses_equal = np.allclose(live["support_margin_paths_m"], reference["support_margin_paths_m"], atol=1e-7, rtol=0.)
    old_conflicts = [x["obstacle"] for x in reference["rejection"]["contacts"]]
    new_conflicts = [x["obstacle"] for x in live.get("rejection", {}).get("contacts", ())]
    return bool(poses_equal and sorted(new_conflicts) == sorted(old_conflicts))


def timed_prefix(nodes, dt):
    if nodes.shape != (3, 7):
        raise ValueError("physical validation is limited to the first two route nodes")
    path, progress = [], []
    for i, (start, end) in enumerate(zip(nodes[:-1], nodes[1:])):
        portion = slow_segments(start, [end], dt)
        u = np.arange(1, len(portion) + 1, dtype=float) / len(portion)
        path.extend(portion)
        progress.extend((i + u**3 * (10. - 15. * u + 6. * u**2)) / 30.)
    if len(path) > 120:
        raise Rejected("the first two return nodes exceed the guarded motion budget")
    return np.asarray(path), np.asarray(progress)


def verify_physical_prefix(checker, pose_at, arm, values, *, frozen_caps=None):
    pair, variants = palm_hypotheses(checker, pose_at(0.))
    path = np.vstack((checker.start[checker.indices], arm))
    fractions = np.r_[0., values]
    result = []
    for k, (variation, cap) in enumerate(variants):
        if frozen_caps is not None:
            cap = frozen_caps[k]
            checker.place(variation, checker.start)
            initial = contact_depths(checker.world)
            if set(initial) != {pair} or not 0. < initial[pair] <= cap:
                raise Rejected("measured contact does not fit the original pressure budget")
        shift = variation[0, 3] - pose_at(0.)[0, 3]
        hits = checker.scene.contacts(variation)
        if not support_only(hits):
            raise Rejected("return starts with a non-support fixture contact")
        supports = {x["obstacle"]: x["depth_m"] for x in hits}
        peak = 0.
        for n, ((a, b), (u, v)) in enumerate(zip(zip(path[:-1], path[1:]), zip(fractions[:-1], fractions[1:])), 1):
            for q, position in (((a + b) / 2., (u + v) / 2.), (b, v)):
                pose = pose_at(position)
                pose[0, 3] += shift
                stock = checker.scene.contacts(pose)
                if not support_only(stock) or any(x["obstacle"] not in supports or
                                                 x["depth_m"] > supports[x["obstacle"]] + .00025 for x in stock):
                    raise Rejected(f"unsupported fixture contact at command {n}, hypothesis {k}")
                full = checker.start.copy()
                full[checker.indices] = q
                checker.place(pose, full)
                contacts = contact_depths(checker.world)
                if set(contacts) != {pair} or not 0. < contacts[pair] <= cap:
                    raise Rejected(f"no shallow palm support at command {n}, hypothesis {k}: {contacts}")
                peak = max(peak, contacts[pair])
        result.append(dict(hypothesis=k, samples=2 * len(arm), peak_palm_depth_m=peak))
    return result


def lateral_prefix_variant(checker, commands, values, bias_m, dt):
    if not 0. <= bias_m <= .00020:
        raise ValueError("lateral trimming is limited to a two-tenth millimetre supported experiment")
    saved = checker.start.copy()
    direction = checker.scene.plan_from_slot[:3, 0]
    moved = []
    try:
        for q, progress in zip(commands, values):
            checker.start[checker.indices] = q
            moved.append(q + solve_palm_translation(checker, direction * bias_m * progress / values[-1],
                                                    joint_step_max=.005))
    finally:
        checker.start = saved
    path = np.asarray(moved)
    paced = np.vstack((saved[checker.indices], saved[checker.indices], path, path[-1]))
    if np.max(abs(np.diff(paced, axis=0))) / dt > .13 or np.max(abs(np.diff(paced, n=2, axis=0))) / dt**2 > .50:
        raise Rejected("lateral trimming exceeds the guarded joint-motion limits")
    return path


def physical_return_prefix(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, deck, mesh,
                           recipe, stationary_control=False, lateral_trim=False):
    nodes, archived_pose, advance, final_pitch, digest = recipe
    result = dict(status="physical_return_prefix_not_admitted", arm_commands=0, closure_commands=0,
                  independent_standing=False, recipe_sha256=digest, terminal_pitch_deg=final_pitch,
                  stationary_control=stationary_control)
    frame = matrix(shelf)
    snapshot = out / "after_inward_roll_09.npz"
    if (not snapshot.is_file() or hashlib.sha256(snapshot.read_bytes()).hexdigest()
            != "33340b6c32dd0f6f2088491516324490ab90d379fd43d07d0aae502c5108e6ac"):
        return dict(result, reason="live RGB-D start differs from the independent route preview")
    visual = visual_matrix(fit)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    if lateral_trim:
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(deck.parent.parent, nominal))
        hold.shelf_arm_frames = checker.shelf_arm_frames
    joint_delta = float(np.max(abs(checker.start[checker.indices] - nodes[0])))
    if joint_delta > .0001 or not np.allclose(archived_pose, visual, atol=1e-7, rtol=0.):
        return dict(result, reason="live arm or visual fit differs from the independent route preview",
                    start_joint_error_rad=joint_delta)
    front = front_support_margin(deck, float(nominal[0, 2] + .004), fit)["deck_front_y_m"]
    pose_at = partial(return_pose, mesh, visual, front, advance, final_pitch_deg=final_pitch)
    try:
        dt = float(hold.env.control_timestep)
        commands, values = timed_prefix(nodes, dt)
        if stationary_control:
            commands = np.repeat(checker.start[None, checker.indices], len(commands), axis=0)
            values = np.zeros_like(values)
        if lateral_trim:
            records = result["lateral_trim_candidates"] = []
            for bias in (.00016, .00008):
                row = {"bias_m": bias}
                records.append(row)
                try:
                    amended = lateral_prefix_variant(checker, commands, values, bias, dt)
                    require_arm_frames(checker, checker.start[checker.indices], amended, row)
                    row["hypotheses"] = verify_physical_prefix(checker, pose_at, amended, values)
                except Rejected as exc:
                    row["rejected"] = str(exc)
                else:
                    result["physical_lateral_trim_m"] = bias
                    result["hypotheses"] = row["hypotheses"]
                    commands = amended
                    break
            else:
                raise Rejected("neither small lateral correction retains the checked support envelope")
        else:
            result["hypotheses"] = verify_physical_prefix(checker, pose_at, commands, values)
        result["timed_commands"] = len(commands)
    except Rejected as exc:
        return dict(result, reason=str(exc))
    original = hold.env._after_simulation_step
    inverse = np.linalg.inv(frame)
    audit = []

    def witness():
        original()
        axis = (inverse @ matrix(target))[:3, 2]
        audit.append([float(np.rad2deg(np.arctan2(axis[1], axis[2]))),
                      float(np.rad2deg(np.arcsin(np.clip(axis[0], -1., 1.))))])

    hold.env._after_simulation_step = witness
    try:
        motion = execute_checked(hold, shelf, target, commands, retain_palm_contact=True, inward_roll_deg=0.,
                                 trace_palm=lateral_trim)
    finally:
        hold.env._after_simulation_step = original
    obs = hold.env.get_obs()
    capture(obs, out / ("after_inward_palm_hold29.npz" if stationary_control else "after_return_prefix29.npz"),
            include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(frame)), nominal, search, model, fit)
    result.update(motion=motion, arm_commands=motion["arm_commands"], final_observation=fresh,
                  offline_physics_pitch_side_deg=audit)
    if "catalog_pose" not in fresh:
        return dict(result, status="physical_return_prefix_visual_unverified")
    after = fresh["catalog_pose"]
    inward_m = float(after["origin_m"][1] - fit["origin_m"][1])
    pitch_deg = inward_pitch_deg(fit) - inward_pitch_deg(after)
    lateral_m = float(after["origin_m"][0] - fit["origin_m"][0])
    result.update(visual_inward_m=inward_m, visual_righting_deg=pitch_deg, visual_lateral_m=lateral_m)
    if stationary_control and motion["status"] == "supported_pivot_executed":
        return dict(result, status="physical_stationary_supported")
    if motion["status"] != "supported_pivot_executed":
        return dict(result, status="physical_return_prefix_guarded_stop")
    good = (.0008 <= inward_m <= .003 and .12 <= pitch_deg <= .7 and abs(lateral_m) <= .001
            and motion["still_supported_by_arm"])
    return dict(result, status="physical_return_prefix_followed" if good else "physical_return_prefix_no_follow")


def constant_pitch_target(mesh, origin, front, inward):
    if not 0. <= inward <= .001:
        raise ValueError("the first translation must stay inside the submillimetre contact window")
    target = origin.copy()
    target[1, 3] += inward
    target[2, 3] += lowest_on_deck(mesh, origin, front) - lowest_on_deck(mesh, target, front)
    if abs(target[2, 3] - origin[2, 3]) > .00035:
        raise Rejected("constant-pitch motion would require a different deck height")
    return target


def fixed_attitude_push(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, deck, mesh,
                        preclear=False):
    experiment = dict(status="fixed_attitude_push_not_admitted", arm_commands=0, closure_commands=0,
                      independent_standing=False, candidates=[])
    start_frame = out / "after_inward_roll_09.npz"
    if (not start_frame.is_file() or hashlib.sha256(start_frame.read_bytes()).hexdigest()
            != "33340b6c32dd0f6f2088491516324490ab90d379fd43d07d0aae502c5108e6ac"):
        return dict(experiment, reason="the guarded 6.4 degree source frame did not reproduce")
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(deck.parent.parent, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    hold.shelf_arm_frames = checker.shelf_arm_frames
    start = checker.start.copy()
    origin = visual_matrix(fit)
    direction = checker.scene.plan_from_slot[:3, 1]
    dt = float(hold.env.control_timestep)
    frozen_caps = None
    if preclear:
        try:
            _, hypotheses = palm_hypotheses(checker, origin)
            frozen_caps = [cap for _, cap in hypotheses]
            retreat_arm = start[checker.indices] + solve_palm_translation(
                checker, -.00012 * direction, joint_step_max=.010)
            relief = slow_segments(start[checker.indices], [retreat_arm], dt)
            require_arm_frames(checker, start[checker.indices], relief, {})
            verified = verify_physical_prefix(checker, lambda _: origin.copy(), relief, np.zeros(len(relief)),
                                              frozen_caps=frozen_caps)
        except Rejected as exc:
            return dict(experiment, reason=str(exc))
        motion = execute_checked(hold, shelf, target, relief, retain_palm_contact=True, inward_roll_deg=0.,
                                 settle_steps=0, trace_palm=True)
        experiment.update(physical_relief=motion, arm_commands=motion["arm_commands"],
                          unloaded_original_caps_m=frozen_caps, unload_sweep=verified)
        if motion["status"] != "supported_pivot_executed" or not motion["still_supported_by_arm"]:
            return dict(experiment, status="fixed_attitude_relief_guarded_stop", reason=motion.get("reason"))
        obs = hold.env.get_obs()
        capture(obs, out / "after_fixed_attitude_relief29.npz", include_right_head=True)
        fresh, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
        fit = fresh.get("catalog_pose")
        if fit is None:
            return dict(experiment, status="fixed_attitude_relief_missing_rgbd_pose")
        origin = visual_matrix(fit)
        experiment["post_relief_catalog_pose"] = fit
        start = as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
        checker.start = start.copy()
    for push in (.00060, .00045, .00030):
        row = {"tcp_translation_m": push}
        experiment["candidates"].append(row)
        try:
            target_arm = start[checker.indices] + solve_palm_translation(checker, direction * push,
                                                                       joint_step_max=.012)
            path = slow_segments(start[checker.indices], [target_arm], dt)
            if not 2 <= len(path) <= 60:
                raise Rejected("constant-pitch probe exceeds the command budget")
            u = np.arange(1, len(path) + 1, dtype=float) / len(path)
            progress = u**3 * (10. - 15. * u + 6. * u**2)
            require_arm_frames(checker, start[checker.indices], path, row)
            row["payload_response_brackets"] = {}
            for follow in (.5, .75, 1.):
                pose_at = partial(constant_pitch_target, mesh, origin, cell.front)
                row["payload_response_brackets"][str(follow)] = verify_physical_prefix(
                    checker, pose_at, path, progress * follow * push, frozen_caps=frozen_caps)
        except Rejected as exc:
            row["rejected"] = str(exc)
            continue
        row["selected"] = True
        break
    else:
        return dict(experiment, reason="no translation preserved the complete bracketed shallow-contact envelope")

    true_start = inverse @ matrix(target)
    motion = execute_checked(hold, shelf, target, path, retain_palm_contact=True, inward_roll_deg=0.,
                             settle_steps=0, trace_palm=True)
    true_end = inverse @ matrix(target)
    obs = hold.env.get_obs()
    capture(obs, out / "after_fixed_attitude_push29.npz", include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
    experiment.update(motion=motion, arm_commands=experiment["arm_commands"] + motion["arm_commands"],
                      new_push_arm_commands=motion["arm_commands"], final_observation=fresh,
                      offline_actor_delta_shelf_m=(true_end[:3, 3] - true_start[:3, 3]).tolist())
    after = fresh.get("catalog_pose")
    if after is None:
        return dict(experiment, status="fixed_attitude_push_visual_unverified")
    measured = visual_matrix(after)
    inward = float(measured[1, 3] - origin[1, 3])
    experiment["rgbd_inward_m"] = inward
    experiment["rgbd_axis_delta_deg"] = float(np.rad2deg(np.arccos(np.clip(origin[:3, 2] @ measured[:3, 2], -1., 1.))))
    if motion["status"] != "supported_pivot_executed":
        return dict(experiment, status="fixed_attitude_push_guarded_stop")
    followed = inward >= .00020 and abs(measured[0, 3] - origin[0, 3]) <= .0006
    return dict(experiment, status="fixed_attitude_push_observed" if followed else "fixed_attitude_push_no_follow")


def foot_step(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, deck, mesh):
    deck_z = float(nominal[0, 2] + .004)
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    visual = visual_matrix(fit)
    height = float(mesh.bounds[1, 2])
    mass = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * height]
    result = dict(status="deck_step_not_admitted", arm_commands=0, closure_commands=0, independent_standing=False)
    try:
        front = front_support_margin(deck, deck_z, fit)["deck_front_y_m"]
        baseline, rows, ranked = candidates(mesh, visual, front, deck_z, mass)
        result.update(deck_front_y_m=front, support_margin_before_m=baseline, candidates=rows)
        if not ranked:
            return result
        for row in ranked[:3]:
            pose_at = partial(pose_on_deck, mesh, visual, front, row["advance_m"], row["pitch_change_deg"])
            plan = checked_plan(hold.env, shelf, target, fit, model, nominal, planner, mode="deck_step", deck_step=pose_at)
            row["plan"] = plan
            if plan["status"] != "supported_pivot_checked":
                continue
            arm = np.asarray(plan["arm_path"], dtype=float)
            try:
                row["hypotheses"] = sweep(SharedExitCheck(hold.env, target, frame, planner), arm, pose_at)
            except Rejected as exc:
                row["reason"] = str(exc)
                continue
            break
        else:
            return result
    except Rejected as exc:
        return dict(result, reason=str(exc))
    motion = execute_checked(hold, shelf, target, arm, retain_palm_contact=True, inward_roll_deg=0.)
    obs = hold.env.get_obs()
    capture(obs, out / "after_deck_step_29.npz", include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
    result.update(motion=motion, arm_commands=motion["arm_commands"], final_observation=fresh)
    if motion["status"] != "supported_pivot_executed":
        return dict(result, status="deck_step_guarded_stop")
    if not fresh.get("catalog_pose"):
        return dict(result, status="deck_step_final_pose_unverified")
    fitted = visual_matrix(fresh["catalog_pose"])
    try:
        actual_margin = margin(mesh, fitted, front, deck_z, mass)
    except Rejected as exc:
        return dict(result, status="deck_step_support_unverified", reason=str(exc))
    advance = float(fitted[1, 3] - visual[1, 3])
    improvement = actual_margin - baseline[0]
    return dict(result, status="deck_step_visual_progress" if advance >= .0008 and improvement >= .0005
                else "deck_step_no_confirmed_progress", visual_advance_m=advance,
                support_margin_after_m=actual_margin, support_margin_gain_m=improvement)


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck, mesh,
          return_preview=False, return_recipe=None, inward_palm=False, inward_reference=None,
          inward_stationary_control=False, lateral_trim=False, fixed_attitude=False, preclear=False):
    if fixed_attitude:
        frame = matrix(shelf)
        checker = SharedExitCheck(hold.env, target, frame, planner)
        hold.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(deck.parent.parent, nominal))
    pivot = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                       planner=planner, execute=True, max_corrections=14, precise_righting=True)
    result = dict(status=pivot["status"], prior=pivot, independent_standing=False, closure_commands=0)
    if pivot["status"] != "visual_upright_candidate_requires_supported_release":
        return result
    stock = [(x, matrix(x)[:3, 3]) for x in hold.env.actors["products"].values() if x is not target]
    fit = pivot["steps"][-1]["observation"]["catalog_pose"]
    roll = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, fit=fit, planner=planner,
                             result=result, roll_steps=9, deck_mesh=None, normal_rest=False)
    if roll["status"] != "inward_roll_supported_only" or not roll["inward_roll_steps"]:
        return roll
    last = roll["inward_roll_steps"][-1]
    fit = last["observation"]["catalog_pose"]
    if not 5.8 <= inward_pitch_deg(fit) <= 6.7 or not last["motion"]["still_supported_by_arm"]:
        return roll
    if fixed_attitude:
        step = fixed_attitude_push(hold, shelf, target, before, nominal, search, model, out,
                                   planner=planner, fit=fit, deck=deck, mesh=mesh, preclear=preclear)
    elif return_recipe is not None:
        step = physical_return_prefix(hold, shelf, target, before, nominal, search, model, out, planner=planner,
                                      fit=fit, deck=deck, mesh=mesh, recipe=return_recipe)
    elif return_preview:
        try:
            deck_z = float(nominal[0, 2] + .004)
            front = front_support_margin(deck, deck_z, fit)["deck_front_y_m"]
            advance = float(np.mean(nominal[:, 1]) - fit["origin_m"][1])
            visual = visual_matrix(fit)
            mass = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * mesh.bounds[1, 2]]
            checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            step = return_route_preview(checker, mesh, visual, front, deck_z, mass, advance, inward_palm=inward_palm)
            if inward_reference is not None:
                if not reproduce_inward_route(step, inward_reference):
                    step["physical_prefix"] = dict(status="physical_return_prefix_not_admitted", arm_commands=0,
                                                  reason="live safe prefix or later collision differs from prior preview")
                else:
                    first = np.asarray(step["verified_prefix_arm_rad"][:3], dtype=float)
                    recipe = first, visual, advance, step["final_pitch_deg"], INWARD_ROUTE_SHA
                    step["physical_prefix"] = physical_return_prefix(
                        hold, shelf, target, before, nominal, search, model, out, planner=planner, fit=fit,
                        deck=deck, mesh=mesh, recipe=recipe, stationary_control=inward_stationary_control,
                        lateral_trim=lateral_trim)
        except Rejected as exc:
            step = dict(status="return_route_not_admitted", reason=str(exc), arm_commands=0)
    else:
        step = foot_step(hold, shelf, target, before, nominal, search, model, out, planner=planner,
                         fit=fit, deck=deck, mesh=mesh)
    step["cumulative_neighbor_m"] = max(float(np.linalg.norm(matrix(x)[:3, 3] - p)) for x, p in stock)
    if step["cumulative_neighbor_m"] > .0015 and step["arm_commands"]:
        step["status"] = "deck_step_neighbor_guarded"
    if "physical_prefix" in step:
        step["physical_prefix"]["cumulative_neighbor_m"] = step["cumulative_neighbor_m"]
        if step["cumulative_neighbor_m"] > .0015 and step["physical_prefix"]["arm_commands"]:
            step["physical_prefix"]["status"] = "deck_step_neighbor_guarded"
    roll["deck_step"] = step
    return roll


if __name__ == "__main__":
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--return-preview", action="store_true")
    modes.add_argument("--return-prefix", type=Path)
    modes.add_argument("--inward-palm-preview", action="store_true")
    modes.add_argument("--inward-palm-prefix", type=Path)
    modes.add_argument("--inward-stationary-control", type=Path)
    modes.add_argument("--inward-lateral-trim", type=Path)
    modes.add_argument("--fixed-attitude-push", action="store_true")
    modes.add_argument("--fixed-attitude-preclear", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS_SHA:
        parser.error("29 station calibration differs from the frozen shelf")
    recipe = checked_return_recipe(args.return_prefix.resolve(strict=True)) if args.return_prefix else None
    inward_path = args.inward_palm_prefix or args.inward_stationary_control or args.inward_lateral_trim
    inward = checked_inward_reference(inward_path.resolve(strict=True)) if inward_path else None
    assets = root / "shelf_recovery_assets_v01"
    catalog = assets / "shelf/scene/bottles/GenericRedWineBottle.glb"
    if hashlib.sha256(catalog.read_bytes()).hexdigest() != BOTTLE_SHA:
        parser.error("catalog differs from the frozen visual model")
    mesh = trimesh.load(catalog, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(assets, root / "recovery_v01/shelf_calibration.json", args.out.resolve(), "cuda:0", "GenericRedWineBottle",
        True, "nudge", scan=partial(probe, planner=args.planner.resolve(strict=True),
                                  deck=published / "scene/shelf_metal_lateral_gap2.glb", mesh=mesh,
                                  return_preview=args.return_preview or args.inward_palm_preview or inward is not None,
                                  return_recipe=recipe, inward_palm=args.inward_palm_preview or inward is not None,
                                  inward_reference=inward, inward_stationary_control=args.inward_stationary_control is not None,
                                  lateral_trim=args.inward_lateral_trim is not None,
                                  fixed_attitude=args.fixed_attitude_push or args.fixed_attitude_preclear,
                                  preclear=args.fixed_attitude_preclear),
        published_shelf=published, aligned_stations=(stations, STATIONS_SHA))
