"""Find a bilateral wine grasp without first giving up shallow palm support."""

import argparse
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths
from dataset_station import capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_inward_support import lower_contact_goal, probe_inward_roll
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import execute_checked, test_pivot
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline, rotate_about_point, slow_segments
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from visual_closure import measure_pad_envelope


def palm_hypotheses(checker, pose):
    pair = tuple(sorted((checker.label, "gripper_link")))
    variants = []
    for shift in (0, 1, -1):
        current = pose.copy()
        current[0, 3] += shift * .001
        checker.place(current, checker.start)
        initial = contact_depths(checker.world)
        if set(initial) != {pair} or not 0. < initial[pair] <= .0006:
            raise Rejected(f"no common measured shallow palm contact at lateral offset {shift:+g} mm: {initial}")
        variants.append((current, min(.00065, initial[pair] + .00008)))
    return pair, variants


class PalmSweepRejected(Rejected):
    def __init__(self, index, variant, contacts, pair, limit):
        super().__init__(f"the arm route loses support or adds competing contact at command {index//2+1}, "
                         f"hypothesis {variant}: {contacts}")
        self.sample_index = index
        self.excess_m = contacts[pair] - limit if set(contacts) == {pair} and contacts[pair] > limit else 0.


def fixed_payload_support_sweep(checker, pair, variants, path, *, margin_m=0.):
    if not 0. <= margin_m <= .00004:
        raise ValueError("predictive contact margin outside the reviewed range")
    start = checker.start[checker.indices]
    previous = np.vstack((start, path[:-1]))
    probes = np.stack(((previous + path) / 2., path), axis=1).reshape(-1, 7)
    rows = []
    for variant_index, (pose, cap) in enumerate(variants):
        checker.place(pose, checker.start)
        peak = 0.
        for index, q in enumerate(probes):
            checker.world.set_qpos_all(q)
            contacts = contact_depths(checker.world)
            if set(contacts) != {pair} or not 0. < contacts[pair] <= cap - margin_m:
                raise PalmSweepRejected(index, variant_index, contacts, pair, cap - margin_m)
            peak = max(peak, contacts[pair])
        rows.append(dict(samples=len(probes), peak_palm_depth_m=peak, terminal_palm_depth_m=contacts[pair]))
    return rows


def catalog_palm_anchor(checker, pose, pair):
    from mplib.collision_detection.fcl import CollisionRequest

    checker.place(pose, checker.start)
    points = []
    for hit in checker.world.check_collision(CollisionRequest(num_max_contacts=32, enable_contact=True)):
        if tuple(sorted((hit.link_name1, hit.link_name2))) != pair:
            continue
        points.extend(np.asarray(c.pos, dtype=float) for c in hit.res.get_contacts())
    if not points or not np.isfinite(points).all() or np.max(np.ptp(points, axis=0)) > .025:
        raise Rejected("nominal palm contact does not define a compact anchor")
    return np.median(points, axis=0)


def check_supported_jaws(checker, terminal, radius, variants, *, jaw_step_m, independent, observe=None):
    kwargs = dict(max_jaw_step_m=jaw_step_m, observe_contact=observe)
    if not independent:
        return [checker.pad_contact(hypothesis, terminal, radius, palm_support_max_m=cap, **kwargs)
                for hypothesis, cap in variants]
    nominal, nominal_cap = variants[0]
    failures = []
    fingers = ("l_gripper_finger_link", "r_gripper_finger_link")
    for first, second in (fingers, fingers[::-1]):
        try:
            stage1 = checker.pad_contact(nominal, terminal, radius, palm_support_max_m=nominal_cap,
                                         seek_finger=first, **kwargs)
            held = terminal.copy()
            held[checker.jaws] = stage1["jaws_m"]
            stage2 = checker.pad_contact(nominal, held, radius, palm_support_max_m=nominal_cap,
                                         seek_finger=second, **kwargs)
            path = stage1["jaw_path_m"] + stage2["jaw_path_m"][1:]
            reports = [checker.pad_contact(hypothesis, terminal, radius, palm_support_max_m=cap,
                                           jaw_path_m=path, **kwargs) for hypothesis, cap in variants]
            return dict(first_finger=first, jaw_path_m=path, hypotheses=reports)
        except Rejected as exc:
            failures.append(f"{first}: {exc}")
    raise Rejected("; ".join(failures))


def pad_contact_center(first):
    lateral = []
    for side in ("l", "r"):
        point = first.get(f"{side}_gripper_finger_link", {}).get("palm_m")
        if point is None or not np.isfinite(point).all() or not -.024 <= point[2] <= .026:
            return None
        lateral.append(point[1])
    if lateral[0] >= 0. or lateral[1] <= 0.:
        return None
    bias = .5 * sum(lateral)
    return bias if .0015 < abs(bias) <= .006 else None


def opening_progress(u, staged):
    # Hold lateral translation and roll until the small initial pitch/lowering segment is complete.
    return max(0., (u - .25) / .75) if staged else u


def orientation_before_lowering(u):
    return min(u / .60, 1.), float(np.clip((u - .25) / .35, 0., 1.)), max(0., (u - .60) / .40)


def blend_height_displacement(displacement, up, release):
    return displacement - (1. - release) * (displacement @ up) * up


def prefix_height_range(checker, seed, path):
    fk = checker.pp.pinocchio_model
    slot_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    heights = []
    for arm in np.vstack((seed[checker.indices], path[:24])):
        q = seed.copy()
        q[checker.indices] = arm
        fk.compute_forward_kinematics(q)
        pose = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        heights.append(float((slot_from_plan @ pose)[2, 3]))
    return (float(min(heights) - heights[0]), float(max(heights) - heights[0]))


def endpoint_relief_candidates(fine=False):
    coarse = [i * .0005 for i in range(19)]
    if not fine:
        return coarse
    return coarse + [sign * i * .000075 for i in range(1, 7) for sign in (1, -1)]


def screen_static_endpoint(checker, pose, goal, outward, pair, variants, mask, radius, *, jaw_center_search=False,
                           jaw_step_m=None, independent=False, recenter_from_contact=False, fine_support=False):
    import mplib

    acm = checker.world.get_allowed_collision_matrix()
    seed = checker.start.copy()
    quat = Rotation.from_matrix(goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
    rows = []
    retry = []

    def evaluate(relief, lateral, *, coupled=False):
        entry = dict(outward_m=relief, jaw_lateral_m=lateral)
        rows.append(entry)
        checker.place(pose, seed)
        acm.set_entry(*pair, True)
        try:
            position = goal[:3, 3] + relief * outward + lateral * goal[:3, 1]
            status, q = checker.pp.IK(mplib.Pose(p=position, q=quat), seed.copy(), mask,
                                      n_init_qpos=3, return_closest=True)
        finally:
            acm.set_entry(*pair, False)
        if status != "Success":
            entry["reason"] = "no contact-aware inverse solution"
            return None
        try:
            for index, (hypothesis, cap) in enumerate(variants):
                checker.place(hypothesis, q)
                contacts = contact_depths(checker.world)
                if set(contacts) != {pair} or not .000035 <= contacts[pair] <= cap:
                    if fine_support:
                        entry["palm_rejection"] = dict(hypothesis=index, depth_m=contacts.get(pair), cap_m=cap,
                                                       other_pairs=[key for key in contacts if key != pair])
                    raise Rejected("candidate does not retain the verified shallow palm support")
            entry["palm_verified"] = True
            deepest = {}
            first = {}
            extremes = {}

            def observe(contact):
                if contact["fingertip"] and isinstance(contact["depth_m"], float):
                    key = next(x for x in contact["pair"] if x.endswith("finger_link"))
                    first.setdefault(key, contact)
                    peak = deepest.get(key, 0.)
                    if contact["depth_m"] > peak:
                        extremes[key] = contact
                    deepest[key] = max(peak, contact["depth_m"])

            entry["finger_depth_m"] = deepest
            entry["first_pad_contact"] = first
            entry["deepest_pad_contact"] = extremes
            pads = check_supported_jaws(checker, q, radius, variants, jaw_step_m=jaw_step_m,
                                        independent=independent and not coupled, observe=observe)
            if recenter_from_contact and not coupled:
                pads = check_supported_jaws(checker, q, radius, variants, jaw_step_m=jaw_step_m, independent=False)
        except Rejected as exc:
            entry["reason"] = str(exc)
            if lateral == 0. and entry.get("palm_verified"):
                retry.append(relief)
            return None
        return dict(status="static_endpoint_checked", outward_m=relief, jaw_lateral_m=lateral,
                    terminal_q=q, pads=pads, rejected_endpoints=rows[:-1])

    for relief in endpoint_relief_candidates(fine_support):
        candidate = evaluate(relief, 0.)
        if candidate is not None:
            return candidate
    if recenter_from_contact:
        anchors = [(r["outward_m"], pad_contact_center(r.get("first_pad_contact", {}))) for r in rows]
        seen = set()
        for relief, center in anchors:
            if center is None:
                continue
            for lateral, trim in product((center, center * .85), (0., -.0004, .0004, -.0008, .0008)):
                if not 0. <= relief + trim <= .009:
                    continue
                key = (round(relief + trim, 6), round(lateral, 5))
                if key in seen:
                    continue
                seen.add(key)
                candidate = evaluate(relief + trim, lateral, coupled=True)
                if candidate is not None:
                    return candidate
        return dict(status="static_endpoint_rejected", rejected_endpoints=rows)
    if jaw_center_search:
        for relief, lateral, adjustment in product(retry[:3], (-.0005, .0005, -.001, .001, -.0015, .0015),
                                                   (0., -.0003, .0003)):
            if not (-.00045 if fine_support else 0.) <= relief + adjustment <= .009:
                continue
            candidate = evaluate(relief + adjustment, lateral)
            if candidate is not None:
                return candidate
    return dict(status="static_endpoint_rejected", rejected_endpoints=rows)


def tipped_axis_wrist_candidates(axis_in_palm):
    x, _, z = axis_in_palm
    pitch = float(np.rad2deg(np.arctan2(-z, x)))
    if not 65. < abs(pitch) <= 80.:
        raise Rejected("measured bottle axis is outside the tipped-grasp pitch window")
    # Use measurable fractions of the alignment turn; do not command a full wrist flip.
    return pitch, [(offset, pitch * p, roll, 0.) for offset, p, roll in
                   product((-.012, -.024), (.45, .60, .78), (0., -8.))]


def screen_supported_transfer(hold, shelf, target, fit, model, planner, *, optical_roll=False,
                              bidirectional_relief=False, contact_centered=False, endpoint_first=False,
                              jaw_center_search=False, compound_wrist=False, dense_jaw_sweep=False,
                              progress_file=None, cross_axis_wrist=False, independent_jaws=False,
                              axis_parallel_pad=False, recenter_from_contact=False, refine_branch=False,
                              staged_open=False, hold_approach_height=False, full_adaptive_route=False,
                              orientation_first=False, tipped_axis_stage=False):
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    pose = visual_matrix(fit)
    try:
        pair, variants = palm_hypotheses(checker, pose)
    except Rejected as exc:
        return dict(status="supported_grasp_no_common_anchor", reason=str(exc))
    q0 = checker.start.copy()
    robot = checker.pp
    joints = checker.indices
    robot.pinocchio_model.compute_forward_kinematics(q0)
    palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    observed = checker.scene.plan_from_slot @ pose
    axis, root = observed[:3, 2], observed[:3, 3]
    h = float((palm[:3, 3] - root) @ axis)
    outward = palm[:3, 3] - (root + h * axis)
    if np.linalg.norm(outward) < .01 or not .06 <= h <= model.z[-1] - .025:
        return dict(status="supported_grasp_no_body_anchor", contact_height_m=h)
    outward /= np.linalg.norm(outward)
    anchor_point = None
    if contact_centered:
        try:
            anchor_point = catalog_palm_anchor(checker, pose, pair)
        except Rejected as exc:
            return dict(status="supported_grasp_no_compact_anchor", reason=str(exc))
        anchor_axis_m = float((anchor_point - root) @ axis)
        anchor_radial = anchor_point - root - anchor_axis_m * axis
        if np.linalg.norm(anchor_radial) < .01:
            return dict(status="supported_grasp_anchor_too_close_to_axis")
        anchor_radial /= np.linalg.norm(anchor_radial)
    else:
        anchor_axis_m = h
        anchor_radial = outward
    mask = np.ones(len(q0), dtype=bool)
    mask[joints] = False
    surface = model.support_points(144)
    result = dict(status="supported_grasp_not_admitted", contact_height_m=h, candidates=[], closure_commands=0,
                  bottle_axis_in_palm=(palm[:3, :3].T @ axis).tolist(),
                  anchor_height_m=anchor_axis_m, contact_centered=contact_centered, independent_jaws=independent_jaws,
                  staged_open=staged_open, hold_approach_height=hold_approach_height, orientation_first=orientation_first)
    candidates = ([(offset, 0., roll) for offset, roll in product((0., -.012, -.024, -.032),
                                                                  (0., 15., -15., 30., -30., 45., -45.))]
                  if optical_roll else [(offset, pitch, 0.) for offset, pitch in
                                        product((0., -.006, -.012, .006), (0., 3., -3., 6., -6.))])
    if endpoint_first:
        candidates = [(offset, 0., roll) for offset, roll in product((-.016, -.021, -.026), (-12., -15., -18.))]
    if compound_wrist:
        candidates = list(product((-.016, -.021, -.026), (-8., -4., 4., 8.), (-12., -15.)))
    jaw_step_m = .00015 if dense_jaw_sweep else None
    poses = [(*angles, 0.) for angles in candidates]
    if cross_axis_wrist:
        known = ((-.016, -8., -15.), (-.021, 8., -12.), (-.016, -4., -12.), (-.021, -4., -12.))
        poses = [(*angles, cant) for angles, cant in product(known, (-6., -3., 0., 3., 6.))]
    if axis_parallel_pad:
        ux, _, uz = palm[:3, :3].T @ axis
        pitch = float(np.rad2deg(np.arctan2(-uz, ux)))
        if not 12. <= abs(pitch) <= 65.:
            return dict(result, status="supported_pad_axis_outside_reviewed_pitch", requested_pitch_deg=pitch)
        poses = [(drop, pitch * fraction, roll, 0.) for drop, fraction, roll in
                 product((-.016, -.026), (.5, .75, 1.), (0., -12.))]
        result["measured_axis_pitch_deg"] = pitch
    if tipped_axis_stage:
        try:
            pitch, poses = tipped_axis_wrist_candidates(palm[:3, :3].T @ axis)
        except Rejected as exc:
            return dict(result, status="supported_tipped_axis_outside_reviewed_pitch", reason=str(exc))
        result["measured_axis_pitch_deg"] = pitch
    for offset, pitch, roll, cant in poses:
        row = dict(axial_offset_m=offset, pitch_deg=pitch, optical_roll_deg=roll, cross_axis_deg=cant)
        result["candidates"].append(row)
        lateral_bias = 0.
        terminal_relief_m = None
        shelf_up = checker.scene.plan_from_slot[:3, 2]

        def progress(u):
            if orientation_first:
                return orientation_before_lowering(u)
            return u, opening_progress(u, staged_open), opening_progress(u, True)

        def relief_direction(u):
            return blend_height_displacement(outward, shelf_up, progress(u)[2])

        def pose_at(u):
            pitch_progress, lateral_progress, height_progress = progress(u)
            height = h + offset * u
            moved = lower_contact_goal(palm, axis, anchor_radial, anchor_axis_m, -offset * u, model)
            anchor = (root + height * axis + np.interp(height, model.z, model.radius) * outward
                      if anchor_point is None else anchor_point + moved[:3, 3] - palm[:3, 3])
            turn = Rotation.from_rotvec(np.deg2rad(pitch_progress * pitch * palm[:3, 1] + lateral_progress * (
                cant * palm[:3, 0] + roll * palm[:3, 2]))).as_matrix()
            moved = rotate_about_point(moved, anchor, turn)
            try:
                pads = measure_pad_envelope(surface, np.linalg.solve(moved, observed), (0.,))
                estimate = np.clip(pads.center_m, -.003, .003)
            except ValueError:
                estimate = 0.
            moved[:3, 3] += lateral_progress * (estimate + lateral_bias) * moved[:3, 1]
            if hold_approach_height:
                moved[:3, 3] = palm[:3, 3] + blend_height_displacement(moved[:3, 3] - palm[:3, 3], shelf_up,
                                                                      height_progress)
            return moved

        def independently_checked_prefix(path, rejection, *, allow_later_rechecks=False):
            row["full_support_rejection"] = str(rejection)
            row["prefix_support"] = fixed_payload_support_sweep(checker, pair, variants, path[:24])
            receipt = dict(result, status="supported_grasp_prefix_geometry_checked", prefix_arm_path_rad=path[:24].tolist(),
                           chosen_prefix_index=len(result["candidates"]) - 1, visual_pose_shelf=pose.tolist())
            if allow_later_rechecks:
                receipt["status"] = "supported_grasp_route_requires_live_rechecks"
                receipt["unverified_later_arm_path_rad"] = path.tolist()
            return receipt

        try:
            rough = measure_pad_envelope(surface, np.linalg.solve(pose_at(1.), observed), (0.,))
            row["visual_center_m"] = rough.center_m
            row["visual_contact_range_m"] = rough.contact_range_m
            if abs(rough.center_m) > .003 or rough.contact_range_m[0] < .023:
                raise Rejected("catalog surface does not fit inside the jaw travel")
            radius = float(np.interp(h + offset, model.z, model.radius))
            if endpoint_first:
                terminal = screen_static_endpoint(checker, pose, pose_at(1.), outward, pair, variants, mask, radius,
                                                  jaw_center_search=jaw_center_search, jaw_step_m=jaw_step_m,
                                                  independent=independent_jaws,
                                                  recenter_from_contact=recenter_from_contact,
                                                  fine_support=tipped_axis_stage)
                row["static_endpoint"] = {k: v for k, v in terminal.items() if k != "terminal_q"}
                if terminal["status"] != "static_endpoint_checked":
                    continue
                lateral_bias = terminal["jaw_lateral_m"]
                if refine_branch:
                    terminal_relief_m = terminal["outward_m"]
            if offset == pitch == roll == cant == 0. and abs(rough.center_m) < .0004:
                terminal = q0.copy()
                path = terminal[joints][None]
            else:
                angle = np.linalg.norm([cant, pitch, roll])
                sample_count = max(4, int(np.ceil(max(angle / 2.5, abs(offset) / .0025))))
                fractions = np.linspace(0., 1., sample_count + 1)[1:]
                nodes, row["keyframes"] = adaptive_support_nodes(checker, pose, q0, mask, pose_at,
                                                                 relief_direction if hold_approach_height else outward, pair,
                                                                 fractions=fractions,
                                                                 max_outward_m=(.009 if endpoint_first else .006)
                                                                 if bidirectional_relief else 0.,
                                                                 max_branch_bisections=3 if refine_branch else 0,
                                                                 terminal_relief_m=terminal_relief_m,
                                                                 refine_contact_gaps=orientation_first)
                if (not nodes or row["keyframes"][-1]["fraction"] != 1.
                        or "inset_m" not in row["keyframes"][-1]):
                    continue
                path = slow_segments(q0[joints], nodes, float(hold.env.control_timestep))
                budget = 360 if optical_roll else 180
                row["stop_at_nodes_samples"] = len(path)
                if len(path) > budget and refine_branch:
                    path = paced_support_spline(q0[joints], nodes, float(hold.env.control_timestep),
                                                local_timing=full_adaptive_route)
                    row["paced_spline_samples"] = len(path)
                if len(path) > budget and hold_approach_height:
                    row["prefix_height_range_m"] = prefix_height_range(checker, q0, path)
                    if max(abs(z) for z in row["prefix_height_range_m"]) <= .00008:
                        return independently_checked_prefix(path, "full route exceeds the slow joint budget")
                if len(path) > budget:
                    raise Rejected("support-preserving approach exceeds the slow joint budget")
                terminal = q0.copy()
                terminal[joints] = path[-1]
            if hold_approach_height:
                row["prefix_height_range_m"] = prefix_height_range(checker, q0, path)
                if max(abs(z) for z in row["prefix_height_range_m"]) > .00008:
                    raise Rejected("first opening commands deviate from the checked constant-height slab")
            row["pads"] = check_supported_jaws(checker, terminal, radius, variants, jaw_step_m=jaw_step_m,
                                               independent=independent_jaws and not recenter_from_contact)
            try:
                row["open_support"] = fixed_payload_support_sweep(checker, pair, variants, path)
            except Rejected as error:
                if not staged_open or len(path) <= 24:
                    raise
                return independently_checked_prefix(path, error, allow_later_rechecks=full_adaptive_route)
        except Rejected as exc:
            row["reason"] = str(exc)
        except ValueError as exc:
            row["reason"] = str(exc)
        else:
            return dict(result, status="supported_grasp_geometry_checked", arm_path_rad=path.tolist(),
                        chosen_index=len(result["candidates"]) - 1, visual_pose_shelf=pose.tolist())
        finally:
            if progress_file is not None:
                with progress_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
    return result


def approach_pace_ok(recent, commands, dt):
    combined = np.vstack((recent, commands))
    return (np.max(abs(np.diff(combined, axis=0))) <= .088 * dt + 1e-9
            and np.max(abs(np.diff(combined, n=2, axis=0))) <= .248 * dt**2 + 1e-9)


def carried_offset_schedule(prior, prior_step, goal, count):
    t = (np.arange(1, count + 1, dtype=float) / count)[:, None]
    return (2. * t**3 - 3. * t**2 + 1.) * prior + (t**3 - 2. * t**2 + t) * (count * prior_step) + (
        3. * t**2 - 2. * t**3) * goal


def short_outward_replan(checker, chunk, recent, dt, fit, pair, variants, *, recent_nominal=None, margin_m=0.,
                        target_peak_m=None, target_terminal_m=None):
    seed = checker.start.copy()
    joints = checker.indices
    fk = checker.pp.pinocchio_model

    def palm(arm):
        q = seed.copy()
        q[joints] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    package = checker.scene.plan_from_slot @ visual_matrix(fit)
    radial = palm(seed[joints])[:3, 3] - package[:3, 3]
    radial -= (radial @ package[:3, 2]) * package[:3, 2]
    up = checker.scene.plan_from_slot[:3, 2]
    radial = blend_height_displacement(radial, up, 0.)
    if np.linalg.norm(radial) < .01:
        raise Rejected("no measured horizontal direction for shallow-palm correction")
    radial /= np.linalg.norm(radial)
    prior, prior_step = np.zeros(3), np.zeros(3)
    if recent_nominal is not None:
        offsets = [blend_height_displacement(palm(q)[:3, 3] - palm(reference)[:3, 3], up, 0.)
                   for q, reference in zip(recent, recent_nominal)]
        prior = offsets[-1]
        prior_step = offsets[-1] - offsets[-2]
    references, jacobians = [], []
    delta = 1e-5
    for arm in chunk:
        pose = palm(arm)
        jac = np.zeros((6, 7))
        for i, basis in enumerate(np.eye(7)):
            shifted = palm(arm + delta * basis)
            jac[:3, i] = (shifted[:3, 3] - pose[:3, 3]) / delta
            jac[3:, i] = .1 / delta * Rotation.from_matrix(shifted[:3, :3] @ pose[:3, :3].T).as_rotvec()
        references.append(pose)
        jacobians.append(jac)
    failures = []
    for relief in ((0., .00004, .00008, .00012, .00016) if np.linalg.norm(prior) > .000005
                   else (.00004, .00008, .00012, .00016)):
        offsets = carried_offset_schedule(prior, prior_step, prior + relief * radial, len(chunk))
        if np.max(np.linalg.norm(offsets, axis=1)) > .00032:
            failures.append("cumulative outward correction would exceed the 0.32 mm comparison window")
            continue
        commands = []
        for arm, pose, jac, offset in zip(chunk, references, jacobians, offsets):
            step = np.linalg.lstsq(jac, np.r_[offset, 0., 0., 0.], rcond=1e-4)[0]
            q = arm + step
            reached = palm(q)
            residual = np.linalg.norm(reached[:3, 3] - pose[:3, 3] - offset)
            twist = Rotation.from_matrix(reached[:3, :3] @ pose[:3, :3].T).magnitude()
            if np.max(abs(step)) > .008 or residual > .000015 or twist > np.deg2rad(.02):
                break
            commands.append(q)
        if len(commands) != len(chunk):
            failures.append("small Cartesian correction is outside the local joint branch")
            continue
        commands = np.asarray(commands)
        if not approach_pace_ok(recent, commands, dt):
            failures.append("local correction would exceed the approach pace limits")
            continue
        try:
            checked = fixed_payload_support_sweep(checker, pair, variants, commands, margin_m=margin_m)
        except Rejected as exc:
            failures.append(str(exc))
            continue
        if target_peak_m is not None and max(x["peak_palm_depth_m"] for x in checked) > target_peak_m:
            failures.append("outward correction does not maintain the preventive depth reserve")
            continue
        if target_terminal_m is not None and max(x["terminal_palm_depth_m"] for x in checked) > target_terminal_m:
            failures.append("unloading did not establish the required terminal depth reserve")
            continue
        return commands, dict(outward_relief_m=relief, inherited_offset_m=prior.tolist(),
                              final_offset_m=offsets[-1].tolist(), samples=checked)
    raise Rejected("no bounded outward correction: " + failures[-1])


def approach_guard_reference(hold, target, fit):
    stock = [(actor, matrix(actor)[:3, 3].copy()) for actor in hold.env.actors["products"].values() if actor is not target]
    return matrix(target), np.rad2deg(np.arctan2(fit["upright"][0], fit["upright"][2])), stock


def guarded_feedback_prefix(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, path,
                            command_budget=24, allow_outward_replan=False, full_adaptive_route=False,
                            contact_lookahead=False, guard_reference=None, previous_commands=None, frame_index=0,
                            single_step_from=None, preventive_contact=False, max_visual_shift_m=None,
                            initial_unload_steps=0, initial_unload_depth_m=.00043, max_observation_span=6):
    if not 1 <= command_budget <= (360 if full_adaptive_route and allow_outward_replan else 60):
        raise ValueError("feedback prefix exceeds the reviewed short-motion budget")
    if preventive_contact and not allow_outward_replan:
        raise ValueError("preventive contact requires bounded vision-based rechecks")
    if not 1 <= max_observation_span <= 6:
        raise ValueError("invalid maximum number of commands between observations")
    if initial_unload_steps and (not full_adaptive_route or not allow_outward_replan
                                 or not 6 <= initial_unload_steps < min(command_budget, len(path))
                                 or not .00035 <= initial_unload_depth_m <= .00043):
        raise ValueError("initial unloading requires a complete guarded adaptive route")
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    baseline, reference_side, stock = guard_reference or approach_guard_reference(hold, target, fit)
    start_visual_origin = np.asarray(fit["origin_m"], dtype=float)
    result = dict(status="staged_feedback_prefix_guarded", moves=[])
    measured = np.repeat(np.asarray(hold.joints_now()[4:11])[None], 2, axis=0)
    if initial_unload_steps and not np.allclose(path[:initial_unload_steps], measured[-1], atol=1e-10, rtol=0.):
        raise ValueError("initial unloading must start from the measured stationary arm pose")
    recent = measured if previous_commands is None else previous_commands.copy()
    recent_nominal = recent.copy()
    stop = min(command_budget, len(path))
    start, drift, correction_active = 0, 0., False
    while start < stop:
        unloading = bool(initial_unload_steps and start == 0)
        shorter = contact_lookahead and (initial_unload_steps or start + frame_index >= 36 or abs(drift) >= .12)
        span = min(max_observation_span, 3 if shorter else 6)
        if unloading:
            span = initial_unload_steps
        command = start + 1 + frame_index
        trace = single_step_from is not None and command >= single_step_from
        if trace:
            span = 1
        elif single_step_from is not None:
            span = min(span, single_step_from - command)
        margin = .000035 if shorter and not unloading else 0.
        chunk = path[start:min(start + span, stop)]
        nominal_chunk = chunk.copy()
        row = dict(first_command=start + 1 + frame_index, observation_span=span, predictive_margin_m=margin,
                   start_arm_rad=hold.joints_now()[4:11].tolist())
        result["moves"].append(row)
        try:
            checker = SharedExitCheck(hold.env, target, frame, planner)
            pair, variants = palm_hypotheses(checker, visual_matrix(fit))
        except Rejected as exc:
            return dict(result, reason=str(exc))
        try:
            if allow_outward_replan and not approach_pace_ok(recent, chunk, float(hold.env.control_timestep)):
                raise Rejected("recent commands cannot join the original chunk within the approach pace limits")
            row["checked_support"] = fixed_payload_support_sweep(checker, pair, variants, chunk, margin_m=margin)
            if initial_unload_steps:
                raise Rejected("establish or retain the initial shallow-palm offset")
            if preventive_contact:
                peak = max(x["peak_palm_depth_m"] for x in row["checked_support"])
                if peak >= .00041 or correction_active:
                    raise Rejected("estimated palm contact approaches the preventive reserve")
        except Rejected as exc:
            if not allow_outward_replan:
                return dict(result, reason=str(exc))
            row["original_chunk_rejected"] = str(exc)
            try:
                reserve = {"target_terminal_m": initial_unload_depth_m} if unloading else {}
                if preventive_contact:
                    reserve["target_peak_m"] = .00042
                chunk, row["outward_replan"] = short_outward_replan(checker, chunk, recent,
                    float(hold.env.control_timestep), fit, pair, variants, recent_nominal=recent_nominal, margin_m=margin,
                    **reserve)
                if preventive_contact:
                    correction_active = np.linalg.norm(row["outward_replan"]["final_offset_m"]) > .000005
            except Rejected as retry_error:
                return dict(result, reason=str(retry_error))
        motion = execute_checked(hold, shelf, target, chunk, retain_palm_contact=True, retained_pose=baseline,
                                 settle_steps=0, **({"trace_palm": True} if trace else {}))
        row["commanded_arm_rad"] = chunk[:motion["arm_commands"]].tolist()
        row["motion"] = motion
        row["end_arm_rad"] = hold.joints_now()[4:11].tolist()
        row["cumulative_neighbor_m"] = max((float(np.linalg.norm(matrix(actor)[:3, 3] - origin))
                                             for actor, origin in stock), default=0.)
        obs = hold.env.get_obs()
        capture(obs, out / f"supported_open_feedback_{start+1+frame_index:03}.npz", include_right_head=True)
        fresh, _, _ = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, fit)
        new_fit = fresh.get("catalog_pose")
        row["visual_fit"] = fresh
        if motion["status"] != "supported_pivot_executed" or not motion["still_supported_by_arm"]:
            return dict(result, reason=motion.get("reason", "no sustained physical palm contact"))
        if row["cumulative_neighbor_m"] > .0015:
            return dict(result, reason="neighbor displacement accumulated across support segments")
        if new_fit is None:
            return dict(result, reason="could not refit the supported target after this prefix")
        if max_visual_shift_m is not None:
            row["visual_origin_shift_m"] = float(np.linalg.norm(np.asarray(new_fit["origin_m"]) - start_visual_origin))
            if not 0. <= row["visual_origin_shift_m"] <= max_visual_shift_m:
                return dict(result, reason="target drift invalidates the archived pad geometry")
        side = np.rad2deg(np.arctan2(new_fit["upright"][0], new_fit["upright"][2]))
        row["side_drift_deg"] = float(side - reference_side)
        if abs(side - reference_side) > .7:
            return dict(result, reason="RGB-D detected lateral tipping; no next prefix was commanded")
        fit = new_fit
        drift = row["side_drift_deg"]
        recent = np.vstack((recent, chunk))[-2:]
        recent_nominal = np.vstack((recent_nominal, nominal_chunk))[-2:]
        start += len(chunk)
    return dict(result, status="staged_feedback_prefix_verified")


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, optical_roll,
          bidirectional_relief, contact_centered, endpoint_first, jaw_center_search, compound_wrist, dense_jaw_sweep,
          supported_roll_steps, cross_axis_wrist, independent_jaws, axis_parallel_pad, recenter_from_contact,
          refine_branch, execute_open_approach, stationary_open_control, staged_open, hold_approach_height,
          allow_outward_replan, full_adaptive_route, contact_lookahead, orientation_first, replan_checkpoint,
          execute_replanned_open, second_replan_checkpoint=False, late_contact_reanchor=False, preventive_contact=False,
          staged_preventive_relief=False, restore_lateral=False, lower_support=False, stabilize_palm_anchor=False):
    upright = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                         planner=planner, execute=True, max_corrections=14, precise_righting=True)
    result = dict(status=upright["status"], upright=upright, independent_standing=False, closure_commands=0)
    if upright["status"] != "visual_upright_candidate_requires_supported_release":
        return result
    fit = upright["steps"][-1]["observation"]["catalog_pose"]
    leaning = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, fit=fit,
                                planner=planner, result={}, roll_steps=supported_roll_steps,
                                deck_mesh=None, normal_rest=False)
    result["supported_inward_roll"] = leaning
    if leaning["status"] != "inward_roll_supported_only":
        return dict(result, status=leaning["status"])
    if not any("gripper_link" in pair and entity_names(target).intersection(pair)
               for pair in scene_contacts(hold.env)):
        return dict(result, status="supported_grasp_missing_physical_anchor")
    fit = leaning["inward_roll_steps"][-1]["observation"]["catalog_pose"]
    if stationary_open_control:
        arm = hold.joints_now()[4:11]
        motion = execute_checked(hold, shelf, target, np.repeat(arm[None], 14, axis=0), retain_palm_contact=True,
                                 retained_pose=matrix(target), settle_steps=0)
        obs = hold.env.get_obs()
        capture(obs, out / "supported_grasp_stationary_control.npz", include_right_head=True)
        fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(matrix(shelf))), nominal, search,
                                         model, fit)
        return dict(result, status="supported_grasp_stationary_control", control_before=fit,
                    control_after=fresh, stationary_motion=motion)
    screen = screen_supported_transfer(hold, shelf, target, fit, model, planner, optical_roll=optical_roll,
                                       bidirectional_relief=bidirectional_relief, contact_centered=contact_centered,
                                       endpoint_first=endpoint_first, jaw_center_search=jaw_center_search,
                                       compound_wrist=compound_wrist, dense_jaw_sweep=dense_jaw_sweep,
                                       progress_file=out / "supported_grasp_candidates.jsonl",
                                       cross_axis_wrist=cross_axis_wrist, independent_jaws=independent_jaws,
                                       axis_parallel_pad=axis_parallel_pad, recenter_from_contact=recenter_from_contact,
                                       refine_branch=refine_branch, staged_open=staged_open,
                                       hold_approach_height=hold_approach_height, full_adaptive_route=full_adaptive_route,
                                       orientation_first=orientation_first)
    result.update(status=screen["status"], support_grasp=screen)
    if not execute_open_approach:
        return result
    if staged_open and screen["status"] in ("supported_grasp_geometry_checked", "supported_grasp_prefix_geometry_checked",
                                            "supported_grasp_route_requires_live_rechecks"):
        path = np.asarray(screen.get("arm_path_rad", screen.get("unverified_later_arm_path_rad",
                          screen.get("prefix_arm_path_rad"))), dtype=float)
        budget = len(path) if full_adaptive_route else 24
        if replan_checkpoint:
            budget = min(72, budget)
        limits = approach_guard_reference(hold, target, fit)
        feedback = guarded_feedback_prefix(hold, shelf, target, before, nominal, search, model, out,
                                           planner=planner, fit=fit, path=path, allow_outward_replan=allow_outward_replan,
                                           command_budget=budget, full_adaptive_route=full_adaptive_route,
                                           contact_lookahead=contact_lookahead, guard_reference=limits)
        if replan_checkpoint:
            if feedback["status"] != "staged_feedback_prefix_verified" or budget >= len(path):
                return dict(result, status=feedback["status"], open_feedback=feedback)
            from wine_retarget_approach29 import brake_at_checkpoint, reseed_approach

            if execute_replanned_open:
                brake = brake_at_checkpoint(hold, shelf, target, before, nominal, search, model, out,
                                            planner=planner, feedback=feedback, guard_reference=limits)
                result["checkpoint_brake"] = brake
                if brake["status"] != "retarget_brake_verified":
                    return dict(result, status=brake["status"], open_feedback=feedback)
                feedback["moves"].append(brake)

            index = screen.get("chosen_index", screen.get("chosen_prefix_index"))
            contact_z = screen["contact_height_m"] + screen["candidates"][index]["axial_offset_m"]
            radius = float(np.interp(contact_z, model.z, model.radius))
            remainder = reseed_approach(hold, shelf, target, planner, fit, feedback, path, radius)
            result.update(status=remainder["status"], open_feedback=feedback, fresh_remainder=remainder)
            if (not execute_replanned_open or remainder["status"] != "fresh_remainder_geometry_checked"
                    or remainder["requires_checked_braking_transition"]):
                return result
            later = np.asarray(remainder["arm_path_rad"], dtype=float)

            def follow_retarget(path, prior, start_index, budget, *, single_step_from=None, prevent=False):
                rows = prior["moves"]
                recent = np.asarray([q for row in rows for q in row["commanded_arm_rad"]][-2:])
                return guarded_feedback_prefix(hold, shelf, target, before, nominal, search, model, out, planner=planner,
                    fit=rows[-1]["visual_fit"]["catalog_pose"], path=path, command_budget=budget,
                    allow_outward_replan=True, full_adaptive_route=True, contact_lookahead=True, guard_reference=limits,
                    previous_commands=recent, frame_index=start_index, single_step_from=single_step_from,
                    preventive_contact=prevent)

            resume_at = remainder["executed_before_replan"]
            # The first retargeted run reached 42 commands; stop before that measured contact boundary.
            checkpoint = 30 if second_replan_checkpoint and len(later) > 30 else len(later)
            follow = follow_retarget(later, feedback, resume_at, checkpoint)
            result.update(status=follow["status"], retarget_feedback=follow)
            if follow["status"] != "staged_feedback_prefix_verified":
                return result
            if checkpoint < len(later):
                brake = brake_at_checkpoint(hold, shelf, target, before, nominal, search, model, out,
                    planner=planner, feedback=follow, guard_reference=limits, command_offset=resume_at)
                result.update(status=brake["status"], second_checkpoint_brake=brake)
                if brake["status"] != "retarget_brake_verified":
                    return result
                follow["moves"].append(brake)
                first_fit = feedback["moves"][-1]["visual_fit"]["catalog_pose"]
                next_route = reseed_approach(hold, shelf, target, planner, first_fit, follow, later, radius,
                                            command_offset=resume_at)
                result.update(status=next_route["status"], second_fresh_remainder=next_route)
                if (next_route["status"] != "fresh_remainder_geometry_checked"
                        or next_route["requires_checked_braking_transition"]):
                    return result
                final_path = np.asarray(next_route["arm_path_rad"], dtype=float)
                resumed_at = next_route["executed_before_replan"]
                # Stop before the measured late increase in palm contact, not at its protection limit.
                late_stop = min(33, len(final_path)) if late_contact_reanchor else len(final_path)
                follow = follow_retarget(final_path, follow, resumed_at, late_stop, single_step_from=138)
                result.update(status=follow["status"], second_retarget_feedback=follow)
                if follow["status"] != "staged_feedback_prefix_verified":
                    return result
                if late_stop < len(final_path):
                    brake = brake_at_checkpoint(hold, shelf, target, before, nominal, search, model, out,
                        planner=planner, feedback=follow, guard_reference=limits, command_offset=resumed_at)
                    result.update(status=brake["status"], late_checkpoint_brake=brake)
                    if brake["status"] != "retarget_brake_verified":
                        return result
                    follow["moves"].append(brake)
                    start_fit = result["second_checkpoint_brake"]["visual_fit"]["catalog_pose"]
                    anchored = reseed_approach(hold, shelf, target, planner, start_fit, follow, final_path, radius,
                                               command_offset=resumed_at, reanchor_support=True,
                                               staged_preventive_relief=staged_preventive_relief,
                                               restore_lateral=restore_lateral, lower_support=lower_support,
                                               stabilize_palm_anchor=stabilize_palm_anchor)
                    result.update(status=anchored["status"], late_fresh_remainder=anchored)
                    if (anchored["status"] != "fresh_remainder_geometry_checked"
                            or anchored["requires_checked_braking_transition"]):
                        return result
                    checked_path = np.asarray(anchored["arm_path_rad"], dtype=float)
                    follow = follow_retarget(checked_path, follow, anchored["executed_before_replan"], len(checked_path),
                                            single_step_from=138, prevent=preventive_contact)
                    result.update(status=follow["status"], late_retarget_feedback=follow)
                    if follow["status"] != "staged_feedback_prefix_verified":
                        return result
            checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            try:
                latest = follow["moves"][-1]["visual_fit"]["catalog_pose"]
                _, variants = palm_hypotheses(checker, visual_matrix(latest))
                result["fresh_endpoint_pads"] = check_supported_jaws(checker, checker.start, radius, variants,
                                                                      jaw_step_m=.00015, independent=False)
            except Rejected as exc:
                return dict(result, status="supported_grasp_live_endpoint_rejected", endpoint_reason=str(exc))
            return dict(result, status="supported_grasp_live_open_approach_verified")
        if (feedback["status"] == "staged_feedback_prefix_verified" and full_adaptive_route
                and screen["status"] != "supported_grasp_prefix_geometry_checked"):
            latest = feedback["moves"][-1]["visual_fit"]["catalog_pose"]
            checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            try:
                _, variants = palm_hypotheses(checker, visual_matrix(latest))
                index = screen.get("chosen_index", screen.get("chosen_prefix_index"))
                contact_z = screen["contact_height_m"] + screen["candidates"][index]["axial_offset_m"]
                radius = float(np.interp(contact_z, model.z, model.radius))
                endpoint = check_supported_jaws(checker, checker.start, radius, variants,
                                                jaw_step_m=.00015, independent=False)
            except Rejected as exc:
                return dict(result, status="supported_grasp_live_endpoint_rejected", open_feedback=feedback,
                            endpoint_reason=str(exc))
            return dict(result, status="supported_grasp_live_open_approach_verified", open_feedback=feedback,
                        fresh_endpoint_pads=endpoint)
        return dict(result, status=feedback["status"], open_feedback=feedback)
    if screen["status"] != "supported_grasp_geometry_checked":
        return result
    path = np.asarray(screen["arm_path_rad"], dtype=float)
    motion = execute_checked(hold, shelf, target, path, retain_palm_contact=True, retained_pose=matrix(target))
    obs = hold.env.get_obs()
    capture(obs, out / "supported_grasp_open_arrival.npz", include_right_head=True)
    fresh, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(matrix(shelf))), nominal, search,
                                     model, fit)
    result.update(status="supported_grasp_open_approach_guarded", open_approach_motion=motion, open_approach_refit=fresh)
    if motion["status"] != "supported_pivot_executed" or not motion["still_supported_by_arm"]:
        return result
    if not fresh.get("catalog_pose"):
        return dict(result, status="supported_grasp_open_approach_not_visually_confirmed")
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    try:
        _, variants = palm_hypotheses(checker, visual_matrix(fresh["catalog_pose"]))
        candidate = screen["candidates"][screen["chosen_index"]]
        radius = float(np.interp(screen["contact_height_m"] + candidate["axial_offset_m"], model.z, model.radius))
        result["fresh_endpoint_pads"] = check_supported_jaws(checker, checker.start, radius, variants,
                                                              jaw_step_m=.00015, independent=False)
    except Rejected as error:
        return dict(result, status="supported_grasp_live_endpoint_rejected", endpoint_reason=str(error))
    return dict(result, status="supported_grasp_live_open_approach_verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--optical-roll", action="store_true")
    p.add_argument("--bidirectional-relief", action="store_true")
    p.add_argument("--contact-centered", action="store_true")
    p.add_argument("--endpoint-first", action="store_true")
    p.add_argument("--jaw-center-search", action="store_true")
    p.add_argument("--compound-wrist", action="store_true")
    p.add_argument("--dense-jaw-sweep", action="store_true")
    p.add_argument("--supported-roll-steps", type=int, choices=(5, 9), default=5)
    p.add_argument("--cross-axis-wrist", action="store_true")
    p.add_argument("--independent-jaws", action="store_true")
    p.add_argument("--axis-parallel-pad", action="store_true")
    p.add_argument("--recenter-from-contact", action="store_true")
    p.add_argument("--refine-branch", action="store_true")
    p.add_argument("--execute-open-approach", action="store_true")
    p.add_argument("--stationary-open-control", action="store_true")
    p.add_argument("--staged-open", action="store_true")
    p.add_argument("--hold-approach-height", action="store_true")
    p.add_argument("--allow-outward-replan", action="store_true")
    p.add_argument("--full-adaptive-route", action="store_true")
    p.add_argument("--contact-lookahead", action="store_true")
    p.add_argument("--orientation-first", action="store_true")
    p.add_argument("--replan-checkpoint", action="store_true")
    p.add_argument("--execute-replanned-open", action="store_true")
    p.add_argument("--second-replan-checkpoint", action="store_true")
    p.add_argument("--late-contact-reanchor", action="store_true")
    p.add_argument("--preventive-contact", action="store_true")
    p.add_argument("--staged-preventive-relief", action="store_true")
    p.add_argument("--restore-lateral", action="store_true")
    p.add_argument("--lower-support", action="store_true")
    p.add_argument("--stabilize-palm-anchor", action="store_true")
    a = p.parse_args()
    if a.bidirectional_relief and not a.optical_roll:
        p.error("bidirectional relief applies to the optical roll screen")
    if a.contact_centered and not a.bidirectional_relief:
        p.error("contact-centered roll requires bidirectional relief")
    if a.endpoint_first and not a.contact_centered:
        p.error("endpoint-first comparison requires the contact-centered roll")
    if a.jaw_center_search and not a.endpoint_first:
        p.error("jaw center search requires robust terminal geometry screening")
    if a.compound_wrist and not a.jaw_center_search:
        p.error("compound wrist angles require terminal jaw centering")
    if a.cross_axis_wrist and not (a.compound_wrist and a.dense_jaw_sweep):
        p.error("cross-axis wrist study requires dense compound wrist screening")
    if a.independent_jaws and not a.cross_axis_wrist:
        p.error("independent-jaw comparison requires the same dense cross-axis candidates")
    if a.axis_parallel_pad and not a.independent_jaws:
        p.error("axis-aligned approach requires the independently checked jaw sweeps")
    if a.recenter_from_contact and not a.axis_parallel_pad:
        p.error("contact recentering requires the axis-aligned diagnostic")
    if a.refine_branch and not a.recenter_from_contact:
        p.error("branch subdivision requires the contact-recentered endpoint")
    if a.execute_open_approach and not a.refine_branch:
        p.error("physical open approach requires the refined contact-recentered trajectory")
    if a.stationary_open_control and (a.execute_open_approach or a.supported_roll_steps != 9):
        p.error("stationary comparison requires the same nine-step support prefix and no approach")
    if a.staged_open and not a.refine_branch:
        p.error("staged opening requires the refined contact-recentered path")
    if a.hold_approach_height and not a.staged_open:
        p.error("height-constrained opening requires the staged path and short RGB-D rechecks")
    if a.allow_outward_replan and not (a.hold_approach_height and a.execute_open_approach):
        p.error("outward replanning requires the height-constrained short simulation approach")
    if a.full_adaptive_route and not a.allow_outward_replan:
        p.error("full staged approach requires live outward rechecks and the original 360-command limit")
    if a.contact_lookahead and not a.full_adaptive_route:
        p.error("contact lookahead requires the reviewed full adaptive approach")
    if a.orientation_first and not a.contact_lookahead:
        p.error("orientation-first approach requires short contact lookahead validation")
    if a.replan_checkpoint and not a.orientation_first:
        p.error("object-relative replanning starts after the verified orientation-first prefix")
    if a.execute_replanned_open and not a.replan_checkpoint:
        p.error("continued open approach requires the checked checkpoint brake and fresh replan")
    if a.second_replan_checkpoint and not a.execute_replanned_open:
        p.error("second checkpoint requires the checked retargeted open approach")
    if a.late_contact_reanchor and not a.second_replan_checkpoint:
        p.error("late support reference requires the two verified preceding checkpoints")
    if (a.preventive_contact or a.staged_preventive_relief) and not a.late_contact_reanchor:
        p.error("preventive contact applies only to the third verified approach segment")
    if a.restore_lateral and not a.staged_preventive_relief:
        p.error("lateral restoring bias requires the bounded relief ramp")
    if a.lower_support and (not a.staged_preventive_relief or a.restore_lateral):
        p.error("lower palm comparison must isolate support height within the bounded relief ramp")
    if a.stabilize_palm_anchor and (not a.lower_support or a.preventive_contact):
        p.error("palm anchor comparison requires the lower support baseline without the optional tighter reserve")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    if digest != "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9":
        p.error("expected the independently verified 29 alignment receipt")
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True), optical_roll=a.optical_roll,
                     bidirectional_relief=a.bidirectional_relief, contact_centered=a.contact_centered,
                     endpoint_first=a.endpoint_first, jaw_center_search=a.jaw_center_search,
                     compound_wrist=a.compound_wrist, dense_jaw_sweep=a.dense_jaw_sweep,
                     supported_roll_steps=a.supported_roll_steps, cross_axis_wrist=a.cross_axis_wrist,
                     independent_jaws=a.independent_jaws, axis_parallel_pad=a.axis_parallel_pad,
                     recenter_from_contact=a.recenter_from_contact, refine_branch=a.refine_branch,
                     execute_open_approach=a.execute_open_approach, stationary_open_control=a.stationary_open_control,
                     staged_open=a.staged_open, hold_approach_height=a.hold_approach_height,
                     allow_outward_replan=a.allow_outward_replan, full_adaptive_route=a.full_adaptive_route,
                     contact_lookahead=a.contact_lookahead, orientation_first=a.orientation_first,
                     replan_checkpoint=a.replan_checkpoint, execute_replanned_open=a.execute_replanned_open,
                     second_replan_checkpoint=a.second_replan_checkpoint, late_contact_reanchor=a.late_contact_reanchor,
                     preventive_contact=a.preventive_contact, staged_preventive_relief=a.staged_preventive_relief,
                     restore_lateral=a.restore_lateral, lower_support=a.lower_support,
                     stabilize_palm_anchor=a.stabilize_palm_anchor),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(stations, digest))
