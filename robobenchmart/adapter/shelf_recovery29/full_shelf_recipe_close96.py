"""Replay a sensor-admitted open approach and prove closure in PhysX."""

import argparse
from collections import deque
from functools import partial
import hashlib
import json
import os
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths, verify_sweep
from dataset_station import as_array, capture
from full_shelf_active_view import entity_names
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from full_shelf_temporal_track import (confirm_visible_rays, confirm_wrist_against_offsets, expand_reference_rays,
                                       observe_with_prior)
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import support_only, visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from visual_closure import EncoderLimitedClose, bounded_mimic_close, measure_pad_envelope


RECIPE_DISTURBANCES = {"CherrySodaCan": "cherry_pivot_threshold", "cola": "cola_pivot_threshold"}


def require_recipe(path, digest, case="CherrySodaCan", disturbance=None, *, diagnostic_open_only=False):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("checked recipe digest changed")
    document = json.loads(data)
    trial, = document["trials"]
    expected = disturbance if disturbance is not None else RECIPE_DISTURBANCES[case]
    if trial["case"] != case or trial["impulse"] != expected:
        raise ValueError("recipe has a different target or disturbance")
    checked = trial["active_view"]["grasp_screen"]
    if diagnostic_open_only:
        candidates = [row for row in checked["candidates"] if row.get("matched_pads")
                      and row.get("approach", {}).get("status") == "open_approach_checked"
                      and "lift" in row.get("carry_preview", {}).get("completed_prefix", [])]
        if not candidates or checked.get("arm_commands") != 0 or checked.get("closure_commands") != 0:
            raise ValueError("numerical comparison requires a dry-checked open approach")
        fit = trial["active_view"]["observation"]["catalog_pose"]
        return document, dict(visual_pose_shelf=visual_matrix(fit).tolist(),
                              measured_start_arm_rad=checked["arm_seed_measured_rad"],
                              measured_start_jaws_m=checked["jaw_seed_measured_m"]), candidates[0]
    recipe = checked["checked_recipe"]
    candidate = checked["candidates"][recipe["candidate_index"]]
    if (checked["status"] != "grasp_and_hover_geometry_checked"
            or candidate["approach"]["status"] != "open_approach_checked"
            or candidate["carry_preview"]["status"] != "dry_transfer_to_hover_verified"
            or recipe["simulation_commands"] != 0):
        raise ValueError("recipe does not include both a checked open approach and checked carry")
    return document, recipe, candidate


def pose_distance(reference, observed):
    shift = float(np.linalg.norm(reference[:3, 3] - observed[:3, 3]))
    tilt = float(np.rad2deg(np.arccos(np.clip(reference[:3, 2] @ observed[:3, 2], -1., 1.))))
    return shift, tilt


def entry_alignment(recipe, observed, measured):
    """Use identical station and RGB-D alignment limits for preview and execution."""
    reference=np.asarray(recipe["visual_pose_shelf"],float)
    arm=np.asarray(recipe["measured_start_arm_rad"],float)
    jaws=np.asarray(recipe["measured_start_jaws_m"],float)
    q=np.asarray(measured,float)
    observed=np.asarray(observed,float)
    if (reference.shape!=(4,4) or observed.shape!=(4,4) or arm.shape!=(7,) or jaws.shape!=(2,)
            or q.ndim!=1 or q.size<13
            or not all(np.isfinite(x).all() for x in (reference,observed,arm,jaws,q))):
        raise Rejected("invalid pose or station readback")
    for pose in (reference,observed):
        rotation=pose[:3,:3]
        if (not np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=1e-5)
                or np.linalg.det(rotation)<0 or not np.allclose(pose[3],[0,0,0,1],rtol=0,atol=1e-6)):
            raise Rejected("invalid entry transform")
    shift,tilt=pose_distance(reference,observed)
    arm_error=float(np.max(abs(q[4:11]-arm)))
    jaw_error=float(np.max(abs(q[11:13]-jaws)))
    return dict(consistent=bool(shift<=.001 and tilt<=1.5 and arm_error<=.0015 and jaw_error<=.001),
                initial_error_m=shift,initial_axis_error_deg=tilt,
                measured_arm_rad=q[4:11].tolist(),measured_jaws_m=q[11:13].tolist(),
                visual_pose_shelf=observed.tolist(),
                arm_error_rad=arm_error,jaw_error_m=jaw_error)


def slow_interpolation(start, route, factor):
    previous = np.vstack((start, route[:-1]))
    weights = np.arange(1, factor + 1, dtype=float) / factor
    return (previous[:, None, :] + weights[None, :, None] * (route - previous)[:, None, :]).reshape(-1, 7)


def remote_motion_control(checker, package, route, height):
    """Repeat only the initial travel while the wrist is clear of the target."""
    start = checker.start.copy()
    center = package[:3, 3] + .5 * height * package[:3, 2]
    center = checker.scene.plan_from_slot[:3, :3] @ center + checker.scene.plan_from_slot[:3, 3]
    robot, joints = checker.pp, checker.indices
    keep = [start[joints].copy()]
    clearance = []
    for arm in route[:max(1, len(route) // 3)]:
        q = start.copy()
        q[joints] = arm
        robot.pinocchio_model.compute_forward_kinematics(q)
        tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
        distance = float(np.linalg.norm(tip[:3, 3] - center))
        if distance < .15:
            break
        keep.append(arm.copy())
        clearance.append(distance)
    if len(keep) < 12 or np.max(abs(keep[-1] - keep[0])) < .04:
        raise Rejected("no informative remote wrist motion before entering the target's neighborhood")
    t = np.arange(1, 2 * len(keep) + 1, dtype=float) / (2 * len(keep))
    phase = (len(keep) - 1) * t**3 * (10. - 15. * t + 6. * t**2)
    knots = np.arange(len(keep))
    matrix = np.asarray(keep)
    forward = np.column_stack([np.interp(phase, knots, column) for column in matrix.T])
    reverse = np.column_stack([np.interp(phase, knots, column[::-1]) for column in matrix.T])
    cycle = np.vstack((forward, reverse))
    controls = np.tile(cycle, (int(np.ceil((len(route) + 8) / len(cycle))), 1))[: len(route) + 8]
    return controls, dict(prefix_commands=len(keep) - 1, cycle_commands=len(cycle),
                          nominal_min_wrist_center_distance_m=min(clearance),
                          max_joint_excursion_rad=float(np.max(abs(matrix - matrix[0]))))


def verify_open_replay(checker, package, route, *, diagnostics=None):
    q = checker.start.copy()
    q[checker.indices] = route[-1]
    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(q)
    tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    jaw = np.linalg.solve(checker.scene.plan_from_slot, tip)[:3, 1]
    count = []
    for shift in (0, 1, -1):
        hypothesis = package.copy()
        hypothesis[:3, 3] += shift * .001 * jaw
        checker.place(hypothesis, checker.start)
        if checker.world.check_collision():
            raise Rejected("fresh open pose now has a collision")
        row = dict(lateral_offset_mm=shift) if diagnostics is not None else None
        if diagnostics is not None:
            diagnostics.append(row)
        count.append(verify_sweep(checker.world, checker.start[checker.indices], route, {}, evidence=row))
    return count


def verify_sim_preopen(checker, package, route, opening, *, extra_widths=None):
    """Check the simultaneous arm and finger sweep, including lateral uncertainty."""
    if not .02 < opening < min(checker.start[checker.jaws]) <= .05:
        raise Rejected("invalid approach aperture")
    q = checker.start.copy()
    q[checker.indices] = route[-1]
    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(q)
    tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    jaw = np.linalg.solve(checker.scene.plan_from_slot, tip)[:3, 1]
    aperture = np.linspace(min(checker.start[checker.jaws]), opening, 41)
    widths = np.pad(aperture, (0, len(route)-40), mode="edge")
    commands = (widths[1:] - .02) / .03
    if extra_widths is not None:
        widths = np.vstack((checker.start[checker.jaws], extra_widths))
        if (widths.shape != (len(route)+1,2) or not np.isfinite(widths).all()
                or widths.min() <= .02 or widths.max() > .05):
            raise Rejected("invalid supplementary jaw sweep")
    path = np.vstack((checker.start[checker.indices], route))
    for shift in (0, 1, -1):
        pose = package.copy()
        pose[:3, 3] += shift * .001 * jaw
        checker.place(pose, checker.start)
        if checker.world.check_collision() or contact_depths(checker.world):
            raise Rejected("preopen start collision")
        for arm, width in zip((path[:-1]+path[1:])*.5, (widths[:-1]+widths[1:])*.5):
            q[checker.indices], q[checker.jaws] = arm, width
            robot.robot.set_qpos(q, True)
            checker.world.set_qpos_all(arm)
            if checker.world.check_collision() or contact_depths(checker.world):
                raise Rejected("preopen midpoint collision")
        for arm, width in zip(route, widths[1:]):
            q[checker.indices], q[checker.jaws] = arm, width
            robot.robot.set_qpos(q, True)
            checker.world.set_qpos_all(arm)
            if checker.world.check_collision() or contact_depths(checker.world):
                raise Rejected("preopen endpoint collision")
    checker.place(package, checker.start)
    return commands


def checked_jaw_increment(checker, package, target_m, *, pose_family=None):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    end = start.copy()
    end[checker.jaws] = target_m
    if np.max(start[checker.jaws] - end[checker.jaws]) > .0012 or np.any(end[checker.jaws] >= start[checker.jaws]):
        raise Rejected("measured jaw separation is outside the small closing window")
    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(start)
    palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id)
    palm_from_plan = palm.inv().to_transformation_matrix()
    jaw = np.linalg.solve(checker.scene.plan_from_slot, palm.to_transformation_matrix())[:3, 1]
    fingers = {"l_gripper_finger_link", "r_gripper_finger_link"}
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    verified = []
    if pose_family is None:
        variants = []
        for shift in (0, 1, -1):
            hypothesis = package.copy()
            hypothesis[:3, 3] += shift * .001 * jaw
            variants.append((dict(lateral_mm=shift), hypothesis))
    else:
        variants = [(dict(pose_hypothesis=i), q) for i, q in enumerate(pose_family)]
        if len(variants) < 2:
            raise Rejected("stationary trim requires a nonempty qualified pose family")
    for label, hypothesis in variants:
        checker.place(hypothesis, start)
        peak = 0.
        for q in np.linspace(start, end, 15):
            checker.pp.robot.set_qpos(q, True)
            checker.world.set_qpos_all(q[checker.indices])
            supported = set()
            for event in checker.world.check_collision(request):
                links = {event.link_name1, event.link_name2}
                sides = links & fingers
                if checker.label not in links or len(sides) != 1:
                    raise Rejected(f"increment contacts something outside the target finger pads: {sorted(links)}")
                for contact in event.res.get_contacts():
                    depth = float(contact.penetration_depth)
                    if not np.isfinite(depth) or not 0. <= depth <= .003:
                        raise Rejected("increment would exceed the 3 mm virtual finger contact depth")
                    peak = max(peak, depth)
                    point = palm_from_plan[:3, :3] @ np.asarray(contact.pos) + palm_from_plan[:3, 3]
                    if np.isfinite(point).all() and -.024 <= point[2] <= .026:
                        supported.update(sides)
        if supported != fingers:
            raise Rejected(f"increment does not maintain both inner finger contacts at {label}")
        verified.append(dict(label, samples=15, peak_depth_m=peak))
    return verified


def small_increment_needed(trace):
    if len(trace) < 8:
        return False
    for sample in trace[-8:]:
        pair = [sample[side] for side in ("left", "right")]
        if not all(.47 <= reading["force_n"] <= 1.1
                   and reading["opening_axis_angle_deg"] is not None
                   and reading["opening_axis_angle_deg"] <= 45. for reading in pair):
            return False
        if sum(reading["passes_grasp_check"] for reading in pair) != 1:
            return False
    return True


def stationary_trim_target(held_grip, readings, *, cola_grasp=False):
    start = float(.02 + .03 * held_grip)
    window = (.03615, .040) if cola_grasp else (.03015, .034)
    if (not np.isfinite(start) or not window[0] <= start <= window[1]
            or set(readings) != {"left", "right"}
            or not all(row["passes_grasp_check"] and .35 <= row["force_n"] <= 1.10 for row in readings.values())):
        raise Rejected("stationary grip response requires a verified grasp with remaining force margin")
    return start - .00015


def measure_stationary_trim(guard, checker, package, arm, held_grip, out, report, *,
                            pose_family=None, cola_grasp=False):
    hold = guard.hold
    data = dict(status="stationary_trim_not_admitted", commands=0, arm_motion_commands=0, samples=[])
    report["stationary_trim"] = data
    report["status"] = data["status"]
    if not guard.held():
        raise Rejected("stationary trim must start with bilateral contact")
    actual_arm = hold.joints_now()[4:11].copy()
    if np.max(abs(actual_arm - arm)) > .004:
        raise Rejected("stationary trim cannot latch a changed grasp arm")
    baseline = guard.finger_readback()
    old_width = hold.joints_now()[11:13].copy()
    target = stationary_trim_target(held_grip, baseline, cola_grasp=cola_grasp)
    data.update(before_jaws_m=old_width.tolist(), before_forces=baseline,
                before_command_m=float(.02 + .03 * held_grip), requested_command_m=target)
    capture(hold.env.get_obs(), out / "recipe_before_stationary_trim.npz", include_right_head=True)
    data["trim_geometry"] = checked_jaw_increment(checker, package, target, pose_family=pose_family)
    guard.stationary_trim_pose = matrix(guard.target).copy()
    data["status"] = report["status"] = "stationary_trim_guarded_stop"
    try:
        for command in np.r_[np.linspace(data["before_command_m"], target, 4)[1:], [target] * 12]:
            data["commands"] += 1
            guard.step(actual_arm, float((command - .02) / .03))
            joints = hold.joints_now()
            reads = guard.finger_readback()
            data["samples"].append(dict(command_m=float(command), measured_jaws_m=joints[11:13].tolist(), **reads))
            if (np.max(abs(joints[4:11] - actual_arm)) > .004 or not guard.held()
                    or any(not row["passes_grasp_check"] or not .35 <= row["force_n"] <= 1.20
                           for row in reads.values())):
                raise Rejected("stationary trim exceeded the arm or bilateral force window")
        data["status"] = report["status"] = "stationary_trim_response_measured"
    finally:
        guard.stationary_trim_pose = None
        current = hold.joints_now()[11:13]
        data.update(after_jaws_m=current.tolist(), measured_narrowing_m=(old_width - current).tolist(),
                    after_forces=guard.finger_readback())
        capture(hold.env.get_obs(), out / "recipe_after_stationary_trim.npz", include_right_head=True)


def palm_lateral_shift(checker, displacement_m):
    if not np.isfinite(displacement_m) or not 0. < abs(displacement_m) <= .000150001:
        raise Rejected("jaw centering exceeds its 0.15 mm correction budget")
    checker.pp.pinocchio_model.compute_forward_kinematics(checker.start)
    initial = checker.pp.pinocchio_model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    return initial, solve_palm_translation(checker, displacement_m * initial[:3, 1], joint_step_max=.003)


def solve_palm_translation(checker, delta_xyz, *, joint_step_max, delta_rotation=None):
    rotation = np.zeros(3) if delta_rotation is None else np.asarray(delta_rotation, dtype=float)
    if rotation.shape != (3,) or not np.isfinite(rotation).all() or np.linalg.norm(rotation) > np.deg2rad(.25) + 1e-9:
        raise ValueError("small palm correction requires a rotation vector within 0.25 degrees")
    seed = checker.start.copy()
    indexes = checker.indices
    fk = checker.pp.pinocchio_model

    def tip(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    original = tip(seed)
    jac = np.empty((6, 7))
    for column, index in enumerate(indexes):
        moved = seed.copy()
        moved[index] += .0001
        probe = tip(moved)
        jac[:3, column] = (probe[:3, 3] - original[:3, 3]) / .0001
        jac[3:, column] = Rotation.from_matrix(probe[:3, :3] @ original[:3, :3].T).as_rotvec() / .0001
    arm, *_ = np.linalg.lstsq(jac, np.r_[delta_xyz, rotation], rcond=1e-4)
    final = seed.copy()
    final[indexes] += arm
    measured = tip(final)
    if (np.max(abs(arm)) > joint_step_max
            or np.linalg.norm(measured[:3, 3] - original[:3, 3] - delta_xyz) > .000035
            or (Rotation.from_matrix(measured[:3, :3] @ original[:3, :3].T)
                * Rotation.from_rotvec(-rotation)).magnitude() > .001):
        raise Rejected("this arm branch cannot track the bounded Cartesian shift")
    return arm


def checked_force_balance(checker, package, direction):
    from mplib.collision_detection.fcl import CollisionRequest

    seed = checker.start.copy()
    indexes = checker.indices
    original, arm = palm_lateral_shift(checker, .00015 * direction)
    fractions = (np.linspace(0., 1., 7)[1:])
    blend = fractions**3 * (10. + fractions * (-15. + 6. * fractions))
    jaws_shelf = np.linalg.solve(checker.scene.plan_from_slot, original)[:3, 1]
    fingers = {"l_gripper_finger_link", "r_gripper_finger_link"}
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    verified = []
    for offset in (0, 1, -1):
        hypoth = package.copy()
        hypoth[:3, 3] += .001 * offset * jaws_shelf
        checker.place(hypoth, seed)
        peak = 0.
        observed = set()
        for u in np.linspace(0., 1., 19):
            checker.world.set_qpos_all(seed[indexes] + u * arm)
            for event in checker.world.check_collision(request):
                links = {event.link_name1, event.link_name2}
                sides = links & fingers
                if checker.label not in links or len(sides) != 1:
                    raise Rejected(f"balance path collisions outside the two intended pads: {sorted(links)}")
                for contact in event.res.get_contacts():
                    depth = float(contact.penetration_depth)
                    if not np.isfinite(depth) or not 0. <= depth <= .003:
                        raise Rejected("balance path exceeds 3 mm virtual pad contact depth")
                    peak = max(peak, depth)
                    observed.update(sides)
        verified.append(dict(lateral_mm=offset, samples=19, peak_depth_m=peak, projected_finger_contacts=sorted(observed)))
    return blend[:, None] * arm, verified


def checked_open_center(checker, package, camera_axis_slot, proposal_m, dt):
    pp = checker.pp
    pp.pinocchio_model.compute_forward_kinematics(checker.start)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    axis = np.linalg.solve(checker.scene.plan_from_slot, palm)[:3, 1]
    alignment = float(axis @ camera_axis_slot)
    if not np.isfinite(alignment) or abs(alignment) < .995:
        raise Rejected("wrist camera horizontal is not aligned with the measured jaw axis")
    _, delta = palm_lateral_shift(checker, float(proposal_m) * alignment)
    start = checker.start[checker.indices]
    t = np.linspace(0., 1., 13)[1:]
    route = start + (t**3 * (10. - 15.*t + 6.*t*t))[:, None] * delta
    padded = np.vstack((start, start, route, route[-1]))
    speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
    if speed > .09 or acceleration > .25:
        raise Rejected("open centering exceeds the original correction dynamics")
    samples = verify_open_replay(checker, package, route)
    return route, dict(camera_jaw_dot=alignment, collision_samples=samples,
                       peak_joint_speed_rad_s=speed, peak_joint_acceleration_rad_s2=acceleration)


def verify_preclose_pads(checker, package, arm, radius, *, step_m=None, diagnostics=None, long_screen=False):
    pp = checker.pp
    pp.pinocchio_model.compute_forward_kinematics(arm)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    axis = np.linalg.solve(checker.scene.plan_from_slot, palm)[:3, 1]
    contacts = []
    try:
        for offset in (0, 1, -1):
            pose = package.copy()
            pose[:3, 3] += .001 * offset * axis
            entry = dict(offset_mm=offset, status="checking")
            if long_screen:
                entry["contact_samples"] = []
            if diagnostics is not None:
                diagnostics.append(entry)

            def observe(sample):
                if long_screen:
                    entry["contact_samples"].append(sample)
                depth = sample["depth_m"]
                if not sample["fingertip"] or isinstance(depth, str) or not 0. <= depth <= .003:
                    entry.setdefault("first_conflict", sample)
                if not isinstance(depth, str) and depth > entry.get("max_depth_m", -np.inf):
                    entry["max_depth_m"] = depth

            try:
                pad = checker.pad_contact(pose, arm, radius, max_jaw_step_m=step_m,
                                          observe_contact=observe if diagnostics is not None else None,
                                          **({"long_screen": True} if long_screen else {}))
            except Rejected as exc:
                entry.update(status="rejected", reason=str(exc))
                raise
            contacts.append(pad)
            entry.update(status="bilateral_pads", sampled_jaw_positions=pad["sampled_jaw_positions"])
            if long_screen:
                entry.update(checked_widths_m=pad["checked_widths_m"], radius_m=float(radius),
                             final_jaws_m=pad["jaws_m"])
    finally:
        checker.place(package, checker.start)
    return contacts


def screen_open_centering(checker, package, camera_axis, radius, dt, result):
    attempts = result.setdefault("preclose_trials", [])
    for scale in (1., .5):
        proposal = scale * result["proposed_m"]
        row = dict(displacement_m=proposal, fine_closure=[])
        attempts.append(row)
        try:
            route, geometry = checked_open_center(checker, package, camera_axis, proposal, dt)
            row["open_path"] = geometry
            end = checker.start.copy()
            end[checker.indices] = route[-1]
            verify_preclose_pads(checker, package, end, radius, step_m=.00015, diagnostics=row["fine_closure"])
        except Rejected as exc:
            row.update(status="rejected", reason=str(exc))
            continue
        row["status"] = "checked"
        return route, proposal, geometry
    raise Rejected("neither bounded wrist correction preserves the open route and bilateral pad closure")


def run_wrist_centering(guard, checker, frame, fresh_pose, model, before, nominal, out, checkpoints, radius, report):
    from cherry_supported_roll29 import track_through_closure, tracked_package
    from full_shelf_visual_probe import points_and_pixels
    from wrist_pad_centering import center_consensus, fit_wrist_lateral

    inverse = np.linalg.inv(frame)
    package = visual_matrix(fresh_pose)
    _, reference, _ = points_and_pixels(before, nominal)
    original = out / "recipe_before_close.npz"
    with np.load(original, allow_pickle=False) as obs:
        camera_axis = (inverse @ obs["wrist_world_from_camera_cv"])[:3, 0]
    samples = [out / f"recipe_checkpoint_{i:03}.npz" for i in sorted(checkpoints)] + [original]
    evidence = []
    for path in samples:
        with np.load(path, allow_pickle=False) as obs:
            evidence.append(dict(frame=path.name, **fit_wrist_lateral(obs, inverse, fresh_pose, model, reference, camera_axis)))
    result = center_consensus(evidence)
    report["wrist_open_centering"] = result
    result["arm_commands"] = 0
    if result["status"] != "centering_proposed":
        raise Rejected(result["reason"])

    route, displacement, geometry = screen_open_centering(checker, package, camera_axis, radius,
                                                          guard.env.control_timestep, result)
    result["chosen_displacement_m"] = displacement
    result["path_check"] = geometry
    start = (inverse @ matrix(guard.palm))[:3, 3]
    for arm in np.vstack((route, np.repeat(route[-1:], 12, axis=0))):
        result["arm_commands"] += 1
        guard.step(arm)
    observed = (inverse @ matrix(guard.palm))[:3, 3] - start
    result["measured_shift_m"] = float(observed @ camera_axis)
    result["shift_error_m"] = float(np.linalg.norm(observed - camera_axis * displacement))
    if result["shift_error_m"] > .000055:
        raise Rejected("open jaw centering did not reach the measured displacement")
    path = out / "recipe_after_open_center.npz"
    camera_obs = guard.env.get_obs()
    capture(camera_obs, path, include_right_head=True)
    witness = confirm_wrist_against_offsets(sensor_views(camera_obs, inverse)["wrist"], fresh_pose, model, reference)
    result["wrist_recheck"] = witness
    if witness["status"] != "wrist_pose_confirmed_against_offsets":
        raise Rejected("wrist did not re-confirm the target after open centering")
    tracked = track_through_closure(out, frame, model, package, reference,
                                    first_name=original.name, last_name=path.name)
    result["target_pose_recheck"] = tracked
    tracked_package(tracked, model.z[-1])
    if tracked["center_shift_m"] > .0005 or tracked["angle_deg"] > .5:
        raise Rejected("target moved during the open centering correction")
    result["status"] = "open_centering_verified"
    return route[-1], path.name


def support_plane_axis(axis):
    # Preserve the same change in finger spacing without changing support height.
    flat=np.asarray(axis,float).copy()
    flat[2]=0.
    norm2=float(flat @ flat)
    if not np.isfinite(norm2) or norm2 < .25:
        return None
    return flat/norm2


def closed_pose_audit(checker, package):
    """Inspect the unmodified jaw encoders against offsets without attaching the object."""
    q=checker.start.copy()
    fk=checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    tcp=fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    axis=np.linalg.solve(checker.scene.plan_from_slot,tcp)[:3,1]
    def sweep(direction):
        samples=[]
        for shift in np.linspace(-1,1,21):
            pose=package.copy()
            pose[:3,3]+=.001*shift*direction
            checker.place(pose,q)
            pairs=contact_depths(checker.world)
            samples.append(dict(offset_mm=round(float(shift),3),stock=checker.scene.contacts(pose),
                                arm=[dict(pair=k,depth_m=v) for k,v in pairs.items()]))
        return samples
    try:
        flat=support_plane_axis(axis)
        samples=sweep(axis)
        planar=[] if flat is None else sweep(flat)
    finally:
        checker.place(package,q)
    return dict(jaws_m=q[checker.jaws].tolist(),axis=axis.tolist(),samples=samples,
                support_plane_samples=planar)


def supported_jaw_band(samples, label):
    """Infer an interval from fingertips alone. Never select offsets by stock clearance."""
    pads={f"{side}_gripper_finger_link" for side in "lr"}
    if [r["offset_mm"] for r in samples]!=[i/10 for i in range(-10,11)]:
        raise Rejected("incomplete support-plane sweep")
    matches=[]
    for i,row in enumerate(samples):
        links=set()
        for hit in row["arm"]:
            pair=set(hit["pair"])
            if (label not in pair or len(pair)!=2 or not pair-{label}<=pads
                    or not np.isfinite(hit["depth_m"]) or hit["depth_m"]<0):
                raise Rejected("unexpected collision in support-plane probe")
            links.update(pair-{label})
        if links==pads:
            matches.append(i)
    if (len(matches)<2 or matches!=list(range(matches[0],matches[-1]+1))
            or matches[0]<2 or matches[-1]>18):
        raise Rejected("unbounded or ambiguous bilateral pose")
    return [r["offset_mm"] for r in samples[matches[0]-2:matches[-1]+3]]


def check_lift_prefix(checker, package, path, *, arm_reference=None, deck_slide=False,
                      plane_hypotheses=None):
    start = checker.start.copy()
    if arm_reference is not None:
        start[checker.indices] = arm_reference
    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(start)
    tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    jaw = np.linalg.solve(checker.scene.plan_from_slot, tip)[:3, 1]
    evidence = []
    offsets=(0,1,-1)
    if plane_hypotheses is not None:
        jaw,offsets=plane_hypotheses
        if jaw is None or not offsets:
            raise Rejected("missing planar lift hypotheses")
    for shift in offsets:
        pose = package.copy()
        pose[:3, 3] += .001 * shift * jaw
        props = checker.scene.contacts(pose)
        if not support_only(props):
            raise Rejected("lift begins next to an unapproved support or object")
        allowed = {tuple(sorted((checker.label, k["obstacle"]))): k["depth_m"] for k in props}
        checker.place(pose, start, attach=True)
        initial = contact_depths(checker.world)
        if any(k not in allowed or v > allowed[k] + .0001 for k, v in initial.items()):
            raise Rejected("measured grasp introduces an unapproved virtual contact")
        n = verify_sweep(checker.world, start[checker.indices], path, initial,
                         persistent_support=tuple(initial) if deck_slide else ())
        evidence.append(dict(lateral_mm=shift, samples=n, support_contacts=props))
    return evidence


def pad_stop_snapshot(contacts,pair,previous,hz):
    points=[]
    for contact in contacts:
        names=[getattr(b,"entity",b).name for b in contact.bodies]
        if tuple(sorted(names))!=pair:
            continue
        sign=1 if names[0]==pair[0] else -1
        for pt in contact.points:
            force=sign*float(hz)*np.asarray(pt.impulse,float)
            points.append(dict(position_m=np.asarray(pt.position,float).tolist(),force_n=force.tolist()))
    forces=np.asarray([p["force_n"] for p in points]).reshape(-1,3)
    return dict(pair=list(pair),points=points,previous_peak_ns=float(previous),hz=float(hz),
                resultant_n=float(np.linalg.norm(forces.sum(axis=0))))


def pad_history_frame(contacts, peaks, previous, hz):
    rows=[]
    for pair,peak in sorted(peaks.items()):
        row=pad_stop_snapshot(contacts,pair,previous.get(pair,0.),hz)
        row["peak_ns"]=float(peak)
        rows.append(row)
    return rows


def check_load_impulse(impulse, previous, hz, *, seated_trace=None):
    # A persistent finger contact carries a steady impulse F*dt every physics tick.
    if not np.isfinite([impulse, previous, hz]).all() or hz <= 0 or impulse < 0 or previous < 0:
        raise Rejected("invalid simulated pad impulse")
    if impulse * hz > 50. or (seated_trace is None and impulse - previous > .045):
        raise Rejected(f"finger impulse exceeded load or impact bound: {previous:.7f} -> {impulse:.7f} N s at {hz} Hz")
    if seated_trace is not None:
        seated_trace["pad_rise_ns_audit_only"]=max(seated_trace.get("pad_rise_ns_audit_only",0.),
                                                   float(impulse-previous))


def release_tick(guard, contacts, pose, held, peak_motion):
    phase = {"open_approach": "approach", "close": "approach", "lift": "right",
             "lower": "right", "release": "release", "withdraw": "withdraw",
             "standing": "standing"}[guard.phase]
    arm, stock = [], []
    hand = support = neighbor = False
    for pair, impulse in contacts.items():
        members = set(pair)
        target = bool(members & guard.target_names)
        if members & guard.robot and members & guard.obstacles:
            if target and members & guard.fingers:
                hand = True
            else:
                arm.append(pair)
        if target and members & guard.deck:
            support = True
        if target and members & guard.other_stock:
            neighbor = True
            if pair not in guard.starting_contacts or impulse > guard.starting_contacts[pair] + .004:
                stock.append(pair)
    return dict(tick=len(guard.release_ticks), phase=phase, actor_pose_slot=pose.tolist(),
                held=bool(held), arm_supporting=hand, on_deck_support=support,
                hand_withdrawn=bool(getattr(guard, "withdrawal_verified", False)),
                non_target_arm_contacts=arm, new_product_contacts=stock,
                target_neighbor_contact=neighbor, neighbor_disturbed=not peak_motion <= .0015,
                neighbor_peak_m=float(peak_motion))


def check_unloading(guard, touched, support, impulses, pose):
    if getattr(guard,"physical_seat",False):
        # The old force-filtered contact dictionary can omit a resting pair.
        raw_support=False
        raw_pads=set()
        for contact in guard.env.scene.get_contacts():
            names={getattr(x,"entity",x).name for x in contact.bodies}
            if not names & guard.target_names or not any(p.separation<=0 for p in contact.points):
                continue
            raw_support |= bool(names & guard.deck)
            raw_pads.update(names & guard.fingers)
        tick=guard.release_ticks[-1]
        supported=raw_support or support
        tick.update(surface_support=raw_support,physical_support=supported,physical_pads=sorted(raw_pads))
        guard.seat_gap_ticks=0 if supported else guard.seat_gap_ticks+1
        guard.free_ticks=guard.free_ticks+1 if supported and not raw_pads and not touched else 0
        if guard.seat_gap_ticks>2:
            raise Rejected("deck support lost during "+guard.phase)
        if guard.phase!="release" and raw_pads:
            raise Rejected("finger recontact during "+guard.phase)
        return
    if not support:
        raise Rejected("deck support interrupted during release or withdrawal")
    if not touched.issubset(guard.remaining_pads):
        raise Rejected("finger regained contact after separation")
    guard.remaining_pads = touched.copy()
    for pair, impulse in impulses.items():
        if pair not in guard.unload_limits:
            raise Rejected("unexpected pad during unloading")
        if hasattr(guard,"can_comparison"):
            event = guard.comparison_event
            key = next((k for k in pair if k in guard.fingers),None)
            if (not event or not event.get("accepted") or key not in event["pads"] or
                    abs(event["pads"][key]["peak_ns"]-impulse)>1e-7):
                raise Rejected("pad comparison sample mismatch")
        elif impulse > guard.unload_limits[pair] + .004:
            raise Rejected("pad impulse rose during unloading")
        guard.unload_limits[pair] = min(guard.unload_limits[pair], impulse)
    distance, angle = pose_distance(guard.unload_start, pose)
    if not (distance <= .0012 and angle <= .8):
        raise Rejected("bottle moved during grounded release")
    guard.free_ticks = 0 if touched else guard.free_ticks + 1


def supported_deck_probe(peak, vertical, vz, prior):
    """Simulation comparison only: credit prior support, never first contact."""
    if (len(prior)!=5 or not np.isfinite([peak,vertical,vz,*prior]).all()
            or not min(prior)>0 or not peak>0):
        raise Rejected("missing continuous deck observations")
    # Static point maximum in deckIdle29.Xgjn6eSk; 315.24 g, 100 Hz.
    credit = min(.015001259744167328,min(prior))
    if (peak-credit>.015 or not 0<vertical<=.31524*9.81/100+.015
            or abs(vz)>.003):
        raise Rejected("dynamic deck impulse or vertical motion during supported release")
    return credit


def deck_point_samples(contact, targets, shelf_inverse):
    """Raw reported vectors on the product, expressed in the shelf frame."""
    names = [getattr(b,"entity",b).name for b in contact.bodies]
    if len(names)!=2 or sum(n in targets for n in names)!=1:
        raise ValueError("ambiguous deck contact")
    rotation = shelf_inverse[:3,:3]
    sign = 1 if names[0] in targets else -1
    return [dict(xyz_m=(rotation @ p.position+shelf_inverse[:3,3]).tolist(),
                 normal=(sign*rotation @ p.normal).tolist(),
                 impulse_ns=(sign*rotation @ p.impulse).tolist()) for p in contact.points]


class LiveGuard:
    def __init__(self, hold, shelf, target, *, trace_neighbor_id=None, stock_reference=None):
        self.hold, self.env, self.target = hold, hold.env, target
        self.target_names = entity_names(target)
        stock = self.env.actors["products"]
        self.other_stock = {n for item in stock.values() if item is not target for n in entity_names(item)}
        self.obstacles = entity_names(shelf) | self.other_stock | self.target_names
        self.fingers = {"l_gripper_finger_link", "r_gripper_finger_link"}
        self.robot = {n for link in hold.robot.get_links() for n in entity_names(link)}
        self.deck = entity_names(shelf)
        self.shelf_actor = shelf
        self.palm = next(link for link in hold.robot.get_links() if link.name == "gripper_link")
        self.starting_contacts = scene_contacts(self.env)
        self.origins = [(item, matrix(item)[:3, 3] if stock_reference is None else stock_reference[name])
                        for name, item in stock.items() if item is not target]
        self.trace_neighbor = None
        self.trace_tail = deque(maxlen=150)
        self.guard_substeps = 0
        self.guard_commands = 0
        if trace_neighbor_id:
            matches = [(item, origin) for item, origin in self.origins
                       if any(trace_neighbor_id in name for name in entity_names(item))]
            if len(matches) != 1:
                raise Rejected("the requested contact trace did not identify one neighboring item")
            self.trace_neighbor = matches[0]
            self.traced_names = entity_names(matches[0][0])
        self.initial_pose = matrix(target)
        self.target_trace = []
        self.sleep_events = []
        if trace_neighbor_id == "MineralWater:0:1:5:1":
            from sapien.physx import PhysxRigidDynamicComponent
            self.audit_bodies = [a._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                                 for a in (target, self.trace_neighbor[0])]
            if any(body is None for body in self.audit_bodies):
                raise Rejected("missing water sleep audit body")
        self.peak_neighbor_m = 0.
        self.peak_neighbor_names = []
        self.peak_neighbor_contact = []
        self.peak_finger_impulse_ns = 0.
        self.phase = "open_approach"
        self.require_bilateral_roll = False
        self.stationary_trim_pose = None
        self.previous = self.env._after_simulation_step
        self.deck_clear_substeps = 0

    def __enter__(self):
        self.env._after_simulation_step = self.inspect
        return self

    def __exit__(self, kind, value, traceback):
        self.env._after_simulation_step = self.previous

    def inspect(self):
        self.previous()
        contacts = scene_contacts(self.env)
        if hasattr(self, "row_observer"):
            self.row_observer(self, contacts)
        if hasattr(self, "release_ticks"):
            peak = self.peak_neighbor_m
            if self.phase in ("release", "withdraw", "standing"):
                peak = max(peak, max(float(np.linalg.norm(matrix(item)[:3,3]-origin))
                                     for item,origin in self.origins))
            self.release_ticks.append(release_tick(self, contacts, self.shelf_inverse @ matrix(self.target),
                                                   self.held(contacts), peak))
            if hasattr(self, "placement_vertices") and self.phase in ("release","withdraw","standing"):
                sample = self.release_ticks[-1]
                pose = np.asarray(sample["actor_pose_slot"])
                xs = self.placement_vertices @ pose[0,:3] + pose[0,3]
                sample["target_span_x_m"] = [float(xs.min()), float(xs.max())]
            if hasattr(self, "deck_audit_geometry"):
                vertices, deck_z = self.deck_audit_geometry
                row = self.release_ticks[-1]
                pose = np.asarray(row["actor_pose_slot"])
                row["hull_gap_m_audit_only"] = float(np.min(vertices @ pose[2,:3])+pose[2,3]-deck_z)
                row["jaws_m_audit_only"] = self.hold.joints_now()[11:13].tolist()
                row["deck_ns_audit_only"] = float(sum(
                    impulse for pair,impulse in contacts.items()
                    if self.target_names.intersection(pair) and self.deck.intersection(pair)))
                if getattr(self, "raw_support_audit", False):
                    raw = []
                    points = []
                    pads = {finger:0. for finger in sorted(self.fingers)}
                    for pair in self.env.scene.get_contacts():
                        names = {getattr(body,"entity",body).name for body in pair.bodies}
                        if names & self.target_names and names & self.deck:
                            raw.extend(float(np.linalg.norm(pt.impulse)) for pt in pair.points)
                            if self.phase in ("lower","release","withdraw","standing"):
                                points.extend(deck_point_samples(pair,self.target_names,self.shelf_inverse))
                        if names & self.target_names:
                            for finger in names & self.fingers:
                                pads[finger] = max(pads[finger],max(
                                    (float(np.linalg.norm(pt.impulse)) for pt in pair.points),default=0.))
                    row["pad_peak_ns_audit_only"] = pads
                    row["pad_guard_contacts_audit_only"] = sorted(
                        finger for finger in pads if any(finger in pair and self.target_names.intersection(pair)
                                                        for pair in contacts))
                    row["arm_rad_audit_only"] = self.hold.joints_now()[4:11].tolist()
                    row["raw_deck_max_ns_audit_only"] = max(raw, default=0.)
                    row["raw_deck_points_audit_only"] = len(raw)
                    if points:
                        row["deck_vectors_audit_only"] = points
                    if self.phase in ("lower","release"):
                        if hasattr(self,"load_body"):
                            row["com_vz_m_s_audit_only"] = float(self.load_body.linear_velocity[2])
                        row["target_z_ns_audit_only"] = target_z_impulses(
                            self.env.scene.get_contacts(), self.target_names, self.fingers, self.deck)
                        # Pairwise forces are on each finger. Negate to report load on the target.
                        row["pad_on_target_z_n_audit_only"] = {
                            side: -float(read["force_world_n"][2])
                            for side,read in self.finger_readback().items()}
        if self.trace_neighbor is not None:
            self.guard_substeps += 1
            if hasattr(self, "audit_bodies"):
                from cola_near_contact_audit96 import rigid_readback
                reads = [rigid_readback(body) for body in self.audit_bodies]
                states = [r["sleeping"] for r in reads]
                if not self.sleep_events or self.sleep_events[-1]["front_rear"] != states:
                    self.sleep_events.append(dict(command=self.guard_commands, substep=self.guard_substeps,
                                                  front_rear=states, readings=reads))
            item, origin = self.trace_neighbor
            position = matrix(item)[:3, 3] - origin
            watched = self.traced_names | self.target_names
            changes = []
            for pair, active in contacts.items():
                members = set(pair)
                initial = self.starting_contacts.get(pair, 0.)
                if members & watched or (members & self.robot and pair not in self.starting_contacts) or (
                        len(members & self.other_stock) == 2 and active > initial + .002):
                    changes.append(dict(pair=pair, impulse_ns=active, initial_impulse_ns=initial))
            raw = []
            for contact in self.env.scene.get_contacts():
                pair = sorted(getattr(body, "entity", body).name for body in contact.bodies)
                watch_deck = (self.phase in ("lower","release","withdraw","standing")
                              and self.target_names.intersection(pair) and self.deck.intersection(pair))
                if not self.traced_names.intersection(pair) and not watch_deck:
                    continue
                samples = [(float(pt.separation), float(np.linalg.norm(pt.impulse))) for pt in contact.points]
                samples = [(distance, impulse) for distance, impulse in samples
                           if np.isfinite(distance) and np.isfinite(impulse)]
                if samples:
                    raw.append(dict(pair=pair, points=len(samples), minimum_separation_m=min(p[0] for p in samples),
                                    sum_impulse_ns=sum(p[1] for p in samples)))
            self.trace_tail.append(dict(substep=self.guard_substeps, command=self.guard_commands,
                                        neighbor_displacement_world_m=position.tolist(),
                                        measured_arm_rad=self.hold.joints_now()[4:11].tolist(), contacts=changes,
                                        raw_neighbor_contact=raw))
        touching_deck = False
        touched_fingers = set()
        steady_load = getattr(self, "water_load_cap", None) == 50
        current_impulses = {}
        for pair, impulse in contacts.items():
            members = set(pair)
            if members & self.robot and members & self.obstacles:
                if (self.phase in ("close", "lift", "supported_roll", "lower", "release")
                        and members & self.target_names and members & self.fingers):
                    touched_fingers.update(members & self.fingers)
                    self.peak_finger_impulse_ns = max(self.peak_finger_impulse_ns, impulse)
                    if steady_load:
                        previous = getattr(self, "previous_pad_impulses", {}).get(pair, 0.)
                        seated = (self.phase == "release" and getattr(self,"physical_seat",False)
                                  and self.release_ticks and self.release_ticks[-1]["phase"]=="release")
                        try:
                            check_load_impulse(impulse, previous, self.env.sim_freq,
                                               seated_trace=self.release_ticks[-1] if seated else None)
                        except Rejected:
                            if np.isfinite([impulse,previous]).all():
                                self.pad_stop=pad_stop_snapshot(self.env.scene.get_contacts(),pair,previous,self.env.sim_freq)
                                self.pad_stop.update(phase=self.phase,peak_ns=float(impulse))
                                if self.phase=="lift" and hasattr(self,"lift_pad_history"):
                                    self.pad_stop["preceding_ticks"]=list(self.lift_pad_history)
                            raise
                        current_impulses[pair] = impulse
                    elif impulse > .045:
                        raise Rejected("finger impulse above the bounded closure limit")
                else:
                    raise Rejected(f"unexpected arm contact: {pair}")
            if members & self.target_names and members & self.other_stock:
                if pair not in self.starting_contacts or impulse > self.starting_contacts[pair] + .004:
                    raise Rejected(f"new or increased neighbor contact: {pair}")
            if self.phase in ("lower","release","withdraw","standing") and members & self.target_names and members & self.deck:
                if not self.deck_window:
                    raise Rejected(f"deck contact outside permitted window during {self.phase}")
                if not np.isfinite(impulse) or impulse<=0:
                    raise Rejected(f"invalid deck support impulse during {self.phase}: {impulse}")
                if hasattr(self,"deck_comparison") and self.phase in ("release","withdraw","standing"):
                    row = self.release_ticks[-1]
                    prior = [x["raw_deck_max_ns_audit_only"] for x in self.release_ticks[-6:-1]]
                    vertical = target_z_impulses(self.env.scene.get_contacts(),self.target_names,
                                                 self.fingers,self.deck)["deck"]
                    row["legacy_point_exceeded"] = bool(impulse>.015)
                    if impulse>.015:
                        self.deck_comparison["legacy_exceedances"] += 1
                    row["static_credit_ns"] = supported_deck_probe(
                        impulse,vertical,float(self.load_body.linear_velocity[2]),prior)
                elif hasattr(self,"can_comparison") and self.phase in ("release","withdraw","standing"):
                    event = self.comparison_event
                    if (not event or not event.get("accepted") or
                            abs(event["deck_peak_ns"]-impulse)>1e-7):
                        raise Rejected("deck comparison sample mismatch")
                elif self.phase=="release" and hasattr(self,"side_comparison"):
                    if abs(self.side_comparison.pop("checked_peak")-impulse)>1e-7:
                        raise Rejected("inconsistent comparison contact")
                elif getattr(self,"physical_seat",False):
                    self.release_ticks[-1]["support_peak_ns_audit_only"]=impulse
                elif impulse>.015:
                    raise Rejected(f"deck point impulse during {self.phase}: {impulse:.10f} N s exceeds 0.015")
                touching_deck = True
                self.deck_impulse = max(self.deck_impulse, impulse)
            if self.phase in ("lift", "supported_roll") and members & self.target_names and members & self.deck:
                touching_deck = True
                if ((self.phase == "lift" and self.deck_clear_substeps >= 3) or pair not in self.lift_support
                        or impulse > self.lift_support[pair] + .015):
                    raise Rejected("new or increasing deck contact during held motion")
        if steady_load:
            if os.environ.get("SIM_LIFT_PAD_HISTORY")=="1":
                from collections import deque
                if self.phase!="lift" or not hasattr(self,"lift_pad_history"):
                    self.lift_pad_history=deque(maxlen=10)
                if self.phase=="lift":
                    self.lift_pad_history.append(pad_history_frame(
                        self.env.scene.get_contacts(),current_impulses,
                        getattr(self,"previous_pad_impulses",{}),self.env.sim_freq))
            self.previous_pad_impulses = current_impulses
        if getattr(self, "water_load_cap", None) is not None:
            forces = [s["force_n"] for s in self.finger_readback().values()]
            closing = self.phase=="close" and getattr(self,"second_closing",False)
            minimum = 0. if self.phase in ("release","withdraw","standing") or closing else .35
            if not all(minimum <= f <= self.water_load_cap for f in forces):
                raise Rejected(f"water force outside bounded substep window: {forces}")
        actual = matrix(self.target)
        if self.phase in ("release","withdraw","standing"):
            if any(set(pair) & self.target_names and set(pair) & self.other_stock for pair in contacts):
                raise Rejected("neighbor contact during release or withdrawal")
            check_unloading(self, touched_fingers, touching_deck, current_impulses, actual)
            if getattr(self,"pad_floor",None) is not None:
                require_pad_floor(self.hold.joints_now()[11:13],self.pad_floor)
            return
        if self.stationary_trim_pose is not None:
            reads = self.finger_readback()
            if touched_fingers != self.fingers or any(not .35 <= side["force_n"] <= 1.20 for side in reads.values()):
                raise Rejected("stationary trim exceeded the per-substep bilateral force window")
            shift, angle = pose_distance(self.stationary_trim_pose, actual)
            if shift > .0005 or angle > 1.:
                raise Rejected("stationary trim moved the target beyond its bounded contact window")
        if self.phase == "lower":
            if touched_fingers != self.fingers:
                raise Rejected("descent lost bilateral pad contact")
            self.support_ticks = self.support_ticks + 1 if touching_deck else 0
        if self.phase in ("lift", "supported_roll", "lower"):
            if self.phase == "supported_roll" and self.require_bilateral_roll and touched_fingers != self.fingers:
                raise Rejected("contact-witness roll lost one of its observed finger contacts")
            self.deck_clear_substeps = 0 if touching_deck else self.deck_clear_substeps + 1
            relative = np.linalg.solve(matrix(self.palm), actual)
            slide, spin = pose_distance(self.grasp_relative, relative)
            if hasattr(self, "pad_witness"):
                axis, height, rows = self.pad_witness
                center = relative[:3, 3] + height * relative[:3, 2]
                rows.append([self.lift_substep + 1, *self.hold.joints_now()[11:13].tolist(),
                             float(axis @ center), *forces, touched_fingers == self.fingers])
            self.lift_substep += 1
            if self.phase == "lift" and hasattr(self, "lift_contact_audit"):
                inv, com, rows = self.lift_contact_audit
                center = (actual @ com)[:3]
                points = []
                for contact in self.env.scene.get_contacts():
                    names = [getattr(b, "entity", b).name for b in contact.bodies]
                    for i, name in enumerate(names):
                        if name not in self.target_names:
                            continue
                        for pt in contact.points:
                            force = np.asarray(pt.impulse, float) * ((1-2*i)*self.env.sim_freq)
                            if np.linalg.norm(force) < .0001:
                                continue
                            delta = np.asarray(pt.position, float) - center
                            points.append([names[1-i], float(delta @ actual[:3,2]),
                                           (inv @ delta).tolist(), (inv @ force).tolist(),
                                           (inv @ np.cross(delta, force)).tolist()])
                row=dict(tick=self.lift_substep, axis=(inv @ actual[:3,2]).tolist(), points=points)
                if hasattr(self,"audit_axis_height"):
                    row["grip_motion"]=axis_motion(self.grasp_relative,relative,self.audit_axis_height)
                rows.append(row)
            self.lift_measurement = dict(
                substep=self.lift_substep, touching_deck=touching_deck,
                continuous_clear_substeps=self.deck_clear_substeps,
                rise_m=float(self.lift_up @ (actual[:3, 3] - self.lift_start[:3, 3])),
                translation_in_palm_m=(relative[:3, 3] - self.grasp_relative[:3, 3]).tolist(),
                slip_m=slide, tilt_change_deg=spin,
            )
            if not touching_deck and self.first_clear_substep is None:
                self.first_clear_substep = self.lift_substep
            if self.phase == "supported_roll" and self.deck_clear_substeps > 4:
                raise Rejected("supported roll lost continuous deck contact")
            if slide > .003 or spin > 3.:
                raise Rejected("object slipped relative to the gripper during held motion")
            return
        translation = np.linalg.norm(actual[:3, 3] - self.initial_pose[:3, 3])
        rotation = Rotation.from_matrix(actual[:3, :3] @ self.initial_pose[:3, :3].T).magnitude()
        if self.trace_neighbor is not None:
            axis_angle = np.arccos(np.clip(actual[:3, 2] @ self.initial_pose[:3, 2], -1., 1.))
            sample = dict(command=self.guard_commands, substep=self.guard_substeps,
                          translation_m=float(translation), rotation_deg=float(np.rad2deg(rotation)),
                          axis_deg=float(np.rad2deg(axis_angle)),
                          neighbor_peak_ns=max((v for pair, v in contacts.items()
                                                if self.target_names.intersection(pair)
                                                and self.other_stock.intersection(pair)), default=0.))
            if self.target_trace and self.target_trace[-1]["command"] == self.guard_commands:
                sample["neighbor_peak_ns"] = max(sample["neighbor_peak_ns"], self.target_trace.pop()["neighbor_peak_ns"])
            self.target_trace.append(sample)
        if translation > .003 or rotation > np.deg2rad(3.):
            if not hasattr(self, "target_motion_stop"):
                self.target_motion_stop = dict(command=self.guard_commands, phase=self.phase,
                                               translation_m=float(translation), rotation_deg=float(np.rad2deg(rotation)),
                                               translation_exceeded=bool(translation > .003),
                                               rotation_exceeded=bool(rotation > np.deg2rad(3.)))
            raise Rejected("target moved out of the checked approach or closure pose")

    def step(self, arm, grip=None, *, head=None):
        shelf_gate = getattr(self, "shelf_arm_frames", None)
        if shelf_gate is not None:
            before = self.hold.joints_now()[4:11].copy()
            planned = shelf_gate.audit(before, np.asarray(arm)[None, :])
            if planned["status"] != "shelf_arm_frames_passed":
                self.shelf_arm_stop = planned
                raise Rejected("planned arm left the shelf lane during recipe execution")
        self.guard_commands += 1
        if getattr(self, "keep_front_active", False):
            from cola_near_contact_audit96 import rigid_readback
            front = self.audit_bodies[0]
            if rigid_readback(front)["sleeping"]:
                raise Rejected("front bottle slept before continuous dynamics control")
            front.wake_up()
        if head is None:
            self.hold.step(arm, grip=grip)
        else:
            self.hold.step(arm, grip=grip, head=head)
        if hasattr(self, "side_view"):
            self.side_view(self.guard_commands)
        if shelf_gate is not None:
            actual = shelf_gate.audit(before, self.hold.joints_now()[None, 4:11])
            if actual["status"] != "shelf_arm_frames_passed":
                self.shelf_arm_stop = actual
                raise Rejected("measured arm left the shelf lane during recipe execution")
        peak_item, peak = max(((item, float(np.linalg.norm(matrix(item)[:3, 3] - p)))
                               for item, p in self.origins), key=lambda row: row[1])
        if peak > self.peak_neighbor_m:
            self.peak_neighbor_m = peak
            self.peak_neighbor_names = sorted(entity_names(peak_item))
            self.peak_neighbor_contact = [dict(pair=pair, impulse_ns=impulse)
                                          for pair, impulse in scene_contacts(self.env).items()
                                          if set(pair).intersection(self.peak_neighbor_names)]
        if self.peak_neighbor_m > .0015:
            raise Rejected("neighbor displacement above 1.5 mm")

    def held(self, contacts=None):
        # Only the caller inside this same physics substep may reuse its snapshot.
        if contacts is None:
            contacts = scene_contacts(self.env)
        touched = set()
        for pair in contacts:
            if self.target_names.intersection(pair):
                touched.update(self.fingers.intersection(pair))
        return touched == self.fingers and bool(self.env.agent.is_grasping(self.target).item())

    def finger_readback(self):
        readings = {}
        for side, link, sign in (("left", self.env.agent.finger1_link, -1.),
                                 ("right", self.env.agent.finger2_link, 1.)):
            force = as_array(self.env.scene.get_pairwise_contact_forces(link, self.target)).reshape(-1, 3)[0]
            direction = sign * matrix(link)[:3, 1]
            length = float(np.linalg.norm(force))
            dot = float(force @ direction) / length if length > 1e-10 else None
            angle = float(np.rad2deg(np.arccos(np.clip(dot, -1., 1.)))) if dot is not None else None
            readings[side] = dict(force_n=length, opening_axis_angle_deg=angle, force_world_n=force.tolist(),
                                  passes_grasp_check=bool(length >= .5 and angle is not None and angle <= 85.))
        return readings

    def begin_lift(self, shelf_up):
        self.lift_start = matrix(self.target)
        self.lift_up = shelf_up
        self.grasp_relative = np.linalg.solve(matrix(self.palm), self.lift_start)
        self.lift_support = {pair: value for pair, value in scene_contacts(self.env).items()
                             if self.deck.intersection(pair) and self.target_names.intersection(pair)}
        self.deck_clear_substeps = 0
        self.lift_substep = 0
        self.first_clear_substep = None
        self.lift_measurement = None
        self.phase = "lift"


def preload_water(guard, arm, grip, cap, result, *, target_n=None):
    """Ramp the simulated position drive only after the original bilateral latch."""
    if cap not in (5, 10, 15, 20, 50) or not guard.held():
        raise Rejected("water preload needs a checked force tier and bilateral latch")
    if target_n is not None and (cap != 50 or target_n not in (9, 12, 20, 38)):
        raise Rejected("unsupported water preload target")
    guard.water_load_cap = cap
    trace = result["preload_trace"] = []
    target = .76 * cap if target_n is None else target_n
    result.update(status="water_preload_guarded_stop", load_cap_n=cap, preload_target_n=target)
    steady = 0
    for _ in range(300 if cap == 50 else 150):
        forces = [s["force_n"] for s in guard.finger_readback().values()]
        if not all(.35 <= f <= cap for f in forces):
            raise Rejected("water preload lost contact or exceeded force budget")
        if min(forces) < target:
            steady = 0
            grip -= .00015 / .03
        else:
            steady += 1
        if not -1. <= grip <= 1.:
            raise Rejected("water preload outside drive limits")
        guard.step(arm, grip)
        jaws = guard.hold.joints_now()[11:13]
        trace.append(dict(grip=grip, measured_m=jaws.tolist(), **guard.finger_readback()))
        if not guard.held():
            raise Rejected("water preload lost bilateral grasp")
        if not np.all(np.abs(jaws - guard.water_jaw_start) <= .0015):
            result["jaw_delta_m"]=(jaws-guard.water_jaw_start).tolist()
            raise Rejected("water preload displaced measured jaws")
        if steady >= 10:
            return grip
    raise Rejected("water preload failed to stabilize")


def lift_nodes(preview, water=False, *, yogurt_full=False):
    if yogurt_full and (water or preview.get("status") != "dry_transfer_to_hover_verified"
                        or preview.get("completed_prefix", [])[:1] != ["lift"]):
        raise Rejected("expected screened side-bottle lift")
    if water:
        if preview["stages"][0] != "lift" or preview["lift_height_m"] != .009:
            raise Rejected("expected a 9 mm water lift")
        prefix = np.asarray(preview["dry_arm_paths_rad"][0], dtype=float)
    else:
        prefix = np.asarray(preview["prefix_arm_paths_rad"][0], dtype=float)
    if prefix.shape != (3 if water else 6, 7) or not np.isfinite(prefix).all():
        raise Rejected("unexpected waypoints in the archived lift stage")
    return prefix if water or yogurt_full else prefix[:2]


def loaded_joint_trim(goal, measured, gain):
    if np.shape(goal) != (7,) or np.shape(measured) != (7,):
        raise Rejected("loaded joint correction needs seven joint readings")
    residual = np.asarray(goal, dtype=float) - np.asarray(measured, dtype=float)
    if (gain not in (.6, .9) or residual.shape != (7,) or not np.isfinite(residual).all()
            or np.max(abs(residual)) > .005):
        raise Rejected("loaded joint correction outside reviewed bounds")
    return gain * residual


def loaded_withdrawal_preview(preview, last_command, measured, dt):
    """Keep the settled drive offset across the first straight withdrawal segment."""
    if preview["stages"][:2] != ["lift", "withdraw_for_righting"]:
        raise Rejected("unexpected water withdrawal order")
    goal = lift_nodes(preview, water=True)[-1]
    start = np.asarray(measured, dtype=float)
    command = np.asarray(last_command, dtype=float)
    nodes = np.asarray(preview["dry_arm_paths_rad"][1], dtype=float)
    if (nodes.shape != (3, 7) or start.shape != (7,) or command.shape != (7,)
            or not all(np.isfinite(x).all() for x in (nodes, start, command))
            or not 0. < dt <= .1 or np.max(abs(start - goal)) > .005
            or np.max(abs(command - start)) > .005):
        raise Rejected("loaded withdrawal does not match the lift branch")
    return loaded_segment(goal, nodes, start, command, dt)


def loaded_segment(goal, nodes, start, command, dt, *, interpolation=20, loaded_feedback=False):
    if (nodes.ndim != 2 or nodes.shape[1] != 7 or not 1 <= len(nodes) <= 31
            or not 0 < dt <= .1 or not np.isfinite(np.vstack((goal, nodes, start, command))).all()
            or np.max(abs(start - goal)) > .005 or np.max(abs(command - start)) > (.009 if loaded_feedback else .005)):
        raise Rejected("loaded segment outside checked branch")
    if interpolation not in (10,20,40):
        raise Rejected("unreviewed interpolation count")
    relative = slow_interpolation(goal, nodes, interpolation) - goal
    padded = np.vstack((np.zeros(7), relative, relative[-1]))
    if (np.max(abs(np.diff(padded, axis=0))) > .9 * dt
            or np.max(abs(np.diff(padded, n=2, axis=0))) > 2.5 * dt**2):
        raise Rejected("loaded withdrawal exceeds joint rate bounds")
    return command + relative, start + relative


def loaded_turn(goal,nodes,start,command,dt,*,interpolation=20,loaded_feedback=False):
    """Split long aisle turns without dropping knots or resetting the measured bias."""
    if nodes.ndim!=2 or nodes.shape[1]!=7 or not 32<=len(nodes)<=62:
        raise Rejected("invalid split aisle turn")
    parts=[]
    for chunk in np.array_split(nodes,2):
        drive,predicted=loaded_segment(goal,chunk,start,command,dt,
                                      interpolation=interpolation,loaded_feedback=loaded_feedback)
        parts.append((drive,predicted))
        start,command,goal=predicted[-1],drive[-1],chunk[-1]
    result=tuple(np.vstack(pair) for pair in zip(*parts))
    for path in result:
        if (not np.isfinite(path).all() or np.max(abs(np.diff(path,axis=0)))>.9*dt
                or np.max(abs(np.diff(path,n=2,axis=0)))>2.5*dt**2):
            raise Rejected("split turn exceeds joint rate bounds")
    return result


def lateral_first_gap_route(preview):
    """Move across before the diagonal; retain the original fourth endpoint."""
    paths = list(preview["prefix_arm_paths_rad"])
    centers = np.array(preview["retreat_corridor"]["payload_centers_shelf_m"],float)
    if (centers.shape != (7,3) or not np.isfinite(centers).all()
            or not np.allclose(centers[3]-centers[2],[-.0125,0,0],atol=1e-6)
            or np.shape(paths[3]) != (5,7) or np.shape(paths[4]) != (3,7)):
        raise Rejected("unexpected gap corner geometry")
    diagonal, lateral = np.asarray(paths[3]), np.asarray(paths[4])
    shift = lateral[-1]-diagonal[-1]
    paths[3] = np.asarray(paths[2][-1]) + (lateral-diagonal[-1])
    paths[4] = diagonal + shift
    centers[2] = centers[1] + (centers[3]-centers[2])
    return paths, centers


def blend_loaded_residual(commanded, predicted, command, start, reference, dt):
    """Rejoin the screened joint branch without removing loaded drive bias."""
    delta = np.asarray(reference) - start
    if not np.max(abs(delta)) <= .005 or not 0 < dt <= .1:
        raise Rejected("unverified loaded branch residual")
    u = np.arange(1,len(predicted)+1)[:,None]/len(predicted)
    offset = u**3*(10-15*u+6*u*u)*delta
    routes = commanded + offset, predicted + offset
    for first, route in zip((command,start), routes):
        padded = np.vstack((first,first,route,route[-1]))
        if (not np.isfinite(padded).all() or np.max(abs(np.diff(padded,axis=0))) > .9*dt
                or np.max(abs(np.diff(padded,n=2,axis=0))) > 2.5*dt**2):
            raise Rejected("loaded correction exceeds joint rate bounds")
    return routes


def outward_clearance_trim(tip, measured, drive, reference):
    """Move both predicted and drive endpoints toward the aisle, within the checked branch."""
    from scipy.optimize import least_squares
    poses=[tip(q).copy() for q in (measured,drive)]
    lo=np.maximum(-.005,reference-measured-.0049)
    hi=np.minimum(.005,reference-measured+.0049)
    if np.any(lo>=hi) or np.max(abs(drive-measured))>.005:
        raise Rejected("no loaded clearance adjustment interval")
    def objective(delta):
        rows=[]
        for q,origin in zip((measured,drive),poses):
            pose=tip(q+delta)
            angle=Rotation.from_matrix(pose[:3,:3]@origin[:3,:3].T).as_rotvec()
            rows.extend([pose[:3,3]-origin[:3,3]+[0,.0018,0],.10*angle])
        return np.concatenate([*rows,.02*delta])
    def jac(delta):
        return np.column_stack([(objective(delta+d)-objective(delta-d))/.0004
                                for d in np.eye(7)*.0002])
    fit=least_squares(objective,np.clip(np.zeros(7),lo,hi),bounds=(lo,hi),
                      jac=jac,max_nfev=40,gtol=1e-11)
    if not fit.success or not all(np.linalg.norm(row[:3])<.00055 and np.linalg.norm(row[3:])<.0005
                                  for row in fit.fun[:12].reshape(2,6)):
        raise Rejected("insufficient outward clearance or excessive wrist rotation")
    return fit.x


def shift_return_tail(route, cut, tip, distance=.008):
    """Blend a shelf-frame clearance offset into the reentry, preserving tip orientation."""
    from scipy.optimize import least_squares
    shifted = np.asarray(route, dtype=float).copy()
    if not 1 <= cut < len(route) or distance != .008:
        raise Rejected("unreviewed return offset")
    correction = np.zeros(7)
    for i in range(cut, len(route)):
        reference = np.asarray(route[i])
        desired = tip(reference).copy()
        u = min(1., (i-cut+1) / min(16, len(route)-cut))
        desired[1,3] -= distance * (3*u*u - 2*u*u*u)
        def residual(delta):
            actual = tip(reference + delta)
            angle = Rotation.from_matrix(actual[:3,:3] @ desired[:3,:3].T).as_rotvec()
            return np.r_[actual[:3,3]-desired[:3,3], .15*angle, .001*delta]
        def jacobian(delta):
            # Some simulator FK builds return float32; use a resolvable central difference.
            return np.column_stack([(residual(delta+d)-residual(delta-d))/.0004
                                    for d in np.eye(7)*.0002])
        result = least_squares(residual, correction, bounds=(-.12, .12), max_nfev=60,
                               jac=jacobian, gtol=1e-10)
        correction = result.x
        if not result.success or not np.linalg.norm(result.fun[:6]) < .00005:
            raise Rejected("offset return local IK mismatch")
        shifted[i] = reference + correction
    return shifted


def finger_support_points(checker):
    """Express each FCL part in its own FK link frame, independent of robot pose."""
    from wine_release_bias29 import part_vertices
    robot = checker.pp.robot
    robot.set_qpos(checker.start, True)
    names = ("l_gripper_finger_link", "r_gripper_finger_link")
    parts = {}
    for item in robot.get_fcl_model().get_collision_objects():
        if item.name not in names:
            continue
        frame = item.pose.to_transformation_matrix()
        vertices = np.vstack([points for points, _ in part_vertices(item)])
        parts[item.name] = (vertices-frame[:3,3]) @ frame[:3,:3]
    if set(parts) != set(names) or not all(len(v) and np.isfinite(v).all() for v in parts.values()):
        raise Rejected("incomplete collision geometry for return fingers")
    return [parts[name] for name in names]


def upright_bridge(start, bridge, payload, limits, height, radius, audit, *, finger_centers=None, coffee=False,
                   gap_center=False, gap_yogurt=False):
    """Optimize intermediate arm poses while keeping both checked ends fixed."""
    from scipy.optimize import least_squares
    from scipy.interpolate import CubicSpline
    from full_shelf_supported_transfer import front_clearance
    length = len(bridge)
    sizes = ((83,) if gap_center else (189,)) if coffee else (140,194)
    if gap_yogurt and not coffee:
        sizes = (148,)
    if length not in sizes or np.shape(bridge) != (length,7) or not np.isfinite(bridge).all():
        raise Rejected("unexpected aisle bridge length")
    x = np.rint(np.linspace(0, length, 1 + int(np.ceil(length/7)))).astype(int)
    seed = np.vstack((start, bridge))[x]
    front = -.25117233395576477
    safe_height = min(payload(start)[2,3], payload(bridge[-1])[2,3]) - .010
    def feature(q, fraction):
        m = payload(q)
        center = m[:3,3] + .5*height*m[:3,2]
        clearance = front_clearance(m, front, height, radius)
        # Keep both finger frames outboard while yaw changes. Ease back to the fixed entry.
        spare = .018 * min(1., fraction/.15, (1.-fraction)/.15)
        pads = (np.maximum(0., finger_centers(q) - front + .004 + spare)
                if finger_centers is not None else np.zeros(2))
        # The shelf lip projects farther out than the flat support surface.
        low = np.clip((safe_height-m[2,3])/.016, 0., 1.)
        return np.r_[m[:3,2]-[0.,0.,1.], min(0., clearance-.004-.025*low)*30., pads*12., center*.15]
    def features(nodes):
        return np.array([feature(q, i/(len(nodes)-1)) for i,q in enumerate(nodes[1:-1],1)])
    baseline = features(seed)
    baseline[:,:6] = 0
    def unpack(v):
        return np.vstack((seed[0], v.reshape(-1,7), seed[-1]))
    def residual(v):
        nodes = unpack(v)
        error = features(nodes)-baseline
        return np.r_[error.ravel(), .24*np.diff(nodes, n=2, axis=0).ravel(), .004*(nodes-seed)[1:-1].ravel()]
    from scipy.sparse import eye, kron, vstack
    n = len(seed)-2
    pattern = vstack([kron(eye(n), np.ones((9,7))), kron(np.abs(np.diff(np.eye(n+2), n=2, axis=0)[:,1:-1]), eye(7)),
                      eye(n*7)]).tocsr()
    # Reserve spline and drive-bias headroom at the interior knots, never clip the executed path.
    bounds = np.array(limits, dtype=float, copy=True)
    if length in (148,194):
        bounds[:,0] += .012
        bounds[:,1] -= .012
    initial = np.clip(seed[1:-1], bounds[:,0], bounds[:,1])
    result = least_squares(residual, initial.ravel(), jac_sparsity=pattern,
                           bounds=tuple(np.tile(col,n) for col in bounds.T), max_nfev=80,
                           diff_step=.0002, ftol=1e-6)
    path = CubicSpline(x, unpack(result.x))(np.arange(1,length+1))
    path[-1] = bridge[-1]
    probes = np.stack(((np.vstack((start,path[:-1]))+path)/2, path), axis=1).reshape(-1,7)
    poses = np.array([payload(q) for q in probes])
    if finger_centers is not None:
        audit["finger_mesh_max_y_m"] = [finger_centers(q).tolist() for q in probes]
    audit.update(evaluations=result.nfev, peak_deg=float(np.degrees(np.arccos(np.clip(poses[:,2,2].min(),-1,1)))),
                 minimum_clearance_m=min(front_clearance(m,front,height,radius) for m in poses),
                 arm_rad=path.tolist())
    if not (audit["peak_deg"] <= 8 and audit["minimum_clearance_m"] >= .001):
        raise Rejected("aisle tilt or clearance outside envelope")
    return path


def compensate_attachment(route, cut, fk, nominal, observed, audit):
    """Blend the inverse of the wrist-observed grasp error into the aisle path."""
    from scipy.optimize import least_squares
    correction = nominal @ np.linalg.inv(observed)
    rot = Rotation.from_matrix(correction[:3,:3]).as_rotvec()
    offset = nominal[:3,3]-observed[:3,3]
    if not (0 < cut <= len(route) and np.linalg.norm(offset) <= .003
            and np.linalg.norm(rot) <= np.deg2rad(3.)):
        raise Rejected("attachment correction outside wrist budget")
    result = np.array(route,dtype=float,copy=True)
    delta = np.zeros(7)
    audit.update(offset_m=offset.tolist(),rotation_rad=rot.tolist())
    for i,q in enumerate(route):
        u = np.clip(((i+1)/cut-.62)/.35,0.,1.)
        if u == 0:
            continue
        alpha = u**3*(10-15*u+6*u*u)
        local = observed.copy()
        local[:3,:3] = Rotation.from_rotvec(rot*alpha).as_matrix() @ observed[:3,:3]
        local[:3,3] += alpha*offset
        goal = fk(q) @ local
        def residual(d):
            m = fk(q+d) @ observed
            angle = Rotation.from_matrix(m[:3,:3] @ goal[:3,:3].T).as_rotvec()
            return np.r_[m[:3,3]-goal[:3,3],.15*angle,.001*d]
        def jac(d):
            return np.column_stack([(residual(d+e)-residual(d-e))/.0004 for e in np.eye(7)*.0002])
        fit = least_squares(residual,delta,jac=jac,bounds=(-.12,.12),gtol=1e-10,max_nfev=60)
        if not fit.success or not np.linalg.norm(fit.fun[:6]) <= .00005:
            audit["ik_stop"] = dict(index=i, solver_status=int(fit.status),
                                    joint_delta_rad=fit.x.tolist(),error=fit.fun[:6].tolist())
            raise Rejected(f"attachment correction IK failed at {i}")
        delta = fit.x
        result[i] += delta
    return result


def reserve_vertical_step(xyz, hover, cut):
    """Leave the last vertical increment for visually guided seating."""
    xyz=np.asarray(xyz,float)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not 0<cut<len(xyz)-1
            or not np.isfinite(xyz).all()):
        raise Rejected("missing loaded descent")
    delta=xyz[-2]-xyz[-1]
    if not (.002<=delta[2]<=.004 and np.linalg.norm(delta[:2])<=.0001
            and np.linalg.norm(xyz[-2]-hover)<=.005 and xyz[-2,2]>hover[2]):
        raise Rejected("no vertical clearance reserve within hover tolerance")
    return len(xyz)-1


def hover_prefix_length(xyz, hover, cut):
    """Only truncate the last vertical descent, never a lateral or bridge step."""
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or hover.shape!=(3,) or not 0<cut<len(xyz)
            or not np.isfinite(xyz).all() or not np.isfinite(hover).all()):
        raise Rejected("invalid hover projection")
    n=len(xyz)
    while n>cut+1 and xyz[n-1,2]<hover[2]:
        delta=xyz[n-2]-xyz[n-1]
        if not (0<delta[2]<=.0041 and np.linalg.norm(delta[:2])<=.0002):
            break
        if abs(xyz[n-2,2]-hover[2])>=abs(xyz[n-1,2]-hover[2]):
            break
        n-=1
    if abs(xyz[n-1,2]-hover[2])>.002:
        raise Rejected("no suitable vertical hover endpoint")
    return n


def bridge_relief(route,cut,goal,measured,last,limits):
    """Smooth a small forearm limit conflict at the bridge, preserving both endpoints."""
    route=np.array(route,dtype=float,copy=True)
    if cut<13 or len(route)-cut<12 or not np.isfinite(route).all():
        raise Rejected("invalid shape return bridge")
    lo,hi=limits[4]
    bias=np.stack([measured,last])-goal
    peak=route[cut-1,4]+bias[:,4]
    delta=max(0.,lo+.002-peak.min())-max(0.,peak.max()+.002-hi)
    if not abs(delta)<=.005:
        raise Rejected("different forearm branch required")
    route[cut-13:cut+12,4]+=delta*np.hanning(25)
    nodes=route[None,:,:]+bias[:,None,:]
    if (not np.isfinite(nodes).all() or np.any(nodes<limits[:,0]) or np.any(nodes>limits[:,1])
            or np.max(abs(np.diff(np.vstack([goal,route]),axis=0)))>.0150001):
        raise Rejected("invalid adjusted return")
    return route,float(delta)


def aisle_sight_loop(anchor, fk, limits):
    """Fixed-tool elbow excursion; caller must recheck both loaded paths."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    anchor = np.asarray(anchor, float)
    reference = fk(anchor).copy()
    if (anchor.shape != (7,) or not np.isfinite(reference).all()
            or not np.all((anchor >= limits[:,0]) & (anchor <= limits[:,1]))):
        raise Rejected("invalid aisle sight anchor")

    def residual(q, offset):
        mat = fk(q)
        return np.r_[mat[:3,3]-reference[:3,3],
                     Rotation.from_matrix(reference[:3,:3].T @ mat[:3,:3]).as_rotvec(),
                     q[2]-anchor[2]-offset]

    path = [anchor]
    for u in np.arange(1, 37)/36:
        offset = .24*u**3*(10.-15.*u+6.*u*u)
        fit = least_squares(residual, path[-1], args=(offset,), bounds=limits.T, gtol=1e-11)
        if (not fit.success or not np.max(abs(fit.fun)) < 1e-6
                or not np.max(abs(fit.x-path[-1])) <= .015):
            raise Rejected("aisle sight loop discontinuity")
        for a in np.arange(1, 12)/12:
            delta = residual(path[-1]+a*(fit.x-path[-1]), offset)
            if not (np.linalg.norm(delta[:3]) <= .0001 and np.linalg.norm(delta[3:6]) <= .0002):
                raise Rejected("interpolated aisle sight pose drift")
        path.append(fit.x)
    return np.asarray(path[1:] + path[-2::-1])


def aisle_sight_entry(anchor, raised, route, fk, limits):
    """Retain the aisle elbow offset while following the original tool path."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def error(q, nominal):
        reference = fk(nominal).copy()
        mat = fk(q)
        return np.r_[mat[:3,3]-reference[:3,3],
                     Rotation.from_matrix(reference[:3,:3].T @ mat[:3,:3]).as_rotvec(),
                     q[2]-nominal[2]-.24]

    if not len(route) or not np.max(abs(error(raised, anchor))) < 1e-6:
        raise Rejected("unconfirmed raised elbow")
    path = [raised]
    for nominal in route:
        guess = path[-1]+(nominal-anchor)
        fit = least_squares(error, np.clip(guess,*limits.T), args=(nominal,),
                            bounds=limits.T, gtol=1e-11)
        if (not fit.success or not np.max(abs(fit.fun)) < 1e-6
                or not np.max(abs(fit.x-path[-1])) <= .015):
            raise Rejected("raised elbow entry discontinuity")
        for a in np.arange(1,12)/12:
            drift = error(path[-1]+a*(fit.x-path[-1]), anchor+a*(nominal-anchor))
            if not (np.linalg.norm(drift[:3]) <= .0001 and np.linalg.norm(drift[3:6]) <= .0002):
                raise Rejected("interpolated raised elbow entry drift")
        path.append(fit.x)
        anchor = nominal
    return np.asarray(path[1:])


def return_preview(checker, guard, pose, last, measured, preview, audit, *, nominal_only=False,
                    diagnostic_bias=None, sight_loop=False, sight_entry=False):
    """Screen the archived return from the visually confirmed held pose; no control steps."""
    audit["status"] = "blocked"
    goal = np.asarray(preview["prefix_arm_paths_rad"][-1][-1])
    route = np.asarray(preview["arm_path_rad"], dtype=float)
    # fixed_center_return omits each segment's initial point, unlike the joined IK path.
    fixed=preview.get("stage")=="fixed_center"
    if (route.shape != (preview["bridge_samples"] + preview["reverse_samples"] - int(not fixed), 7)
            or len(route) < 2 or not np.isfinite(route).all()
            or (fixed and (not 0<preview["bridge_samples"]<len(route)
                           or np.max(abs(np.diff(np.vstack((goal,route)),axis=0)))>.0150001))
            or np.max(abs(measured-goal)) > .005 or not loaded_tracking_ok(last-measured,diagnostic_bias)):
        raise Rejected("return branch discontinuity")
    robot = checker.pp
    q = checker.start.copy()
    slot = np.linalg.inv(checker.scene.plan_from_slot)

    def tip(arm):
        q[checker.indices] = arm
        robot.pinocchio_model.compute_forward_kinematics(q)
        return slot @ robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()

    attachment = np.linalg.solve(tip(measured), pose)
    if sight_entry and not sight_loop:
        raise Rejected("entry requires the verified aisle excursion")
    if sight_loop:
        cut = preview["bridge_samples"]
        delta = measured-goal
        loop = aisle_sight_loop(route[cut-1]+delta, tip, np.asarray(robot.joint_limits)[checker.indices])
        if sight_entry:
            outward = loop[:len(loop)//2]
            entry = aisle_sight_entry(route[cut-1]+delta, outward[-1], route[cut:]+delta,
                                      tip, np.asarray(robot.joint_limits)[checker.indices])
            route = np.vstack((route[:cut], outward-delta, entry-delta))
            audit["sight_entry"] = dict(nodes=len(entry), roll_delta_rad=.24)
        else:
            route = np.vstack((route[:cut], loop-delta, route[cut:]))
            preview["reverse_samples"] += len(loop)//2
        preview["bridge_samples"] += len(loop)//2
        audit["sight_loop"] = dict(original_cut=cut, extra_nodes=len(loop)//2 if sight_entry else len(loop), roll_delta_rad=.24)
        audit["shifted_route_rad"] = route.tolist()
    if "upright_dimensions" in preview:
        route = route.copy()
        cut = preview["bridge_samples"]
        bias = measured-goal
        audit["bridge"] = {}
        fk = robot.pinocchio_model
        fingers = [fk.get_link_names().index(f"{side}_gripper_finger_link") for side in ("l","r")]
        vertices = finger_support_points(checker)
        def finger_centers(arm):
            tip(arm+bias)
            frames = [slot @ fk.get_link_pose(i).to_transformation_matrix() for i in fingers]
            return np.array([np.max(points @ mat[1,:3])+mat[1,3] for points,mat in zip(vertices,frames)])
        route[:cut] = upright_bridge(goal, route[:cut], lambda q: tip(q+bias) @ attachment,
                                    np.asarray(robot.joint_limits)[checker.indices], *preview["upright_dimensions"],
                                    audit["bridge"], finger_centers=finger_centers, coffee=preview.get("coffee",False),
                                    gap_center=preview.get("gap_center",False),
                                    gap_yogurt=preview.get("gap_yogurt",False))
        if preview.get("coffee"):
            # Blend measured and commanded forearm headroom across the aisle/entry seam.
            upper = robot.joint_limits[checker.indices[4]][1]
            offset = max(measured[4], last[4]) - goal[4]
            relief = max(0., route[cut-1,4] + offset + .002 - upper)
            if not 0 <= relief <= .005 or cut < 13 or len(route)-cut < 12:
                raise Rejected("coffee forearm needs a different entry branch")
            route[cut-13:cut+12,4] -= relief * np.hanning(25)
            audit["forearm_relief_rad"] = float(relief)
            audit["shifted_route_rad"] = route.tolist()
    if preview.get("front_offset_m"):
        route = shift_return_tail(route, preview["bridge_samples"], tip, preview["front_offset_m"])
        if preview.get("early_hover"):
            change = (tip(route[-2]) @ attachment - tip(route[-1]) @ attachment)[:3,3]
            if not .003 <= change[2] <= .0041 or np.linalg.norm(change[:2]) > .0002:
                raise Rejected("final return waypoint is not a short vertical descent")
            audit["early_hover_delta_m"] = change.tolist()
            route = route[:-1]
        audit["shifted_route_rad"] = route.tolist()
    if preview.get("gap_yogurt") and "wrist_refit" in audit:
        fit = audit["wrist_refit"]
        if fit["status"] != "held_profile_consistent":
            raise Rejected("unresolved turn wrist pose")
        pose = np.asarray(fit["pose"])
        observed = np.linalg.solve(tip(measured),pose)
        route = compensate_attachment(route,cut,lambda q: tip(q+bias),attachment,observed,
                                      audit.setdefault("compensation",{}))
        attachment = observed
        audit["shifted_route_rad"] = route.tolist()
    if preview.get("shape_bridge_review") in SHAPE_LEGS:
        route,audit["forearm_relief_rad"]=bridge_relief(
            route,preview["bridge_samples"],goal,measured,last,np.asarray(robot.joint_limits)[checker.indices])
        audit["shifted_route_rad"]=route.tolist()
    path = route + (measured - goal)
    samples = np.array([tip(arm) @ attachment for arm in path])
    if preview.get("visual_hover"):
        xyz=samples[:,:3,3]
        n=hover_prefix_length(xyz,np.asarray(preview["hover_pose_shelf"])[:3,3],preview["bridge_samples"])
        audit["omitted_vertical_tail_m"]=xyz[n:].tolist()
        route,samples=route[:n],samples[:n]
        audit["shifted_route_rad"]=route.tolist()
    if diagnostic_bias is not None and os.environ.get("SIM_VERTICAL_RESERVE")=="1":
        target_xyz=np.array(preview["hover_pose_shelf"],float)[:3,3]
        target_xyz[1]-=preview.get("front_offset_m",0.)
        n=reserve_vertical_step(samples[:,:3,3],target_xyz,preview["bridge_samples"])
        audit["reserved_descent_m"]=float(samples[-2,2,3]-samples[-1,2,3])
        route,samples=route[:n],samples[:n]
        audit["shifted_route_rad"]=route.tolist()
    audit["projected_bases_m"] = samples[:,:3,3].tolist()
    tilts = np.degrees(np.arccos(np.clip(samples[:, 2, 2], -1., 1.)))
    hover = np.asarray(preview["hover_pose_shelf"]).copy()
    hover[1,3] -= preview.get("front_offset_m", 0.)
    if preview.get("early_hover"):
        hover[:3,3] += audit["early_hover_delta_m"]
    audit.update(tilts_deg=tilts.tolist(), peak_deg=float(tilts.max()), end_deg=float(tilts[-1]),
                 hover_error_m=(samples[-1,:3,3] - hover[:3,3]).tolist())
    limits = np.asarray(robot.joint_limits)[checker.indices]
    for key, initial in (("measured", measured), ("drive", last)):
        # Only the offline FK sweep passes one identical nominal origin for both paths.
        if key=="drive" and nominal_only and guard is checker and np.array_equal(measured,last):
            from copy import deepcopy
            for suffix in ("","_lane","_joint_margin_rad"):
                audit["drive"+suffix]=deepcopy(audit["measured"+suffix])
            audit["drive_reused_identical_nominal_path"]=True
            continue
        nodes = route + (initial-goal)
        lane = audit[key + "_lane"] = guard.shelf_arm_frames.audit(initial, nodes)
        audit[key + "_joint_margin_rad"] = float(np.minimum(nodes-limits[:,0],limits[:,1]-nodes).min())
        if (lane["status"] != "shelf_arm_frames_passed" or np.any(nodes < limits[:,0])
                or np.any(nodes > limits[:,1])):
            raise Rejected("return arm envelope rejected")
        try:
            audit[key] = check_lift_prefix(checker, pose, nodes, arm_reference=initial)
        except Rejected:
            from mplib.collision_detection.fcl import CollisionRequest
            audit["blocked_points"] = [
                dict(links=[pair.link_name1, pair.link_name2],
                     shelf_m=(slot[:3,:3] @ np.asarray(hit.pos) + slot[:3,3]).tolist(),
                     normal=(slot[:3,:3] @ np.asarray(hit.normal)).tolist())
                for pair in checker.world.check_collision(CollisionRequest(num_max_contacts=8, enable_contact=True))
                for hit in pair.res.get_contacts()]
            raise
        if any(item["support_contacts"] for item in audit[key]):
            raise Rejected("return needs airborne start")
    audit["status"] = "dry_sweep_checked"
    return samples


def release_envelope(grip, measured, archived, dt, *, slow_unload=False, delayed=False):
    """Separate coupled drive unloading from geometric finger clearance samples."""
    jaws = np.asarray(measured, dtype=float)
    reference = np.asarray(archived, dtype=float)
    if (jaws.shape != (2,) or reference.ndim != 2 or reference.shape[1] != 2 or len(reference) < 2
            or not np.isfinite(np.vstack((jaws, reference))).all() or not -1 <= grip <= 1
            or not .001 <= dt <= .1 or np.any(np.diff(reference, axis=0) < 0)
            or np.max(abs(reference[:,0]-reference[:,1])) > .000015
            or np.max(abs(jaws-reference[0])) > .0015):
        raise Rejected("unsupported release geometry")
    drive = .02 + .03 * grip
    stop = float(reference[-1].mean())
    if not 0 <= drive <= jaws.min() <= jaws.max() < stop <= .05:
        raise Rejected("opening would reverse a finger or exceed travel")
    step = min(.00015, .0016 * dt)
    ticks = int(np.ceil((stop-drive) / step))
    targets = np.linspace(drive, stop, ticks+1)
    if delayed:
        if slow_unload:
            raise Rejected("incompatible opening schedules")
        # Retain all drive points. Cross the first loss of preload in one longer
        # subinterval instead of dwelling near intermittent finger contact.
        begin = jaws.mean()
        midpoints = (targets[:-1]+targets[1:])/2
        crossing = (targets[:-1]<begin+.00009)&(targets[1:]>=begin+.00009)
        midpoints[crossing] = targets[:-1][crossing]+.16*np.diff(targets)[crossing]
        # Keep half steps after separation: encoder lag can overshoot a full
        # 80 um command even when both pads are unloaded.
        targets = np.sort(np.r_[targets,midpoints[targets[1:]>=begin]])
    if slow_unload:
        # Keep every original waypoint. Subdivide from 40% preload travel through pad clearance.
        begin = drive+.4*(jaws.mean()-drive)
        end = jaws.max()+.001
        segments = [np.linspace(a,b,5)[1:] if b>=begin and a<=end else [b]
                    for a,b in zip(targets[:-1],targets[1:])]
        targets = np.concatenate(([drive],*segments))
    # For geometry only: sample both a rigidly coupled opening and retained jaw asymmetry.
    symmetric = np.maximum(jaws, targets[:,None])
    offset = np.minimum(stop, jaws + np.maximum(0., targets[:,None] - jaws.min()))
    return (targets-.02)/.03, symmetric, offset


PAYLOAD_RETURN_STEPS = 48  # 2.4 s at 20 Hz, after bilateral clearance


def unload_center_profile(drives, jaws, dt, *, delayed=False):
    """Predict pad midpoint relaxation as the common spring preload approaches zero."""
    targets = .02 + .03*np.asarray(drives)
    jaws = np.asarray(jaws)
    if (jaws.shape != (2,) or targets.ndim != 1 or len(targets)<2
            or not np.isfinite(targets).all() or not np.isfinite(jaws).all()
            or not .001<=dt<=.1 or not np.all(np.diff(targets)>0)
            or not 0<=targets[0]<jaws.min()<=jaws.max()<targets[-1]<=.05
            or np.ptp(jaws)>.0012):
        raise Rejected("unsupported midpoint compensation")
    center = .5*(jaws[0]-jaws[1])
    ratio = np.clip((targets-targets[0])/(jaws.mean()-targets[0]),0.,1.)
    predicted = np.maximum(targets,jaws.mean())[:,None] + (1-ratio[:,None])*center*np.array([1.,-1.])
    # Only unwind the correction at full clearance.
    count = PAYLOAD_RETURN_STEPS if delayed else 12
    t = np.linspace(0.,1.,count+1)[1:]
    offsets = center*np.r_[ratio,1-t**3*(10-15*t+6*t*t)]
    if np.max(abs(np.diff(offsets)))/dt>.002:
        raise Rejected("midpoint compensation speed")
    return offsets, np.vstack((predicted,np.repeat(predicted[-1:],count,axis=0)))


def airborne_prefix(drives, jaws):
    targets = .02+.03*np.asarray(drives)
    jaws = np.asarray(jaws)
    if (jaws.shape!=(2,) or not np.all(np.isfinite(jaws)) or not .026<=jaws.mean()<=.028
            or not np.all(np.diff(targets)>0) or not 0<=targets[0]<=jaws.min()-.010):
        raise Rejected("unsupported airborne preload")
    count = int(np.searchsorted(targets,jaws.mean()-.0045,side="right"))
    if count<2 or count>=len(targets) or targets[count-1]>jaws.min()-.0038:
        raise Rejected("insufficient airborne retention margin")
    return count


def opening_origin_hits(hits, label, measured=None):
    from wine_landing29 import separating_pad_load
    if measured is None:
        return separating_pad_load(None, hits, label)
    # Drive setpoints bound the sweep; only the encoder pose proves the grasp.
    actual = separating_pad_load(None, measured, label)
    if not hits:
        raise Rejected("no pad in drive envelope at release start")
    return separating_pad_load({pair: .003 for pair in actual}, hits, label)


def unload_vertical_profile(drives, jaws):
    targets = .02 + .03*np.asarray(drives)
    preload = np.mean(jaws)-targets[0]
    if not (.003 < preload < .006 and np.all(np.diff(targets)>0)
            and targets[-1] > max(jaws)+.001):
        raise Rejected("unsupported grounded preload")
    def smooth(t):
        return t**3*(10-15*t+6*t*t)
    ramp = np.clip(((targets-targets[0])/preload-.58)/.20,0.,1.)
    return -.00009*np.r_[smooth(ramp),1-smooth(np.linspace(0.,1.,13)[1:])]


def yogurt_trim_profile(trace, grip, jaws, dt):
    """Reverse the measured loading branch, anchoring both pads at current encoders."""
    measured = np.asarray(jaws,dtype=float)
    branch = np.array([[s["grip"],*s["measured_m"],s["left"]["force_n"],s["right"]["force_n"]]
                       for s in reversed(trace)],dtype=float)
    if (measured.shape!=(2,) or len(branch)<10 or branch.shape[1]!=5 or not .001<=dt<=.1
            or not np.isfinite(branch).all() or not np.all((measured>.025)&(measured<.030))
            or not abs(branch[0,0]-grip)<1e-7 or not -1<=grip<0 or np.any(np.diff(branch[:,0])<0)
            or not np.max(abs(measured-branch[0,1:3]))<=.00025):
        raise Rejected("invalid yogurt trim calibration")
    # Stop before the low-force part of the closure; never extrapolate past a lost contact.
    count = 0
    for s, row in zip(reversed(trace),branch):
        if not all(s[k]["passes_grasp_check"] for k in ("left","right")) or not np.all((row[3:]>=12)&(row[3:]<=50)):
            break
        count += 1
    values, indices = np.unique(branch[:count,0],return_index=True)
    if len(values)<10 or np.max(np.diff(values))>.0051 or not .20<=values[-1]-grip<=.32:
        raise Rejected("insufficient continuous yogurt preload")
    samples = int(np.ceil(.03*(values[-1]-grip)/(.0016*dt)))
    drives = np.linspace(grip,values[-1],samples+1)
    predicted = measured+np.column_stack([np.interp(drives,values,branch[indices,i])-branch[0,i] for i in (1,2)])
    offsets = (predicted-measured)@np.array([-.5,.5])
    if (np.max(abs(offsets))>.0004 or np.max(abs(np.diff(offsets)))>.002*dt
            or np.max(abs(predicted.sum(axis=1)-measured.sum()))>.0005
            or np.min(predicted-(.02+.03*drives[:,None]))<.010):
        raise Rejected("yogurt trim outside loaded envelope")
    return drives,offsets,predicted


def next_release_index(previous, proposed, tracking_error):
    """Subdivide only along the screened path when encoder lag consumes headroom."""
    if not 0 <= tracking_error <= .0002 or not 0 <= previous < proposed:
        raise Rejected("invalid opening feedback")
    limit = 1 if tracking_error >= .00018 else 4 if tracking_error >= .00015 else 12
    return min(previous+limit, proposed)


def spring_release_indices(drives, jaws, arm_path, dt, *, payload_offsets=None, loaded_start=None, delayed=False):
    """Retain dense geometric screening. Only shorten the compressed spring interval."""
    targets = .02+.03*np.asarray(drives)
    pads = np.asarray(jaws)
    arm = np.asarray(arm_path)
    count = PAYLOAD_RETURN_STEPS if delayed else 12
    if (targets.ndim!=1 or len(targets)<3 or pads.shape!=(2,) or arm.shape!=(len(targets)-1+count,7)
            or not np.isfinite(arm).all() or not np.isfinite(pads).all()
            or not .001<=dt<=.1 or not np.all(np.diff(targets)>0)
            or not .010<=pads.min()-targets[0]<=.014 or not targets[-1]>pads.max()+.001
            or not np.max(np.diff(targets))<=.0016*dt+1e-10):
        raise Rejected("invalid compressed release")
    # Keep the original rate at and beyond the first possible finger separation.
    stop = int(np.searchsorted(targets,pads.min()-.0008,side="right")-1)
    fast = int(np.searchsorted(targets,pads.min()-.003,side="right")-1)
    idx = np.unique(np.r_[0,3,np.arange(6,fast,12),np.arange(fast,stop,4),np.arange(stop,len(targets))])
    if payload_offsets is not None:
        if payload_offsets.shape!=arm.shape or not np.isfinite(payload_offsets).all():
            raise Rejected("missing payload bias route")
        # Preserve the first two compressed steps, but limit changes in spring bias thereafter.
        idx = np.unique(np.r_[idx,np.arange(6,fast,4)])
        if np.max(abs(np.diff(payload_offsets[idx[1:]-1],axis=0))) > .002*dt:
            raise Rejected("payload bias slew exceeded")
    _,predicted = unload_center_profile(drives,pads,dt,delayed=delayed)
    path = np.r_[idx[1:]-1,np.arange(len(targets)-1,len(arm))]
    if payload_offsets is not None:
        _,reserved,forecast = compliant_pad_profile(drives,pads,dt,delayed=delayed)
        for curve in (reserved,forecast):
            if np.max(abs(np.diff(curve[np.r_[0,path+1]],axis=0)))>.0016*dt+1e-10:
                raise Rejected("compressed compliant pad rate exceeded")
    origin = arm[-1] if payload_offsets is None else np.asarray(loaded_start,dtype=float)
    if origin.shape!=(7,) or not np.isfinite(origin).all():
        raise Rejected("missing loaded release start")
    motion = np.vstack((origin,origin,arm[path],arm[-1]))
    vertical = grounded_transfer_profile(drives,pads,dt)
    if (np.max(abs(np.diff(vertical[idx])))>.001*dt
            or np.max(abs(np.diff(predicted[idx],axis=0)))>.0016*dt+1e-10
            or np.max(abs(np.diff(motion,axis=0)))>.09*dt
            or np.max(abs(np.diff(motion,n=2,axis=0)))>.25*dt**2):
        raise Rejected("compressed path exceeds measured motion budget")
    return path


def grounded_transfer_profile(drives, jaws, dt, *, limit_deflection=False):
    targets = .02 + .03*np.asarray(drives)
    pads = np.asarray(jaws)
    if (targets.ndim!=1 or len(targets)<3 or pads.shape!=(2,) or not np.isfinite(targets).all()
            or not np.isfinite(pads).all() or not np.all(np.diff(targets)>0)
            or not .010 <= pads.mean()-targets[0] <= .014 or not targets[-1]>pads.max()+.001
            or not .001<=dt<=.1 or not 0<=targets[0]<pads.min()):
        raise Rejected("unverified seated preload")
    travel = targets-targets[0]
    ratio = np.minimum(1.,travel/(pads.mean()-targets[0]))
    # A short initial seat followed by slow downward travel while spring load decays.
    down = .00005*np.minimum(1.,travel/.00032) + .0002*ratio
    if limit_deflection:
        # Contact constrains the palm; taper the added preload instead of accumulating joint error.
        u = np.clip((down-.000135)/.00005,0.,1.)
        down = np.minimum(down,.000135) + .00005*(u-.5*u*u)
    t = np.linspace(0.,1.,13)[1:]
    path = -np.r_[down,down[-1]*(1-t**3*(10-15*t+6*t*t))]
    if np.max(abs(np.diff(path))) > .001*dt:
        raise Rejected("seated transfer rate exceeded")
    return path


LOAD_RAMP_SOURCE = "bcf647e864dc562f2ffc17fbe5c344d53fc1f134b8e22fdc4f37b7c3c1a3ac14"
LOAD_RAMP_SHA = "a8a68db3aa7de8d20670fa8652ecd04730dd8a349c255f3d666150607f9b8299"


def payload_fraction(drives, jaws, bias, dt, *, delayed=False, reduced_state=None):
    """Projected spring preload; no shelf contact force or simulator pose feedback."""
    targets = .02+.03*np.asarray(drives)
    jaws = np.asarray(jaws)
    bias = np.asarray(bias)
    if (bias.shape!=(7,) or not np.isfinite(bias).all() or not .001<=dt<=.1
            or not .001<=np.max(abs(bias))<=.005 or jaws.shape!=(2,) or not np.isfinite(jaws).all()
            or targets.ndim!=1 or len(targets)<3 or not np.isfinite(targets).all()
            or not np.all(np.diff(targets)>0) or not targets[-1]>jaws.max()+.001
            or not (0 < jaws.min()-targets[0])):
        raise Rejected("invalid payload bias anchor")
    travel=jaws.min()-targets[0]
    if reduced_state is None:
        if not .010<=travel<=.014:
            raise Rejected("invalid payload bias anchor")
    else:
        # Independent 9 N simulation calibration: compare deflection against both pad readings.
        state=reduced_state
        if not (delayed and .009<=travel<.010 and state["support_ticks"]>=40
                and abs(state["grip"]-drives[0])<=1e-7
                and np.allclose(jaws,state["jaws_m"][::-1],atol=1e-7,rtol=0)
                and all(state[k]["passes_grasp_check"] and 9<=state[k]["force_n"]<=10
                        and abs(state[k]["force_n"]-1000*travel)<=.15 for k in ("left","right"))):
            raise Rejected("invalid reduced preload witness")
    remaining = np.clip((jaws.min()-targets)/(jaws.min()-targets[0]),0.,1.)
    if np.max(abs(np.diff(remaining)))*np.max(abs(bias))>.001*dt:
        raise Rejected("payload bias decay too fast")
    return np.r_[remaining,np.zeros(PAYLOAD_RETURN_STEPS if delayed else 12)]


def tangent_preload(jac, axis, up, remaining, *, clearance=None):
    """Feed forward a bounded, transient correction; leave the encoder target unchanged."""
    # Yogurt padBrakeLive29.C76Le8R2, control 14, encoder minus physical reference.
    error = np.array([88,-35,-3,-201,205,-29,170])*1e-6
    normal = np.stack([axis,up]) @ jac
    tangent = error - np.linalg.pinv(normal,rcond=1e-5) @ (normal @ error)
    w = np.asarray(remaining)
    if (not np.all(np.isfinite(w)) or w.ndim!=1 or len(w)<2 or w[0]!=1 or w[-1]!=0
            or not np.all(np.diff(w)<=0) or np.linalg.matrix_rank(normal)!=2
            or np.max(abs(normal @ tangent))>1e-9):
        raise Rejected("unsupported tangential preload")
    # Additional encoder residuals at drive indices 13,37,61,70 in padTangentLive29.1kpCPMm9.
    # Hold the last measured correction beyond the observed range, then taper to zero.
    from scipy.interpolate import PchipInterpolator
    samples = np.array([[0]*7,[-2,-20,11,-57,5,-12,-14],[23,-36,22,-118,38,-35,-20],
                        [50,-48,19,-185,105,-50,47],[63,-42,17,-203,158,-56,94]])*1e-6
    ramp = PchipInterpolator([0,.090,.245,.400,.458,.72,1.],
                             np.vstack((samples,samples[-1],np.zeros(7))))
    extra = ramp(1-w)
    extra -= (extra @ normal.T) @ np.linalg.pinv(normal,rcond=1e-5).T
    extra[(w==0)|(w==1)] = 0
    correction = -(4*w*(1-w))[:,None]*tangent - extra
    correction *= .000399/max(.000399,float(np.max(abs(correction))))
    if clearance is not None:
        from scipy.optimize import minimize
        keep = np.asarray(clearance)
        if (keep.shape!=w.shape or not np.isfinite(keep).all() or keep[0]!=1
                or keep[-1]!=0 or np.any(np.diff(keep)>0) or np.any(keep[w>0]!=1)):
            raise Rejected("unverified pad clearance taper")
        # Resolve the last measured tracking error in the two-axis null space.
        # Solve in microradians so the equality constraint remains well scaled.
        residual = np.array([29,-39,13,-202,162,-53,104])
        anchor = correction[np.argmin(abs(w-.5))]*1e6
        goal = anchor-residual
        result = minimize(lambda x: .5*np.sum((x-goal)**2),anchor,
                          jac=lambda x:x-goal,method="SLSQP",bounds=[(-399,399)]*7,
                          constraints=[dict(type="eq",fun=lambda x:normal@x,jac=lambda x:normal)])
        if not result.success or not np.isfinite(result.x).all():
            raise Rejected("late unload compensation infeasible")
        t = np.clip((1-w-.40)/.232,0,1)
        blend = (t*t*(3-2*t))[:,None]
        correction = (1-blend)*correction + blend*keep[:,None]*result.x*1e-6
    if np.max(abs(correction))>.0004 or np.max(abs(correction @ normal.T))>1e-9:
        raise Rejected("phased compensation exceeds tangential budget")
    return correction


def pad_axis_translation(arm, axis, pose, audit, *, loaded=False):
    """Minimum joint motion for a small pad midpoint shift, with bounded tilt."""
    center, rotation = pose(arm)
    step = .0005*np.eye(7)
    jac = np.column_stack([(pose(arm+h)[0]-pose(arm-h)[0])/.001 for h in step])
    audit["pad_jacobian"] = jac.tolist()
    goal = .0006*axis
    delta = np.linalg.lstsq(jac,goal,rcond=1e-4)[0]
    # Use only translation-null directions to brake excessive rotation.
    def turn(h):
        return Rotation.from_matrix(pose(arm+h)[1] @ rotation.T).as_rotvec()
    angular = np.column_stack([(turn(h)-turn(-h))/.001 for h in step])
    spin = angular @ delta
    if np.linalg.norm(spin)>.0009:
        null = np.eye(7)-np.linalg.pinv(jac,rcond=1e-4) @ jac
        correction = np.linalg.lstsq(angular @ null,-spin,rcond=1e-4)[0]
        delta += (1-.0009/np.linalg.norm(spin))*(null @ correction)
    if loaded:
        from scipy.optimize import minimize
        # Measured residual at 0.335 mm of travel in padReserveLive29.C2O2V7Eb.
        # Redistribute wrist rotation only in the midpoint translation null space.
        goal_mrad = delta*1000-np.array([21,3,15,-109,204,-70,44])*.6/335
        solve = minimize(lambda x:.5*np.sum((x-goal_mrad)**2),delta*1000,
                         jac=lambda x:x-goal_mrad,method="SLSQP",
                         constraints=[dict(type="eq",fun=lambda x:jac@(x-delta*1000),
                                           jac=lambda x:jac),
                                      dict(type="ineq",fun=lambda x:.98**2-np.sum((angular@x)**2))])
        if not solve.success or not np.isfinite(solve.x).all() or np.linalg.norm(jac@(solve.x-delta*1000))>1e-6:
            raise Rejected("loaded pad redistribution failed")
        audit["original_delta_rad"] = delta.tolist()
        delta = solve.x*.001
    end, rot = pose(arm+delta)
    error = np.linalg.norm(end-center-goal)
    tilt = Rotation.from_matrix(rot @ rotation.T).magnitude()
    audit.update(pad_error_m=float(error),pad_tilt_rad=float(tilt))
    if not (error<=.000035 and tilt<=.001 and np.max(abs(delta))<=.005):
        raise Rejected("pad axis motion exceeds pose budget")
    return delta


def retained_axis_profile(drives, jaws, shift, *, delayed=False):
    """Keep the transverse component of spring bias until both fingers have clearance."""
    targets = .02+.03*np.asarray(drives)
    margin = targets - max(jaws)
    if not abs(shift)<=.0006 or not margin[-1]>.004:
        raise Rejected("unverified transverse load shift")
    t = np.clip((margin-.001)/.003,0.,1.)
    return np.r_[1-t**3*(10-15*t+6*t*t),np.zeros(PAYLOAD_RETURN_STEPS if delayed else 12)]


def compliant_pad_profile(drives, jaws, dt, *, delayed=False):
    """Use measured differential relaxation but reserve all common-mode opening for screening."""
    offsets, conservative = unload_center_profile(drives,jaws,dt,delayed=delayed)
    target = .02+.03*np.asarray(drives)
    mid = np.mean(jaws)
    center = (jaws[0]-jaws[1])/2
    if not -.00056<=center<=-.00048 or not target[-1]>max(jaws)+.004:
        raise Rejected("unmatched pad compliance calibration")
    # padClearLive29.7SPvavzv: 309 um differential / 383 um nominal; 116 um common.
    progress = np.clip((target-target[0])/(mid-target[0]),0,1)
    t = np.clip((target-mid)/.0015 if delayed else (progress-.76)/.22,0,1)
    lag = .18*center*progress*(1-t*t*(3-2*t))
    offsets[:len(target)] -= lag
    conservative[:len(target)] += lag[:,None]*np.array([1.,-1.])
    forecast = conservative.copy()
    forecast[:len(target)] += np.maximum(0,mid+.00015*progress-np.maximum(mid,target))[:,None]
    if max(np.max(abs(np.diff(a,axis=0))) for a in (forecast,conservative))>.0016*dt+1e-10:
        raise Rejected("compliant opening too fast")
    return offsets,conservative,forecast


def require_pad_floor(measured, floor):
    margin = np.asarray(measured)-np.asarray(floor)
    if margin.shape!=(2,) or not np.isfinite(margin).all() or np.min(margin)<0:
        raise Rejected("unconfirmed bilateral encoder clearance")


def encoder_reserve(predicted, remaining, clearance, mid, shift):
    # padDelayLive29.owkFMavh: previous encoder pair at least 72 um wider after 55%.
    if not .0004<shift<.0005:
        raise Rejected("unexpected lateral compliance")
    t = np.clip((1-remaining-.55)/.25,0,1)
    allowance = .000060*t*t*(3-2*t)
    late = np.clip((1-remaining-.80)/.20,0,1)
    allowance += .000030*late*late*(3-2*late)
    credit = np.maximum(0,allowance-np.maximum(0,predicted.mean(axis=1)-mid))
    bounded = predicted+credit[:,None]
    floors = [row.tolist() if extra>0 else None for row,extra in zip(bounded,credit,strict=True)]
    retained = remaining+.82*(clearance-remaining)-allowance*clearance/shift
    if np.any(retained<remaining) or np.any(np.diff(retained)>1e-12):
        raise Rejected("nonmonotone retained load")
    return bounded,floors,retained


def unloaded_balance(normal, lateral, retained, travel, correction):
    """Minimize worst unloaded drive error without changing lateral or vertical preload."""
    from scipy.optimize import linprog
    start = int(np.searchsorted(travel,0))
    if not 0<start<len(travel) or not np.all(np.diff(travel)>=0):
        raise Rejected("missing unloaded transition")
    base = lateral*retained[start]*1e6
    sides = np.vstack((np.eye(7),-np.eye(7)))
    # Wrist roll contributes virtually no pad translation. Avoid an arbitrary LP
    # extreme on this axis as contact torque disappears.
    constraints = np.vstack((normal,np.eye(7)[6]))
    result = linprog(np.r_[np.zeros(7),1.],A_ub=np.c_[sides,-np.ones(14)],b_ub=-sides@base,
                     A_eq=np.c_[constraints,np.zeros(3)],b_eq=[0.,0.,-base[6]],
                     bounds=[(-399.,399.)]*7+[(0.,190.)],method="highs")
    if not result.success:
        raise Rejected("unloaded balance infeasible")
    end = retained[:,None]/retained[start]*result.x[:7]*1e-6
    t = np.clip((travel+.00093)/.00108,0.,1.)[:,None]
    path = correction+(end-correction)*t*t*(3-2*t)
    if not (np.max(abs(path))<=.0004 and np.max(abs(path@normal.T))<=1e-9):
        raise Rejected("unloaded balance outside pad budget")
    return path


def centered_unload_path(checker, observed, drives, dt, last, audit, *, airborne=False, yogurt=None,
                         grounded_transfer=False, load_ramp=False):
    from wine_landing29 import separating_pad_load
    q = checker.start.copy()
    fk = checker.pp.pinocchio_model
    idx = checker.indices
    if yogurt is not None:
        if not airborne:
            raise Rejected("yogurt trim is airborne only")
        offsets,predicted = yogurt
        if len(offsets)!=len(drives) or len(predicted)!=len(drives):
            raise Rejected("incomplete trim route")
    elif load_ramp:
        offsets,predicted,forecast = compliant_pad_profile(drives,q[checker.jaws],dt,delayed=True)
        audit["delayed_drive_count"] = len(drives)
        audit["return_steps"] = PAYLOAD_RETURN_STEPS
        audit["forecast_jaws_m"] = forecast.tolist()
    else:
        offsets, predicted = unload_center_profile(drives,q[checker.jaws],dt)
    if airborne and yogurt is None:
        count = airborne_prefix(drives,q[checker.jaws])
        offsets, predicted = offsets[:count], predicted[:count]
    axes = []
    for joint,side in zip(checker.jaws,("l","r"),strict=True):
        link = fk.get_link_names().index(side+"_gripper_finger_link")
        fk.compute_forward_kinematics(q)
        pos = fk.get_link_pose(link).to_transformation_matrix()[:3,3].copy()
        wider = q.copy()
        wider[joint] += .001
        fk.compute_forward_kinematics(wider)
        axes.append((fk.get_link_pose(link).to_transformation_matrix()[:3,3]-pos)/.001)
    fk.compute_forward_kinematics(q)
    if not (abs(np.linalg.norm(axes[0])-1)<.001 and np.linalg.norm(axes[0]+axes[1])<.001):
        raise Rejected("unverified jaw axes")
    if load_ramp:
        def pad_pose(arm):
            sample = q.copy()
            sample[idx] = arm
            fk.compute_forward_kinematics(sample)
            pads = [fk.get_link_pose(fk.get_link_names().index(side+"_gripper_finger_link"))
                    .to_transformation_matrix() for side in ("l","r")]
            return (pads[0][:3,3]+pads[1][:3,3])/2,pads[0][:3,:3]
        delta = pad_axis_translation(q[idx],axes[0],pad_pose,audit,loaded=True)
    else:
        delta = solve_palm_translation(checker,axes[0]*.0006,joint_step_max=.005)
    motion = offsets[:,None]/.0006*delta
    if grounded_transfer and (airborne or yogurt is not None):
        raise Rejected("transfer requires grounded release")
    if grounded_transfer or (not airborne and .003 < q[checker.jaws].mean()-(.02+.03*drives[0]) < .006):
        dz = (grounded_transfer_profile(drives,q[checker.jaws],dt,
              limit_deflection=os.environ.get("YOGURT_LIMIT_DEFLECTION")=="1") if grounded_transfer
              else unload_vertical_profile(drives,q[checker.jaws]))
        up = checker.scene.plan_from_slot[:3,2]
        vertical = solve_palm_translation(checker,up*.0006,joint_step_max=.005)
        motion += dz[:,None]/.0006*vertical
        audit.update(vertical_m=dz.tolist(),vertical_delta_rad=vertical.tolist())
    limits = np.asarray(checker.pp.joint_limits)[idx]
    audit.update(offset_m=offsets.tolist(),axis_slot=np.linalg.solve(
        checker.scene.plan_from_slot[:3,:3],axes[0]).tolist(),delta_rad=delta.tolist())
    if (np.max(abs(np.diff(motion,axis=0)))>.09*dt or
            np.max(abs(np.diff(motion,n=2,axis=0)))>.25*dt**2):
        raise Rejected("compensated opening rate")
    origins = [("measured", q[idx])]
    if not airborne or yogurt is not None:
        origins.extend((f"bias_{i}", q[idx]+(last-q[idx])*i/4) for i in (1,2,3))
    origins.append(("drive",last))
    if load_ramp:
        if airborne or grounded_transfer or yogurt is not None:
            raise Rejected("payload ramp requires isolated grounded opening")
        remaining = payload_fraction(drives,q[checker.jaws],last-q[idx],dt,delayed=True)
        audit["payload_fraction"] = remaining.tolist()
        shift = float(axes[0] @ (pad_pose(last)[0]-pad_pose(q[idx])[0]))
        clearance = retained_axis_profile(drives,q[checker.jaws],shift,delayed=True)
        predicted,floors,retained = encoder_reserve(predicted,remaining,clearance,
                                                    q[checker.jaws].mean(),shift)
        audit["encoder_floors_m"] = floors
        audit["pad_clearance_fraction"] = clearance.tolist()
        lateral = (shift/.0006)*delta
        correction = tangent_preload(np.array(audit["pad_jacobian"]),axes[0],
                                      checker.scene.plan_from_slot[:3,2],remaining,clearance=clearance)
        audit["clearance_taper"] = True
        travel = .02+.03*np.asarray(drives)-q[checker.jaws].mean()
        normal = np.stack((axes[0],checker.scene.plan_from_slot[:3,2])) @ np.array(audit["pad_jacobian"])
        correction = unloaded_balance(normal,lateral,retained,np.r_[travel,np.repeat(travel[-1],PAYLOAD_RETURN_STEPS)],correction)
        audit["unloaded_balance"] = True
        audit["neutral_roll"] = True
        audit["tangent_peak_rad"] = np.max(abs(correction),axis=0).tolist()
        audit.update(axis_bias_m=shift, retained_fraction=retained.tolist(),lateral_rad=lateral.tolist())
    measured = None
    for key,origin in origins:
        route = origin+motion
        if load_ramp:
            scale = 0. if key=="measured" else 1. if key=="drive" else int(key[-1])/4
            route = q[idx]+motion+remaining[:,None]*(origin-q[idx])
            route += scale*(retained-remaining)[:,None]*lateral
            route += scale*correction
            if (np.max(abs(np.diff(route,axis=0)))>.09*dt
                    or np.max(abs(np.diff(route,n=2,axis=0)))>.25*dt**2):
                raise Rejected("payload route exceeds joint rates")
        audit[key] = checker.shelf_arm_frames.audit(origin,route[1:])
        if (audit[key]["status"]!="shelf_arm_frames_passed" or
                not np.all((route>=limits[:,0]) & (route<=limits[:,1]))):
            raise Rejected("compensated opening leaves shelf lane")
        previous = None
        for index,(arm,jaws) in enumerate(zip(route,predicted,strict=True)):
            audit["last_sample"] = dict(path=key,index=index,jaws_m=jaws.tolist(),arm_rad=arm.tolist())
            sample = q.copy()
            sample[idx] = arm
            sample[checker.jaws] = jaws
            checker.place(observed,sample)
            hits = contact_depths(checker.world)
            audit["last_sample"]["contacts"] = [[*pair,float(depth)] for pair,depth in hits.items()]
            if index == 0:
                previous = opening_origin_hits(hits, checker.label, None if airborne else measured)
                if key == "measured":
                    measured = previous.copy()
                audit.setdefault("origin_contacts", {})[key] = audit["last_sample"]["contacts"]
            else:
                previous = separating_pad_load(previous,hits,checker.label)
            if airborne and len(previous)!=2:
                raise Rejected("airborne path loses pad contact")
        if previous and not airborne:
            raise Rejected("compensated opening does not clear both pads")
    return route[1:] if load_ramp else last+motion[1:]


def target_z_impulses(contacts, targets, fingers, deck):
    """Signed vertical impulses on the target, N s. Diagnostic only."""
    result = {"deck": 0., "other": 0., **{name: 0. for name in fingers}}
    for contact in contacts:
        bodies = [getattr(body,"entity",body).name for body in contact.bodies]
        if sum(name in targets for name in bodies) != 1:
            continue
        index = int(bodies[1] in targets)
        other = bodies[1-index]
        key = "deck" if other in deck else other if other in fingers else "other"
        result[key] += (1-2*index)*sum(float(pt.impulse[2]) for pt in contact.points)
    return result


def return_commands(last, nodes, dt, *, unloaded_exit=False):
    if (not 0 < dt <= .1 or nodes.ndim != 2 or nodes.shape[1] != 7 or not len(nodes)
            or not np.isfinite(np.vstack((last, nodes))).all()):
        raise Rejected("invalid return commands")
    subdivisions = 6
    if unloaded_exit:
        # Preserve every screened substep, including the high-yaw middle of a diagonal exit.
        peak = float(np.max(np.abs(np.diff(np.vstack((last,nodes)),axis=0))))
        subdivisions *= max(1,int(np.ceil(peak/(6*.04*dt))))
        if subdivisions > 96:
            raise Rejected("excessive open-hand joint interval")
    path = slow_interpolation(last, nodes, subdivisions)
    padded = np.vstack((last, last, path, path[-1]))
    if (np.max(abs(np.diff(padded, axis=0))) > .9 * dt
            or np.max(abs(np.diff(padded, n=2, axis=0))) > 2.5 * dt**2):
        raise Rejected("return rate limit exceeded")
    return np.vstack((path, np.repeat(path[-1:], 12, axis=0)))


def level_targets(pose, deck_z, mesh):
    """Turn about the visual bottle base, with bounded translation to 4 mm clearance."""
    axis = pose[:3,2]
    pivot = np.cross(axis, [0.,0.,1.])
    sine = np.linalg.norm(pivot)
    angle = np.arctan2(sine,axis[2])
    if not np.isfinite(pose).all() or not angle <= np.deg2rad(3.):
        raise Rejected("hover needs more than a local orientation correction")
    rotation = pivot * (angle/max(sine,1e-12))
    goal = Rotation.from_rotvec(rotation).as_matrix() @ pose[:3,:3]
    dz = deck_z + .004 - pose[2,3] - float((mesh.vertices @ goal[2]).min())
    if not abs(dz) <= .003:
        raise Rejected("hover height outside local correction range")
    n = max(1,int(np.ceil(max(angle/np.deg2rad(.15),abs(dz)/.0002))))
    for f in np.arange(1,n+1)/n:
        desired = pose.copy()
        desired[:3,:3] = Rotation.from_rotvec(rotation*f).as_matrix() @ pose[:3,:3]
        desired[2,3] += f*dz
        yield desired


def coffee_level_plan(checker, pose, last, home, deck_z, support, dt, audit):
    """Center the visually measured base while leveling, without using obstacle poses as goals."""
    initial = checker.start.copy()
    indices = checker.indices
    start = initial[indices]
    bias = last-start
    shift = np.asarray(home)-pose[:2,3]
    if not (np.max(abs(bias)) <= .005 and np.max(abs(shift)) <= .002):
        raise Rejected("coffee hover outside local adjustment range")
    fk = checker.pp.pinocchio_model
    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    transform = checker.scene.plan_from_slot
    attachment = np.linalg.solve(transform @ pose,palm(initial))
    targets = list(level_targets(pose,deck_z,support))
    steps = max(len(targets),int(np.ceil(np.linalg.norm(shift)/.0002)))
    axis = pose[:3,2]
    pivot = np.cross(axis,[0.,0.,1.])
    sine = np.linalg.norm(pivot)
    vector = pivot * (np.arctan2(sine,axis[2])/max(sine,1e-12))
    nodes = []
    try:
        for f in np.arange(1,steps+1)/steps:
            desired = pose.copy()
            desired[:3,:3] = Rotation.from_rotvec(vector*f).as_matrix() @ pose[:3,:3]
            desired[:2,3] += shift*f
            desired[2,3] += (targets[-1][2,3]-pose[2,3])*f
            current = palm(checker.start)
            tcp = transform @ desired @ attachment
            rot = Rotation.from_matrix(tcp[:3,:3] @ current[:3,:3].T).as_rotvec()
            checker.start[indices] += solve_palm_translation(
                checker,tcp[:3,3]-current[:3,3],joint_step_max=.015,delta_rotation=rot)
            nodes.append(checker.start[indices].copy())
        terminal = checker.start.copy()
    finally:
        checker.start = initial.copy()
    path = return_commands(last,np.asarray(nodes)+bias,dt)
    limits = np.asarray(checker.pp.joint_limits)[indices]
    audit.update(shift_m=shift.tolist(), count=len(path), goal=desired.tolist())
    for tag, origin, route in (("drive",last,path),("measured",start,path-bias)):
        lane = audit[tag+"_lane"] = checker.shelf_arm_frames.audit(origin,route)
        if (lane["status"] != "shelf_arm_frames_passed" or not np.isfinite(route).all()
                or np.any(route<limits[:,0]) or np.any(route>limits[:,1])):
            raise Rejected("coffee leveling exceeds limits")
        audit[tag] = check_lift_prefix(checker,pose,route,arm_reference=origin)
        if any(item["support_contacts"] for item in audit[tag]):
            raise Rejected("coffee leveling not clear of deck")
    return path, terminal, desired


COFFEE_SUPPORT_SHA = "13923ff09151d088044b81680867f5d6214f25913a98562ff07f7a14d0b611d7"


YOGURT_TRIM_SOURCE = "ca889dafb7ba876304efb0978d948e18771670221c154d71b22858cd668ce8e5"
HOME_TRIM_SOURCE = "2357f5df19d97561cb407fd81b3fe08bc2011c25fe45e9494a07f5f609ce42c8"
HOME_TRIM_SHA = "347605197450366123ef6304cce034f8ae1d1fd256c3e2130c635dd801d0b6a7"


def home_trim_profile(trace,grip,jaws,dt):
    """Use only the continuously held part of this bottle's own loading trace."""
    start = next((i for i,s in enumerate(trace) if abs(s["grip"]-grip)<1e-7),None)
    if start is None or not .001<=dt<=.1:
        raise Rejected("missing home trim anchor")
    branch = []
    for s in reversed(trace[:start+1]):
        if not all(s[k]["passes_grasp_check"] and 9.5<=s[k]["force_n"]<=50 for k in ("left","right")):
            break
        branch.append([s["grip"],*s["measured_m"]])
    b = np.asarray(branch)
    jaws = np.asarray(jaws)
    if (len(b)<10 or not np.isfinite(b).all() or not np.all((jaws>.025)&(jaws<.030))
            or not np.max(abs(b[0,1:]-jaws))<=.00025 or not np.all((np.diff(b[:,0])>0)&(np.diff(b[:,0])<=.0051))
            or not .075<=b[-1,0]-grip<=.105):
        raise Rejected("home trim calibration mismatch")
    drives = np.linspace(grip,b[-1,0],1+int(np.ceil(.03*(b[-1,0]-grip)/(.0016*dt))))
    predicted = jaws+np.column_stack([np.interp(drives,b[:,0],b[:,i])-b[0,i] for i in (1,2)])
    offsets = (predicted-jaws)@np.array([-.5,.5])
    if (np.max(abs(offsets))>.0003 or np.max(abs(np.diff(offsets)))>.002*dt
            or np.max(abs(predicted.sum(axis=1)-jaws.sum()))>.00035
            or np.min(predicted-(.02+.03*drives[:,None]))<.009):
        raise Rejected("insufficient retention at home")
    return drives,offsets,predicted


def plan_home_trim(checker,observed,trace,grip,last,dt,audit):
    if not np.max(abs(last-checker.start[checker.indices]))<=.005:
        raise Rejected("unsettled home trim")
    drives,offsets,predicted = home_trim_profile(trace,grip,checker.start[checker.jaws],dt)
    audit.update(drives=drives.tolist(),predicted_m=predicted.tolist())
    path = centered_unload_path(checker,observed,drives,dt,last,audit,airborne=True,yogurt=(offsets,predicted))
    return drives[1:],path
YOGURT_TRIM_SHA = "041a830c2a2bfd888711b2f7cec255de47f5b34e1efa548543dfdbb3bdc18703"


def home_air_trim(guard, checker, pose, grip, inv, mesh, colors, report, out, proof):
    from full_shelf_temporal_track import refine_sim_landing, height_witness, ring_profile
    if (proof!=HOME_TRIM_SHA or report["home"].get("hover_confirmation")!="paired_head_depth_and_wrist"
            or not guard.held() or guard.deck_clear_substeps<40):
        raise Rejected("unconfirmed home trim entry")
    log = report["home_trim"] = dict(proof=proof,trace=[])
    report["status"] = "home_trim_guarded_stop"
    hold = guard.hold
    last = np.asarray(report["home"]["trace"][-1]["commanded_rad"])
    bias = last-checker.start[checker.indices]
    drives,route = plan_home_trim(checker,pose,report["preload_trace"],grip,last,
                                  float(hold.env.control_timestep),log)
    if len(route)!=34 or abs(drives[-1]+.08258495611173436)>1e-7:
        raise Rejected("different home preload curve")
    try:
        for i,(arm,value) in enumerate(zip(route,drives,strict=True),1):
            for _ in range(13 if i==len(route) else 1):
                guard.step(arm,float(value))
                state = hold.joints_now()
                fingers = guard.finger_readback()
                err = state[11:13]-log["predicted_m"][i]
                log["trace"].append(dict(step=i,commanded_rad=arm.tolist(),measured_rad=state[4:11].tolist(),
                                         grip=float(value),error_m=err.tolist(),motion=guard.lift_measurement,**fingers))
                if (not guard.held() or guard.deck_clear_substeps<40
                        or not np.max(abs(state[4:11]-arm+bias))<=.001
                        or not np.max(abs(err))<=.00025
                        or not all(x["passes_grasp_check"] and 9.5<=x["force_n"]<=50 for x in fingers.values())):
                    raise Rejected("lost home trim retention")
        views = sensor_views(hold.env.get_obs(),inv)
        fit = log["fit"] = refine_sim_landing(views["wrist"],pose,mesh,colors,fixed=views,mean_facets=True)
        observed = np.asarray(fit["pose"])
        check = log["height"] = height_witness(views,observed,ring_profile(mesh,mean_facets=True),fixed_rays=True)
        if (check["status"]!="three_view_height_supported" or not fit["tilt_deg"]<=.25
                or not np.linalg.norm(observed[:3,3]-pose[:3,3])<=.0005
                or not np.linalg.norm(observed[:3,3]-np.asarray(report["home"]["end"])[:3,3])<=.001
                or not (fit["status"]=="held_profile_consistent" or held_height_candidate(fit,pose,log,fixed_rays=True))):
            raise Rejected("home trim requires upright three-view confirmation")
        report["status"]="home_trim_verified"
        return observed,float(value)
    finally:
        capture(hold.env.get_obs(),out/"recipe_home_trim.npz",include_right_head=True)


def plan_yogurt_trim(checker, observed, trace, grip, last, dt, audit):
    if not np.max(abs(last-checker.start[checker.indices]))<=.005:
        raise Rejected("unsettled arm at yogurt trim")
    drives,offsets,predicted = yogurt_trim_profile(trace,grip,checker.start[checker.jaws],dt)
    audit.update(drives=drives.tolist(),predicted_m=predicted.tolist())
    route = centered_unload_path(checker,observed,drives,dt,last,audit,airborne=True,yogurt=(offsets,predicted))
    return drives[1:],route


def yogurt_air_trim(guard,checker,landing,grip,inv,mesh,colors,report,out):
    from full_shelf_temporal_track import refine_sim_landing
    hold = guard.hold
    log = report["yogurt_trim"] = dict(trace=[], observations=[], proof=YOGURT_TRIM_SHA)
    report["status"] = "yogurt_trim_guarded_stop"
    last = np.asarray(report["level"]["trace"][-1]["commanded_rad"])
    bias = last-checker.start[checker.indices]
    if not guard.held() or guard.deck_clear_substeps<40:
        raise Rejected("trim requires a stable airborne hold")
    drives,route = plan_yogurt_trim(checker,landing,report["preload_trace"],grip,last,
                                    float(hold.env.control_timestep),log)
    if len(route)!=107 or abs(drives[-1]+.17258495611173444)>1e-6:
        raise Rejected("loading curve changed since trim preview")
    try:
        for i,(arm,value) in enumerate(zip(route,drives,strict=True),1):
            for _ in range(13 if i==107 else 1):
                guard.step(arm,float(value))
                state = hold.joints_now()
                fingers = guard.finger_readback()
                err = state[11:13]-log["predicted_m"][i]
                log["trace"].append(dict(step=i,commanded_rad=arm.tolist(),measured_rad=state[4:11].tolist(),
                                         jaws_m=state[11:13].tolist(),grip=float(value),error_m=err.tolist(),
                                         motion=guard.lift_measurement,**fingers))
                if (not guard.held() or guard.deck_clear_substeps<40
                        or not np.max(abs(state[4:11]-arm+bias))<=.001
                        or not np.max(abs(err))<=.00025
                        or not all(x["passes_grasp_check"] and 12<=x["force_n"]<=50 for x in fingers.values())):
                    raise Rejected("air trim lost grip, clearance or predicted pad tracking")
            if i in (36,72,107):
                obs = hold.env.get_obs()
                capture(obs,out/f"recipe_air_trim_{i:03}.npz",include_right_head=True)
                views = sensor_views(obs,inv)
                fit = refine_sim_landing(views["wrist"],landing,mesh,colors,fixed=views,mean_facets=True)
                log["observations"].append(dict(step=i,fit=fit))
                if (fit["status"]!="held_profile_consistent" or not fit["tilt_deg"]<=.25
                        or not np.linalg.norm(np.asarray(fit["pose"])[:3,3]-landing[:3,3])<=.0005):
                    raise Rejected("trim requires new upright visual confirmation")
        log["landing_fit"] = fit
        report["status"] = "yogurt_trim_verified"
        return np.asarray(fit["pose"]),float(value)
    finally:
        capture(hold.env.get_obs(),out/"recipe_air_trim.npz",include_right_head=True)


def coffee_air_trim(guard,checker,landing,grip,last,inv,mesh,colors,report,out):
    from can_axis_sequence import paired_hover_witness
    from full_shelf_temporal_track import refine_sim_landing,ring_profile
    hold = guard.hold
    dt = float(hold.env.control_timestep)
    q = checker.start.copy()
    jaws = q[checker.jaws]
    bias = last-q[checker.indices]
    log = report["air_trim"] = dict(trace=[])
    report["status"] = "air_trim_guarded_stop"
    if not guard.held() or guard.deck_clear_substeps<40 or not np.max(abs(bias))<=.005:
        raise Rejected("unstable air trim entry")
    drives,_,_ = release_envelope(grip,jaws,[[jaws.mean()]*2,[.042]*2],dt,slow_unload=True)
    route = centered_unload_path(checker,landing,drives,dt,last,log,airborne=True)
    try:
        def advance(arm,value):
            guard.step(arm,float(value))
            state = hold.joints_now()
            forces = guard.finger_readback()
            log["trace"].append(dict(commanded_rad=arm.tolist(),measured_rad=state[4:11].tolist(),
                                     grip=float(value),jaws_m=state[11:13].tolist(),**forces))
            if (not guard.held() or guard.deck_clear_substeps<40
                    or not np.max(abs(state[4:11]-arm+bias))<=.001
                    or not abs(state[11:13].sum()-jaws.sum())<=.0007
                    or not all(3.5<=f["force_n"]<=50 for f in forces.values())):
                raise Rejected("air trim lost retention or tracking")
            return [f["force_n"] for f in forces.values()]
        for arm,value in zip(route,drives[1:len(route)+1],strict=True):
            if max(advance(arm,value))<=4.5:
                break
        for _ in range(12):
            if not all(3.8<=n<=4.9 for n in advance(arm,value)):
                raise Rejected("air trim did not stabilize")
        views = sensor_views(hold.env.get_obs(),inv)
        fit = log["fit"] = refine_sim_landing(views["wrist"],landing.copy(),mesh,colors,fixed=views)
        prior_jaws = np.asarray(report["return_preview"]["hover"]["measured_jaws_m"])
        current_jaws = np.asarray(log["trace"][-1]["jaws_m"])
        center_change = float((current_jaws-prior_jaws) @ np.array([.5,-.5]))
        if not abs(center_change)<=.0006:
            raise Rejected("unexpected air trim jaw center change")
        shift = center_change*np.asarray(log["axis_slot"])
        log["shift_wrist_m"] = (views["wrist"][3][:3,:3].T@shift).tolist()
        if fit["status"]!="held_profile_consistent":
            preview = report["return_preview"]
            log["paired"] = paired_hover_witness(np.asarray(preview["aisle_camera"]),
                preview["aisle"]["refinement"],views,fit,ring_profile(mesh.vertices),
                shift_wrist=log["shift_wrist_m"])
        observed = np.asarray(fit["pose"])
        if not (fit["tilt_deg"]<=.25 and np.linalg.norm(observed[:3,3]-landing[:3,3])<=.0005):
            raise Rejected("air trim changed target pose")
        return observed,float(value)
    finally:
        capture(hold.env.get_obs(),out/"recipe_air_trim.npz",include_right_head=True)


def coffee_land(guard, frame, target, planner, grip, before, nominal, model, mesh, colors, out, report, open_jaws):
    from can_axis_sequence import upright_can_reference
    from full_shelf_temporal_track import refine_sim_landing,ring_profile
    from shelf_base_repair import support_mesh
    from wine_landing29 import dry_landing
    if report["status"]!="coffee_held_hover" or not report.get("can_land_sha"):
        raise Rejected("missing centered coffee hover")
    support = support_mesh(target)
    ref = report["coffee_home_reference"] = upright_can_reference(before,nominal,ring_profile(mesh.vertices))
    from recovery_acceptance import placement_bounds
    report["coffee_bounds"] = placement_bounds(np.median(ref["xy_m"], axis=0))
    home = np.array([np.median(np.asarray(ref["xy_m"])[:,0]),np.mean(ref["depth_span_m"])])
    deck = float(nominal[0,2]+.004)
    pose = np.asarray(report["return_preview"]["hover"]["refinement"]["pose"])
    last = np.asarray(report["return_trace"][-1]["commanded_rad"])
    hold = guard.hold
    checker = SharedExitCheck(hold.env,target,frame,planner)
    checker.shelf_arm_frames = guard.shelf_arm_frames
    report["status"] = "coffee_level_guarded_stop"
    record = report["level"] = dict(trace=[])
    inv = np.linalg.inv(frame)
    reference = sensor_views(hold.env.get_obs(),inv)["wrist"][3].copy()
    path,end,goal = coffee_level_plan(checker,pose,last,home,deck,support,float(hold.env.control_timestep),record)
    try:
        for arm in path:
            guard.step(arm,grip)
            actual = hold.joints_now()[4:11].copy()
            forces = guard.finger_readback()
            record["trace"].append(dict(commanded_rad=arm.tolist(),measured_rad=actual.tolist(),**forces))
            if (not guard.held() or guard.deck_clear_substeps<40 or not np.max(abs(actual-arm))<=.005
                    or not all(.35<=f["force_n"]<=50 for f in forces.values())):
                raise Rejected("coffee leveling lost support or tracking")
        if not np.max(abs(actual-end[checker.indices]))<=.001:
            raise Rejected("coffee level pose not reached")
        wrist = sensor_views(hold.env.get_obs(),inv)["wrist"]
        moved = wrist[3] @ np.linalg.solve(reference,pose)
        fit = record["landing_fit"] = refine_sim_landing(wrist,moved,mesh,colors)
        if fit["status"] != "held_profile_consistent" and report["can_land_sha"] == COFFEE_SUPPORT_SHA:
            from can_axis_sequence import paired_hover_witness
            preview = report["return_preview"]
            record["paired_airborne"] = paired_hover_witness(
                np.asarray(preview["aisle_camera"]),preview["aisle"]["refinement"],
                sensor_views(hold.env.get_obs(),inv),fit,ring_profile(mesh.vertices))
        elif fit["status"] != "held_profile_consistent":
            raise Rejected("coffee leveling not visually confirmed")
        if not fit["tilt_deg"]<=.25:
            raise Rejected("coffee leveling not visually confirmed")
        landing = np.asarray(fit["pose"])
        if not np.linalg.norm(landing[:3,3]-goal[:3,3])<=.001:
            raise Rejected("coffee level displaced")
    finally:
        capture(hold.env.get_obs(),out/"recipe_level.npz",include_right_head=True)
    trace = record["trace"]
    if report["can_land_sha"]==COFFEE_SUPPORT_SHA:
        gap = float(np.min(support.vertices@landing[2,:3])+landing[2,3]-deck)
        if not .003<=gap<=.005:
            raise Rejected("air trim outside hover window")
        checker = SharedExitCheck(hold.env,target,frame,planner)
        checker.shelf_arm_frames = guard.shelf_arm_frames
        landing,grip = coffee_air_trim(guard,checker,landing,grip,np.asarray(trace[-1]["commanded_rad"]),
                                       inv,mesh,colors,report,out)
        trace = report["air_trim"]["trace"]
    report["status"] = "coffee_landing_screen"
    report["home"] = dict(home_xy=home.tolist(),trace=trace)
    checker = SharedExitCheck(hold.env,target,frame,planner)
    checker.shelf_arm_frames = guard.shelf_arm_frames
    q = checker.start.copy()
    report["live_landing"] = dry_landing(checker,landing,q,landing,q,model,support,deck,
        -.25117233395576477,open_reference=open_jaws,contact_conditioned=True,seek_support=True)
    checked_landing_row(report["live_landing"])
    observed = lower_to_contact(guard,checker,landing,grip,frame,out,report,mesh,colors,deck,support)
    supported_open_exit(guard,frame,target,planner,observed,grip,support,model,nominal,before,out,report)


def verify_current_hover(report):
    trace = report.get("return_trace", [])
    if (report.get("status") != "yogurt_held_hover" or not trace or not report.get("bridge_sha")
            or not report.get("return_sha") or not all(
                s[side]["passes_grasp_check"] and .35 <= s[side]["force_n"] <= 50
                for s in trace for side in ("left","right"))):
        raise Rejected("missing continuous live hover retention")


def checked_landing_row(plan, *, stage_only=False):
    if stage_only:
        if plan.get("status") != "pad_envelope_audit_passed":
            raise Rejected("missing independent staging clearance")
        row = plan["attempts"][-1]
        proof = row["release"]
        wanted = [(i, fixed) for i in range(5) for fixed in (False,True)]
        checks = proof["variants"]
        if (proof["status"] != "pad_envelope_audit_passed" or "opening_jaws_m" in proof
                or [(v["index"],v["fixed_error"]) for v in checks] != wanted
                or not all(v["status"] == ("fixed_error_clearance_only" if v["fixed_error"] else
                                           "grounded_release_geometry_checked")
                           and len(v["checks"]) == 1 and v["checks"][0]["settling_poses"] == 5
                           for v in checks)
                or not .002 <= row["drop_m"] <= .006 or not row["lowering_arm_rad"]):
            raise Rejected("incomplete staging proof")
        return row
    if plan.get("status") != "wine_landing_and_open_retreat_geometry_checked":
        raise Rejected("descent requires a verified landing and retreat")
    row = plan["attempts"][-1]
    checks = row["release"]["variants"]
    expected = [(i, fixed) for i in range(5) for fixed in ([False,True] if i else [False])]
    if ([(v["index"], v["fixed_error"]) for v in checks] != expected
            or not all(v["status"] == ("fixed_error_clearance_only" if v["fixed_error"] else
                                       "grounded_release_geometry_checked")
                       and len(v["checks"]) == 1 and v["checks"][0]["settling_poses"] == 5
                       for v in checks)
            or not .002 <= row["drop_m"] <= .006 or not row["retreat_arm_rad"]):
        raise Rejected("missing contact-conditioned proof")
    return row


GAP_YOGURT_LANDING_SHA = "bd596569d6b941472961e585047a98d0a22d4489c887599fa3f0218f93849a70"
GAP_CENTER_SHA = "c027e8e2c9a96a856928e07130d2da6f896f1bc7904886e7e3a28ed12184e722"
GAP_HOMES = (GAP_YOGURT_LANDING_SHA, GAP_CENTER_SHA)


def held_height_candidate(fit, moved, record, *, fixed_rays=False):
    check = fit.get("wrist", {})
    nominal = check.get("nominal", {})
    if (check.get("status") != "wrist_pose_ambiguous" or not nominal.get("passed")
            or not nominal["matching"] >= 120 or not fit["position_spread_mm"] <= .75
            or not fit["angle_spread_deg"] <= .5 or not fit["tilt_deg"] <= .25):
        return False
    alternatives = check["alternatives"]
    if {(e["axis"], e["offset_m"]) for e in alternatives} != {
            (i, dz) for i in range(3) for dz in (-.006, .006)}:
        return False
    for e in alternatives:
        if fixed_rays and e["axis"] == 2 and nominal["score"] == e["score"] and e["score"] is not None:
            continue  # A tie still requires independent 1 mm and half-bin discrimination.
        if e["score"] is None or not nominal["score"] - e["score"] >= (1. if e["axis"] == 2 else 30.):
            return False
    pose = np.asarray(fit["pose"])
    if (not np.linalg.norm(pose[:3,3]-moved[:3,3]) <= .0005
            or not pose[:3,2] @ moved[:3,2] >= np.cos(np.deg2rad(.5))):
        return False
    trace = record["trace"]
    if not trace or not all(step[side]["passes_grasp_check"] and .35 <= step[side]["force_n"] <= 50.
                            for step in trace for side in ("left", "right")):
        return False
    return True


def supported_stage_height(views, fit, moved, mesh, record):
    from full_shelf_temporal_track import height_witness, ring_profile
    if not held_height_candidate(fit, moved, record):
        return False
    profile = ring_profile(mesh)
    checks = record["stage_height"] = [height_witness(views, p, profile) for p in (np.asarray(fit["pose"]), moved)]
    return all(x["status"] == "three_view_height_supported" for x in checks)


def paired_height_evidence(previous, current):
    # Count only fixed cameras for temporal support; wrist pixels follow the grip.
    if previous.get("status") != "three_view_height_supported" or "combined_margins" not in current:
        return False
    if not np.all(np.asarray(current["combined_margins"])[:, 1] >= 45.):
        return False
    heads = sum(np.asarray(view["cameras"][name]["margins"])
                for view in (previous, current) for name in ("head", "right_head"))
    return bool(np.all(heads >= 30.) and np.all(heads[:, 1] >= 45.))


def gap_hover_witness(start_views, views, moved, mesh, colors, record):
    from full_shelf_temporal_track import height_witness, refine_sim_landing, ring_profile
    fixed = record.get("proof") == GAP_CENTER_SHA and record.get("trim_proof") == YOGURT_TRIM_SHA
    if fixed:
        for frame in (start_views, views):
            if not {"wrist", "head", "right_head"}.issubset(frame):
                return None
            centers = [frame[key][3][:3,3] for key in ("wrist","head","right_head")]
            if not all(np.linalg.norm(p-q) >= .02 for i,p in enumerate(centers) for q in centers[:i]):
                return None
    if not held_height_candidate(record["fit"], moved, record, fixed_rays=fixed):
        return None
    first, last = start_views["wrist"][3], views["wrist"][3]
    if not np.linalg.norm(first[:3,3]-last[:3,3]) >= .015:
        return None
    facets = record.get("proof") == GAP_CENTER_SHA
    joint = record["joint_home_fit"] = refine_sim_landing(
        views["wrist"], moved, mesh, colors, fixed=views, mean_facets=facets)
    if not held_height_candidate(joint, moved, record, fixed_rays=fixed):
        return None
    checks = record["paired_height"] = []
    profile = ring_profile(mesh, mean_facets=facets)
    for fit in (record["fit"], joint):
        current = np.asarray(fit["pose"])
        previous = first @ np.linalg.solve(last, current)
        pair = [height_witness(start_views, previous, profile),
                height_witness(views, current, profile, fixed_rays=fixed)]
        checks.append(pair)
        if fixed and pair[1]["status"] != "three_view_height_supported":
            return None
        if not paired_height_evidence(*pair):
            return None
    return joint


def restore_slot_depth(guard, checker, frame, before, nominal, model, mesh, colors, pose,
                       grip, out, report, proof, *, staging=False):
    from wine_landing29 import home_from_views, home_scan, home_drive_check
    from full_shelf_temporal_track import refine_sim_landing
    hold = guard.hold
    home = home_from_views(before, nominal, model)
    if proof == GAP_CENTER_SHA:
        if staging:
            raise Rejected("original slot required for calibrated return")
        bounds = home_from_views(before, nominal, model, return_bounds=True)
        calibration = dict(reference_sha256=GAP_DEPTH_REFERENCE, lag_m=.0003631019295414484)
        home = centered_gap_goal(home, bounds, calibration)
        report["depth_calibration"] = calibration
    if staging:
        home = home - np.array([0.,.002])
        report["temporary_only"] = True
    record = report["home"] = dict(proof=proof, home_xy=home.tolist(), trace=[])
    report["status"] = "home_guarded_stop"
    if not guard.held() or guard.deck_clear_substeps < 40:
        raise Rejected("airborne grasp required before restoring depth")
    entry = report.get("yogurt_trim",report["level"])
    record["trim_proof"] = report.get("yogurt_trim",{}).get("proof")
    last = np.asarray(entry["trace"][-1]["commanded_rad"])
    initial = checker.start.copy()
    predicted, terminal = home_scan(checker, initial, pose, home, 0 if staging else 8, record)
    commands = home_drive_check(checker, initial, pose, last, record, float(hold.env.control_timestep))
    bias = last-initial[checker.indices]
    inv = np.linalg.inv(frame)
    start_views = sensor_views(hold.env.get_obs(), inv)
    wrist0 = start_views["wrist"][3].copy()
    try:
        for arm in commands:
            guard.step(arm,grip)
            measured = hold.joints_now()[4:11]
            record["trace"].append(dict(commanded_rad=arm.tolist(), measured_rad=measured.tolist(),
                                        motion=guard.lift_measurement, **guard.finger_readback()))
            if not guard.held() or guard.deck_clear_substeps < 40 or not np.max(abs(measured-(arm-bias))) <= .005:
                raise Rejected("home return lost grip, clearance or tracking")
        if not np.max(abs(measured-terminal[checker.indices])) <= .001:
            raise Rejected("arm did not settle at original depth")
        views = sensor_views(hold.env.get_obs(),inv)
        wrist = views["wrist"]
        moved = wrist[3] @ np.linalg.solve(wrist0,pose)
        record["mean_facets"] = proof == GAP_CENTER_SHA
        fit = record["fit"] = refine_sim_landing(wrist,moved,mesh,colors,mean_facets=record["mean_facets"])
        confirmed = fit["status"] == "held_profile_consistent"
        if staging and not confirmed and report["level"]["landing_fit"]["status"] == "held_profile_consistent":
            confirmed = supported_stage_height(views, fit, moved, mesh, record)
        if (not staging and not confirmed and entry["landing_fit"]["status"] == "held_profile_consistent"
                and proof in GAP_HOMES):
            joint = gap_hover_witness(start_views, views, moved, mesh, colors, record)
            if joint is not None:
                fit = joint
                confirmed = True
                record["hover_confirmation"] = "paired_head_depth_and_wrist"
        if not confirmed or not fit["tilt_deg"] <= .25:
            raise Rejected("restored depth lacks upright wrist confirmation")
        result = np.asarray(fit["pose"])
        record["error_m"] = (result[:3,3]-predicted[:3,3]).tolist()
        if not np.linalg.norm(record["error_m"]) <= .001:
            raise Rejected("observed home differs from planned slot")
        report["status"] = "home_hover_verified"
        return result
    finally:
        capture(hold.env.get_obs(),out/"recipe_home.npz",include_right_head=True)


def release_precision_probe(body, record):
    """Local PhysX convergence comparison, isolated from the standard acceptance run."""
    def read():
        return [int(body.solver_position_iterations), int(body.solver_velocity_iterations)]
    original = read()
    requested = [max(original[0],32), max(original[1],8)]
    record.update(before=original, requested=requested, baseline_eligible=False)
    if original == requested:
        raise Rejected("no increase in solver precision")
    body.solver_position_iterations, body.solver_velocity_iterations = requested
    record["readback"] = read()
    if record["readback"] != requested:
        raise Rejected("precision setting did not read back")


def payload_bias_path(audit, bias):
    w = np.asarray(audit["payload_fraction"])
    retained = np.asarray(audit["retained_fraction"])
    lateral = np.asarray(audit["lateral_rad"])
    if (w.shape!=retained.shape or w.ndim!=1 or len(w)<14 or lateral.shape!=(7,)
            or not np.all(np.isfinite(lateral)) or not np.all(retained>=w)
            or any(v[0]!=1 or v[-1]!=0 or not np.all(np.diff(v)<=0) for v in (w,retained))):
        raise Rejected("inconsistent payload path")
    return (w[:,None]*bias+(retained-w)[:,None]*lateral)[1:]


def measured_pad_origins(checker,q):
    fk=checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    return np.array([fk.get_link_pose(fk.get_link_names().index(side+"_gripper_finger_link"))
                     .to_transformation_matrix()[:3,3] for side in ("r","l")])


def pad_feedback_direction(checker):
    fk = checker.pp.pinocchio_model
    axes = []
    for side, joint in zip(("l","r"), checker.jaws, strict=True):
        link = fk.get_link_names().index(side+"_gripper_finger_link")
        q = checker.start.copy()
        fk.compute_forward_kinematics(q)
        start = fk.get_link_pose(link).to_transformation_matrix()[:3,3].copy()
        q[joint] += .001
        fk.compute_forward_kinematics(q)
        axes.append((fk.get_link_pose(link).to_transformation_matrix()[:3,3]-start)/.001)
    if not (abs(np.linalg.norm(axes[0])-1)<.001 and np.linalg.norm(axes[0]+axes[1])<.001):
        raise Rejected("unexpected opening axis")
    return solve_palm_translation(checker,axes[0]*.0006,joint_step_max=.005)/.0006


def check_pad_motion(checker, observed, actual, drive, change, limits, prior, sample):
    from wine_landing29 import separating_pad_load
    for origin in (actual[checker.indices],drive):
        route = origin+change[None,:]
        if (not np.all((route>=limits[:,0]) & (route<=limits[:,1])) or
                checker.shelf_arm_frames.audit(origin,route)["status"]!="shelf_arm_frames_passed"):
            raise Rejected("pad feedback outside joint or shelf bounds")
    # Test both pads at their last measured separation, before counting on any opening.
    for fraction in (0.,.5,1.):
        probe = actual.copy()
        probe[checker.indices] += change*fraction
        checker.place(observed,probe)
        hits = contact_depths(checker.world)
        sample.setdefault("contacts",[]).append(dict(fraction=fraction,
            depth_m=[[*pair,float(depth),None if prior is None else prior.get(pair)]
                     for pair,depth in hits.items()]))
        prior = separating_pad_load(prior,hits,checker.label)
    return prior


def release_bias_fraction(bias, measured, start, retained, dt, free_ticks):
    """Shed only the measured load component along the original drive offset."""
    b, pos, ref = (np.asarray(x, float) for x in (bias, measured, start))
    if (any(x.shape != (7,) or not np.isfinite(x).all() for x in (b,pos,ref))
            or not 0 <= retained <= 1 or not 0 < dt <= .1 or free_ticks < 0):
        raise Rejected("invalid seated encoder feedback")
    peak=float(np.max(abs(b)))
    if peak < 1e-8:
        return 0.
    # With the load gone, complete the transition to the unloaded retreat path.
    drift=float((pos-ref) @ b / (b @ b))
    requested = 0. if free_ticks >= 20 else retained - .65*max(0.,drift-.00006/peak)
    return max(0.,retained-.007*dt/peak,requested)


def seated_bias_schedule(drives, jaws, bias, dt):
    # Fade only the drive residual, keeping the physical reference at the seated pose.
    weights = payload_fraction(drives,jaws,bias,dt,delayed=True)
    if not (weights[0]==1 and np.all(np.diff(weights)<=0) and weights[-1]==0):
        raise Rejected("invalid seated bias schedule")
    return weights[1:,None]*np.asarray(bias)


def lead_vertical_transfer(weights,dt,*,before_open=False):
    """Shift a fraction or all of the vertical compensation ahead of jaw motion."""
    w=np.asarray(weights,float)
    if (abs(dt-.05)>1e-7 or not np.isfinite(dt) or w.ndim!=1 or len(w)<2 or
            w[0]!=1 or w[-1]!=0 or not np.all(np.diff(w)<=0)):
        raise Rejected("invalid transfer prefix")
    if before_open:
        # Quintic ramp at <=1% per command, then hold for half a second.
        x=np.linspace(0.,1.,191)
        return np.r_[1-x**3*(10-15*x+6*x*x),np.zeros(10+len(w)-1)]
    return np.r_[np.linspace(1.,.7,31),.7*w[1:]]


def vertical_drive_offsets(xml, labels, initial_rl, start, bias, drives, dt, restore, *, reduced_state=None, lead=False, before_open=False):
    import xml.etree.ElementTree as et
    from audit_seated_release import reference_frames
    from can_pad_feedback import vertical_schedule
    joints = {j.get("name"):j for j in et.parse(xml).findall("joint")}
    def fk(arm):
        state = dict(arm_rad=arm,jaws_m=initial_rl)
        return reference_frames(joints,labels,state)["gripper_link"]
    weights = payload_fraction(drives,initial_rl,bias,dt,delayed=True,reduced_state=reduced_state)[:len(drives)]
    prefix=0
    if before_open and not lead:
        raise Rejected("vertical preload requires transfer prefix")
    if lead:
        if reduced_state is None:
            raise Rejected("transfer prefix requires confirmed 9 N seat")
        weights=lead_vertical_transfer(weights,dt,before_open=before_open)
        prefix=len(weights)-len(drives)
    try:
        route,stats = vertical_schedule(fk,start,bias,weights,dt,restore)
    except ValueError as exc:
        raise Rejected(str(exc)) from exc
    stats.update(hold_steps=prefix,hold_drop_m=float(1-weights[prefix])*stats["height_m"])
    return route[1:],stats


def screened_retreat_options(row):
    # The preview returns immediately on the first collision-checked route.
    candidates=row.get("retreat_candidates",[])
    if not candidates or candidates[-1].get("release_status")!="grounded_release_geometry_checked":
        raise Rejected("missing approved open-hand route")
    chosen=candidates[-1]
    keys=("lateral_m","lift_m","yaw_deg")
    if any(key not in chosen or not np.isfinite(chosen[key]) for key in keys):
        raise Rejected("invalid open-hand route parameters")
    return {key:float(chosen[key]) for key in keys}


def paired_hover_bias(prior, live):
    """Compare encoder plateaus at the same loaded pose, without object truth."""
    def plateau(rows):
        command=np.asarray([s["commanded_rad"] for s in rows[-8:]],float)
        actual=np.asarray([s["measured_rad"] for s in rows[-8:]],float)
        forces=np.asarray([[s[k]["force_n"] for k in ("left","right")] for s in rows[-8:]],float)
        if (command.shape!=(8,7) or actual.shape!=command.shape
                or not np.all(np.isfinite([command,actual]))
                or not np.all((forces>=.35)&(forces<=50))
                or np.max(np.ptp(command,axis=0))>1e-7 or np.max(np.ptp(actual,axis=0))>.0003
                or np.max(abs(command-actual))>.025):
            raise Rejected("unverified loaded hover plateau")
        return command[-1], command-actual, forces
    ref,old,old_load=plateau(prior)
    end,new,new_load=plateau(live)
    if (np.max(abs(ref-end))>.0005 or np.max(abs(old-new))>.0005
            or np.max(abs(old_load-new_load))>1.):
        raise Rejected("loaded hover not reproduced")
    return np.median(new,axis=0).tolist()


def matched_turn_bias(reference,live):
    """Reproduce a reviewed dry sweep before using its loaded start for reentry."""
    from full_shelf_temporal_track import verified_turn_views
    status=live.get("final_wrist",{}).get("status")
    confirmed=(status=="wrist_pose_confirmed_against_offsets")
    if reference.get("stereo_required"):
        confirmed=status=="wrist_pose_ambiguous" and verified_turn_views(live.get("fused_turn",{}))
    trim=np.asarray(reference["turn_trim_rad"])
    if (trim.shape!=(7,) or not np.isfinite(trim).all() or np.max(abs(trim))>.00445
            or not np.array_equal(trim,live.get("turn_trim_rad"))
            or live.get("leg")!=reference["leg"] or live.get("dwell_ticks")!=20
            or not confirmed
            or not live.get("center_error_m",np.inf)<=.005):
        raise Rejected("turn trim or endpoint differs from reviewed trajectory")
    bias=paired_hover_bias(reference["trace"],live["trace"])
    if np.max(np.abs(bias))>.009:
        raise Rejected("unverified loaded turn bias")
    return bias


def check_loaded_return_plateau(trace,reference):
    """Compare the live endpoint to the loaded path used in the measured sweep."""
    reference=np.asarray(reference,float)
    if reference.shape!=(7,) or not np.max(abs(reference))<=.009:
        raise Rejected("invalid turn load reference")
    bias=np.asarray(paired_hover_bias(trace,trace))
    tail=np.asarray([np.subtract(s["commanded_rad"],s["measured_rad"]) for s in trace[-8:]])
    if not np.max(abs(tail))<=.009 or not np.max(abs(tail-reference))<=.005:
        raise Rejected("return deviates from calibrated loaded path")
    return bias.tolist()


def stationary_load_bias(trace,reference):
    """Calibrate from an encoder plateau, not from ground-truth object poses."""
    command=np.asarray([x["commanded_rad"] for x in trace[-8:]])
    actual=np.asarray([x["measured_rad"] for x in trace[-8:]])
    reference=np.asarray(reference)
    if (command.shape!=(8,7) or actual.shape!=command.shape or reference.shape!=(7,)
            or not np.isfinite(np.vstack((command,actual,reference))).all()
            or np.max(np.ptp(command,axis=0))>1e-7 or np.max(np.ptp(actual,axis=0))>.0003):
        raise Rejected("loaded arm has not settled")
    bias=command-actual
    if (np.max(abs(reference))>.005 or np.max(abs(bias-reference))>.005
            or np.max(abs(bias))>.025):
        raise Rejected("loaded arm drifted from the verified approach")
    return np.median(bias,axis=0).tolist()


def loaded_tracking_ok(bias,reference=None):
    if reference is None:
        return np.max(abs(bias))<=.005
    return (np.max(abs(bias))<=.025 and np.max(abs(bias-np.asarray(reference)))<=.005)


def supported_open_exit(guard, frame, target, planner, observed, grip, mesh, model, nominal,
                        before, out, report, *, full_exit=False):
    from wine_landing29 import home_from_views, contact_conditioned_screen
    from screen_roll_release96 import near_upright_settling_samples, outward_retreat_ik
    from recovery_acceptance import full_shelf_release_score, placement_bounds
    if (report.get("status") != "held_support_visually_verified" or not report.get("home")
            or not guard.held() or guard.support_ticks < 40 or guard.water_load_cap != 50):
        raise Rejected("opening needs verified grounded handoff at original depth")
    if full_exit:
        from supported_center import can_home
        if hasattr(guard,"side_comparison") or hasattr(guard,"deck_comparison"):
            raise Rejected("comparison credit forbidden for upright release")
        if report.get("shape_release") and not report.get("contact_barrel"):
            from shape_skill import profile_home_views
            bounds=home_from_views(profile_home_views(before),nominal,model,placement=True)
        else:
            bounds=can_home(before,nominal,model,report)
    elif report.get("contact_barrel"):
        from supported_center import can_home
        bounds=can_home(before,nominal,model,report)
    elif report.get("can_land_sha"):
        bounds = placement_bounds(np.median(report["coffee_home_reference"]["xy_m"], axis=0))
    else:
        bounds = home_from_views(before, nominal, model, placement=True)
    cell = guard.shelf_arm_frames.cell
    protocol = dict(physics_hz=float(guard.env.sim_freq), lane_x=[float(cell.x_min),float(cell.x_max)])
    guard.placement_vertices = np.asarray(mesh.vertices).copy()
    audit = report["unload"] = dict(bounds=bounds, trace=[], withdraw_commands=0, protocol=protocol)
    report["status"] = "opening_guarded_stop"
    if not all(lo <= pos <= hi for (lo,hi),pos in zip(bounds,observed[:2,3],strict=True)):
        raise Rejected("supported visual pose outside original lateral or depth band")
    row = checked_landing_row(report["live_landing"])
    hold = guard.hold
    checker = SharedExitCheck(hold.env, target, frame, planner)
    checker.shelf_arm_frames = guard.shelf_arm_frames
    q = checker.start.copy()
    start = q[checker.indices]
    last = np.asarray(report["descent"]["trace"][-1]["commanded_rad"])
    bias = last-start
    if not loaded_tracking_ok(bias,report.get("load_bias_rad")):
        raise Rejected("unsupported descent tracking residual")
    dt = float(hold.env.control_timestep)
    archived = np.asarray(row["release"]["opening_jaws_m"])
    reference = np.repeat(archived.mean(axis=1,keepdims=True),2,axis=1)
    slow = report.get("can_land_sha")==COFFEE_SUPPORT_SHA
    ramp = report.get("payload_proof")==LOAD_RAMP_SHA
    can_slow=os.environ.get("CAN_FINE_UNLOAD")=="1"
    if can_slow and (slow or ramp or not full_exit or not os.environ.get("CAN_LOAD_REFERENCE")
                     or os.environ.get("CAN_MIDPOINT_SERVO")!="1"):
        raise Rejected("fine can release requires centered comparison")
    drives, coupled, shifted = release_envelope(grip, q[checker.jaws], reference, dt,
                                                 slow_unload=slow or can_slow,delayed=ramp)
    if can_slow:
        audit["can_fine_unload"]=dict(subdivision=4,drive_count=len(drives)-1)
    if slow:
        audit["slow_unload"] = dict(subdivision=4,dt_s=dt,drive_count=len(drives)-1)
    opened = q.copy()
    opened[checker.jaws] = reference[-1]
    checker.place(observed, opened)
    if full_exit:
        from shelf_arm_frames import measured_exit
        from screen_roll_release96 import full_outward_ik
        choice=(row.get("retreat_candidates") or [{}])[-1]
        if not choice.get("checks") or not choice["checks"][-1]["clear"]:
            raise Rejected("missing full exit preview")
        audit["lateral_m"]=choice["lateral_m"]
        retreat=full_outward_ik(checker,observed,opened,choice["lateral_m"],audit.setdefault("exit_checks",[]),
                                split=choice.get("split",False))
    elif report.get("contact_barrel"):
        options=screened_retreat_options(row)
        audit["retreat_offsets"]=options
        retreat=outward_retreat_ik(checker,observed,opened,distance_m=.025,**options)
    else:
        retreat = outward_retreat_ik(checker, observed, opened, distance_m=.025)
    if ramp and (report.get("lower_sha")!=GAP_CENTER_SHA or report["home"].get("trim_proof")!=YOGURT_TRIM_SHA
                 or report["home"].get("hover_confirmation")!="paired_head_depth_and_wrist"
                 or "home_trim" in report or "solver_diagnostic" in report
                 or report["descent"].get("extra_half_step_diagnostic")
                 or any(os.environ.get(k) for k in ("YOGURT_GROUNDED_TRANSFER","YOGURT_SPRING_RELEASE",
                                                    "YOGURT_RELEASE_PRECISION_DIAGNOSTIC"))):
        raise Rejected("payload proof requires isolated original seat")
    encoder_unload = bool(report.get("contact_three_view") and os.environ.get("CONTACT_ENCODER_UNLOAD")=="1")
    commands = return_commands(last,retreat+bias,dt,unloaded_exit=encoder_unload)
    if encoder_unload:
        audit["withdraw_planned_commands"]=len(commands)
        audit["withdraw_tracking"]=[]
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    paths = []
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        variant = observed.copy()
        variant[:2,3] += np.array([dx,dy])*.001
        paths.append(near_upright_settling_samples(variant,model.support_points(96)))
    for name, origin, route in (("measured",start,commands-bias),("drive",last,commands)):
        lane = audit[name] = guard.shelf_arm_frames.audit(origin,route)
        if lane["status"] != "shelf_arm_frames_passed" or not np.all((route>=limits[:,0]) & (route<=limits[:,1])):
            raise Rejected("withdrawal fails frame or joint limits")
        for poses in paths:
            checker.place(poses[0],opened)
            verify_sweep(checker.world,origin,route,{})
    live_bilateral = bool(report.get("contact_barrel") and guard.held())
    proof = audit["opening_geometry"] = contact_conditioned_screen(
        checker,q,paths,reference[-1],retreat,mesh,-.25117233395576477,float(nominal[0,2]+.004),
        live_bilateral=live_bilateral)
    if proof["status"] != "grounded_release_geometry_checked":
        raise Rejected(proof.get("reason","unsupported release path"))
    from wine_landing29 import separating_pad_load, pad_start
    for envelope in (coupled,shifted):
        previous = pad_start(checker.label, live_bilateral)
        for jaws in np.unique(envelope,axis=0):
            sample = q.copy()
            sample[checker.jaws] = jaws
            checker.place(observed,sample)
            previous = separating_pad_load(previous,contact_depths(checker.world),checker.label)
        if previous:
            raise Rejected("live coupled opening cannot clear bottle")
    feedback = full_exit and os.environ.get("CAN_PAD_FEEDBACK")=="1"
    if feedback:
        from can_pad_feedback import correction, encoder_rl, verify_mapping
        if ramp or slow or not report.get("seat_sha256") or abs(dt-.05)>1e-7:
            raise Rejected("feedback requires verified seat and standard opening")
        names = [j.name for j in checker.b.agent.robot.get_active_joints()][4:]
        try:
            verify_mapping(names,hold.labels[4:11],checker.indices,checker.jaws)
        except ValueError as exc:
            raise Rejected(str(exc)) from exc
        direction = pad_feedback_direction(checker)
        labels = hold.labels[11:13]
        initial_rl = q[checker.jaws][::-1]
        if not np.allclose(initial_rl,encoder_rl(labels,hold.joints_now()[11:13]),atol=1e-7,rtol=0):
            raise Rejected("inconsistent pad encoders")
        dx, prior, previous_drive = 0., None, last
        audit["pad_feedback"] = dict(direction=direction.tolist(),samples=[])
    vertical_only = feedback and os.environ.get("CAN_VERTICAL_ONLY")=="1"
    project_pad = vertical_only and os.environ.get("CAN_PROJECT_PAD")=="1"
    midpoint_feedback=project_pad and os.environ.get("CAN_MIDPOINT_SERVO")=="1"
    if midpoint_feedback:
        from can_pad_feedback import pad_drift
        reference_pads=measured_pad_origins(checker,q)
    if project_pad and not os.environ.get("CAN_LOAD_REFERENCE"):
        raise Rejected("projected commands require diagnostic load comparison")
    return_steps = 160 if vertical_only else PAYLOAD_RETURN_STEPS if ramp or feedback else 12
    values = np.r_[drives[1:],np.repeat(drives[-1],return_steps)]
    arm_path = np.repeat(last[None],len(values),axis=0)
    seated = vertical_only or (feedback and os.environ.get("CAN_SEATED_BIAS")=="1")
    if seated:
        if vertical_only:
            reduced_state=None
            if os.environ.get("CAN_REDUCED_PRELOAD")=="1":
                if not project_pad or os.environ.get("CAN_HOVER_CENTER")!="1":
                    raise Rejected("missing centered diagnostic preload")
                reduced_state=report["descent"]["settled_state"]
            lead=os.environ.get("CAN_TRANSFER_FIRST")=="1"
            seated_offsets,meta = vertical_drive_offsets(out.parent/"fetch_basket_lift800.urdf",
                hold.labels[4:11],initial_rl,start,bias,drives,dt,return_steps,reduced_state=reduced_state,lead=lead,
                before_open=os.environ.get("CAN_SEAT_BEFORE_OPEN")=="1")
            if lead:
                values=np.r_[np.repeat(drives[0],meta["hold_steps"]),values]
                arm_path=np.repeat(last[None],len(values),axis=0)
            audit["pad_feedback"]["vertical"] = meta
            if not np.all((start+seated_offsets>=limits[:,0]) & (start+seated_offsets<=limits[:,1])):
                raise Rejected("vertical bias outside arm limits")
        else:
            seated_offsets = seated_bias_schedule(drives,q[checker.jaws],bias,dt)
        if len(seated_offsets)!=len(values):
            raise Rejected("incomplete seated bias schedule")
        audit["pad_feedback"]["seated_bias_rad"] = bias.tolist()
        # Use the already screened, unloaded withdrawal starting at the encoder reference.
        commands = commands-bias
        previous_jaws = hold.joints_now()[11:13].copy()
    transfer = (report.get("lower_sha")==GAP_CENTER_SHA
                and report.get("home",{}).get("trim_proof")==YOGURT_TRIM_SHA
                and report["home"].get("hover_confirmation")=="paired_head_depth_and_wrist"
                and os.environ.get("YOGURT_GROUNDED_TRANSFER")=="1")
    if transfer and ("solver_diagnostic" in report or report["descent"].get("extra_half_step_diagnostic")):
        raise Rejected("weight transfer requires baseline solver and descent")
    if report.get("can_land_sha")==COFFEE_SUPPORT_SHA or transfer or ramp:
        audit["centering"] = {}
        arm_path = centered_unload_path(checker,observed,drives,dt,last,audit["centering"],
                                        grounded_transfer=transfer,load_ramp=ramp)
    if ramp:
        offsets = payload_bias_path(audit["centering"],bias)
        # Feedforward is a drive adjustment, not part of the physical tracking target.
        physical_path = start + np.asarray(audit["centering"]["offset_m"])[1:,None]*np.asarray(
            audit["centering"]["delta_rad"])/.0006
        drive_offsets = arm_path-physical_path
        if not np.max(abs(np.diff(np.vstack((bias,drive_offsets)),axis=0)))<=.002*dt:
            raise Rejected("corrected drive slew exceeded")
        if len(offsets)!=len(values) or not np.max(abs(arm_path[-1]-start))<=1e-9:
            raise Rejected("payload route does not meet unloaded retreat")
        # The measured lane and unloaded retreat were screened separately above.
        commands = commands-bias
        previous_jaws = q[checker.jaws].copy()
    coupled_ramp = ramp and os.environ.get("YOGURT_PAYLOAD_SPRING")=="1"
    spring = coupled_ramp or os.environ.get("YOGURT_SPRING_RELEASE")=="1"
    if spring:
        if not (transfer or coupled_ramp) or "home_trim" in report or os.environ.get("YOGURT_RELEASE_PRECISION_DIAGNOSTIC"):
            raise Rejected("spring probe requires original calibrated transfer")
        indices = spring_release_indices(drives,q[checker.jaws],arm_path,dt,
                                         payload_offsets=drive_offsets if coupled_ramp else None,loaded_start=last,delayed=ramp)
        if coupled_ramp and not np.max(abs(drive_offsets[indices[0]]-bias))<=.002*dt:
            raise Rejected("payload initial bias slew exceeded")
        audit["drive_indices"] = indices.tolist()
        audit["executed_indices"] = []
        previous_jaws = q[checker.jaws].copy()
    guard.unload_start = matrix(target).copy()
    if report.get("contact_three_view"):
        guard.physical_seat=True
        guard.seat_gap_ticks=0
    guard.unload_limits = guard.previous_pad_impulses.copy()
    guard.remaining_pads = guard.fingers.copy()
    guard.free_ticks = 0
    if full_exit and os.environ.get("CAN_LOAD_REFERENCE"):
        from can_load_comparison import Comparison, reference
        if not vertical_only or not out.name.endswith("_tip") or guard.support_ticks<40:
            raise Rejected("load comparison requires verified upright vertical seat")
        case = out.name[:-4]
        try:
            baseline = reference(os.environ["CAN_LOAD_REFERENCE"],case,
                                 edge_probe=os.environ.get("CAN_EDGE_PROBE")=="1" or
                                 getattr(guard,"aisle_edge_probe",False))
            guard.can_comparison = Comparison(baseline,guard.seat_history,
                                              report.setdefault("can_comparison",{}))
        except (KeyError,ValueError) as exc:
            raise Rejected(str(exc)) from exc
    guard.phase = "release"
    if encoder_unload:
        if (feedback or seated or ramp or spring or "centering" in audit
                or (full_exit and not (report.get("compound_transfer") or report.get("shape_release")))):
            raise Rejected("encoder release requires isolated seated trial")
        retained=1.
        prior_drive=last.copy()
        audit["unload_bias_rad"]=bias.tolist()
        commands=commands-bias
    if os.environ.get("YOGURT_STATIC_COMPARISON")=="1":
        if (not coupled_ramp or guard.support_ticks<5 or guard.env.sim_freq!=100
                or abs(guard.load_body.mass-.31524)>.00001 or guard.load_body.disable_gravity
                or abs(guard.env.scene.px.get_config().gravity[2]+9.81)>.001):
            raise Rejected("static comparison requires calibrated seated yogurt")
        guard.deck_comparison = report["deck_comparison"] = dict(
            diagnostic_only=True,legacy_exceedances=0,baseline="deckIdle29.Xgjn6eSk")
    if os.environ.get("YOGURT_RELEASE_PRECISION_DIAGNOSTIC") == "1":
        from sapien.physx import PhysxRigidDynamicComponent
        if report.get("lower_sha") != GAP_CENTER_SHA or report["descent"].get("seating_end_step") != 125:
            raise Rejected("precision comparison requires matched seated prefix")
        report["status"] = "solver_diagnostic_interrupted"
        report["solver_diagnostic"] = {}
        release_precision_probe(target._objs[0].find_component_by_type(PhysxRigidDynamicComponent),
                                report["solver_diagnostic"])
    try:
        if len(values)!=len(arm_path):
            raise Rejected("inconsistent release length")
        tracking_error = 0.
        current = -1
        while current+1<len(values):
            if spring:
                goal = int(indices[np.searchsorted(indices,current+1)])
                current = next_release_index(current+1,goal+1,tracking_error)-1
                audit["executed_indices"].append(current)
            else:
                current += 1
            value,command = values[current],arm_path[current]
            if encoder_unload:
                measured=hold.joints_now()[4:11]
                retained=release_bias_fraction(bias,measured,start,retained,dt,guard.free_ticks)
                command=start+retained*bias
                if (not np.all((command>=limits[:,0]) & (command<=limits[:,1]))
                        or guard.shelf_arm_frames.audit(prior_drive,command[None,:])["status"]!="shelf_arm_frames_passed"):
                    raise Rejected("encoder release outside screened joint or lane bounds")
                prior_drive=command.copy()
            i = len(audit["trace"])
            audit["attempted_drive"] = dict(index=i+1,grip=float(value))
            if current>=len(values)-return_steps and (guard.held() or guard.free_ticks<20) and ("centering" in audit or feedback):
                raise Rejected("no pad clearance before restoring wrist")
            if feedback:
                state = hold.joints_now()
                actual = q.copy()
                actual[checker.indices] = state[4:11]
                try:
                    rl = encoder_rl(labels,state[11:13])
                    actual[checker.jaws] = rl[::-1]
                    projection = {} if project_pad else None
                    if project_pad:
                        audit["attempted_drive"]["projection"] = projection
                    restoring=current>=len(values)-return_steps
                    drift=None
                    if midpoint_feedback and not restoring and guard.free_ticks<20:
                        drift=pad_drift(reference_pads,measured_pad_origins(checker,actual))
                    if midpoint_feedback and guard.free_ticks>=20 and not restoring:
                        drift=0.
                    next_dx = correction(initial_rl,rl,dx,dt,restoring,
                                         projection=projection,drift=drift)
                    if (midpoint_feedback and vertical_only and not restoring and
                            os.environ.get("CAN_SHARED_SLEW")=="1"):
                        from can_pad_feedback import shared_slew
                        base_delta=start+seated_offsets[current]+direction*dx-previous_drive
                        requested=next_dx
                        next_dx=shared_slew(base_delta,direction,dx,requested,dt)
                        projection.update(before_slew_m=requested, slew_limited=next_dx!=requested)
                except ValueError as exc:
                    raise Rejected(str(exc)) from exc
                command = last+direction*next_dx
                if seated:
                    command = start+seated_offsets[current]+direction*next_dx
                    if not np.max(abs(command-previous_drive)) <= .002*dt:
                        raise Rejected("seated drive correction slew exceeded")
                audit["pad_feedback"]["samples"].append(dict(index=i+1,shift_m=next_dx,
                                                             jaws_rl_m=rl.tolist(), **(projection or {})))
                prior = check_pad_motion(checker,observed,actual,previous_drive,command-previous_drive,
                                         limits,prior,audit["pad_feedback"]["samples"][-1])
                dx, previous_drive = next_dx, command
            if ramp:
                guard.pad_floor = audit["centering"]["encoder_floors_m"][current+1]
                if guard.pad_floor is not None:
                    require_pad_floor(hold.joints_now()[11:13],guard.pad_floor)
            guard.step(command,float(value))
            state = hold.joints_now()
            audit["trace"].append(dict(grip=float(value),jaws_m=state[11:13].tolist(),
                                       arm_rad=state[4:11].tolist(),command_rad=command.tolist(),
                                       free_ticks=guard.free_ticks,**guard.finger_readback()))
            tolerance = .0002 if "centering" in audit else .005
            if spring or ramp or seated:
                change = float(np.max(abs(state[11:13]-previous_jaws)))
                audit["trace"][-1]["measured_jaw_step_m"] = change
                if not change<=.0016*dt+1e-10:
                    raise Rejected("jaw encoder exceeded release rate")
                previous_jaws = state[11:13].copy()
            expected_bias = offsets[current] if ramp else bias
            if seated:
                expected_bias = seated_offsets[current]
            desired = physical_path[current] if ramp else command-expected_bias
            if encoder_unload:
                desired=start
                audit["trace"][-1]["retained_bias"]=retained
            tracking_error = float(np.max(abs(state[4:11]-desired)))
            if ramp:
                audit["trace"][-1]["physical_reference_rad"] = desired.tolist()
                audit["trace"][-1]["drive_offset_rad"] = drive_offsets[current].tolist()
                audit["trace"][-1]["bias_rad"] = expected_bias.tolist()
            if spring or ramp:
                audit["trace"][-1]["tracking_error_rad"] = tracking_error
            if not tracking_error <= tolerance:
                raise Rejected("arm moved during opening")
        if feedback and abs(dx)>1e-10:
            raise Rejected("pad feedback did not return to the verified withdrawal path")
        if encoder_unload and retained!=0.:
            raise Rejected("residual seated bias before withdrawal")
        if guard.free_ticks < 20 or guard.held() or np.max(abs(state[11:13]-reference[-1])) > .001:
            raise Rejected("no independent support with opened fingers")
        capture(hold.env.get_obs(),out/"recipe_released.npz",include_right_head=True)
        guard.phase = "withdraw"
        for arm in commands:
            guard.step(arm,float(drives[-1]))
            audit["withdraw_commands"] += 1
            residual=hold.joints_now()[4:11]-arm+(0. if ramp or seated or encoder_unload else bias)
            if encoder_unload:
                audit["withdraw_tracking"].append(dict(command=arm.tolist(),error_rad=residual.tolist()))
            if not np.max(abs(residual)) <= .005:
                raise Rejected("arm error while withdrawing")
        if not np.max(abs(hold.joints_now()[4:11]-retreat[-1])) <= .001:
            raise Rejected("withdrawal endpoint not verified")
        if full_exit:
            # Use the same articulation order as SharedExitCheck, including non-arm joints.
            actual_q=as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
            audit["exit_q_rad"]=actual_q.tolist()
            audit["measured_exit"]=measured_exit(checker,actual_q)
            if not audit["measured_exit"]["clear"]:
                raise Rejected("actual open hand or arm did not clear shelf front")
        guard.withdrawal_verified = True
        guard.phase = "standing"
        for _ in range(int(np.ceil(1./dt))+1):
            guard.step(commands[-1],float(drives[-1]))
        score = full_shelf_release_score(guard.release_ticks,placement_xy_bounds_m=bounds,**protocol)
        if "can_comparison" in report:
            report.update(status="can_load_comparison_finished", diagnostic_score=score)
        elif "solver_diagnostic" in report:
            report.update(status="solver_diagnostic_finished", diagnostic_score=score)
        elif "deck_comparison" in report:
            report.update(status="deck_comparison_finished", diagnostic_score=score)
        else:
            report.update(status=score["status"], release_score=score)
    finally:
        capture(hold.env.get_obs(),out/"recipe_release_end.npz",include_right_head=True)


def stage_contact_check(views, fit, estimate, support, deck_z, audit):
    """Resolve axial symmetry only at sustained contact, never authorize release."""
    from wine_landing29 import measured_deck, release_floor_gate
    ticks = audit.get("hold_support_ticks", [])
    wrist = fit.get("wrist", {})
    nominal = wrist.get("nominal", {})
    if (len(ticks) < 12 or ticks[-1] < 40 or not np.all(np.diff(ticks[-12:]) > 0)
            or wrist.get("status") != "wrist_pose_ambiguous" or not nominal.get("passed")
            or not nominal["matching"] >= 120 or not fit["position_spread_mm"] <= .75
            or not fit["angle_spread_deg"] <= .5 or not fit["tilt_deg"] <= .25):
        raise Rejected("unsupported or ambiguous stage contact")
    alternatives = wrist["alternatives"]
    if {(e["axis"], e["offset_m"]) for e in alternatives} != {
            (i, dz) for i in range(3) for dz in (-.006, .006)}:
        raise Rejected("missing wrist offset evidence")
    for e in alternatives:
        if e["score"] is None or not nominal["score"] - e["score"] >= (0. if e["axis"] == 2 else 30.):
            raise Rejected("wrist contradicts contact pose")
    observed = np.asarray(fit["pose"])
    if (not np.linalg.norm(observed[:3,3] - estimate[:3,3]) <= .0005
            or not observed[:3,2] @ estimate[:3,2] >= np.cos(np.deg2rad(.5))):
        raise Rejected("inconsistent post-contact motion")
    planes = audit["visual_deck"] = measured_deck(views, observed[:2,3], deck_z)
    audit["contact_footprints"] = [release_floor_gate(p, support, -.25117233395576477, z)
                                   for p in (observed, estimate)
                                   for z in (deck_z, planes[0]["z_m"], planes[1]["z_m"])]


def verify_supported_pose(guard, frame, wrist_before, pose, mesh, colors, deck_z, audit, support, *, staging=False, coffee=None, gap_home=False, held_profile=None, seat_checker=None):
    from full_shelf_temporal_track import refine_sim_landing
    from wine_landing29 import release_floor_gate
    if guard.support_ticks < 40 or not guard.held():
        raise Rejected("no sustained bilateral support for visual check")
    from probe_simulation import landing_observation,level_observation
    native=audit.get("rest_native_stereo",False)
    sample=(level_observation if native else landing_observation)(guard.hold.env.get_obs())
    views = sensor_views(sample, np.linalg.inv(frame))
    if native:
        audit["native_shapes"]={k:list(views[k][0].shape) for k in ("right_head","wrist")}
        if not audit.get("contact_three_view") or audit["native_shapes"]!={"right_head":[512,512],"wrist":[256,256]}:
            raise Rejected("lost native rest stereo during seating")
    now = views["wrist"]
    estimate = now[3] @ np.linalg.solve(wrist_before, pose)
    if audit.get("contact_three_view"):
        from full_shelf_temporal_track import contact_triangulation
        audit["grounded_views"]={}
        fit=contact_triangulation(views,estimate,mesh,colors,audit["grounded_views"],
                                  **held_view_options(guard,audit.get("compound_transfer",False)))
    elif held_profile is not None:
        if staging or coffee is not None or gap_home or mesh is not None:
            raise Rejected("ambiguous supported profile source")
        fit=refine_sim_landing(now,estimate,held_profile,colors,fixed=views,mean_facets=True)
        if fit["status"]=="held_profile_consistent":
            from supported_center import landing_height_only
            corrected=landing_height_only(estimate,fit["pose"],audit)
            audit["ring_shift_xy_m"]=float(np.linalg.norm(np.asarray(fit["pose"])[:2,3]-pose[:2,3]))
            if not audit["ring_shift_xy_m"]<=.001:
                raise Rejected("ring estimate indicates lateral motion during descent")
            fit=dict(fit,raw_ring_pose=fit["pose"],pose=corrected.tolist())
    else:
        fit = refine_sim_landing(now, estimate, mesh, colors,
            fixed=views if coffee is not None or gap_home else None, mean_facets=audit.get("mean_facets",False))
    audit["supported_fit"]=fit
    if seat_checker is not None:
        from supported_center import verified_can_pose
        if held_profile is None or fit["status"]!="unresolved" or not guard.held():
            raise Rejected("unmatched supported can observation")
        observed=verified_can_pose(seat_checker,views,fit,estimate,held_profile,audit)
        audit["contact_confirmation"]="barrel_pads_three_view"
        fit=dict(fit,pose=observed.tolist())
    elif gap_home and fit["status"] != "held_profile_consistent":
        # Axial wrist symmetry requires measured shelf planes and both footprint estimates.
        stage_contact_check(views, fit, estimate, support, deck_z, audit)
        audit["contact_confirmation"] = "joint_fit_two_deck_planes"
    elif staging and fit["status"] != "held_profile_consistent":
        stage_contact_check(views, fit, estimate, support, deck_z, audit)
    elif coffee is not None and fit["status"] != "held_profile_consistent":
        from can_axis_sequence import grounded_can_witness
        from full_shelf_temporal_track import ring_profile
        preview,bounds,shift = coffee
        audit["grounded_witness"] = grounded_can_witness(
            views,fit,estimate,preview,ring_profile(mesh),support,deck_z,bounds,shift_wrist=shift)
    elif (fit["status"] != ("three_view_contact_pose" if audit.get("contact_three_view")
                           else "held_profile_consistent") or not fit["tilt_deg"] <= .25):
        raise Rejected("supported wrist view does not confirm a level bottle")
    observed = np.asarray(fit["pose"])
    audit["post_contact_shift_xy_m"] = float(np.linalg.norm(observed[:2,3]-pose[:2,3]))
    audit["vertical_gap_m"] = float(np.min(support.vertices @ observed[2,:3])+observed[2,3]-deck_z)
    if not audit["post_contact_shift_xy_m"] <= .001:
        raise Rejected("bottle moved sideways during descent")
    audit["support_geometry"] = release_floor_gate(observed, support, -.25117233395576477, deck_z)
    return observed


def seated_step_budget(nodes, drop_m, start, path, index):
    # Use only a remaining waypoint of the previously screened final descent segment.
    end = len(nodes)*6
    if not end-6 <= index < end-1 or len(path) != end+12:
        return False
    if not 0 < drop_m/float(end) <= .00005:
        return False
    delta = path[index+1]-path[index]
    return bool(np.max(abs(delta)) <= .0002 and np.max(abs(path[index+1]-start)) <= .02)


def finish_seating_segment(audit, i, node_count, ticks, peak_ns):
    # Only complete the final interpolation interval, never request a deeper IK target.
    return (i == 6*node_count-2 and audit.get("first_contact_step") == i-1
            and audit.get("seating_step") == i and ticks >= 6
            and 0 < peak_ns <= .002 and 0 < audit["nominal_increment_m"] <= .00005)


def complete_split_seat(audit, i, node_count, ticks, peak_ns):
    # Two half steps together must fit within a single original seating increment.
    first = audit.get("first_contact_step")
    return (audit.get("final_interval_subdivision") == 2 and first == i-1
            and audit.get("seating_step") == i and 6*node_count-6 <= first
            and i < 6*node_count-1 and ticks >= 6 and 0 < peak_ns <= .002
            and 0 < audit.get("nominal_increment_m",0)*2 <= .00005)


def split_final_descent(nodes):
    if nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) < 2 or not np.isfinite(nodes).all():
        raise Rejected("invalid final descent segment")
    return np.vstack((nodes[:-1], .5*(nodes[-2]+nodes[-1]), nodes[-1]))


def gentle_seat_tail(path, count, drop, dt):
    """Replace four stationary samples by a bounded continuation of the last descent tangent."""
    end=6*count
    if (count<2 or path.shape!=(end+12,7) or not np.isfinite(path).all()
            or not abs(dt-.05)<1e-7 or not .00003<=drop/end<=.00005
            or not np.all(path[end:]==path[end-1])):
        raise Rejected("unverified descent hold segment")
    step=(path[end-1]-path[end-2])*(.000015*end/drop)
    out=path.copy()
    out[end:]+=np.minimum(np.arange(1,13),4)[:,None]*step
    if not (0<np.max(abs(step))<=.0001 and np.max(abs(np.diff(out[end-3:],n=2,axis=0)))<=.25*dt**2):
        raise Rejected("seat tangent outside rate bounds")
    return out


def verify_descent_paths(guard,checker,pose,last,start,path,bias,audit):
    from carry_check import contact_depths
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    allowed = {tuple(sorted((name,checker.label))) for name,_ in checker.scene.obstacles if "mixed_shelf" in name}
    for tag, origin, route in (("drive",last,path), ("measured",start,path-bias)):
        lane = audit[tag+"_lane"] = guard.shelf_arm_frames.audit(origin, route)
        if (not np.isfinite(route).all() or lane["status"] != "shelf_arm_frames_passed" or np.any(route<limits[:,0])
                or np.any(route>limits[:,1])):
            raise Rejected("descent outside arm envelope")
        q = checker.start.copy()
        q[checker.indices] = origin
        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            variant = pose.copy()
            variant[:2,3] += np.array([dx,dy])*.001
            checker.place(variant,q,attach=True)
            for i, arm in enumerate(route):
                checker.world.set_qpos_all(arm)
                hits = contact_depths(checker.world)
                if any(pair not in allowed or depth > .0004 or i < len(route)-31 for pair,depth in hits.items()):
                    audit["blocked"]=dict(route=tag,step=i,offset_mm=[dx,dy],
                                          contacts=[dict(pair=k,depth_m=float(v)) for k,v in hits.items()])
                    raise Rejected("descent sweep hit obstacle or premature support")


def lower_to_contact(guard, checker, pose, grip, frame, out, report, mesh, colors, deck_z, support, *, held_profile=None):
    row = checked_landing_row(report["live_landing"],stage_only=report.get("temporary_only",False))
    hold = guard.hold
    start = checker.start[checker.indices]
    last = np.asarray((report.get("home") or report["level"])["trace"][-1]["commanded_rad"])
    if "home_trim" in report:
        last = np.asarray(report["home_trim"]["trace"][-1]["commanded_rad"])
    bias = last - start
    if not loaded_tracking_ok(bias,report.get("load_bias_rad")) or not guard.held() or guard.deck_clear_substeps < 40:
        raise Rejected("unsettled grip before descent")
    nodes = np.asarray(row["lowering_arm_rad"])
    split = (report.get("lower_sha") == GAP_CENTER_SHA
             and report.get("home",{}).get("trim_proof") == YOGURT_TRIM_SHA
             and report["home"].get("hover_confirmation") == "paired_head_depth_and_wrist")
    original_count = len(nodes)
    if split:
        nodes = split_final_descent(nodes)
    path = return_commands(last, nodes+bias, float(hold.env.control_timestep))
    audit = report["descent"] = dict(trace=[], release_commands=0)
    if report.get("rest_native_stereo"):
        audit["rest_native_stereo"]=True
    if report.get("contact_three_view"):
        audit["contact_three_view"]=True
        audit["compound_transfer"]=pooled_barrel_views(report)
    gentle = os.environ.get("CAN_GENTLE_SEAT")=="1"
    if gentle:
        if split or held_profile is None or os.environ.get("CAN_HOVER_CENTER")!="1":
            raise Rejected("gentle seat requires centered can")
        path=gentle_seat_tail(path,len(nodes),row["drop_m"],float(hold.env.control_timestep))
        audit["gentle_tail"]=dict(first=6*len(nodes),increments=4,nominal_step_m=.000015)
    if split:
        audit["final_interval_subdivision"] = 2
        audit["extra_half_step_diagnostic"] = os.environ.get("YOGURT_EXTRA_HALF_STEP_DIAGNOSTIC") == "1"
    report["status"] = "descent_guarded_stop"
    verify_descent_paths(guard,checker,pose,last,start,path,bias,audit)
    wrist_before = sensor_views(hold.env.get_obs(), np.linalg.inv(frame))["wrist"][3].copy()
    guard.phase = "lower"
    centered = (report.get("lower_sha") == GAP_CENTER_SHA
                and report.get("home",{}).get("proof") == GAP_CENTER_SHA
                and report["home"].get("hover_confirmation") == "paired_head_depth_and_wrist"
                and not report.get("temporary_only"))
    if centered:
        guard.raw_support_audit = True
        from sapien.physx import PhysxRigidDynamicComponent
        body = guard.load_body = guard.target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
        report["vertical_reference_audit_only"] = dict(
            mass_kg=float(body.mass), initial_vz=float(body.linear_velocity[2]),
            gravity_z=0. if body.disable_gravity else float(guard.env.scene.px.get_config().gravity[2]),
            sim_hz=float(guard.env.sim_freq))
    if report.get("can_land_sha") or centered:
        guard.deck_audit_geometry = np.asarray(support.vertices).copy(), float(deck_z)
    guard.support_ticks = 0
    guard.deck_window = False
    guard.deck_impulse = 0.
    try:
        for i, arm in enumerate(path):
            guard.deck_window = i >= len(path)-31
            guard.step(arm, grip)
            measured = hold.joints_now()[4:11]
            audit["trace"].append(dict(step=i, ticks=guard.support_ticks, impulse_ns=guard.deck_impulse,
                                       measured_rad=measured.tolist(), commanded_rad=arm.tolist(),
                                       motion=guard.lift_measurement, **guard.finger_readback()))
            if not guard.held() or not np.max(abs(measured-(arm-bias))) <= .005:
                raise Rejected("lost measured tracking while lowering")
            if guard.deck_impulse:
                if gentle and 6*len(nodes)-1<=i<6*len(nodes)+3:
                    tail=audit["gentle_tail"]
                    first=tail.setdefault("contact",i)
                    if (guard.support_ticks>=1+5*(i-first) and guard.deck_impulse<=.0015
                            and guard.held()):
                        tail["continue_after"]=i
                        continue
                if (centered and "first_contact_step" not in audit and guard.support_ticks > 0
                        and guard.deck_impulse <= .0015
                        and seated_step_budget(nodes,row["drop_m"],last,path,i)):
                    audit.update(first_contact_step=i, seating_step=i+1,
                                 nominal_increment_m=row["drop_m"]/(6*original_count*(2 if split else 1)))
                    continue
                finish = complete_split_seat if audit.get("extra_half_step_diagnostic") else finish_seating_segment
                if (centered and finish(audit,i,len(nodes),guard.support_ticks,guard.deck_impulse)
                        and seated_step_budget(nodes,row["drop_m"],last,path,i)):
                    audit["seating_end_step"] = i+1
                    continue
                break
        if not guard.deck_impulse:
            raise Rejected("no support within verified descent")
        gap_home = (report.get("lower_sha") in GAP_HOMES
                    and report.get("home", {}).get("proof") == report["lower_sha"]
                    and report["home"].get("hover_confirmation") == "paired_head_depth_and_wrist"
                    and not report.get("temporary_only"))
        wait_for_deck_support(guard, arm, grip, bias, audit, continuous=gap_home)
        audit["mean_facets"] = gap_home and report["lower_sha"] == GAP_CENTER_SHA
        settled = hold.joints_now()
        audit["settled_state"] = dict(arm_rad=settled[4:11].tolist(),jaws_m=settled[11:13].tolist(),
                                      grip=float(grip),support_ticks=guard.support_ticks,
                                      **guard.finger_readback())
        report["status"] = "held_at_deck_contact"
        coffee = None
        if (report.get("can_land_sha")==COFFEE_SUPPORT_SHA and
                report["level"].get("paired_airborne",{}).get("status")=="paired_airborne_geometry_only"):
            coffee = (report["return_preview"],report["coffee_bounds"],report["air_trim"]["shift_wrist_m"])
        observed = verify_supported_pose(guard, frame, wrist_before, pose, mesh, colors, deck_z, audit, support,
                                         staging=bool(report.get("temporary_only")),coffee=coffee,gap_home=gap_home,
                                         held_profile=held_profile,
                                         seat_checker=checker if held_profile is not None and
                                         "seat_witness" in (getattr(guard,"second_proof",None) or {}) else None)
        if report.get("temporary_only"):
            from wine_landing29 import audit_coupled_opening
            state = checker.start.copy()
            state[checker.indices] = settled[4:11]
            state[checker.jaws] = settled[11:13]
            audit["offline_opening"] = audit_coupled_opening(
                checker,observed,state,grip,float(report["stage_open_stop_m"]),float(hold.env.control_timestep))
        report["status"] = "held_support_visually_verified"
        return observed
    finally:
        audit.update(support_ticks=guard.support_ticks, peak_ns=guard.deck_impulse,
                     pose_audit_only=np.linalg.solve(frame,matrix(guard.target)).tolist())
        capture(hold.env.get_obs(),out/"recipe_lower.npz",include_right_head=True)
        if audit.get("rest_native_stereo"):
            from probe_simulation import level_observation
            capture(level_observation(hold.env.get_obs()),out/"recipe_lower_detail.npz",include_right_head=True)


def wait_for_deck_support(guard, arm, grip, bias, audit, *, continuous=False):
    # Hold the first contact command. Never join contact runs across a gap.
    samples = audit["hold_support_ticks"] = []
    for _ in range(40):
        guard.step(arm, grip)
        if not guard.held() or not np.max(abs(guard.hold.joints_now()[4:11]-(arm-bias))) <= .005:
            raise Rejected("lost grip at support")
        samples.append(guard.support_ticks)
        if (len(samples) >= 12 and guard.support_ticks >= 40
                and (not continuous or np.all(np.diff(samples[-12:]) > 0))):
            return
    raise Rejected("deck contact did not persist")


def pad_follow_summary(rows):
    """Describe the measured range, without extrapolating to larger perturbations."""
    data = np.asarray(rows, dtype=float)
    if (data.ndim != 2 or data.shape[1] != 7 or len(data) < 2 or not np.isfinite(data).all()
            or not np.array_equal(data[:,0], np.arange(1,len(data)+1))
            or not np.isin(data[:,6], (0,1)).all()):
        raise Rejected("incomplete pad audit")
    center = 500 * (data[:,1] - data[:,2])
    bottle = 1000 * data[:,3]
    delta = bottle - center
    return dict(samples=len(data), bilateral_samples=int(data[:,6].sum()),
                pad_center_span_mm=float(np.ptp(center)), bottle_span_mm=float(np.ptp(bottle)),
                separation_span_mm=float(np.ptp(delta)),
                peak_relative_drift_mm=float(np.max(abs(delta-delta[0]))),
                jaw_width_span_mm=float(1000*np.ptp(data[:,1]+data[:,2])),
                min_n=data[:,4:6].min(axis=0).tolist(), max_n=data[:,4:6].max(axis=0).tolist())


def clearance_level_targets(pose,deck_z,support,home=None,*,pivot=False):
    early=pivot=="before_level"
    if early and home is None:
        raise Rejected("early clearance requires a measured home")
    nodes=[] if early else list(level_targets(pose,deck_z,support))
    if home is None:
        return nodes
    from wine_landing29 import release_floor_gate
    # Rotate around the upright package axis, not around the wrist.
    end=pose.copy() if early else nodes[-1].copy()
    count=200 if early else (100 if pivot else 40)
    for i in range(1,count+1):
        f=i/count
        node=end.copy()
        node[1,3]-=(.006 if pivot else .008)*f
        if pivot:
            node[:3,:3]=Rotation.from_euler("z",(20 if early else 10)*f,degrees=True).as_matrix()@end[:3,:3]
        nodes.append(node)
    if early:
        nodes.extend(level_targets(nodes[-1],deck_z,support))
    if not np.all(abs(nodes[-1][:2,3]-np.asarray(home))<=[.019,.009]):
        raise Rejected("palm clearance would exceed placement reserve")
    landing=nodes[-1].copy()
    landing[2,3]-=.00415
    release_floor_gate(landing,support,-.25117233395576477,deck_z)
    return nodes


def pivot_settings(diagonal):
    return (-.014,-.0086,4.) if diagonal else (0.,-.006,10.)


def half_level_targets(pose, clearance_home=None, *, diagonal=False):
    """Rotate about the measured base without descending before a fresh visual fit."""
    if clearance_home is not None:
        home=np.asarray(clearance_home,float)
        dx,dy,yaw=pivot_settings(diagonal)
        if (home.shape!=(2,) or not np.isfinite(pose).all()
                or not np.all(abs(pose[:2,3]+[dx,dy]-home)<=[.019,.009])):
            raise Rejected("early palm pivot outside placement reserve")
        for i in range(1,101):
            node=pose.copy()
            node[:2,3]+=np.array([dx,dy])*i/100
            node[:3,:3]=Rotation.from_euler("z",yaw*i/100,degrees=True).as_matrix()@pose[:3,:3]
            yield node
        pose=node
    axis=pose[:3,2]
    pivot=np.cross(axis,[0.,0.,1.])
    sine=np.linalg.norm(pivot)
    angle=np.arctan2(sine,axis[2])
    if not (np.isfinite(pose).all() and np.deg2rad(3.)<angle<=np.deg2rad(5.)):
        raise Rejected("outside two-stage hover range")
    count=int(np.ceil(angle/np.deg2rad(.30)))
    for i in range(1,count+1):
        node=pose.copy()
        node[:3,:3]=Rotation.from_rotvec(pivot*(angle*.5*i/(count*sine))).as_matrix()@pose[:3,:3]
        yield node


def verify_half_level(landing,desired):
    deviation=np.degrees(np.arccos(np.clip(landing[:3,2]@desired[:3,2],-1.,1.)))
    if not (np.isfinite(landing).all() and landing[2,2]>=np.cos(np.deg2rad(3.))
            and deviation<=.25 and np.linalg.norm(landing[:3,3]-desired[:3,3])<=.001):
        raise Rejected("three-view intermediate leveling missed target")


def visual_level_trim(pose,goal,*,align_axis=False):
    """Correct visual translation and optionally remove residual tilt without estimating axial spin."""
    delta=goal[:3,3]-pose[:3,3]
    distance=np.linalg.norm(delta)
    if not (np.isfinite(pose).all() and pose[2,2]>=np.cos(np.deg2rad(.25))
            and .001<distance<=.002):
        raise Rejected("hover correction outside local bounds")
    axis=pose[:3,2]
    pivot=np.cross(axis,[0.,0.,1.])
    sine=np.linalg.norm(pivot)
    if align_axis and not np.isclose(np.linalg.norm(axis),1.,rtol=0.,atol=1e-6):
        raise Rejected("invalid visual axis")
    rotation=pivot*(np.arctan2(sine,axis[2])/max(sine,1e-12))
    for fraction in np.linspace(0.,1.,int(np.ceil(distance/.00015))+1)[1:]:
        node=pose.copy()
        node[:3,3]+=fraction*delta
        if align_axis:
            node[:3,:3]=Rotation.from_rotvec(rotation*fraction).as_matrix()@pose[:3,:3]
        yield node


def checked_level_path(checker, frames, pose, deck_z, support, last, dt, audit, *, load_bias=None, clearance_home=None, pivot=False, halfway=False, trim_goal=None):
    """Shared by the offline hover witness and the live simulator, without stepping physics."""
    initial = checker.start.copy()
    indices = checker.indices
    fk = checker.pp.pinocchio_model
    def tip(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    transform = checker.scene.plan_from_slot
    attachment = np.linalg.solve(transform @ pose,tip(initial))
    nodes = []
    try:
        align_axis=trim_goal is not None and os.environ.get("SIM_TRIM_AXIS")=="1"
        if align_axis:
            audit["trim_axis_from_vision"]=pose[:3,2].tolist()
        targets=(visual_level_trim(pose,trim_goal,align_axis=align_axis) if trim_goal is not None else
                 half_level_targets(pose,clearance_home,diagonal=pivot=="diagonal") if halfway else
                 clearance_level_targets(pose,deck_z,support,clearance_home,pivot=pivot))
        for desired in targets:
            current = tip(checker.start)
            tcp = transform @ desired @ attachment
            rot = Rotation.from_matrix(tcp[:3,:3] @ current[:3,:3].T).as_rotvec()
            step = solve_palm_translation(checker,tcp[:3,3]-current[:3,3],joint_step_max=.015,delta_rotation=rot)
            checker.start[indices] += step
            nodes.append(checker.start[indices].copy())
    finally:
        checker.start = initial.copy()
    start = initial[indices]
    bias = last-start
    if not loaded_tracking_ok(bias,load_bias):
        raise Rejected("unsettled arm before leveling")
    path = return_commands(last,np.asarray(nodes)+bias,dt)
    limits = np.asarray(checker.pp.joint_limits)[indices]
    for tag, origin, route in (("drive",last,path),("measured",start,path-bias)):
        lane = audit[tag+"_lane"] = frames.audit(origin,route)
        if (lane["status"] != "shelf_arm_frames_passed" or np.any(route<limits[:,0])
                or np.any(route>limits[:,1])):
            raise Rejected("leveling arm outside shelf constraints")
        audit[tag] = check_lift_prefix(checker,pose,route,arm_reference=origin)
        if any(item["support_contacts"] for item in audit[tag]):
            raise Rejected("leveling needs a free bottle")
    audit.update(goal=desired.tolist(),predicted_arm_rad=nodes[-1].tolist(),command_count=len(path))
    return path, desired


GAP_DEPTH_REFERENCE = "66907a4352fbe723c3cc4d3a2dd6f725a69526bbafe6a916dfaf7e3b82c15b59"


def gap_depth_calibration(source):
    trial, = source["trials"]
    motion = trial["active_view"]["physical"]
    home = motion["home"]
    if (not source["row_gap3"] or trial["case"] != "YogurtDrinkBottle"
            or home["proof"] != GAP_YOGURT_LANDING_SHA
            or home["hover_confirmation"] != "paired_head_depth_and_wrist"
            or motion["descent"]["support_ticks"] < 40):
        raise Rejected("missing calibrated home view")
    # Compare vision to planned pose, never to the simulator's object transform.
    lag = float(home["end"][1][3] - home["joint_home_fit"]["pose"][1][3])
    if not 0 < lag <= .0005:
        raise Rejected("home depth lag exceeds correction budget")
    return dict(reference_sha256=GAP_DEPTH_REFERENCE, lag_m=lag)


def centered_gap_goal(home, bounds, calibration):
    low, high = bounds[1]
    lag = calibration["lag_m"]
    goal = np.array(home, dtype=float, copy=True)
    goal[1] = (low+high)*.5 + lag
    if (calibration["reference_sha256"] != GAP_DEPTH_REFERENCE
            or not 0 < lag <= .0005 or not 0 < high-low <= .001
            or not abs(low-home[1]) < 1e-7 or not 0 < goal[1]-home[1] <= .0005):
        raise Rejected("invalid gap depth compensation")
    return goal


def gap_landing_preview(checker, prior, before, nominal, model, support, recipe, dt, audit):
    """Replay only kinematics at the recorded grip; no control or use of target ground truth."""
    from wine_landing29 import home_from_views, home_scan, home_drive_check, dry_landing
    hover = prior["return_preview"]["hover"]
    fit = hover["refinement"]
    trace = prior["return_trace"]
    if (prior["status"] != "yogurt_held_hover" or fit["status"] != "held_profile_consistent"
            or not 0 <= fit["tilt_deg"] <= 3. or len(trace) != 1086
            or not all(t[side]["passes_grasp_check"] and .35 <= t[side]["force_n"] <= 50
                       for t in trace for side in ("left","right"))):
        raise Rejected("missing compensated hover retention")
    original = checker.start.copy()
    try:
        checker.start[checker.indices] = trace[-1]["measured_rad"]
        checker.start[checker.jaws] = hover["measured_jaws_m"]
        deck = float(nominal[0,2] + .004)
        audit["level"] = {}
        commands, level = checked_level_path(
            checker,checker.shelf_arm_frames,np.asarray(fit["pose"]),deck,support,
            np.asarray(trace[-1]["commanded_rad"]),dt,audit["level"])
        checker.start[checker.indices] = audit["level"]["predicted_arm_rad"]
        initial = checker.start.copy()
        home = home_from_views(before,nominal,model)
        if "depth_calibration" in prior:
            bounds = home_from_views(before,nominal,model,return_bounds=True)
            audit["depth_calibration"] = prior["depth_calibration"]
            audit["original_bounds"] = bounds
            home = centered_gap_goal(home,bounds,prior["depth_calibration"])
        record = audit["home"] = dict(home_xy=home.tolist())
        end, terminal = home_scan(checker,initial,level,home,8,record)
        home_drive_check(checker,initial,level,commands[-1],record,dt)
        checker.start = terminal.copy()
        audit["landing"] = dry_landing(
            checker,end,terminal,end,terminal,model,support,deck,-.25117233395576477,
            open_reference=recipe["measured_start_jaws_m"],contact_conditioned=True,seek_support=True)
        checked_landing_row(audit["landing"])
        audit["status"] = "gap_landing_geometry_checked"
    finally:
        checker.start = original


def staged_mesh_level(report,pose):
    """Use the measured tilt and a verified free hover, not a product label."""
    preview=report.get("return_preview",{})
    hover=preview.get("hover",{})
    fit=hover.get("refinement",{})
    return (report.get("landing_depth")=="native_mesh" and report.get("contact_three_view")
            and report.get("shape_release") and report.get("paired_turn_required")
            and preview.get("bias_source")=="matched_shape_encoders"
            and preview.get("stage")=="hover" and .002<=preview.get("reserved_descent_m",0)<=.004
            and fit.get("status")=="three_view_contact_pose"
            and np.shape(pose)==(4,4) and np.isfinite(pose).all()
            and np.array_equal(pose,fit.get("pose"))
            and np.cos(np.deg2rad(5.))<=pose[2,2]<np.cos(np.deg2rad(3.)))


def level_hover(guard, frame, target, planner, grip, model, colors, pose, mesh, deck_z, out, report, support, *, clearance_home=None):
    last=np.asarray(report["return_trace"][-1]["commanded_rad"])
    if staged_mesh_level(report,pose) or (report.get("contact_plan_sha") in {
            "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187",
            "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4"}
            and report.get("contact_three_view") and report.get("shape_release")
            and pose[2,2]<np.cos(np.deg2rad(3.))):
        early=report.get("pivot_before_half",False)
        pose=level_stage(guard,frame,target,planner,grip,model,colors,pose,mesh,deck_z,out,report,support,
                         last,halfway=True,clearance_home=clearance_home if early else None)
        if early:
            if not np.all(abs(pose[:2,3]-np.asarray(clearance_home))<=[.019,.009]):
                raise Rejected("measured pivot outside placement reserve")
            clearance_home=None
        last=np.asarray(report["half_level"]["trace"][-1]["commanded_rad"])
    landing=level_stage(guard,frame,target,planner,grip,model,colors,pose,mesh,deck_z,out,report,support,
                        last,clearance_home=clearance_home)
    if not report["level"].get("trim_required"):
        return landing
    previous=report["pretrim_level"]=report.pop("level")
    last=np.asarray(previous["trace"][-1]["commanded_rad"])
    return level_stage(guard,frame,target,planner,grip,model,colors,landing,mesh,deck_z,out,report,support,
                       last,trim_goal=np.asarray(previous["goal"]))


def level_stage(guard,frame,target,planner,grip,model,colors,pose,mesh,deck_z,out,report,support,
                last,*,clearance_home=None,halfway=False,trim_goal=None,screened_path=None):
    from full_shelf_temporal_track import refine_held_profile
    report["status"] = "level_guarded_stop"
    audit = report["half_level" if halfway else "level"] = dict(trace=[])
    hold = guard.hold
    checker = SharedExitCheck(hold.env,target,frame,planner)
    path, desired = checked_level_path(checker,guard.shelf_arm_frames,pose,deck_z,support,last,
                                       float(hold.env.control_timestep),audit,load_bias=report.get("load_bias_rad"),
                                       clearance_home=clearance_home,
                                       pivot="diagonal" if halfway and report.get("diagonal_pivot") else
                                       "before_level" if not halfway and report.get("palm_yaw_deg")==20
                                       else report.get("palm_yaw_deg")==10,halfway=halfway,trim_goal=trim_goal)
    if screened_path is not None:
        from inspect_rest_hover import verify_level_sweep
        verify_level_sweep(audit)
        if (np.shape(path)!=(36,7) or np.shape(screened_path)!=(36,7)
                or not np.isfinite(path).all() or not np.allclose(path,screened_path,atol=1e-6,rtol=0)):
            raise Rejected("loaded leveling path changed after screening")
    wrist0 = sensor_views(hold.env.get_obs(),np.linalg.inv(frame))["wrist"][3].copy()
    try:
        for command in path:
            if not guard.held() or guard.deck_clear_substeps < 40:
                raise Rejected("lost airborne grasp before leveling step")
            guard.step(command,grip)
            arm = hold.joints_now()[4:11].copy()
            audit["trace"].append(dict(commanded_rad=command.tolist(),measured_rad=arm.tolist(),
                                       motion=guard.lift_measurement,**guard.finger_readback()))
            if not guard.held() or guard.deck_clear_substeps < 40 or not np.max(abs(arm-command)) <= .025:
                raise Rejected("leveling lost bilateral tracking")
        wrist = sensor_views(hold.env.get_obs(),np.linalg.inv(frame))["wrist"]
        estimate = wrist[3] @ np.linalg.inv(wrist0) @ pose
        if report.get("contact_three_view"):
            from full_shelf_temporal_track import contact_triangulation
            from probe_simulation import level_observation
            detail=level_observation(hold.env.get_obs())
            if os.environ.get("SIM_LEVEL_STEREO_DETAIL")=="1":
                label="half" if halfway else ("trim" if trim_goal is not None else "full")
                capture(detail,out/f"recipe_level_{label}_detail.npz",include_right_head=True)
            views=sensor_views(detail,np.linalg.inv(frame))
            audit["wrist_hw"]=list(views["wrist"][0].shape)
            audit["right_hw"]=list(views["right_head"][0].shape)
            audit["joint_views"]={}
            fit=contact_triangulation(views,estimate,mesh,colors,audit["joint_views"],
                                      **held_view_options(guard,pooled_barrel_views(report)))
            landing=np.asarray(fit["pose"])
            if halfway:
                verify_half_level(landing,desired)
                audit["verified_pose"]=landing.tolist()
                return landing
            error=audit["visual_error_m"]=float(np.linalg.norm(landing[:3,3]-desired[:3,3]))
            if (trim_goal is None and report.get("palm_yaw_deg")==20
                    and report.get("contact_plan_sha")=="b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187"
                    and fit["tilt_deg"]<=.25 and .001<error<=.002):
                audit["trim_required"]=True
                return landing
            if not (fit["tilt_deg"]<=.25 and error<=.001):
                raise Rejected("three-view leveling missed the requested hover")
            report["status"]="level_verified"
            return landing
        fit = audit["fit"] = refine_held_profile(wrist,estimate,model,colors)
        if fit["status"] != "held_profile_consistent" or not fit["tilt_deg"] <= .25:
            raise Rejected("leveling endpoint not verified")
        final = np.asarray(fit["pose"])
        if not np.linalg.norm(final[:3,3]-desired[:3,3]) <= .001:
            raise Rejected("leveling endpoint translated away from hover")
        from full_shelf_temporal_track import refine_sim_landing
        check = audit["landing_fit"] = refine_sim_landing(wrist, final, mesh, colors)
        if check["status"] != "held_profile_consistent" or not check["tilt_deg"] <= .25:
            raise Rejected("CAD landing orientation unresolved")
        landing = np.asarray(check["pose"])
        if (not np.linalg.norm(landing[:2,3]-desired[:2,3]) <= .001
                or not abs(landing[2,3]-final[2,3]) <= .0015):
            raise Rejected("landing refit outside held pose neighborhood")
        report["status"] = "level_verified"
        return landing
    finally:
        audit["pose_audit_only"] = np.linalg.solve(frame,matrix(target)).tolist()
        filename="recipe_half_level.npz" if halfway else ("recipe_level_trim.npz" if trim_goal is not None else "recipe_level.npz")
        capture(hold.env.get_obs(),out/filename,include_right_head=True)


def lip_stages(route, samples, cut, edge_y, dt):
    k = cut+int(np.argmin(abs(samples[cut:,:][:,1,3]-edge_y)))
    if (not cut < k < len(route)-1 or abs(samples[k,1,3]-edge_y)>.0015
            or samples[k,2,3]-samples[-1,2,3]<.01):
        raise Rejected("no elevated shelf-edge checkpoint")
    return [("lip",k,return_commands(route[cut-1],route[cut:k+1],dt)),
            ("hover",len(route)-1,return_commands(route[k],route[k+1:],dt))]


def rear_quiet(samples):
    if len(samples)<5 or any(x is None for x in samples[-5:]):
        return False
    readings = np.array(samples[-5:])
    return bool(np.isfinite(readings).all() and np.max(np.ptp(readings,axis=0))<=.0005)


def lip_decision(samples, waiting):
    if not rear_quiet(samples) or len(waiting)<5:
        return "observe"
    # Only veto persistent large encroachment across every floor hypothesis.
    # Borderline radial fits cannot certify clearance; the geometric gates still apply.
    for row in waiting[-5:]:
        checks = row["measurement"].get("checks",[])
        if len(checks)!=3 or not all(c["gap_m"] < -.002 for c in checks):
            return "recheck_path"
    return "occupied"


def held_view_options(guard,pooled):
    prior=getattr(guard,"aisle_reference_views",None)
    if prior is None:
        return dict(pooled=pooled)
    if not guard.held() or pooled:
        raise Rejected("unverified temporal observation chain")
    return dict(pooled=True,prior=prior)


def pooled_barrel_views(report):
    return bool(report.get("compound_transfer") or
                (report.get("shape_release") and report.get("contact_barrel")))


def check_loaded_commands(checker, frames, pose, drive, measured, commands, audit):
    """Recheck the exact interpolated stage from its current loaded joint origin."""
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    if (commands.ndim!=2 or commands.shape[1]!=7 or not len(commands)
            or not np.isfinite(np.vstack((drive,measured,commands))).all()):
        raise Rejected("invalid loaded stage")
    for key,initial,nodes in (("drive",drive,commands),("measured",measured,commands+(measured-drive))):
        if np.any(nodes<limits[:,0]) or np.any(nodes>limits[:,1]):
            raise Rejected("interpolated return beyond joint limits")
        lane=audit[key+"_lane"]=frames.audit(initial,nodes)
        if lane["status"]!="shelf_arm_frames_passed" or lane["samples"]!=2*len(nodes)+1:
            raise Rejected("interpolated return outside shelf corridor")
        checks=audit[key]=check_lift_prefix(checker,pose,nodes,arm_reference=initial)
        if ([x["lateral_mm"] for x in checks]!=[0,1,-1]
                or any(x["support_contacts"] or x["samples"]!=2*len(nodes) for x in checks)):
            raise Rejected("interpolated return lacks airborne sweep")


def registered_hover_mesh(path,report):
    import trimesh
    from shared_wall_batch import clean_contact_history
    from full_shelf_visual_probe import package_asset
    from inspect_rest_hover import trace_delta
    path=Path(path).resolve()
    raw=path.read_bytes()
    paired=os.getenv("SIM_PAIRED_BOTTLE_SCREEN")=="1"
    digest=("30d2be9c1e5f0cd10b918175bff61b95c3706167361914b83d99fb0e242aae88" if paired
            else "32ee13c139056a157da341e4a2c3cd76075e2c9b2f84a4fc3c628ffaacd95328")
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise Rejected("unreviewed hover")
    trial,=json.loads(raw)["trials"]
    prior=trial["active_view"]
    if (trial["case"]!="MineralWater" or trial["slot"]!=[2,6,1] or not clean_contact_history(prior)
            or prior.get("reason")!=("loaded arm drifted from the verified approach" if paired else "return wrist pose unresolved")
            or any(prior[k]!=report.get(k) for k in ("rest_carry_sha","rest_encoder_pilot_sha","return_sha","contact_plan_sha"))
            or len(report["return_trace"])!=754):
        raise Rejected("unmatched hover replay")
    delta=report["registered_hover_delta"]=trace_delta(prior["return_trace"],report["return_trace"])
    if not (delta["max_command_rad"]<=.0005 and delta["max_encoder_rad"]<=.0005 and delta["max_force_n"]<=1):
        raise Rejected("changed hover trace")
    return trimesh.load(package_asset(path.parents[3]/"shelf_recovery_assets_v01",trial["case"]),force="mesh")


def screen_registered_level(guard,frame,target,planner,out,report,ref,colors):
    from shelf_base_repair import support_mesh
    from inspect_rest_stereo import verify_detail
    from short_bottle_upright_audit import read_views
    from full_shelf_temporal_track import contact_triangulation
    evidence=report["registered_level"]=dict(motion_authorized=False,status="pending")
    trial,=json.loads(Path(ref).read_bytes())["trials"]
    inv=np.linalg.inv(frame)
    if (not guard.held() or guard.deck_clear_substeps<40 or
            not np.allclose(inv,trial["shelf_from_world"],atol=1e-6,rtol=0)):
        raise Rejected("unverified held reference frame")
    base,detail=[read_views(out/name,inv) for name in ("recipe_return_hover.npz","recipe_hover_detail.npz")]
    verify_detail(base,detail)
    hover=report["return_preview"]["hover"]
    mesh=registered_hover_mesh(ref,report)
    for key,views in (("base",base),("detail",detail)):
        evidence[key]=contact_triangulation(views,np.array(hover["pose"]),mesh,colors,
                                            evidence.setdefault(key+"_audit",{}),pooled=True)
    pose=matched_rest_axis(evidence,hover)
    matched_rest_axis(evidence,dict(refinement=trial["active_view"]["return_preview"]["hover"]["wrist"]))
    checker=SharedExitCheck(guard.hold.env,target,frame,planner)
    checked_level_path(checker,guard.shelf_arm_frames,pose,float(trial["nominal_box_shelf_m"][0][2]+.004),
                       support_mesh(target),np.array(report["return_trace"][-1]["commanded_rad"]),
                       float(guard.hold.env.control_timestep),evidence.setdefault("sweep",{}),
                       load_bias=report["load_bias_rad"],halfway=pose[2,2]<np.cos(np.deg2rad(3.)))
    evidence["status"]="first_segment_screened_only"
    return pose,mesh,float(trial["nominal_box_shelf_m"][0][2]+.004)


def registered_level_witness(raw,report):
    from inspect_rest_hover import verify_level_sweep, trace_delta
    from shared_wall_batch import clean_contact_history
    digest=hashlib.sha256(raw).hexdigest()
    if digest!="7ead71da9458e22182009448436cbb4ae07a2cfe645fd1b8e858697529217dcb":
        raise Rejected("unknown mineral water in-air screen")
    trial,=json.loads(raw)["trials"]
    prior=trial["active_view"]
    old=prior["registered_level"]
    live=report["registered_level"]
    if (trial["case"]!="MineralWater" or trial["slot"]!=[2,6,1] or not clean_contact_history(prior)
            or prior["fixture"]!="synthetic_rest" or prior.get("reason")
            or any(prior[k]!=report.get(k) for k in ("contact_plan_sha","return_sha","rest_carry_sha"))
            or any(x["status"]!="first_segment_screened_only" or x["sweep"]["command_count"]!=18
                   or x["motion_authorized"] is not False for x in (old,live))):
        raise Rejected("unmatched in-air screen")
    for x in (old,live):
        verify_level_sweep(x["sweep"])
    delta=trace_delta(prior["return_trace"],report["return_trace"])
    if not (delta["max_command_rad"]<=.0005 and delta["max_encoder_rad"]<=.0005
            and delta["max_force_n"]<=1 and all(np.allclose(old["sweep"][k],live["sweep"][k],
                    rtol=0,atol=.0002) for k in ("predicted_arm_rad","goal"))):
        raise Rejected("changed in-air calibration")
    return digest


def rest_preview_reference(path, report):
    from inspect_rest_hover import inspect_hover, trace_delta
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "a793e81c2a1d1d28cc8a1206b399914b819b52915facc2db55e518daacc41b72":
        raise Rejected("unknown held hover reference")
    doc = json.loads(raw)
    if inspect_hover(doc)["errors"]:
        raise Rejected("invalid hover record")
    trial, = doc["trials"]
    ref = trial["active_view"]
    for key in ("rest_carry_sha","rest_encoder_pilot_sha","return_sha","contact_plan_sha"):
        if not ref.get(key) or ref[key] != report.get(key):
            raise Rejected("different loaded route")
    rows,trace = ref["return_trace"],report["return_trace"]
    delta = trace_delta(rows,trace)
    if delta["max_command_rad"] > .0005 or delta["max_encoder_rad"] > .0005 or delta["max_force_n"] > 1.:
        raise Rejected("different return trace")
    return trial,digest,paired_hover_bias(rows,trace)


def matched_rest_axis(evidence,hover):
    if any(evidence[key].get("status")!="three_view_contact_pose" for key in ("base","detail")):
        raise Rejected("incomplete hover depth estimates")
    pose = np.asarray(evidence["detail"]["pose"])
    for src in (evidence["base"],hover["refinement"],evidence["detail"]):
        other = np.asarray(src["pose"])
        if not (pose.shape==other.shape==(4,4) and np.isfinite(other).all()
                and np.allclose(other[:3,:3].T@other[:3,:3],np.eye(3),rtol=0,atol=1e-5)
                and np.linalg.det(other[:3,:3])>.99999 and other[2,2]>=np.cos(np.deg2rad(5.))
                and np.linalg.norm(pose[:3,3]-other[:3,3])<=.00075
                and pose[:3,2]@other[:3,2]>=np.cos(np.deg2rad(.5))):
            raise Rejected("inconsistent hover depth estimates")
    return pose


def preview_rest_level(guard,frame,target,planner,model,colors,report,out,reference):
    """Compute the first leveling segment on the current planning scene. Never step the arm."""
    from inspect_rest_stereo import review_axial,verify_detail
    from full_shelf_visual_probe import package_asset
    from full_shelf_temporal_track import prepare_landing_depth
    from short_bottle_upright_audit import read_views
    from shelf_base_repair import support_mesh
    import trimesh
    evidence = report["rest_level_preview"] = dict(motion_authorized=False,status="incomplete")
    trial,digest,bias = rest_preview_reference(reference,report)
    if (not guard.held() or guard.deck_clear_substeps<40 or trial["slot"]!=[3,2,1]
            or not np.allclose(np.linalg.inv(frame),trial["shelf_from_world"],atol=1e-6,rtol=0)):
        raise Rejected("unverified held reference frame")
    assets = Path(reference).resolve().parents[4]/"shelf_recovery_assets_v01"
    mesh = trimesh.load(package_asset(assets,"LitEnergyDrinkClassic"),force="mesh")
    if prepare_landing_depth(mesh,model)!="native_mesh":
        raise Rejected("unverified preview geometry")
    base,detail = (read_views(out/name,np.linalg.inv(frame)) for name in
                   ("recipe_return_hover.npz","recipe_hover_detail.npz"))
    verify_detail(base,detail)
    hover = report["return_preview"]["hover"]
    initial = np.array(hover["pose"])
    evidence.update(reference=digest,load_bias_rad=bias)
    for name,views in (("base",base),("detail",detail)):
        evidence[name] = review_axial(views,initial,mesh,colors,pooled=True)
    pose = matched_rest_axis(evidence,hover)
    checker = SharedExitCheck(guard.hold.env,target,frame,planner)
    deck = float(trial["nominal_box_shelf_m"][0][2]+.004)
    last = np.asarray(report["return_trace"][-1]["commanded_rad"])
    evidence["sweep"] = {}
    checked_level_path(checker,guard.shelf_arm_frames,pose,deck,support_mesh(target),last,
                       float(guard.hold.env.control_timestep),evidence["sweep"],
                       load_bias=bias,halfway=pose[2,2]<np.cos(np.deg2rad(3.)))
    evidence["status"]="first_segment_screened_only"
    return mesh,deck


# Only an independently reviewed dry run can be registered here.
REST_LEVEL_RECEIPTS = frozenset({
    "24ccd1b84fced2aedcaf2d5f8b5833410fa3e9feb05fd6cee32d767832dab6e4",
})


def checked_rest_witness(path,out,report,frame):
    from inspect_rest_hover import compare_screened_segment,review_level_preview
    proof = Path(path).resolve()
    raw = proof.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in REST_LEVEL_RECEIPTS or proof.parent==out.resolve().parent:
        raise Rejected("unreviewed or non-independent rest leveling proof")
    doc = json.loads(raw)
    trial, = doc["trials"]
    if (trial["case"]!="lit" or trial["slot"]!=[3,2,1]
            or report.get("rest_scene")!=dict(fixture="synthetic_rest",slot=trial["slot"],
                                              station=doc["aligned_stations_sha256"])
            or not np.allclose(trial["shelf_from_world"],np.linalg.inv(frame),rtol=0,atol=1e-6)):
        raise Rejected("wrong leveling station")
    try:
        proof_review = review_level_preview(doc)
        bias = compare_screened_segment(trial["active_view"],report)
    except (ValueError,KeyError,TypeError) as exc:
        raise Rejected("leveling witness: "+str(exc)) from exc
    return dict(digest=digest,review=proof_review,load_bias_rad=bias)


def checked_level_endpoint(guard,stage,pose,*,halfway):
    if (not guard.held() or guard.deck_clear_substeps<40 or guard.phase!="lift"
            or not stage["trace"] or len(stage["trace"])!=stage["command_count"]):
        raise Rejected("incomplete in-air correction")
    for row in stage["trace"]:
        if not all(.35<=row[side]["force_n"]<=50 for side in ("left","right")):
            raise Rejected("invalid in-air load history")
    if stage.get("right_hw")!=[512,512] or stage.get("wrist_hw")!=[256,256]:
        raise Rejected("missing in-air native views")
    if halfway:
        verify_half_level(pose,np.asarray(stage["goal"]))
    elif not (np.isfinite(pose).all() and pose[2,2]>=np.cos(np.deg2rad(.25))
              and np.linalg.norm(pose[:3,3]-np.asarray(stage["goal"])[:3,3])<=.001):
        raise Rejected("incomplete final visual alignment")
    return np.asarray(stage["trace"][-1]["commanded_rad"])


def simulate_rest_level(guard,frame,target,planner,grip,model,colors,mesh,deck,out,report,path):
    """Replay only the in-air correction. No release, handoff, or descent."""
    from full_shelf_temporal_track import SingleSidedVisual
    from inspect_rest_hover import verify_level_sweep
    witness = checked_rest_witness(path,out,report,frame)
    from shelf_base_repair import support_mesh
    if not (guard.phase=="lift" and guard.held() and guard.deck_clear_substeps>=40
            and report["status"]=="yogurt_held_hover" and report["rest_scene"]["fixture"]=="synthetic_rest"):
        raise Rejected("invalid in-air simulation state")
    optical = SingleSidedVisual(mesh)
    support = support_mesh(target)
    pose = matched_rest_axis(report["rest_level_preview"],report["return_preview"]["hover"])
    if not np.cos(np.deg2rad(5))<=pose[2,2]<np.cos(np.deg2rad(3)):
        raise Rejected("outside two-stage range")
    run = report["rest_in_air"] = dict(witness,contact_three_view=True,compound_transfer=True)
    report["status"]="rest_level_guarded_stop"
    last = np.asarray(report["return_trace"][-1]["commanded_rad"])
    for tag in ("half_level","level"):
        pose = level_stage(guard,frame,target,planner,grip,model,colors,pose,optical,deck,out,run,
                           support,last,halfway=tag=="half_level")
        stage = run[tag]
        stage["audit_summary"] = verify_level_sweep(stage)
        last = checked_level_endpoint(guard,stage,pose,halfway=tag=="half_level")
    if run.get("status")!="level_verified":
        raise Rejected("unverified final level")
    run["final_visual_pose"]=pose.tolist()
    report["status"]="rest_level_held"


def screen_rest_seat(guard,frame,target,planner,model,out,report,reference):
    """Planning scene only: retain the closed, leveled grasp throughout."""
    evidence=report["rest_seat_preview"]=dict(status="incomplete",motion_authorized=False)
    run=report["rest_in_air"]
    if (report["status"]!="rest_level_held" or run["status"]!="level_verified"
            or guard.phase!="lift" or not guard.held() or guard.deck_clear_substeps<40):
        raise Rejected("unverified loaded seat preview")
    from rest_landing_review import project_seat
    from short_bottle_upright_audit import read_views
    from shelf_base_repair import support_mesh
    from wine_landing29 import dry_landing
    raw=Path(reference).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=run["digest"]:
        raise Rejected("changed loaded reference")
    trial,=json.loads(raw)["trials"]
    nominal=np.asarray(trial["nominal_box_shelf_m"],float)
    inv=np.linalg.inv(frame)
    before=read_views(out/"upright.npz",inv)
    live=read_views(out/"recipe_level_full_detail.npz",inv)
    cell=guard.shelf_arm_frames.cell
    support=support_mesh(target)
    pose=np.asarray(run["final_visual_pose"],float)
    evidence["projection"]=project_seat(before,live,nominal,model,pose,support,cell)
    fine=os.getenv("SIM_REST_FINE_PREVIEW")=="1"
    if fine and os.getenv("SIM_REST_SEAT_PROOF"):
        raise Rejected("fine preview is planning only")
    screen_seat_geometry(guard,frame,target,planner,model,support,pose,nominal,cell,
                         report["rest_open_reference_m"],run["level"]["trace"][-1],fine,evidence)


def screen_bottle_hover(guard,frame,target,planner,model,nominal,out,report,opening):
    evidence=report["bottle_hover_screen"]=dict(status="incomplete",motion_authorized=False)
    audit=report["return_preview"]
    if (audit["stage"]!="hover" or guard.phase!="lift" or not guard.held()
            or guard.deck_clear_substeps<40 or not audit["axial_diagnostic"]["confirmed"]
            or audit["hover_joint_refit"]["status"]!="held_profile_consistent"
            or audit["hover"]["refinement"]["status"]!="held_profile_consistent"):
        raise Rejected("unverified bottle hover")
    from rest_landing_review import project_seat
    from short_bottle_upright_audit import read_views
    from shelf_base_repair import support_mesh
    cell=guard.shelf_arm_frames.cell
    support=support_mesh(target)
    before=read_views(out/"upright.npz",np.linalg.inv(frame))
    live=read_views(out/"hover_recheck.npz",np.linalg.inv(frame))
    for key in ("hover_joint_refit","recheck"):
        fit=audit[key] if key=="hover_joint_refit" else audit["hover"]["refinement"]
        pose=np.asarray(fit["pose"],float)
        evidence[key]=project_seat(before,live,nominal,model,pose,support,cell)
    ref=os.getenv("SIM_HOVER_LEVEL_PREVIEW")
    if ref:
        from inspect_rest_hover import trace_delta
        raw=Path(ref).read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if digest!="bf68427c6890277bb8868742f7a0629bd488dac7c1c7d106cfdd58f487b751c2":
            raise Rejected("unreviewed hover level preview")
        trial,=json.loads(raw)["trials"]
        old=trial["active_view"]
        if (trial["case"]!="AmberLagerBottle" or trial["slot"]!=[4,3,1]
                or not np.allclose(trial["shelf_from_world"],np.linalg.inv(frame),atol=1e-6,rtol=0)
                or any(not old.get(k) or old[k]!=report.get(k) for k in
                       ("contact_plan_sha","rest_encoder_pilot_sha","rest_carry_sha","return_sha"))):
            raise Rejected("hover identity mismatch")
        delta=trace_delta(old["return_trace"],report["return_trace"])
        if (delta["samples"]!=742 or not delta["max_command_rad"]<=1e-6
                or not delta["max_encoder_rad"]<=1e-5 or not delta["max_force_n"]<=.1):
            raise Rejected("hover trace changed")
        load=paired_hover_bias(old["return_trace"],report["return_trace"])
        evidence["level_preview"]=dict(source=digest,delta=delta,load_bias_rad=load)
    screen_seat_geometry(guard,frame,target,planner,model,support,pose,nominal,cell,
                         opening,report["return_trace"][-1],True,evidence)


def screen_seat_geometry(guard,frame,target,planner,model,support,pose,nominal,cell,
                         opening,endpoint,fine,evidence):
    from wine_landing29 import dry_landing
    checker=SharedExitCheck(guard.hold.env,target,frame,planner)
    checker.shelf_arm_frames=guard.shelf_arm_frames
    q=checker.start.copy()
    last=np.asarray(endpoint["commanded_rad"])
    start=q[checker.indices]
    bias=last-start
    if "level_preview" in evidence:
        stage=evidence["level_preview"]
        dt=float(guard.hold.env.control_timestep)
        path,goal=checked_level_path(checker,guard.shelf_arm_frames,pose,float(nominal[0,2]+.004),
                                     support,last,dt,stage.setdefault("sweep",{}),load_bias=stage["load_bias_rad"])
        # Project the actual FK endpoint, never replace the bottle with the ideal goal.
        fk=checker.pp.pinocchio_model
        def tip(state):
            fk.compute_forward_kinematics(state)
            return np.linalg.solve(checker.scene.plan_from_slot,
                                   fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
        attachment=np.linalg.solve(tip(q),pose)
        last=path[-1].copy()
        start=last-bias
        q[checker.indices]=start
        pose=tip(q)@attachment
        shift,angle=pose_distance(goal,pose)
        stage.update(projected_pose=pose.tolist(),shift_m=shift,angle_deg=angle)
        stage["screened_path"]=np.asarray(path).tolist()
        if not (shift<=.0005 and angle<=.5 and pose[2,2]>=np.cos(np.deg2rad(.25))):
            raise Rejected("level preview diverged from goal")
        checker.start=q.copy()
    def screen_drop(candidate):
        path=return_commands(last,np.asarray(candidate["lowering_arm_rad"])+bias,
                             float(guard.hold.env.control_timestep))
        verify_descent_paths(guard,checker,pose,last,start,path,bias,candidate.setdefault("precheck",{}))
    evidence["fine_preview"]=fine
    plan=evidence["plan"]=dry_landing(checker,pose,q,pose,q,model,support,
        float(nominal[0,2]+.004),cell.front,open_reference=opening,
        rest_fine_preview=fine,precheck_drop=screen_drop if fine else None,
        contact_conditioned=True,seek_support=True,full_exit=True)
    row=checked_landing_row(plan)
    route=return_commands(last,np.asarray(row["lowering_arm_rad"])+bias,
                           float(guard.hold.env.control_timestep))
    audit=evidence["descent"]=dict(commands=len(route))
    verify_descent_paths(guard,checker,pose,last,start,route,bias,audit)
    evidence.update(status="seat_screened_only",drop_m=row["drop_m"])


def amber_level_pair(prior,live):
    from inspect_rest_hover import trace_delta,verify_level_sweep
    for key in ("rest_encoder_pilot_sha","rest_carry_sha","return_sha","contact_plan_sha"):
        if not prior.get(key) or prior[key]!=live.get(key):
            raise Rejected("changed amber plan "+key)
    delta=trace_delta(prior["return_trace"],live["return_trace"])
    if not (delta["samples"]==742 and delta["max_command_rad"]<=1e-6
            and delta["max_encoder_rad"]<=1e-5 and delta["max_force_n"]<=.1):
        raise Rejected("changed amber return")
    previews=[]
    for view in (prior,live):
        s=view["bottle_hover_screen"]
        p=s["level_preview"]
        if (view["status"]!="yogurt_held_hover" or view["load_cap_n"]!=50
                or s["status"]!="seat_screened_only" or s["motion_authorized"] is not False
                or p["source"]!="bf68427c6890277bb8868742f7a0629bd488dac7c1c7d106cfdd58f487b751c2"
                or verify_level_sweep(p["sweep"])["commands"]!=36
                or not (0<=p["shift_m"]<=.0005 and 0<=p["angle_deg"]<=.5)
                or s["descent"]["commands"]!=114 or "blocked" in s["descent"]
                or any(s["descent"][k]["status"]!="shelf_arm_frames_passed"
                       or s["descent"][k]["samples"]!=229 for k in ("drive_lane","measured_lane"))):
            raise Rejected("incomplete amber screen")
        previews.append(p)
    for k in ("goal","predicted_arm_rad"):
        x,y=(p["sweep"][k] for p in previews)
        if not np.isfinite(x).all() or np.shape(x)!=np.shape(y) or not np.allclose(x,y,atol=1e-6,rtol=0):
            raise Rejected("changed amber level target")
    bias=paired_hover_bias(prior["return_trace"],live["return_trace"])
    if not all(np.allclose(bias,p["load_bias_rad"],atol=1e-6,rtol=0) for p in previews):
        raise Rejected("amber load mismatch")
    return bias


def paired_amber_endpoint(old,live):
    from inspect_rest_hover import trace_delta,verify_level_sweep
    for key in ("rest_encoder_pilot_sha","rest_carry_sha","return_sha","contact_plan_sha"):
        if not old.get(key) or old[key]!=live[key]:
            raise Rejected("amber level source changed")
    a,b=old["rest_in_air"],live["rest_in_air"]
    if not a["proof"] or a["proof"]!=b["proof"]:
        raise Rejected("different amber level proof")
    for v in (old,live):
        run=v["rest_in_air"]
        if (v["status"]!="rest_level_held" or v["load_cap_n"]!=50
                or run["status"]!="level_verified" or not run["contact_three_view"]
                or not run["compound_transfer"] or verify_level_sweep(run["level"])["commands"]!=36):
            raise Rejected("unverified amber endpoint")
    for x,y,n in ((old["return_trace"],live["return_trace"],742),
                  (a["level"]["trace"],b["level"]["trace"],36)):
        diff=trace_delta(x,y)
        if not (diff["samples"]==n and diff["max_encoder_rad"]<=1e-5
                and diff["max_command_rad"]<=1e-6 and diff["max_force_n"]<=.1):
            raise Rejected("changed amber level trace")
    shift,angle=pose_distance(np.asarray(a["final_visual_pose"]),np.asarray(b["final_visual_pose"]))
    if not (shift<=.0005 and angle<=.5):
        raise Rejected("changed amber level vision")


def preview_amber_seat(guard,frame,target,planner,model,nominal,out,report,opening):
    from shared_wall_batch import clean_contact_history
    path=Path(os.environ["SIM_AMBER_PREVIEW"]).resolve()
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if (digest!="abe77bed837c03e3e7f14ea0b1ef78f07b3bf47e89103a3febc839f4225a699f"
            or path.parent==out.resolve().parent or os.getenv("SIM_REST_SEAT_PROOF")):
        raise Rejected("unverified amber preview source")
    t,=json.loads(raw)["trials"]
    if (t["case"]!="AmberLagerBottle" or t["slot"]!=[4,3,1]
            or t["disturbance_source"]!="centered_rest_fixture"
            or not clean_contact_history(t["active_view"])
            or not np.allclose(t["shelf_from_world"],np.linalg.inv(frame),atol=1e-6,rtol=0)
            or not np.allclose(t["nominal_box_shelf_m"],nominal,atol=1e-6,rtol=0)):
        raise Rejected("amber preview station changed")
    paired_amber_endpoint(t["active_view"],report)
    report["rest_in_air"]["digest"]=digest
    report["rest_open_reference_m"]=opening
    screen_rest_seat(guard,frame,target,planner,model,out,report,path)


def simulate_amber_level(guard,frame,target,planner,grip,model,colors,nominal,out,report):
    import trimesh
    from full_shelf_visual_probe import package_asset
    from full_shelf_temporal_track import seat_visual
    from shared_wall_batch import clean_contact_history
    from shelf_base_repair import support_mesh
    from inspect_rest_hover import verify_level_sweep
    path=Path(os.environ["SIM_AMBER_LEVEL"]).resolve()
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if (digest!="76a311d7342f9f2bf1f91c46d1e18040918b2fb2e9fb852645da31e2a61df5b3"
            or path.parent==out.resolve().parent or os.getenv("SIM_SAKE_SEAT") or os.getenv("SIM_PEAR_SEAT")):
        raise Rejected("wrong amber level proof")
    t,=json.loads(raw)["trials"]
    prior=t["active_view"]
    if (t["case"]!="AmberLagerBottle" or t["slot"]!=[4,3,1] or not clean_contact_history(prior)
            or t["disturbance_source"]!="centered_rest_fixture" or prior["fixture"]!="synthetic_rest"
            or not np.allclose(t["shelf_from_world"],np.linalg.inv(frame),atol=1e-6,rtol=0)
            or not np.allclose(t["nominal_box_shelf_m"],nominal,atol=1e-6,rtol=0)
            or guard.phase!="lift" or not guard.held() or guard.deck_clear_substeps<40
            or guard.water_load_cap!=50):
        raise Rejected("unverified amber hover")
    bias=amber_level_pair(prior,report)
    run=report["rest_in_air"]=dict(proof=digest,load_bias_rad=bias,compound_transfer=True,contact_three_view=True)
    report["status"]="rest_level_guarded_stop"
    asset=package_asset(path.parents[4]/"shelf_recovery_assets_v01",t["case"])
    run["landing_depth"],optical=seat_visual(trimesh.load(asset,force="mesh"),model)
    pose=np.asarray(report["return_preview"]["hover"]["refinement"]["pose"])
    last=np.asarray(report["return_trace"][-1]["commanded_rad"])
    planned=report["bottle_hover_screen"]["level_preview"]["screened_path"]
    final=level_stage(guard,frame,target,planner,grip,model,colors,pose,optical,float(nominal[0,2]+.004),
                      out,run,support_mesh(target),last,screened_path=planned)
    stage=run["level"]
    stage["audit_summary"]=verify_level_sweep(stage)
    checked_level_endpoint(guard,stage,final,halfway=False)
    if run["status"]!="level_verified":
        raise Rejected("amber visual verification incomplete")
    run["final_visual_pose"]=final.tolist()
    report["status"]="rest_level_held"


SEAT_PROOFS = {
    "SakeBottle": ("be41cc6a48a8dbf88c228bc3ee4f469fab7ba3beb5c9491a2db5ab0aa4d889d2", [4,9,1], 760, 90),
    "PearCiderBottle": ("83e110bafa4249724efb0ca56f113f5f7122cb196b2cd66930ac2bc9cba65cfc", [4,6,1], 754, 102),
}


RING_SEAT_PROOFS = {
    "SakeBottle": ("12fc84ae00610b4a161f6ae8e7a182cc068f32ce4be4a8339f9c8f8af01cb975", [4,9,1], 760, 114),
    "PearCiderBottle": ("a73a2f6bf4a6edfd39bfde1dcad08eb2b27a5f26aff75f2cc927f9d638fce93a", [4,6,1], 754, 108),
}
RING_MESH_SHA = {
    "SakeBottle":"04377c9a20a096e5f8fa3ba416a9a88db1fc87823de030f41f74f30d9cf1b566",
    "PearCiderBottle":"66f5bc176651571ee56d0f64551e38de309548ba437ed35049cf0349b15b72d4",
}


def bottle_seat_pair(prior,live,sku,*,ring=False):
    from inspect_rest_hover import trace_delta
    _,_,samples,commands=(RING_SEAT_PROOFS if ring else SEAT_PROOFS)[sku]
    for key in ("rest_encoder_pilot_sha","rest_carry_sha","return_sha","contact_plan_sha"):
        if not prior.get(key) or prior[key]!=live.get(key):
            raise Rejected("changed bottle plan "+key)
    delta=trace_delta(prior["return_trace"],live["return_trace"])
    if not (delta["samples"]==samples and delta["max_command_rad"]<=1e-6
            and delta["max_encoder_rad"]<=1e-5 and delta["max_force_n"]<=.1):
        raise Rejected("changed bottle return")
    routes=[]
    for view in (prior,live):
        if ring:
            preview=view["return_preview"]
            if (preview.get("ring_preview_sha")!=RING_MESH_SHA[sku]
                    or preview.get("hover_midpoint_m")!=.0005):
                raise Rejected("changed ring calibration")
        s=view["bottle_hover_screen"]
        if (view["status"]!="yogurt_held_hover" or view["load_cap_n"]!=50
                or s["status"]!="seat_screened_only" or s["motion_authorized"] is not False
                or s["descent"]["commands"]!=commands or "blocked" in s["descent"]
                or any(s["descent"][k]["status"]!="shelf_arm_frames_passed"
                       or s["descent"][k]["samples"]!=2*commands+1 for k in ("drive_lane","measured_lane"))):
            raise Rejected("incomplete bottle seat screen")
        row=checked_landing_row(s["plan"])
        if not row["retreat_candidates"][-1]["checks"][-1]["clear"]:
            raise Rejected("unverified bottle retreat")
        routes.append([row["lowering_arm_rad"],row["retreat_arm_rad"],row["release"]["opening_jaws_m"]])
    for x,y,n in zip(*routes,(7,7,2),strict=True):
        x,y=np.asarray(x),np.asarray(y)
        if (x.shape!=y.shape or x.ndim!=2 or not len(x) or x.shape[1]!=n
                or not np.isfinite(x).all() or not np.allclose(x,y,atol=1e-6,rtol=0)):
            raise Rejected("changed bottle seat route")
    return paired_hover_bias(prior["return_trace"],live["return_trace"])


def simulate_bottle_seat(guard,frame,target,planner,grip,model,colors,nominal,out,report):
    import trimesh
    from full_shelf_visual_probe import package_asset
    from shared_wall_batch import clean_contact_history
    from full_shelf_temporal_track import seat_visual
    from short_bottle_upright_audit import read_views
    from shelf_base_repair import support_mesh
    pear=os.getenv("SIM_PEAR_SEAT")
    sku="PearCiderBottle" if pear else "SakeBottle"
    ring=bool(os.getenv("SIM_SAKE_RING") or os.getenv("SIM_PEAR_RING"))
    if ring and (os.getenv("SIM_SAKE_RING") and pear or os.getenv("SIM_PEAR_RING") and not pear):
        raise Rejected("mixed ring seat")
    expected,slot,_,_=(RING_SEAT_PROOFS if ring else SEAT_PROOFS)[sku]
    if pear and (os.getenv("SIM_SAKE_SEAT") or (not ring and os.getenv("SIM_HOVER_BIN_CENTER")!="1")
                 or any(os.getenv(k)!="1" for k in ("SIM_AISLE_DETAIL","SIM_HOVER_RASTER"))):
        raise Rejected("invalid pear seat configuration")
    path=Path(pear or os.environ["SIM_SAKE_SEAT"]).resolve()
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=expected or path.parent==out.resolve().parent:
        raise Rejected("wrong bottle seat proof")
    trial,=json.loads(raw)["trials"]
    prior=trial["active_view"]
    if (trial["case"]!=sku or trial["slot"]!=slot or not clean_contact_history(prior)
            or not np.allclose(trial["shelf_from_world"],np.linalg.inv(frame),atol=1e-6,rtol=0)
            or not np.allclose(trial["nominal_box_shelf_m"],nominal,atol=1e-6,rtol=0)
            or not getattr(guard,"release_ticks",None) or not guard.held() or guard.phase!="lift"
            or guard.water_load_cap!=50 or os.getenv("CONTACT_ENCODER_UNLOAD")!="1"):
        raise Rejected("unverified bottle scene or support monitoring")
    bias=bottle_seat_pair(prior,report,sku,ring=ring)
    checker=SharedExitCheck(guard.hold.env,target,frame,planner)
    checker.shelf_arm_frames=guard.shelf_arm_frames
    before=read_views(out/"upright.npz",np.linalg.inv(frame))
    support=support_mesh(target)
    pose=np.asarray(report["return_preview"]["hover"]["refinement"]["pose"])
    landing=report["bottle_hover_screen"]
    run=report["rest_placement"]=dict(proof=digest,rest_native_stereo=True,shape_release=True,
        contact_three_view=True,compound_transfer=True,load_bias_rad=bias,
        home=dict(home_xy=landing["recheck"]["bounds_m"],trace=report["return_trace"][-1:]),
        live_landing=landing["plan"])
    report["status"]="rest_placement_guarded_stop"
    asset=package_asset(path.parents[4]/"shelf_recovery_assets_v01",sku)
    run["landing_depth"],optical=seat_visual(trimesh.load(asset,force="mesh"),model)
    observed=lower_to_contact(guard,checker,pose,grip,frame,out,run,optical,colors,float(nominal[0,2]+.004),support)
    supported_open_exit(guard,frame,target,planner,observed,grip,support,model,nominal,before,out,run,full_exit=True)
    report.update(status=run["status"],release_score=run["release_score"])


REST_SEAT_RECEIPTS=frozenset({
    "852bfd9fdfe0387dccbbd296281712ed465a3c2b064d95b1a35db160413f4bdc",
})


WATER_SEAT_SCREEN="a807884d076ee169ba92a956aff07acb83807c42749420960f985fdc0f20f274"


AMBER_SEAT_SCREEN="58f9d0f9c948565aeeca279dc6e57356e04749f38d331313b1f58dd979edab2b"


def rest_seat_pair(reference,live,*,registered=False,amber=False):
    from inspect_rest_hover import trace_delta
    identity=("rest_encoder_pilot_sha",) if registered or amber else ("rest_scene",)
    if amber:
        from shared_wall_batch import clean_contact_history
        if registered or not clean_contact_history(reference):
            raise Rejected("unverified amber contact history")
        paired_amber_endpoint(reference,live)
        for view in (reference,live):
            air=view["rest_in_air"]
            descent=view["rest_seat_preview"]["descent"]
            if (air["digest"]!="abe77bed837c03e3e7f14ea0b1ef78f07b3bf47e89103a3febc839f4225a699f"
                    or "half_level" in air or descent["commands"]!=126
                    or any(descent[k]["status"]!="shelf_arm_frames_passed" or descent[k]["samples"]!=253
                           for k in ("drive_lane","measured_lane"))):
                raise Rejected("incomplete amber descent")
    if registered:
        from inspect_rest_hover import verify_level_sweep
        for view in (reference,live):
            air=view["rest_in_air"]
            descent=view["rest_seat_preview"]["descent"]
            if (air["digest"]!="7ead71da9458e22182009448436cbb4ae07a2cfe645fd1b8e858697529217dcb"
                    or air["status"]!="level_verified" or "half_level" in air
                    or len(air["level"]["trace"])!=18 or air["level"]["command_count"]!=18
                    or len(view["return_trace"])!=754 or descent["commands"]!=114
                    or any(descent[k]["status"]!="shelf_arm_frames_passed" or descent[k]["samples"]!=229
                           for k in ("drive_lane","measured_lane"))):
                raise Rejected("incomplete registered seat evidence")
            verify_level_sweep(air["level"])
        delta=trace_delta(reference["return_trace"],live["return_trace"])
        if delta["max_command_rad"]>1e-6 or delta["max_encoder_rad"]>1e-5 or delta["max_force_n"]>.1:
            raise Rejected("changed registered return")
    for key in (*identity,"rest_open_reference_m","contact_plan_sha","rest_carry_sha","return_sha"):
        if not reference.get(key) or reference[key]!=live.get(key):
            raise Rejected("changed rest station or plan: "+key)
    for view in (reference,live):
        screen=view["rest_seat_preview"]
        if (view["status"]!="rest_level_held" or screen["status"]!="seat_screened_only"
                or screen["motion_authorized"] is not False or "blocked" in screen["descent"]
                or screen["descent"]["commands"]<=0):
            raise Rejected("incomplete seat preview")
        row=checked_landing_row(screen["plan"])
        exits=row.get("retreat_candidates") or []
        if not exits or not exits[-1]["checks"][-1]["clear"]:
            raise Rejected("unverified outward retreat")
    a,b=reference["rest_seat_preview"],live["rest_seat_preview"]
    first,second=checked_landing_row(a["plan"]),checked_landing_row(b["plan"])
    for key,width in (("lowering_arm_rad",7),("retreat_arm_rad",7),("opening_jaws_m",2)):
        x,y=(np.asarray((row["release"] if width==2 else row)[key],float) for row in (first,second))
        if (x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=width or not len(x)
                or not np.isfinite(x).all() or not np.allclose(x,y,rtol=0,atol=1e-6)):
            raise Rejected("changed screened seat route: "+key)
    for view in (reference,live):
        run=view["rest_in_air"]
        endpoint=run["level"]["trace"][-1]
        bias=np.subtract(endpoint["commanded_rad"],endpoint["measured_rad"])
        if (bias.shape!=(7,) or np.shape(run["load_bias_rad"])!=(7,)
                or not loaded_tracking_ok(bias,run["load_bias_rad"])):
            raise Rejected("changed loaded seat tracking")
    for stage in (("level",) if registered or amber else ("half_level","level")):
        delta=trace_delta(reference["rest_in_air"][stage]["trace"],live["rest_in_air"][stage]["trace"])
        if delta["max_command_rad"]>1e-6 or delta["max_encoder_rad"]>1e-5 or delta["max_force_n"]>.1:
            raise Rejected("changed loaded leveling trace")


def simulate_rest_seat(guard,frame,target,planner,grip,model,colors,mesh,deck,out,report,proof):
    from full_shelf_temporal_track import seat_visual
    from short_bottle_upright_audit import read_views
    from shelf_base_repair import support_mesh
    path=Path(proof).resolve()
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    registered=digest==WATER_SEAT_SCREEN and os.getenv("SIM_PAIRED_BOTTLE_SCREEN")=="1"
    amber=digest==AMBER_SEAT_SCREEN and os.getenv("SIM_AMBER_SEAT")==str(proof)
    if os.getenv("SIM_AMBER_SEAT") and (not amber or not os.getenv("SIM_AMBER_PREVIEW")
                                      or not os.getenv("SIM_AMBER_LEVEL") or out.name!="AmberLagerBottle_tip"):
        raise Rejected("wrong amber seat receipt")
    if (not registered and not amber and digest not in REST_SEAT_RECEIPTS) or path.parent==out.resolve().parent:
        raise Rejected("missing independent reviewed seat receipt")
    trial,=json.loads(raw)["trials"]
    ref=trial["active_view"]
    if registered:
        from shared_wall_batch import clean_contact_history
        if (trial["case"]!="MineralWater" or trial["slot"]!=[2,6,1] or not clean_contact_history(ref)
                or not np.allclose(np.linalg.inv(frame),trial["shelf_from_world"],atol=1e-6,rtol=0)):
            raise Rejected("wrong registered placement scene")
    if amber and (trial["case"]!="AmberLagerBottle" or trial["slot"]!=[4,3,1]
                  or trial["disturbance_source"]!="centered_rest_fixture"
                  or not np.allclose(np.linalg.inv(frame),trial["shelf_from_world"],atol=1e-6,rtol=0)
                  or abs(deck-(trial["nominal_box_shelf_m"][0][2]+.004))>1e-6):
        raise Rejected("wrong amber placement scene")
    rest_seat_pair(ref,report,registered=registered,amber=amber)
    if (not getattr(guard,"release_ticks",None) or not guard.held() or guard.phase!="lift"
            or guard.water_load_cap!=50 or os.getenv("CONTACT_ENCODER_UNLOAD")!="1"):
        raise Rejected("missing rest support monitoring")
    checker=SharedExitCheck(guard.hold.env,target,frame,planner)
    checker.shelf_arm_frames=guard.shelf_arm_frames
    before=read_views(out/"upright.npz",np.linalg.inv(frame))
    nominal=np.asarray(trial["nominal_box_shelf_m"])
    support=support_mesh(target)
    air=report["rest_in_air"]
    pose=np.asarray(air["final_visual_pose"])
    landing=report["rest_seat_preview"]
    run=report["rest_placement"]=dict(proof=digest,rest_native_stereo=True,shape_release=True,
        contact_three_view=True,compound_transfer=True,load_bias_rad=air["load_bias_rad"],
        home=dict(home_xy=landing["projection"]["bounds_m"],trace=air["level"]["trace"][-1:]),
        live_landing=landing["plan"])
    report["status"]="rest_placement_guarded_stop"
    run["landing_depth"],optical=seat_visual(mesh,model)
    observed=lower_to_contact(guard,checker,pose,grip,frame,out,run,optical,colors,deck,support)
    supported_open_exit(guard,frame,target,planner,observed,grip,support,model,nominal,before,out,run,full_exit=True)
    report.update(status=run["status"],release_score=run["release_score"])


def return_to_slot(guard, frame, target, planner, candidate, package, grip, model, colors, wrist0, out, report,
                   *, observe_lip=None, coffee_mesh=None, contact_mesh=None, hover_reference=None):
    coffee = coffee_mesh is not None
    if not report.get("return_sha") or report.get("status") != ("coffee_held_upright" if coffee else "yogurt_held_upright"):
        raise Rejected("return requires confirmed held upright")
    report["status"] = "coffee_return_guarded_stop" if coffee else "yogurt_return_guarded_stop"
    audit = report["return_preview"] = {}
    hold = guard.hold
    preview = dict(candidate["carry_preview"], front_offset_m=.008, early_hover=True)
    if report.get("contact_plan_sha") in SHAPE_LEGS:
        if coffee or preview.get("stage")!="fixed_center":
            raise Rejected("unexpected shape return geometry")
        preview.update(front_offset_m=0.,early_hover=False)
        audit["shifted_route_rad"]=preview["arm_path_rad"]
        if report["contact_plan_sha"] in {
                "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187",
                "ba08608a0c50bedf0c4e77db4f674713049aa1efbde9de983bb63e9949bb6a81"}:
            preview["visual_hover"]=True
        if report["contact_plan_sha"]=="4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c":
            preview["shape_bridge_review"]=report["contact_plan_sha"]
            # Account for the loaded arm offset before the last vertical descent.
            preview["visual_hover"]=True
    if report.get("compound_transfer") or report.get("return_sha")=="a172cd925612d8bf7efda569f3728c4db8e0c7a76b3f8f604f9e78ef04b4b814":
        if preview.get("stage")!="fixed_center" or coffee:
            raise Rejected("wrong return geometry for can")
        preview.update(front_offset_m=0.,early_hover=False,visual_hover=True)
    if report.get("return_sha")=="6885aefe3fa89422721085a3c4fc941a753fc43ddfb7a9c17baea9d860cc6dff":
        if preview.get("stage")!="fixed_center" or coffee:
            raise Rejected("wrong return geometry for contact replay")
        preview.update(front_offset_m=0.,early_hover=False)
        audit["shifted_route_rad"]=preview["arm_path_rad"]
    if coffee:
        preview.update(early_hover=False, coffee=True,front_offset_m=0. if preview.get("gap_center") else .008)
        audit["live_jaws_m"] = hold.joints_now()[11:13].tolist()
    if candidate.get("approach_mode_gap_lift"):
        if (report["return_sha"] != "1e82e9689cffb00508f8449488546ad36c0e3abade97a8bd61153d54bc5c9e8e"
                or report["bridge_sha"] != "00a55521f48332555109f66e6b000d36a2d8b555f8c1302ef6cfb231ecca1480"
                or (preview["bridge_samples"],preview["reverse_samples"]) != (148,31)):
            raise Rejected("gap return requires matched upright and bridge evidence")
        preview["gap_yogurt"] = True
    dry_bridge = coffee or preview.get("gap_yogurt") or report["return_sha"] in {
        "ccf19c02807a63d014afcc670d7176cdaa5da1df141c8eb2a7b6c9e25b48c171",
        "7ec9386864a1120c623792a5dff36798923e4f7662464c65be72e6947c5537a5",
    }
    if dry_bridge:
        preview["upright_dimensions"] = (float(model.z[-1]), float(model.radius.max()))
    audit["front_offset_m"] = preview["front_offset_m"]
    last = np.asarray(report["retreat"][-1]["trace"][-1]["commanded_rad"])
    start = hold.joints_now()[4:11].copy()
    aisle_detail = None
    hover_model=model
    if os.getenv("SIM_SAKE_RING") or os.getenv("SIM_PEAR_RING"):
        import trimesh
        from full_shelf_temporal_track import ring_profile
        pear_ring=os.getenv("SIM_PEAR_RING")
        source=Path(pear_ring or os.environ["SIM_SAKE_RING"])
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        expected=(
            "66f5bc176651571ee56d0f64551e38de309548ba437ed35049cf0349b15b72d4",
            "a2c9120148fa62ae5e0363de5e1b2301bc9ca2f3d359d6645b0226f1560cbb53",
            "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def"
        ) if pear_ring else (
            "04377c9a20a096e5f8fa3ba416a9a88db1fc87823de030f41f74f30d9cf1b566",
            "df45c6e5b7de878e1aaa9fabee0211f970ec112a25176c6545d8a172729c7d60",
            "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba")
        if ((digest,report["return_sha"],report.get("contact_plan_sha"))!=expected
                or (pear_ring and os.getenv("SIM_SAKE_RING"))
                or os.getenv("SIM_BOTTLE_HOVER_SCREEN")!="1" or os.getenv("SIM_HOVER_JOINT_REFIT")!="1"
                or (os.getenv("SIM_SAKE_SEAT") and (pear_ring or
                    hashlib.sha256(Path(os.environ["SIM_SAKE_SEAT"]).read_bytes()).hexdigest()!=RING_SEAT_PROOFS["SakeBottle"][0]))
                or (os.getenv("SIM_PEAR_SEAT") and (not pear_ring or
                    hashlib.sha256(Path(os.environ["SIM_PEAR_SEAT"]).read_bytes()).hexdigest()!=RING_SEAT_PROOFS["PearCiderBottle"][0]))
                or any(os.getenv(k) for k in ("SIM_AMBER_LEVEL","SIM_HOVER_BIN_CENTER"))):
            raise Rejected("unverified ring preview")
        hover_model=ring_profile(trimesh.load(source,force="mesh"),mean_facets=True)
        audit["ring_preview_sha"]=digest
    def observe():
        nonlocal contact_mesh,hover_reference
        obs=hold.env.get_obs()
        views=sensor_views(obs,np.linalg.inv(frame))
        wrist=views["wrist"]
        pose = held_wrist_pose(guard,frame,wrist,wrist0,package,report,audit,audit.get("stage","upright"))
        fit = dict(origin_m=pose[:3,3].tolist(), upright=pose[:3,2].tolist())
        if coffee:
            from full_shelf_temporal_track import refine_sim_landing
            check = refine_sim_landing(wrist, pose, coffee_mesh, colors)
            audit.setdefault("profile_checks", []).append(check)
            if check["status"] != "held_profile_consistent":
                if not report.get("can_land_sha") or audit.get("stage")!="hover":
                    raise Rejected("can return wrist unresolved")
                from can_axis_sequence import paired_hover_witness
                from full_shelf_temporal_track import ring_profile
                audit["paired_hover"] = paired_hover_witness(np.asarray(audit["aisle_camera"]),
                    audit["aisle"]["refinement"],sensor_views(hold.env.get_obs(),np.linalg.inv(frame)),
                    check,ring_profile(coffee_mesh.vertices))
            shift, angle = pose_distance(pose, np.asarray(check["pose"]))
            if not (shift <= .0015 and angle <= 3. and check["tilt_deg"] <= 8.):
                raise Rejected("coffee moved in grasp on return")
            return pose, check
        check = confirm_wrist_against_offsets(wrist, fit, model, colors, exact_profile=True)
        audit.setdefault("profile_checks", []).append(check)
        registered=os.getenv("SIM_REGISTERED_HOVER_REFERENCE")
        if registered and audit.get("stage")=="hover":
            contact_mesh=registered_hover_mesh(registered,report)
            if os.getenv("SIM_PAIRED_BOTTLE_SCREEN")=="1":
                hover_reference=json.loads(Path(registered).read_bytes())["trials"][0]["active_view"]["return_trace"]
        if contact_mesh is not None and audit.get("stage")=="hover":
            from full_shelf_temporal_track import contact_triangulation
            from probe_simulation import landing_observation, level_observation
            detail=level_observation(obs) if registered else landing_observation(hold.env.get_obs())
            capture(detail,out/"recipe_hover_detail.npz",include_right_head=True)
            views=sensor_views(detail,np.linalg.inv(frame))
            audit["hover_wrist_hw"]=list(views["wrist"][0].shape)
            audit["triangulation"]={}
            joint=contact_triangulation(views,pose,contact_mesh,colors,audit["triangulation"],
                                        **held_view_options(guard,pooled_barrel_views(report)))
            return np.array(joint["pose"]),joint
        if (report.get("stereo_required") and check["status"]=="wrist_pose_ambiguous"
                and audit.get("stage","upright") in ("upright","aisle")):
            from probe_simulation import landing_observation
            from full_shelf_temporal_track import fused_turn_observation, verified_turn_views
            native=sensor_views(landing_observation(obs),np.linalg.inv(frame))["wrist"]
            proof=check["fused_turn"]=fused_turn_observation(views,native,fit,model,colors,check)
            if verified_turn_views(proof):
                return pose,check
        if check["status"] != "wrist_pose_confirmed_against_offsets":
            if os.getenv("SIM_HOVER_WITNESS")=="1":
                from probe_simulation import level_observation
                detail=level_observation(obs)
                capture(detail,out/"unresolved_detail.npz",include_right_head=True)
                detail_views=sensor_views(detail,np.linalg.inv(frame))
                native=detail_views["wrist"]
                audit["diagnostic_only_detail"]=confirm_wrist_against_offsets(native,fit,model,colors,exact_profile=True)
                from full_shelf_temporal_track import axial_witness
                audit["hover_visual_estimate"]=fit
                np.savez_compressed(out/"hover_visual_inputs.npz",pose=pose,z=model.z,
                                    radius=model.radius,colors=colors,shelf_from_world=np.linalg.inv(frame))
                audit["fixed_camera_offsets"]={
                    name:confirm_wrist_against_offsets(detail_views[name],fit,model,colors,exact_profile=True)
                    for name in ("head","right_head") if name in detail_views}
                audit["axial_diagnostic"]=axial_witness(
                    detail_views,fit,model,colors,audit["diagnostic_only_detail"],standing=True)
                if os.getenv("SIM_HOVER_RASTER")=="1" and audit.get("stage")=="hover":
                    from probe_simulation import native_wrist_observation
                    fine=native_wrist_observation(obs,"hover_wrist_detail")
                    capture(fine,out/"hover_native512.npz",include_right_head=True)
                    wrist512=sensor_views(fine,np.linalg.inv(frame))["wrist"]
                    audit["diagnostic_only_512"]=confirm_wrist_against_offsets(
                        wrist512,fit,model,colors,exact_profile=True)
                if (os.getenv("SIM_HOVER_JOINT_REFIT")=="1" and audit.get("stage")=="hover"
                        and audit["axial_diagnostic"]["confirmed"] and contact_mesh is None):
                    from full_shelf_temporal_track import refine_held_profile
                    prior = None
                    if os.getenv("SIM_HOVER_BIN_CENTER")=="1":
                        from full_shelf_temporal_track import hover_bin_center
                        if aisle_detail is None or os.getenv("SIM_BOTTLE_HOVER_SCREEN")!="1":
                            raise Rejected("missing same-run aisle detail or hover screen")
                        native=hover_bin_center(native)
                        prior=aisle_detail
                        audit["hover_midpoint_m"]=.0005
                    if "ring_preview_sha" in audit:
                        from full_shelf_temporal_track import hover_bin_center
                        native=hover_bin_center(native)
                        audit["hover_midpoint_m"]=.0005
                    joint=audit["hover_joint_refit"]=refine_held_profile(
                        native,pose,hover_model,colors,fixed=detail_views,pooled=prior is not None,prior=prior)
                    if joint["status"]=="held_profile_consistent":
                        updated=np.asarray(joint["pose"])
                        shift,angle=pose_distance(pose,updated)
                        if shift<=.0015 and angle<=3. and joint["tilt_deg"]<=8:
                            return updated,joint["wrist"]
            raise Rejected("return wrist pose unresolved")
        return pose, check
    pose, audit["wrist"] = observe()
    if preview.get("gap_yogurt"):
        from full_shelf_temporal_track import bounded_wrist_refit
        turn_wrist = sensor_views(hold.env.get_obs(),np.linalg.inv(frame))["wrist"]
        correction = audit["wrist_refit"] = bounded_wrist_refit(turn_wrist,pose,model,colors)
        if correction["status"] != "held_profile_consistent":
            raise Rejected("gap turn wrist fit failed")
        # Propagate the observed attachment for later wrist checks, not the nominal grasp.
        wrist0 = turn_wrist[3].copy()
        package = np.asarray(correction["pose"])
    checker = SharedExitCheck(hold.env, target, frame, planner)
    bias=None
    if report.get("matched_turn_bias_rad") is not None:
        bias=np.asarray(report["matched_turn_bias_rad"])
        if (not report.get("encoder_pilot_verified") or bias.shape!=(7,)
                or not np.max(abs(last-start-bias))<=.0002):
            raise Rejected("loaded turn changed before return sweep")
        audit["start_bias_rad"]=bias.tolist()
    sight_loop = os.getenv("SIM_LIT_SIGHT_LOOP") == "1"
    if sight_loop:
        if (bias is None or not report.get("paired_turn_required")
                or report.get("contact_plan_sha") not in REST_TURN_PROOFS
                or REST_TURN_PROOFS[report["contact_plan_sha"]] != report["return_sha"]
                or report.get("rest_carry_sha") != "b01edb956a90478171db342c88a4d90cc03f9e99f3156e5f6774c0ee0b6e616b"
                or preview.get("bridge_samples") != 70 or preview.get("stage") != "fixed_center"
                or not preview.get("visual_hover") or preview.get("front_offset_m")
                or "upright_dimensions" in preview or observe_lip is not None):
            raise Rejected("unmatched Lit aisle visual precheck")
    entry_proof = os.getenv("SIM_LIT_SIGHT_ENTRY")
    if entry_proof is not None:
        if (not sight_loop or os.getenv("SIM_VERTICAL_RESERVE") != "1"
                or hashlib.sha256(Path(entry_proof).read_bytes()).hexdigest() !=
                "d292773dba8d26da8598e6727973a94d1df38196d0f00fb9258d4b46e7f8d23d"):
            raise Rejected("Lit entry requires matched hover proof and vertical reserve")
    samples = return_preview(checker, guard, pose, last, start, preview, audit,
                             diagnostic_bias=bias, sight_loop=sight_loop, sight_entry=entry_proof is not None)
    if preview.get("gap_yogurt") and not audit["end_deg"] <= 3.:
        raise Rejected("gap hover would exceed local leveling envelope")
    if not (audit["end_deg"] <= 8 and np.linalg.norm(audit["hover_error_m"]) <= .005):
        raise Rejected("predicted return hover off target")
    route = np.asarray(audit["shifted_route_rad"]) + (last - preview["prefix_arm_paths_rad"][-1][-1])
    cut = preview["bridge_samples"]
    if not 0 < cut < len(route) or not audit["tilts_deg"][cut-1] <= 8:
        raise Rejected("bottle not upright at planned reentry")
    segments = [return_commands(last, route[:cut], float(hold.env.control_timestep)),
                return_commands(route[cut-1], route[cut:], float(hold.env.control_timestep))]
    if bias is not None:
        if observe_lip is not None:
            raise Rejected("calibrated return requires the screened two-stage route")
        segments=[np.vstack([s,np.repeat(s[-1:],8,axis=0)]) for s in segments]
    if report.get("contact_plan_sha")=="b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688":
        # Let the loaded elbow settle before measuring the eight-frame hover plateau.
        segments[1]=np.vstack([segments[1],np.repeat(segments[1][-1:],12,axis=0)])
    trace = report["return_trace"] = []
    if dry_bridge and not report.get("bridge_sha"):
        report["status"] = "yogurt_upright_return_geometry_checked"
        return
    if dry_bridge and not audit["peak_deg"] <= 8:
        raise Rejected("upright path exceeds tilt envelope")
    stages = [("aisle",cut-1,segments[0]),("hover",len(route)-1,segments[1])]
    if observe_lip is not None:
        stages[1:] = lip_stages(route,samples,cut,-.25117233395576477,float(hold.env.control_timestep))
    for label, end, commands in stages:
        audit["stage"] = label
        try:
            if not guard.held() or guard.deck_clear_substeps < 40:
                raise Rejected("unsteady grasp before return")
            if report.get("rest_carry_sha"):
                if label=="aisle":
                    anchor,drive,measured=pose,last,start
                elif label=="hover":
                    anchor=np.asarray(audit["aisle"]["pose"])
                    drive=np.asarray(trace[-1]["commanded_rad"])
                    measured=hold.joints_now()[4:11].copy()
                else:
                    raise Rejected("unexpected rest reentry stage")
                check_loaded_commands(SharedExitCheck(hold.env,target,frame,planner),
                                      guard.shelf_arm_frames,anchor,drive,measured,commands,
                                      audit.setdefault("loaded_commands",{}).setdefault(label,{}))
            if label == "lip":
                waiting = audit["lip_views"] = []
                tail = []
                commands = np.vstack([commands,np.tile(commands[-1],(160,1))])
            for ci,command in enumerate(commands):
                guard.step(command, grip)
                arm = hold.joints_now()[4:11].copy()
                if report.get("encoder_pilot_verified"):
                    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
                    if not np.all((arm>=limits[:,0]) & (arm<=limits[:,1])):
                        raise Rejected("measured return beyond joint limit")
                forces = guard.finger_readback()
                trace.append(dict(commanded_rad=command.tolist(), measured_rad=arm.tolist(),
                                  motion=guard.lift_measurement, **forces))
                if (not guard.held() or guard.deck_clear_substeps < 40 or np.max(abs(arm-command)) > .025
                        or any(not .35 <= x["force_n"] <= 50 for x in forces.values())):
                    raise Rejected("return lost held tracking")
                if label=="lip":
                    elapsed = ci+1-(len(commands)-160)
                    if elapsed>=0 and elapsed%5==0:
                        read = observe_lip(sensor_views(hold.env.get_obs(),np.linalg.inv(frame)))
                        fit = read["estimate"].get("deck_sensitivity",{}).get("0.0",{}).get("fit")
                        witness = None
                        if fit:
                            xyz = np.asarray(fit["origin_m"])
                            witness = np.r_[xyz,xyz+.1*np.asarray(fit["upright"])].tolist()
                        tail.append(witness)
                        waiting.append(dict(step=elapsed, measurement=read))
                        if elapsed>=40:
                            decision = waiting[-1]["decision"] = lip_decision(tail,waiting)
                            if decision == "occupied":
                                report["status"] = "rear_occupied_at_lip"
                                raise Rejected("rear bottle occupies the original depth after settling")
                            if decision == "recheck_path":
                                break
                        if elapsed==160:
                            raise Rejected("rear motion or occlusion persisted at shelf edge")
            current, check = observe()
            error = float(np.linalg.norm(current[:3,3] - samples[end,:3,3]))
            tilt = float(np.degrees(np.arccos(np.clip(current[2,2], -1., 1.))))
            audit[label] = dict(wrist=check, error_m=error, visual_tilt_deg=tilt, pose=current.tolist(),
                                measured_jaws_m=hold.joints_now()[11:13].tolist())
            if (contact_mesh is not None and label=="hover" and (preview.get("visual_hover") or report.get("shape_release"))
                    and tilt<=8 and error<=.005 and check.get("status")=="three_view_contact_pose"):
                if report.get("shape_release"):
                    if hover_reference is None:
                        raise Rejected("shape release requires independent hover encoders")
                    report["load_bias_rad"]=paired_hover_bias(hover_reference,trace)
                    audit["bias_source"]="matched_shape_encoders"
                elif report.get("compound_transfer") and hover_reference is not None:
                    report["load_bias_rad"]=paired_hover_bias(hover_reference,trace)
                    audit["bias_source"]="verified_same_pose_encoders"
                else:
                    report["load_bias_rad"]=stationary_load_bias(trace,last-start)
            if bias is not None:
                audit[label]["plateau_rad"]=check_loaded_return_plateau(trace,bias)
            if not (tilt <= 8 and error <= .005 and loaded_tracking_ok(command-arm,report.get("load_bias_rad",bias))):
                raise Rejected("return checkpoint not confirmed")
            from full_shelf_temporal_track import refine_held_profile
            checkpoint_obs=hold.env.get_obs()
            if label=="hover" and "hover_joint_refit" in audit:
                from probe_simulation import level_observation
                checkpoint_obs=level_observation(checkpoint_obs)
                capture(checkpoint_obs,out/"hover_recheck.npz",include_right_head=True)
            if label=="aisle" and bias is not None and os.getenv("SIM_AISLE_DETAIL")=="1":
                from probe_simulation import level_observation
                checkpoint_obs=level_observation(checkpoint_obs)
                capture(checkpoint_obs,out/"aisle_stereo_detail.npz",include_right_head=True)
            checkpoint_views=sensor_views(checkpoint_obs,np.linalg.inv(frame))
            wrist=checkpoint_views["wrist"]
            if label=="aisle" and bias is not None and os.getenv("SIM_AISLE_DETAIL")=="1":
                aisle_detail=checkpoint_views
            if label=="hover" and "hover_midpoint_m" in audit:
                from full_shelf_temporal_track import hover_bin_center
                wrist=hover_bin_center(wrist)
            if contact_mesh is not None and label=="hover":
                audit[label]["refinement"]=check
                continue
            if coffee:
                from full_shelf_temporal_track import refine_sim_landing
                refined = audit[label]["refinement"] = refine_sim_landing(wrist,current,coffee_mesh,colors)
                if label=="aisle":
                    audit["aisle_camera"] = wrist[3].tolist()
            elif label=="aisle" and bias is not None:
                fixed={name:checkpoint_views[name] for name in ("head","right_head")}
                refined=audit[label]["refinement"]=refine_held_profile(
                    wrist,current,model,colors,fixed=fixed,pooled=True)
            else:
                refined = audit[label]["refinement"] = refine_held_profile(
                    wrist,current,hover_model if label=="hover" else model,colors)
            paired = (coffee and label=="hover" and audit.get("paired_hover") and
                      np.allclose(refined["pose"],check["pose"],rtol=0,atol=1e-7))
            if (not paired and refined["status"] != "held_profile_consistent") or not refined["tilt_deg"] <= 8:
                raise Rejected("independent held profile checks disagree")
            if label=="hover" and "hover_joint_refit" in audit:
                final=np.asarray(refined["pose"])
                shift,angle=pose_distance(current,final)
                if not (shift<=.00075 and angle<=.5 and
                        np.linalg.norm(final[:3,3]-samples[end,:3,3])<=.005):
                    raise Rejected("hover wrist recheck disagrees with stereo fit or route")
            if label=="aisle" and bias is not None:
                # Recheck the rest of the measured sweep at the new encoder and wrist anchor.
                fresh=SharedExitCheck(hold.env,target,frame,planner)
                remaining=(segments[1] if report.get("rest_carry_sha") else route[cut:])+(arm-command)
                lim=np.asarray(fresh.pp.joint_limits)[fresh.indices]
                lane=audit[label]["lane_recheck"]=guard.shelf_arm_frames.audit(arm,remaining)
                if (lane["status"]!="shelf_arm_frames_passed"
                        or not np.all((remaining>=lim[:,0]) & (remaining<=lim[:,1]))):
                    raise Rejected("remaining loaded path outside shelf corridor")
                for key,origin in (("projected",current),("refined",np.asarray(refined["pose"]))):
                    checks=check_lift_prefix(fresh,origin,remaining,arm_reference=arm)
                    audit[label][key+"_resweep"]=checks
                    if any(item["support_contacts"] for item in checks):
                        raise Rejected("remaining loaded path loses deck clearance")
            if label=="aisle" and report.get("shape_release") and not report.get("contact_barrel"):
                # Keep only the last verified in-episode view; never reuse a previous trial's images.
                reference=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
                guard.aisle_reference_views={k:tuple(np.array(a,copy=True) for a in reference[k])
                                             for k in ("head","right_head","wrist")}
        finally:
            actual = np.linalg.solve(frame, matrix(target))
            audit[label + "_audit_only"] = actual.tolist()
            capture(hold.env.get_obs(), out / f"recipe_return_{label}.npz", include_right_head=True)
    if os.getenv("SIM_PAIRED_BOTTLE_SCREEN")=="1":
        if audit.get("bias_source")!="verified_same_pose_encoders" or label!="hover":
            raise Rejected("missing paired loaded return")
        visual,mesh,deck=screen_registered_level(guard,frame,target,planner,out,report,os.environ["SIM_REGISTERED_HOVER_REFERENCE"],colors)
        if proof_path:=os.getenv("SIM_REGISTERED_LEVEL_PROOF"):
            from shelf_base_repair import support_mesh
            from inspect_rest_hover import verify_level_sweep
            digest=registered_level_witness(Path(proof_path).read_bytes(),report)
            if (guard.phase!="lift" or visual[2,2]<np.cos(np.deg2rad(3.))
                    or "rest_open_reference_m" not in report or os.getenv("SIM_REST_IN_AIR_PROOF")):
                raise Rejected("invalid single-stage in-air state")
            run=report["rest_in_air"]=dict(digest=digest,contact_three_view=True,compound_transfer=True,
                                          load_bias_rad=report["load_bias_rad"])
            report["status"]="registered_level_guarded_stop"
            landing=level_stage(guard,frame,target,planner,grip,model,colors,visual,mesh,deck,out,run,
                                support_mesh(target),np.asarray(report["return_trace"][-1]["commanded_rad"]))
            stage=run["level"]
            stage["audit_summary"]=verify_level_sweep(stage)
            checked_level_endpoint(guard,stage,landing,halfway=False)
            run["final_visual_pose"]=landing.tolist()
            report["status"]="rest_level_held"
            screen_rest_seat(guard,frame,target,planner,model,out,report,proof_path)
            if seat:=os.getenv("SIM_WATER_SEAT"):
                if hashlib.sha256(Path(seat).read_bytes()).hexdigest()!=WATER_SEAT_SCREEN:
                    raise Rejected("wrong registered water screen")
                simulate_rest_seat(guard,frame,target,planner,grip,model,colors,mesh,deck,out,report,seat)
            return
    if entry_proof and os.getenv("SIM_LIT_DETAIL_CAPTURE") == "1":
        from probe_simulation import level_observation
        if label != "hover" or os.getenv("SIM_LEVEL_STEREO_DETAIL") != "1" or os.getenv("SIM_LANDING_DETAIL") != "1":
            raise Rejected("native stereo hover capture unavailable")
        capture(level_observation(hold.env.get_obs()), out / "recipe_hover_detail.npz", include_right_head=True)
        if os.getenv("SIM_REST_LEVEL_PREVIEW"):
            visual,deck = preview_rest_level(guard,frame,target,planner,model,colors,report,out,os.environ["SIM_REST_LEVEL_PREVIEW"])
    report["status"] = "coffee_held_hover" if coffee else "yogurt_held_hover"
    proof = os.getenv("SIM_REST_IN_AIR_PROOF")
    if proof:
        if not (entry_proof and os.getenv("SIM_LIT_DETAIL_CAPTURE")=="1" and os.getenv("SIM_REST_LEVEL_PREVIEW")):
            raise Rejected("missing simultaneous loaded precheck")
        simulate_rest_level(guard,frame,target,planner,grip,model,colors,visual,deck,out,report,proof)
        if os.getenv("SIM_REST_SEAT_PREVIEW")=="1":
            screen_rest_seat(guard,frame,target,planner,model,out,report,proof)
            if os.getenv("SIM_REST_SEAT_PROOF"):
                simulate_rest_seat(guard,frame,target,planner,grip,model,colors,visual,deck,out,report,
                                   os.environ["SIM_REST_SEAT_PROOF"])


from shape_skill import SHAPE_TRIALS as REVIEWED_SHAPES

SHAPE_LEGS = {
    "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba": (6,4,4,4,4,3,3,4,41),
    "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f": (6,4,4,4,4,3,4,38),
    "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def": (6,4,4,4,4,3,3,4,40),
    "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0": (6,4,4,4,4,3,4,38),
    "e7820e4066e2c825e76fda1772ea77d7c947f5ee9f5e27f41f37f0e3cc9f653d": (6,3)+(4,)*9+(10,16),
    "af8bce3e5578d700764849889f2066e27238867bc94bc7bd16c7823c56d4def7": (6,)+(3,)*7+(14,10,17,31),
    **{digest: trial.prefix_lengths for digest,trial in REVIEWED_SHAPES.items()
       if trial.mirror_sweep and trial.grip and trial.prefix_lengths},
    "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4": (6,3)+(4,)*15+(21,6),
    "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187": (6,3,3,3,4,3,3,4,31),
    "b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688": (6,)+(3,)*10+(20,10,24,31),
    "4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c": (6,)+(3,)*13+(21,9,28,31),
}


def reviewed_leg_count(preview, *, coffee=False, compound=False, plan_sha=None):
    lane = preview.get("retreat_corridor", {})
    n = lane.get("waypoints")
    if compound or plan_sha in SHAPE_LEGS:
        paths=preview.get("prefix_arm_paths_rad",[])
        lengths=SHAPE_LEGS.get(plan_sha,(6,3,4,3,3,4,31))
        if (coffee or type(n) is not int or n!=len(lengths)-2 or preview.get("status")!="dry_transfer_to_hover_verified"
                or preview.get("completed_prefix")!=["lift"]+[f"retreat_corridor_{i:02}" for i in range(1,n+1)]+["right_in_aisle"]
                or [np.shape(p) for p in paths]!=[(k,7) for k in lengths]
                or not all(np.isfinite(p).all() for p in paths)
                or np.shape(lane.get("payload_centers_shelf_m"))!=(n,3)
                or not np.isfinite(lane["payload_centers_shelf_m"]).all()):
            raise Rejected("unverified compound carry route")
        return n
    if coffee and preview.get("gap_center"):
        paths = preview.get("prefix_arm_paths_rad",[])
        if (n != 2 or preview.get("completed_prefix") !=
                ["lift","withdraw_while_horizontal","raise_in_aisle","right_in_aisle"]
                or [np.shape(path) for path in paths] != [(6,7),(15,7),(5,7),(30,7)]
                or not all(np.isfinite(path).all() for path in paths)
                or np.shape(lane.get("payload_centers_shelf_m")) != (2,3)
                or not np.isfinite(lane["payload_centers_shelf_m"]).all()):
            raise Rejected("unverified centered coffee aisle path")
        return n
    if (type(n) is not int or n not in ((5,) if coffee else (7, 8)) or np.shape(lane.get("payload_centers_shelf_m")) != (n, 3)
            or not np.isfinite(lane["payload_centers_shelf_m"]).all()
            or preview.get("completed_prefix") != ["lift"] + [f"retreat_corridor_{i:02}" for i in range(1,n+1)] + ["right_in_aisle"]
            or len(preview.get("prefix_arm_paths_rad", [])) != n+2
            or np.shape(preview["prefix_arm_paths_rad"][-1]) != (31,7)):
        raise Rejected("unverified yogurt retreat: inconsistent route or missing righting endpoint")
    return n


def encoder_held_pose(pose, axis, initial_lr, current_lr):
    """Project the common pad travel onto Fetch gripper +Y in shelf coordinates."""
    from can_pad_feedback import midpoint_shift, encoder_rl
    from dataset_station import FINGERS
    axis=np.asarray(axis,float)
    initial,current=(encoder_rl(FINGERS,q) for q in (initial_lr,current_lr))
    shift=midpoint_shift(initial,current)
    if (axis.shape!=(3,) or not abs(np.linalg.norm(axis)-1.)<1e-4 or
            abs(shift)>.002 or abs(sum(initial)-sum(current))>.0005):
        raise Rejected("held jaw midpoint outside verified compliance range")
    corrected=np.array(pose,float,copy=True)
    corrected[:3,3]+=axis*shift
    return corrected, float(shift)


# Indexed by rest plan, populated only after independent turn/hover sweep review.
REST_TURN_PROOFS = {
    "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def":
        "a2c9120148fa62ae5e0363de5e1b2301bc9ca2f3d359d6645b0226f1560cbb53",
    "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f":
        "ac0de14c2261697a2f7f93cd153ea9fc374297e3cbd18a0a575351a936b52efd",
    "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba":
        "df45c6e5b7de878e1aaa9fabee0211f970ec112a25176c6545d8a172729c7d60",
    "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0":
        "c17d4e2261679559012ac3adad4aba39c2cbd91fe67f5ee08e5722392f5e56cd",
    "e7820e4066e2c825e76fda1772ea77d7c947f5ee9f5e27f41f37f0e3cc9f653d":
        "10061657255f2a18581c11a72841f1dcff20e44149730b285625c768bfaf1a27",
}


TURN_CALIBRATIONS = {
    "6531c2487c94b58e0326ec3e9fc576461c11bd9a19d01b3ee4624b724dfb09e7":
        ("yogurt_righting_guarded_stop","retreat endpoint not confirmed",8),
    "3f1b9a66096ebe12138b38c2546dd5d35069c5793a1d19de0fdb6e9541ff971c":
        ("yogurt_righting_guarded_stop","retreat endpoint not confirmed",7),
    "ee026ab1c6f5c855ecf5c6cb72c7e23ee601d39c25b7bfef7a4c614c856c3804":
        ("yogurt_righting_guarded_stop","retreat endpoint not confirmed",8),
    "c42bc72d5e28d2c806beb3ab5b009b3d4be5eb37decb394e1a08175a7fb92cbd":
        ("yogurt_righting_guarded_stop","retreat endpoint not confirmed",7),
    "eb4f7400e0c64251fa8eda81776a5e2278b5f2c34b4b7a2d031e9375e29a64ed":
        ("yogurt_held_upright",None,12),
    "3256174b157997533ed21f79b20a003a23ae30dbea1651d6c074bd368d112363":
        ("yogurt_held_upright",None,12),
    # Encoder-only reference; the wrist ambiguity must be checked again in the new run.
    "4cb3b0016f63fc3c4037131fcfc3c56f05535bf5a23c7a04107af845f806ec2b":
        ("yogurt_righting_guarded_stop","retreat endpoint not confirmed",15),
}


def replay_turn_residual(path,plan_sha,goal,endpoint):
    from shared_wall_batch import clean_contact_history
    raw=Path(path).read_bytes()
    expected=TURN_CALIBRATIONS.get(hashlib.sha256(raw).hexdigest())
    if not expected:
        raise Rejected("unknown turn reference")
    v=json.loads(raw)["trials"][0]["active_view"]
    if (plan_sha!=v["contact_plan_sha"] or (v["status"],v.get("reason"),len(v["retreat"]))!=expected
            or any(r["wrist"]["status"]!="wrist_pose_confirmed_against_offsets" for r in v["retreat"])
            or not v["retreat"][-1]["center_error_m"]<=.005
            or not clean_contact_history(v) or not v.get("encoder_pilot_verified")):
        raise Rejected("different turn trajectory")
    return turn_plateau_correction(v["retreat"][-1]["trace"],goal,endpoint)


def turn_plateau_correction(trace,goal,endpoint):
    """Match the loaded drive endpoint before reusing encoder error in simulation."""
    trace=trace[-8:]
    if (len(trace)!=8 or np.shape(goal)!=(7,) or np.shape(endpoint)!=(7,)
            or not all(.35 <= s[side]["force_n"] <= 50 for s in trace for side in ("left","right"))):
        raise Rejected("turn reference needs eight bilateral samples")
    measured=np.asarray([s["measured_rad"] for s in trace])
    drive=np.asarray([s["commanded_rad"] for s in trace])
    if (measured.shape!=(8,7) or drive.shape!=(8,7)
            or not np.isfinite(np.vstack((goal,endpoint,measured,drive))).all()
            or np.max(abs(drive-endpoint))>.0002):
        raise Rejected("turn drive endpoint mismatch")
    if not np.max(np.ptp(measured,axis=0))<.0002 or not np.max(np.ptp(drive,axis=0))<1e-6:
        raise Rejected("turn load not stationary")
    bias=np.median(drive-measured,axis=0)
    trim=.65*(goal-np.median(measured,axis=0))
    if not np.max(abs(trim))<=.00445 or not np.max(abs(bias))<=.009:
        raise Rejected("turn correction outside calibrated range")
    return trim,bias


def loaded_turn_prediction(drive, predicted, start, goal, bias, dt):
    """Blend from measured entry lag to the independently recorded upright load."""
    delta=drive[-1]-bias-predicted[-1]
    if (not np.max(abs(bias))<=.009 or not np.max(abs(delta))<=.009
            or not np.max(abs(drive[-1]-bias-goal))<=.005 or not 0<dt<=.1):
        raise Rejected("turn load prediction outside screened branch")
    u=np.arange(1,len(predicted)+1)[:,None]/len(predicted)
    path=predicted+u**3*(10-15*u+6*u*u)*delta
    padded=np.vstack((start,start,path,path[-1]))
    if (not np.isfinite(path).all() or np.max(abs(np.diff(padded,axis=0)))>.9*dt
            or np.max(abs(np.diff(padded,n=2,axis=0)))>2.5*dt**2):
        raise Rejected("loaded prediction exceeds joint rate bounds")
    return path


def held_wrist_pose(guard,frame,view,wrist0,package,report,evidence,stage):
    rigid=view[3] @ np.linalg.inv(wrist0) @ package
    if not report.get("encoder_pilot_verified"):
        return rigid
    axis=np.linalg.solve(frame,matrix(guard.palm))[:3,1]
    estimated,shift=encoder_held_pose(rigid,axis,report["preload_trace"][-1]["measured_m"],
                                     guard.hold.joints_now()[11:13])
    evidence[stage+"_pad_shift_m"]=shift
    return estimated


def water_withdraw(guard, frame, target, planner, candidate, package, grip, model, colors, wrist0, out, report,
                   *, corridor=0, coffee_mesh=None):
    hold = guard.hold
    wheat = (report.get("contact_plan_sha")=="c7ee83417c99f7508b090207a5261b81a29eff1eee359c2b15ecad7d07f7d524"
             and report.get("yogurt_lift_sha")=="e3e892d41338db5959eb8b9228b738def9efd62d2fd239d6dddeb8b0d9a5b368"
             and report.get("stationary_proof")=="a67bfab7fc24d257cec27cdf1ec567210702e9e458432632120eaf602c273b74")
    if corridor == 9 and report.get("contact_plan_sha") not in SHAPE_LEGS and not (report.get("righting_sha") or wheat):
        raise Rejected("righting requires prior retreat")
    if corridor:
        report.setdefault("retreat", [])
    coffee = coffee_mesh is not None
    if coffee and not (corridor and report.get("can_exit_sha")):
        raise Rejected("unverified coffee route")
    compound=report.get("compound_transfer",False)
    plan_sha=report.get("contact_plan_sha")
    n = reviewed_leg_count(candidate["carry_preview"], coffee=coffee,compound=compound,plan_sha=plan_sha) if corridor else 0
    turning = corridor == n+1
    if plan_sha in SHAPE_LEGS and corridor and corridor>1 and report.get("status")!=(
            "yogurt_retreat_verified" if turning else "yogurt_retreat_partial"):
        raise Rejected("shape transfer requires confirmed preceding segment")
    live=report.get("contact_plan_sha")=="cc16a42b4bb398336e0be6f96bb2aec55cfc874ed096775917785d51713554ab" and report.get("yogurt_lift_sha")=="50543a895a3a7cdab0ba6f8bce4a47316e8c9ca285247144e8bc636d0732d55d"
    live = live or wheat or compound or (plan_sha in SHAPE_LEGS and report.get("yogurt_lift_sha"))
    if turning and (not (coffee or report.get("righting_sha") or live) or report.get("status") !=
                    ("coffee_retreat_verified" if coffee else "yogurt_retreat_verified")):
        raise Rejected("righting requires a verified retreat and screened rotation")
    report["status"] = ("yogurt_righting_guarded_stop" if turning else
                        "yogurt_retreat_guarded_stop" if corridor else "water_withdraw_guarded_stop")
    evidence = dict(commands=0, trace=[])
    if corridor:
        legs = report.setdefault("retreat", [])
        preview = candidate["carry_preview"]
        if (not (coffee or report.get("yogurt_retreat_sha") or live) or not 1 <= corridor <= n+1 or len(legs) != corridor - 1
                or (not wheat and report["observed_lift_m"] < .024)
                or (wheat and not (report["lift_commands"]==133 and n==8
                                   and abs(report["observed_lift_m"]-.02301335334777832)<.0001))):
            raise Rejected("unverified yogurt retreat sequence")
        evidence["leg"] = corridor
        legs.append(evidence)
    else:
        report["withdraw"] = evidence
    if not guard.held() or not report.get("lifted") or guard.deck_clear_substeps < 40:
        raise Rejected("water withdrawal requires sustained free-space grasp")
    started=perf_counter()
    wrist = sensor_views(hold.env.get_obs(), np.linalg.inv(frame))["wrist"]
    moved = held_wrist_pose(guard,frame,wrist,wrist0,package,report,evidence,"start")
    fit = dict(origin_m=moved[:3, 3].tolist(), upright=moved[:3, 2].tolist())
    def verify(view, estimate, axis):
        if not coffee:
            return confirm_wrist_against_offsets(view, axis, model, colors, exact_profile=live)
        from full_shelf_temporal_track import refine_sim_landing
        check = refine_sim_landing(view, estimate, coffee_mesh, colors)
        if check["status"] != "held_profile_consistent":
            return check
        shift, angle = pose_distance(estimate, np.asarray(check["pose"]))
        if not (shift <= .0015 and angle <= 3.):
            raise Rejected("coffee shifted during loaded transfer")
        return dict(status="wrist_pose_confirmed_against_offsets", cad=check)
    confirmation = verify(wrist, moved, fit)
    checked_view=perf_counter()
    elapsed=evidence["timing_seconds"]=dict(initial_view=checked_view-started)
    evidence.update(visual_pose=fit, wrist=confirmation)
    if confirmation["status"] != "wrist_pose_confirmed_against_offsets":
        raise Rejected("loaded wrist pose unresolved before withdrawal")
    last = np.asarray(report["lift_force_trace"][-1]["commanded_rad"])
    start = hold.joints_now()[4:11].copy()
    dt = float(hold.env.control_timestep)
    if corridor:
        if corridor > 1:
            last = np.asarray(legs[-2]["trace"][-1]["commanded_rad"])
        paths = preview["prefix_arm_paths_rad"]
        centers = preview["retreat_corridor"]["payload_centers_shelf_m"]
        if candidate.get("approach_mode_gap_lift"):
            paths, centers = lateral_first_gap_route(preview)
            evidence["lateral_first_goal_m"] = centers[min(corridor,n)-1].tolist()
        slow=(os.getenv("SIM_REST_SLOW_SECOND")=="1" and corridor==2 and
              report.get("rest_carry_sha")=="6d6f9027e187a6f60b7676713c3d0abe325d5419fe155cda922355aecb116c89")
        evidence["interpolation"]=40 if slow else 20
        segment=loaded_turn if turning and len(paths[corridor])>31 else loaded_segment
        commanded, predicted = segment(np.asarray(paths[corridor-1][-1]), np.asarray(paths[corridor]),
                                             start, last, dt, interpolation=evidence["interpolation"],
                                             loaded_feedback=report.get("encoder_pilot_verified") is True)
        diagnostic_bias=None
        if turning and os.environ.get("SIM_TURN_RESIDUAL"):
            if ((report.get("return_sha") and not report.get("paired_turn_required"))
                    or not report.get("encoder_pilot_verified")):
                raise Rejected("turn correction requires isolated turn replay")
            trim,diagnostic_bias=replay_turn_residual(os.environ["SIM_TURN_RESIDUAL"],plan_sha,
                                                       np.asarray(paths[corridor][-1]),commanded[-1])
            evidence["turn_trim_rad"]=trim.tolist()
            commanded,predicted=blend_loaded_residual(commanded,predicted,last,start,start+trim,dt)
        if candidate.get("approach_mode_gap_lift") and corridor == 3:
            reference = np.asarray(paths[2][-1])
            evidence["branch_correction_rad"] = (reference-start).tolist()
            commanded, predicted = blend_loaded_residual(commanded, predicted, last, start, reference, dt)
    else:
        commanded, predicted = loaded_withdrawal_preview(candidate["carry_preview"], last, start, dt)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    if (corridor==15 and plan_sha=="31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4"
            and os.environ.get("SIM_OUTWARD_TRIM")=="1"):
        if not report.get("three_node_verified") or not report.get("load_correction") or n!=17:
            raise Rejected("unverified loaded clearance branch")
        slot=np.linalg.inv(checker.scene.plan_from_slot)
        robot=checker.pp
        def tip_fk(arm):
            state=checker.start.copy()
            state[checker.indices]=arm
            robot.pinocchio_model.compute_forward_kinematics(state)
            return slot @ robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
        offset=outward_clearance_trim(tip_fk,predicted[-1],commanded[-1],np.asarray(paths[corridor][-1]))
        evidence["outward_trim_rad"]=offset.tolist()
        commanded,predicted=blend_loaded_residual(commanded,predicted,last,start,start+offset,dt)
    before_sweeps=perf_counter()
    elapsed["path_generation"]=before_sweeps-checked_view
    extra_sweeps=[]
    if turning and diagnostic_bias is not None and plan_sha in {
            "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def",
            "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f",
            "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0",
            "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba"}:
        extra_sweeps.append(("constant_lag",start,predicted))
        goal=np.asarray(paths[corridor][-1])
        predicted=loaded_turn_prediction(commanded,predicted,start,goal,diagnostic_bias,dt)
        evidence["predicted_endpoint_rad"]=predicted[-1].tolist()
    for name, initial, nodes in (("measured", start, predicted), ("drive", last, commanded), *extra_sweeps):
        lane = evidence[name + "_lane"] = guard.shelf_arm_frames.audit(initial, nodes)
        if (lane["status"] != "shelf_arm_frames_passed" or not np.isfinite(nodes).all()
                or np.any(nodes < limits[:, 0]) or np.any(nodes > limits[:, 1])):
            raise Rejected("withdrawal enters a blocked arm region")
        try:
            evidence[name] = check_lift_prefix(checker, moved, nodes, arm_reference=initial)
        except Rejected:
            if candidate.get("approach_mode_gap_lift"):
                from mplib.collision_detection.fcl import CollisionRequest
                slot = np.linalg.inv(checker.scene.plan_from_slot)
                evidence["blocked_points"] = [
                    dict(links=[pair.link_name1, pair.link_name2],
                         shelf_m=(slot[:3,:3] @ np.asarray(hit.pos) + slot[:3,3]).tolist(),
                         normal=(slot[:3,:3] @ np.asarray(hit.normal)).tolist())
                    for pair in checker.world.check_collision(CollisionRequest(num_max_contacts=8, enable_contact=True))
                    for hit in pair.res.get_contacts()]
            raise
        if any(item["support_contacts"] for item in evidence[name]):
            raise Rejected("withdrawal requires an airborne target for all offsets")
    before_motion=perf_counter()
    elapsed["sweeps"]=before_motion-before_sweeps
    try:
        dwell = 20 if turning and report.get("encoder_pilot_verified") else 12
        evidence["dwell_ticks"] = dwell
        for command in np.vstack((commanded, np.repeat(commanded[-1:], dwell, axis=0))):
            evidence["commands"] += 1
            guard.step(command, grip)
            actual = hold.joints_now()[4:11].copy()
            evidence["trace"].append(dict(commanded_rad=command.tolist(), measured_rad=actual.tolist(),
                                          motion=guard.lift_measurement, **guard.finger_readback()))
            if report.get("encoder_pilot_verified") and not np.all((actual>=limits[:,0]) & (actual<=limits[:,1])):
                raise Rejected("measured loaded withdrawal beyond joint limit")
            if (not guard.held() or np.max(abs(actual - command)) > .025 or guard.deck_clear_substeps < 40
                    or any(not .35 <= evidence["trace"][-1][side]["force_n"] <= 50 for side in ("left","right"))):
                raise Rejected("loaded withdrawal lost bilateral grasp or arm tracking")
        after_motion=perf_counter()
        elapsed["guarded_motion"]=after_motion-before_motion
        final_obs = hold.env.get_obs()
        final_views = sensor_views(final_obs, np.linalg.inv(frame))
        final = final_views["wrist"]
        pose = held_wrist_pose(guard,frame,final,wrist0,package,report,evidence,"end")
        end = dict(origin_m=pose[:3, 3].tolist(), upright=pose[:3, 2].tolist())
        delta = pose[:3, 3] - moved[:3, 3]
        evidence.update(end=end, displacement_m=delta.tolist(),
                        final_wrist=verify(final, pose, end))
        elapsed["final_view"]=perf_counter()-after_motion
        if corridor:
            center = pose[:3, 3] + .5 * model.z[-1] * pose[:3, 2]
            expected = centers[min(corridor,n)-1]
            if turning:
                evidence["visual_tilt_deg"] = float(np.degrees(np.arccos(np.clip(pose[2, 2], -1., 1.))))
                if not evidence["visual_tilt_deg"] <= 8.:
                    raise Rejected("held bottle not visually upright")
            evidence["center_error_m"] = float(np.linalg.norm(center - expected))
            if extra_sweeps:
                evidence["nominal_error_rad"]=float(np.max(abs(actual-goal)))
                if not evidence["nominal_error_rad"]<=.005:
                    raise Rejected("loaded turn missed nominal endpoint")
            fused=False
            if (turning and (not report.get("return_sha") or report.get("stereo_required"))
                    and report.get("encoder_pilot_verified")
                    and evidence["final_wrist"]["status"]=="wrist_pose_ambiguous"
                    and evidence["center_error_m"]<=.005 and np.max(abs(actual-predicted[-1]))<=.005):
                from full_shelf_temporal_track import axial_witness
                witness=evidence["upright_views"]=axial_witness(
                    final_views,end,model,colors,evidence["final_wrist"],standing=True)
                if os.environ.get("SIM_LANDING_DETAIL")=="1":
                    from probe_simulation import landing_observation
                    from full_shelf_temporal_track import audit_upright_detail
                    detail=landing_observation(final_obs)
                    capture(detail,out/"recipe_turn_detail.npz",include_right_head=True)
                    native=sensor_views(detail,np.linalg.inv(frame))["wrist"]
                    evidence["detail_views"]=audit_upright_detail(native,end,model,colors)
                    if os.environ.get("SIM_TURN_STEREO")=="1" and diagnostic_bias is not None:
                        from full_shelf_temporal_track import fused_turn_observation
                        evidence["fused_turn"]=fused_turn_observation(
                            final_views,native,end,model,colors,evidence["final_wrist"])
                        fused=evidence["fused_turn"]["confirmed"]
                if witness["confirmed"] and not fused:
                    preview_only=evidence["multiview_dry_run"]=dict(diagnostic_only=True,motion_authorized=False)
                    try:
                        return_preview(checker,guard,pose,command,actual,preview,preview_only,
                                       diagnostic_bias=diagnostic_bias)
                    except Rejected as exc:
                        preview_only["reason"]=str(exc)
            if ((not fused and evidence["final_wrist"]["status"] != "wrist_pose_confirmed_against_offsets")
                    or not evidence["center_error_m"] <= .005 or np.max(abs(actual - predicted[-1])) > .005):
                raise Rejected("retreat endpoint not confirmed")
            report["status"] = ("yogurt_held_upright" if turning else
                                "yogurt_retreat_verified" if corridor == n else "yogurt_retreat_partial")
            if coffee:
                report["status"] = report["status"].replace("yogurt_", "coffee_")
            if turning and not report.get("return_sha"):
                audit = report["return_preview"] = {}
                try:
                    if plan_sha=="4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c":
                        preview=dict(preview,shape_bridge_review=plan_sha)
                    if diagnostic_bias is not None:
                        audit["diagnostic_only"]=True
                        audit["loaded_bias_rad"]=diagnostic_bias.tolist()
                    return_preview(checker, guard, pose, command, actual, preview, audit,
                                   diagnostic_bias=diagnostic_bias)
                except Rejected as exc:
                    audit["reason"] = str(exc)
            return
        if (evidence["final_wrist"]["status"] != "wrist_pose_confirmed_against_offsets"
                or not .006 <= -delta[1] <= .010 or max(abs(delta[0]), abs(delta[2])) > .002):
            raise Rejected("withdrawal endpoint not confirmed")
        report["status"] = "water_withdraw_verified"
    finally:
        if turning:
            evidence["audit_only_tilt_deg"] = float(np.degrees(np.arccos(np.clip(
                frame[:3, 2] @ matrix(target)[:3, 2], -1., 1.))))
            evidence["audit_only_last_motion"] = guard.lift_measurement
        name = f"recipe_retreat_{corridor:02}.npz" if corridor else "recipe_after_withdraw.npz"
        capture(hold.env.get_obs(), out / name, include_right_head=True)


def outward_lift_offset(axis, rise):
    if (not abs(np.linalg.norm(axis)-1)<.002 or abs(axis[1])<.8
            or not 0 < axis[2]/axis[1] < .6 or not .006 <= rise <= .015):
        raise Rejected("unverified outward lift geometry")
    return min(.003, rise*axis[2]/axis[1])


MID_GRIP_STEPS={
    "b673a03ccf27c17a78841fa458502501bd9bc004635b28a8f125804104b5cd89":104,
    "b7e23b34bd2dc2a381e57be253496c2bf9cf22d3fda21c9c34c17166b8d86371":109,
}


def axial_grip_record(path,stationary_proof):
    import hashlib,json
    from pathlib import Path
    expected={104:"0255f667109f8d3b3f6ccb42db2ad29cf55fd3d92059a6489e4f00609649c1ce",
              109:"b3cf7566e66dfcacec39cfcdbb78156f19ca174b08ce130c3386a767d0eaee98"}
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected.get(MID_GRIP_STEPS.get(stationary_proof)):
        raise Rejected("axial grip evidence does not match this approach")
    view=json.loads(raw)["trials"][0]["active_view"]
    audit=view["contact_verdict"]
    if (view["status"]!="axial_regrasp_held" or view["stationary_proof"]!=stationary_proof
            or audit["initial_collisions"] or audit["collisions"]):
        raise Rejected("missing independent collision-free regrasp")
    return view["second_grasp"]


def axis_motion(start, now, height):
    """Post-step only: compare the same axial point in the moving palm frame."""
    origin=now[:3,3]-start[:3,3]
    rotation=height*(now[:3,2]-start[:3,2])
    return dict(height_m=height,origin_m=float(np.linalg.norm(origin)),
                rotation_term_m=float(np.linalg.norm(rotation)),
                center_m=float(np.linalg.norm(origin+rotation)))


def axial_pull_offsets(package,height,nominal,*,unload=False):
    center=package[:3,3]+.5*height*package[:3,2]
    dx=float(np.mean(nominal[:,0])-center[0])
    if not (np.isfinite(dx) and dx*package[0,2]<0 and abs(package[0,2])>.98 and abs(dx)>.04):
        raise Rejected("no clear pull direction toward home")
    t=np.arange(1,81)/80.
    ramp=lambda u:u**3*(10.-15*u+6*u*u)
    if unload:
        u=np.arange(1,101)/100.
        return np.column_stack((np.sign(dx)*.034*ramp(np.clip((u-.2)/.8,0.,1.)),np.zeros_like(u),
                                .003*ramp(np.minimum(1.,5*u))))
    return np.column_stack((np.sign(dx)*.034*ramp(t),np.zeros_like(t),
                            .00065*ramp(np.minimum(1.,t*4))))


def axial_pull(guard,frame,target,planner,package,nominal,model,arm,grip,out,result,colors):
    from full_shelf_temporal_track import refine_held_profile
    hold=guard.hold
    checker=SharedExitCheck(hold.env,target,frame,planner)
    start=checker.start[checker.indices].copy()
    if (not guard.held() or guard.shelf_arm_frames is None or
            not np.max(abs(start-arm))<=.005 or result.get("preload_target_n")!=12):
        raise Rejected("unsupported axial start")
    result["status"]="axial_precheck"
    proof=result["axial_pull"]=dict(commands=0,checks=[],samples=[])
    offsets=axial_pull_offsets(package,model.z[-1],nominal,unload=os.environ.get("CONTACT_AXIAL_UNLOAD")=="1")
    audit=closed_pose_audit(checker,package)
    shifts=sorted(set(supported_jaw_band(audit["support_plane_samples"],checker.label)+[0.]))
    flat=support_plane_axis(audit["axis"])
    proof["shifts_mm"]=shifts
    proof["goal_m"]=offsets[-1].tolist()
    q0=checker.start.copy()
    route=[]
    try:
        for delta in np.diff(np.vstack((np.zeros(3),offsets)),axis=0):
            dq=solve_palm_translation(checker,checker.scene.plan_from_slot[:3,:3]@delta,joint_step_max=.005)
            checker.start[checker.indices]+=dq
            route.append(checker.start[checker.indices].copy())
    finally:
        checker.start=q0
    route=np.asarray(route)
    drive=arm+(route-start)
    dt=float(hold.env.control_timestep)
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    for name,origin,path in (("measured",start,route),("command",arm,drive)):
        v=np.diff(np.vstack((origin,origin,path,path[-1])),axis=0)/dt
        if not (np.max(abs(v))<=.9 and np.max(abs(np.diff(v,axis=0)))<=2.5*dt
                and np.all(path>=limits[:,0]) and np.all(path<=limits[:,1])):
            raise Rejected("axial pull exceeds arm dynamics")
        proof[name]=guard.shelf_arm_frames.audit(origin,path)
        if proof[name]["status"]!="shelf_arm_frames_passed":
            raise Rejected("axial pull leaves lane")
        for shift in shifts:
            proof["checks"].extend(check_lift_prefix(checker,package,path,arm_reference=origin,
                                  deck_slide=True,plane_hypotheses=(flat,[shift])))
    capture(hold.env.get_obs(),out/"before_center.npz",include_right_head=True)
    center=measured_pad_center(checker,start,q0[checker.jaws])
    result["status"]="axial_pull_guarded_stop"
    guard.begin_lift(frame[:3,2])
    guard.phase="supported_roll"
    guard.require_bilateral_roll=True
    try:
        for i,q in enumerate(np.vstack((drive,np.repeat(drive[-1:],12,axis=0)))):
            proof["commands"]=i+1
            guard.step(q,grip)
            now=hold.joints_now()
            movement=measured_pad_center(checker,now[4:11],now[11:13])-center
            proof["samples"].append(movement.tolist())
            error=movement-offsets[min(i,len(offsets)-1)]
            proof["tracking"]=dict(held=guard.held(),joint_rad=float(np.max(abs(now[4:11]-q))),
                                   residual_m=error.tolist())
            if not proof["tracking"]["held"]:
                raise Rejected("axial pull lost grasp")
            if not proof["tracking"]["joint_rad"]<=.005:
                raise Rejected("axial joint tracking")
            if not np.max(abs(error))<=.003:
                raise Rejected("axial pad tracking")
    finally:
        capture(hold.env.get_obs(),out/"after_center.npz",include_right_head=True)
        point=np.array([0.,0.,.5*model.z[-1],1.])
        proof["audit_delta_m"]=(frame[:3,:3].T@((matrix(target)-guard.lift_start)@point)[:3]).tolist()
        proof["last"]=guard.lift_measurement
    result["status"]="axial_visual_check"
    views=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
    prediction=package.copy()
    prediction[:3,3]+=movement
    fit=proof["vision"]=refine_held_profile(views["wrist"],prediction,model,colors,fixed=views)
    if fit["status"]!="held_profile_consistent" or not np.linalg.norm(
            np.asarray(fit["pose"])[:3,3]-prediction[:3,3])<.003:
        raise Rejected("axial movement not visually confirmed")
    result["status"]="axial_shift_confirmed"
    if os.environ.get("CONTACT_AXIAL_OPEN")=="1":
        from supported_center import open_supported,regrasp_screen
        if not guard.lift_measurement["touching_deck"] or not guard.held():
            raise Rejected("missing supported grip before repositioning")
        guard.release_ticks=[]
        guard.release_log=out/"axial_release_substeps.jsonl.gz"
        guard.shelf_inverse=np.linalg.inv(frame)
        guard.physical_seat=True
        guard.seat_gap_ticks=0
        opening=np.asarray(result["axial_opening_m"])
        open_supported(guard,frame,target,planner,package,model,drive[-1],grip,out,result,colors,opening,nominal)
        result["status"]="axial_separated"
        post=sensor_views(hold.env.get_obs(),np.linalg.inv(frame))
        tracked=np.asarray(result["release_probe"]["tracked_pose"])
        observed=proof["post"]=refine_held_profile(post["wrist"],tracked,model,colors,fixed=post)
        if observed["status"]!="held_profile_consistent":
            raise Rejected("reacquisition after release failed")
        after=SharedExitCheck(hold.env,target,frame,planner)
        proof["regrasp"]=regrasp_screen(after,guard.shelf_arm_frames,np.asarray(observed["pose"]),
                                        dt,model,align=True,axial=True)
        if any(c["verified"] for c in proof["regrasp"]):
            result["status"]="axial_regrasp_screened"
            if os.environ.get("CONTACT_AXIAL_REGRASP")=="1":
                from supported_center import second_grasp
                choice=next(c for c in proof["regrasp"] if c["verified"])
                if getattr(guard,"second_proof",None) is not None:
                    raise Rejected("axial regrasp cannot use a can lift proof")
                witness=os.environ.get("CONTACT_AXIAL_WITNESS")
                if witness:
                    guard.second_proof=axial_grip_record(witness,result["stationary_proof"])
                    transfer=os.environ.get("CONTACT_AXIAL_TRANSFER")
                    if transfer:
                        raw=Path(transfer).read_bytes()
                        expected=("3e113255f54de7095b2cb0720e43aee8d59e57ee270436ec7f947fc6ab037918"
                                  if os.environ.get("CONTACT_DEPARTURE")=="1" else
                                  "73dd33498f3c9a08500d46582a6a7720a2b3e0f0c8608bf5fc0f84085f3b2d03")
                        if hashlib.sha256(raw).hexdigest()!=expected:
                            raise Rejected("unreviewed axial transfer")
                        view=json.loads(raw)["trials"][0]["active_view"]
                        if view["stationary_proof"]!=result["stationary_proof"]:
                            raise Rejected("transfer station mismatch")
                        guard.second_proof["reviewed_path"]=view["second_grasp"]["transfer"]
                        if os.environ.get("CONTACT_AXIAL_HOVER"):
                            if any(os.environ.get(k)!="1" for k in ("CONTACT_EXIT_LOCAL","CONTACT_EARLY_EXIT")):
                                raise Rejected("missing reviewed withdrawal settings")
                            for name,digest in (
                                ("CONTACT_AXIAL_EXIT","aec5f386179f8b832828df2b2525d70bfc261144af8e49a0e453f9f187a0f680"),
                                ("CONTACT_AXIAL_HOVER","f779ae9a586b7a25d62b35266ccd992ae8aac70c9181f3b43104e6b62c574160")):
                                data=Path(os.environ[name]).read_bytes()
                                if hashlib.sha256(data).hexdigest()!=digest:
                                    raise Rejected("unreviewed axial landing evidence")
                                trial,=json.loads(data)["trials"]
                                if trial["case"]!="SpringWater":
                                    raise Rejected("landing asset mismatch")
                            held=trial["active_view"]
                            if held["stationary_proof"]!=result["stationary_proof"]:
                                raise Rejected("hover station mismatch")
                            guard.second_proof.update(prior_hover=held["second_grasp"]["legs"][-1]["vision"]["pose"],
                                                      hover_sha256=digest,seat_asset=os.environ["CONTACT_AXIAL_ASSET"])
                record=result["second_grasp"]=dict(shift_mm=choice["shift_mm"],steps=0,axial_corridor=True,
                                                    opening_m=opening.tolist(),stage="ready")
                result["status"]="axial_regrasp_guarded_stop"
                guard.phase="withdraw"
                end=min(1.,(min(opening)-.02)/.03)
                second_grasp(guard,after,frame,target,planner,np.asarray(observed["pose"]),
                             model,drive[-1],end,out,record,colors,np.asarray(choice["arm_path"]),nominal)
                if record["stage"]=="bilateral_hold":
                    result["status"]="axial_regrasp_held"
                elif record["stage"] in ("held_hover","supported_hold"):
                    result["status"]="axial_"+record["stage"]
                elif record["stage"]=="held_clear":
                    result["status"]="axial_regrasp_clear"


def continuous_lift_path(start, prefix):
    from scipy.interpolate import CubicSpline
    points=np.vstack((start,prefix))
    if points.shape!=(7,7) or not np.isfinite(points).all():
        raise Rejected("invalid six-node lift")
    # Preserve all six waypoints and stop at the end, not at the second node.
    return CubicSpline(np.arange(7),points,bc_type="clamped")(np.arange(1,19)/3.)


def staged_outward_path(start, path):
    if path.shape!=(18,7) or not np.isfinite(path).all():
        raise Rejected("expected continuous six-node route")
    return (np.vstack((np.repeat(start[None,:],12,axis=0),path)),
            np.minimum(np.arange(1,31)/12.,1.))


def measured_pad_center(checker,arm,jaws):
    q=checker.start.copy()
    q[checker.indices]=arm
    q[checker.jaws]=jaws
    fk=checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    centers=[fk.get_link_pose(fk.get_link_names().index(side+"_gripper_finger_link"))
             .to_transformation_matrix()[:3,3] for side in ("l","r")]
    return np.linalg.solve(checker.scene.plan_from_slot,np.r_[np.mean(centers,axis=0),1.])[:3]


def require_pad_travel(delta):
    x,y,z=delta
    if not (abs(x)<=.0005 and .001<=-y<=.002 and abs(z)<=.0005):
        raise Rejected("finger midpoint did not follow the screened outward pull")


def measured_outward_check(start,current):
    delta=current[:3,3]-start[:3,3]
    if not (.001<=-delta[1]<=.002 and abs(delta[0])<=.0005 and abs(delta[2])<=.0005):
        raise Rejected("insufficient measured lateral clearance before load change")
    return delta.tolist()


def verified_plane_sweeps(rows, witness, readings, *, full=False, expected=None, continuous=False,
                           staged=False):
    if (witness.get("status")!="wrist_pose_confirmed_against_offsets"
            or not witness.get("nominal",{}).get("passed")
            or set(readings)!={"left","right"}
            or not all(x["passes_grasp_check"] and .5<=x["force_n"]<=50 for x in readings.values())):
        raise Rejected("missing live wrist or pad evidence")
    if expected is None:
        expected=[i/10 for i in range(-8,2)]
    if (0. not in expected or len(expected)<6 or [r["offset_mm"] for r in rows]!=expected):
        raise Rejected("grip differs from screened spring bottle")
    for r in rows:
        n=480 if staged else (288 if continuous else (264 if full else 80))
        for tag,count in (("measured",n),("drive",n+2)):
            a=r[tag]
            if (not isinstance(a,list) or len(a)!=1 or a[0]["samples"]!=count
                    or a[0]["lateral_mm"]!=r["offset_mm"] or a[0]["support_contacts"]):
                raise Rejected(f"blocked planar lift: {tag} at {r['offset_mm']} mm")
    return [r["measured"][0] for r in rows],[r["drive"][0] for r in rows]


LOAD_REPLAYS = {
    "8a6544d65a97aa612ff54c287dcea85900f55120bd63c14fbd262fe82f4c6136":
        ("695c92ef950d1e94cc70ee8611d6db0e3f659ddfd1987b10efebfef3b5196ee6",12),
    "ab7dfea1c6bca2f090abf72e86f102a81eac6330a5e91067022a166bb4616ec5":
        ("1e05fe1a04df5b736cc723e3f9f0937db15336418af42927539f2061f0cdacf2",12),
    "1ad318514fbf9ca4c396e1589fac85e49119b370807eff4dd4d654f3ecc46418":
        ("c5f342a53e94934920c4d142cb94ced6024af1df41798c6973f3ff8369dacd70",12),
    "80c83fd4d8a7c581d424c2af5e86768729385ecd2f87ba0d5dd2ccbbc19190cd":
        ("72f829a88520b82e29e3bbcdedd8f6963f59a5b9e0c306b5a573c6c122aefd71",12),
    "53d71852d2bf978dc9e08df75bd561397db6a56c0885cb61e217e120bdeb2b07":
        ("46850f426247350e719812de57ce351875e507ca7039bb78786ea0b533478791",20),
    "bbdfeea0341c05b0947bd0d52362c070c928beeada507d3f8ed6670f5c8be483":
        ("a26ab6a3c82ac8c6d080ee5e2e77780540f523954edd86a730255781c72e3c09",20),
    "6d22314b829464050efe030aa9b254673d68b621c537c800266ffb9e48b17248":
        ("5743b552d9489e03483a723932c03eb3e865c61a93cd625a512a9b12879b0a56",12),
    "b1106a083f94ab96af9c73276a489129e2dd5843e311517e53587aabc3c0a4be":
        ("5362e189ad94d170b4cf32d8dff4b48fc7ba33a8def0fece6ed9f6f18600a53a",20),
}


def encoder_feedforward(commands, observations, dt):
    """Use only prior encoder tracking errors on an identical two-knot lift."""
    drive = np.asarray([r["commanded_rad"] for r in observations], float)
    actual = np.asarray([r["measured_rad"] for r in observations], float)
    if (commands.shape!=(41,7) or drive.shape!=(53,7) or actual.shape!=drive.shape
            or not np.isfinite(actual).all() or not np.isfinite(drive).all()
            or not np.max(abs(drive[:41]-commands))<=.0002
            or not np.max(abs(drive[41:]-drive[40]))<=1e-7
            or not np.max(abs(drive-actual))<=.025 or not .001<=dt<=.05):
        raise Rejected("load replay differs from reviewed drive")
    delta=np.median((drive-actual)[-8:],axis=0)-(drive-actual)[0]
    # Smoothly introduce the load bias without altering the initial arm pose.
    trim=delta*min(.85,.00445/max(1e-9,np.max(abs(delta))))
    t=np.linspace(0.,1.,41)[:,None]
    route=commands+t**3*(10-15*t+6*t*t)*trim
    velocity=np.diff(route,axis=0)/dt
    if (not np.max(abs(velocity))<=.9 or
            not np.max(abs(np.diff(np.vstack((np.zeros(7),velocity,np.zeros(7))),axis=0)))<=2.5*dt):
        raise Rejected("load replay exceeds dynamics")
    return route


def continued_encoder_lift(commands, observations, dt, *, wrist_reserve=False, fraction=1.):
    if commands.shape!=(121,7):
        raise Rejected("expected six screened lift knots")
    pilot=encoder_feedforward(commands[:41],observations,dt)
    if fraction not in (1.,.82) or (wrist_reserve and fraction!=1.):
        raise Rejected("unreviewed lift compensation")
    if fraction!=1.:
        pilot=commands[:41]+fraction*(pilot-commands[:41])
    bias=pilot[-1]-commands[40]
    route=np.vstack((pilot,np.repeat(pilot[-1:],12,axis=0),commands[41:]+bias))
    if wrist_reserve:
        # Long-neck replay: measured roll exceeded its drive by 2.2 mrad.
        t=np.minimum(1.,np.arange(1,len(route)-52)/20.)
        reserve=.0025*t**3*(10-15*t+6*t*t)
        if np.max(abs(bias[-1]-reserve))>.00445:
            raise Rejected("wrist reserve exceeds load trim budget")
        route[53:,-1]-=reserve
    velocity=np.diff(route,axis=0)/dt
    if (not np.max(abs(velocity))<=.9 or
            not np.max(abs(np.diff(np.vstack((np.zeros(7),velocity,np.zeros(7))),axis=0)))<=2.5*dt):
        raise Rejected("continued lift exceeds dynamics")
    return route


def confirm_encoder_pilot(result,motion):
    if (result["lift_commands"]!=53 or result["retained_during_lift"]!=[True]*53
            or motion["touching_deck"] or motion["continuous_clear_substeps"]<40
            or not .006<=motion["rise_m"]<=.012 or not motion["slip_m"]<=.002
            or not abs(motion["tilt_change_deg"])<=.5):
        raise Rejected("compensated pilot not reproduced")


THIRD_NODE_LOADS = {
    "383d419d77828625dd33c073ac5d409bcfde1f5a6e053a3dc698d693df3290dd": 20,
    "e547837273e561b9fcb89b3fa4dbdf1b9b433f43edc0644cbafbe2a4c382b99e": 12,
}


def third_lift_segment(result, motion):
    """Require the previous two-node pilot to stay airborne before continuing."""
    load=THIRD_NODE_LOADS.get(result.get("stationary_proof"))
    if (load is None or result.get("preload_target_n")!=load or result.get("lift_commands")!=53
            or result.get("retained_during_lift")!=[True]*53
            or motion["touching_deck"] or motion["continuous_clear_substeps"]<40
            or not (motion["slip_m"]<=.001 and abs(motion["tilt_change_deg"])<=.5)):
        raise Rejected("extended pilot lost the reviewed airborne grip")


def trial_lift(guard, shelf, frame, target, package, candidate, planner, held_arm, held_grip, out, result, *, water=False):
    full_lift = (result.get("rest_encoder_pilot_sha") or result.get("yogurt_lift_sha") or result.get("can_exit_sha")
                 or result.get("stationary_proof") in {
                     "f697517bae5549d6332095fd6c4aad5137aee49a72656461d67d249b7a8af565",
                     "ac199249fddf3afc3042094347137ff03418a9149b5787a6e5ad690a63cff356",
                     "a67bfab7fc24d257cec27cdf1ec567210702e9e458432632120eaf602c273b74"})
    inward=result.get("stationary_proof") in MID_GRIP_STEPS
    plane_full=(os.environ.get("CONTACT_PLANE_FULL")=="1" and
                os.environ.get("CONTACT_PLANE_PILOT")=="1" and
                os.environ.get("CONTACT_OUTWARD_LIFT")=="1" and
                (inward or result.get("stationary_proof")=="1636fba727241efc53100a6f18f0f3dda6b1a8911288f0e1db143278ac0a44df"))
    if inward and not plane_full:
        raise Rejected("inward trial requires full planar preflight")
    continuous=inward and os.environ.get("CONTACT_DIRECT_RISE")=="1"
    staged=continuous and os.environ.get("CONTACT_STAGED_PULL")=="1"
    if staged and (result.get("preload_target_n")!=12 or result.get("yogurt_lift_sha")):
        raise Rejected("staged pull is a standalone 12 N entry trial")
    prefix = lift_nodes(candidate["carry_preview"], water, yogurt_full=bool(full_lift or plane_full))
    extend=os.environ.get("SIM_THIRD_LIFT_NODE")=="1"
    reviewed_grip={
        "d3be60f84aa4e2e3d38b11587d110718df97365a29708d291c5de36533b2b4b0":
            "383d419d77828625dd33c073ac5d409bcfde1f5a6e053a3dc698d693df3290dd",
        "8020d3c56f8559af255995d229d566a8efdd1a913a5fa51a022a620d04a82d60":
            "e547837273e561b9fcb89b3fa4dbdf1b9b433f43edc0644cbafbe2a4c382b99e",
    }.get(full_lift)
    approved_third=reviewed_grip is not None
    if approved_third and not extend:
        raise Rejected("missing three-node lift reproduction")
    if extend:
        load=THIRD_NODE_LOADS.get(result.get("stationary_proof"))
        if (load is None or result.get("preload_target_n")!=load or (full_lift and not approved_third)
                or (approved_third and reviewed_grip!=result.get("stationary_proof")) or water or plane_full
                or candidate.get("approach_mode_gap_lift") or guard.shelf_arm_frames is None):
            raise Rejected("unreviewed extended pilot")
        if not approved_third:
            prefix=lift_nodes(candidate["carry_preview"],yogurt_full=True)[:3]
    hold = guard.hold
    start = hold.joints_now()[4:11]
    if np.max(abs(start - np.asarray(candidate["approach"]["arm_path_rad"][-1]))) > .005:
        raise Rejected("post-closure arm is not on the checked lift branch")
    path = slow_interpolation(start, prefix, 20)
    latched = np.asarray(held_arm, dtype=float)
    bias = latched - start
    result["load_start_command_tracking_error_rad"] = bias.tolist()
    if np.max(abs(bias)) > .005:
        raise Rejected("load trial begins outside the checked joint neighborhood")
    commands = np.vstack((latched, latched + (path - start)))
    if extend:
        path=np.insert(path,40,np.repeat(path[39:40],12,axis=0),axis=0)
        if approved_third:
            path=np.insert(path,72,np.repeat(path[71:72],12,axis=0),axis=0)
        commands=np.vstack((latched,latched+(path-start)))
        for tag,origin,route in (("drive",latched,commands),("measured",start,path)):
            check=result[tag+"_pilot_lane"]=guard.shelf_arm_frames.audit(origin,route)
            if check["status"]!="shelf_arm_frames_passed":
                raise Rejected("extended pilot outside shelf lane")
    result["lift_held_grip_command"] = held_grip
    checker = SharedExitCheck(hold.env, target, frame, planner)
    from shape_skill import ENCODER_LIFTS
    if result.get("rest_encoder_pilot_sha"):
        from shape_skill import REST_ENCODER_LIFTS as ENCODER_LIFTS
        if full_lift not in ENCODER_LIFTS.values():
            raise Rejected("unverified rest pilot")
    continue_encoder=full_lift in ENCODER_LIFTS.values()
    if continue_encoder and not os.environ.get("SIM_ENCODER_LOAD_REPLAY"):
        raise Rejected("missing reviewed encoder replay")
    if os.environ.get("SIM_ENCODER_LOAD_REPLAY"):
        raw=Path(os.environ["SIM_ENCODER_LOAD_REPLAY"]).read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if (LOAD_REPLAYS.get(result.get("stationary_proof"))!=(digest,result.get("preload_target_n"))
                or water or extend or (full_lift and not continue_encoder) or plane_full or candidate.get("approach_mode_gap_lift")
                or guard.shelf_arm_frames is None):
            raise Rejected("unreviewed encoder replay")
        prior=json.loads(raw)["trials"][0]["active_view"]
        if prior["retained_during_lift"]!=[True]*53 or prior["stationary_proof"]!=result["stationary_proof"]:
            raise Rejected("unverified prior lift")
        if continue_encoder and ENCODER_LIFTS.get(prior["trajectory_sha256"])!=full_lift:
            raise Rejected("wrong compensated trajectory")
        dt=float(guard.env.control_timestep)
        if continue_encoder:
            reserve=full_lift=="78ecb3e69267122e548007c15a2fa93502296beed65d8d2497922639a2d8dbec"
            adjusted=continued_encoder_lift(commands,prior["lift_force_trace"],dt,wrist_reserve=reserve,
                                            fraction=result.get("rest_encoder_fraction",1.))
        else:
            adjusted=encoder_feedforward(commands,prior["lift_force_trace"],dt)
            if os.getenv("SIM_REST_HALF_TRIM")=="1" or os.getenv("SIM_REST_TRIM_82")=="1":
                if (digest!="46850f426247350e719812de57ce351875e507ca7039bb78786ea0b533478791"
                        or prior.get("fixture")!="synthetic_rest"
                        or os.getenv("SIM_REST_HALF_TRIM")==os.getenv("SIM_REST_TRIM_82")):
                    raise Rejected("reduced trim requires the reviewed rear clearance trial")
                fraction=.82 if os.getenv("SIM_REST_TRIM_82")=="1" else .5
                adjusted=commands+fraction*(adjusted-commands)
                result["rest_encoder_fraction"]=fraction
        limits=np.asarray(checker.pp.joint_limits)[checker.indices]
        proof=result["encoder_feedforward"]=dict(source=digest,trim_rad=(adjusted[-1]-commands[-1]).tolist())
        for name,origin,nodes in (("measured",start,path),("drive",latched,adjusted)):
            proof[name]=guard.shelf_arm_frames.audit(origin,nodes)
            if (proof[name]["status"]!="shelf_arm_frames_passed"
                    or not np.all((nodes>=limits[:,0]) & (nodes<=limits[:,1]))):
                raise Rejected("load replay exceeds shelf lane or limits")
        proof["original"]=check_lift_prefix(checker,package,commands,arm_reference=latched)
        commands=adjusted
    lane_lift=((inward or result.get("stationary_proof")=="1636fba727241efc53100a6f18f0f3dda6b1a8911288f0e1db143278ac0a44df")
               and os.environ.get("CONTACT_OUTWARD_LIFT")=="1")
    if candidate.get("approach_mode_gap_lift") or lane_lift:
        if lane_lift:
            result["closed_pose_audit"]=closed_pose_audit(checker,package)
        fk = checker.pp.pinocchio_model
        def tcp(arm):
            state = checker.start.copy()
            state[checker.indices] = arm
            fk.compute_forward_kinematics(state)
            return np.linalg.solve(checker.scene.plan_from_slot,
                                   fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
        first = tcp(start)
        if len(path) not in (40,120):
            raise Rejected("unexpected gap lift path length")
        rise=tcp(path[39])[2,3]-first[2,3]
        if continuous:
            path=continuous_lift_path(start,prefix)
        if lane_lift:
            if not .006 <= rise <= .015 or guard.shelf_arm_frames is None:
                raise Rejected("unexpected axial lift geometry")
            travel=.0015
        else:
            travel = outward_lift_offset(first[:3,1],rise)
        # In the narrow lane, returning inward before withdrawal clips the rear bottle.
        t = np.arange(1,41)/40.
        if continuous:
            ramp=12 if os.environ.get("CONTACT_SPREAD_SHIFT")=="1" else 6
            t=np.minimum(np.arange(1,19)/ramp,1.)
            result["shift_ramp_steps"]=ramp
            if staged:
                path,t=staged_outward_path(start,path)
                result["shift_ramp_steps"]=12
        if len(path) == 120:
            path = np.vstack((path[:40],np.repeat(path[39:40],12,axis=0),path[40:]))
            tail=np.ones(80) if plane_full else np.arange(79,-1,-1)/80.
            t = np.r_[t,np.ones(12),tail]
        offsets = travel*t**3*(10-15*t+6*t*t)
        # Avoid a coplanar sweep on the deck; fade the small rise back into the lift.
        lead_z=np.zeros_like(offsets)
        if staged and os.environ.get("CONTACT_LEAD_RISE")=="1":
            lead_z[:12]=.00025*offsets[:12]/travel
            lead_z[12:]=.00025*(1.+np.cos(np.pi*np.arange(1,19)/18.))*.5
            result["lead_rise_m"]=float(max(lead_z))
        seed = checker.start.copy()
        correction = np.zeros_like(start)
        from copy import copy
        local = copy(checker)
        for i,amount in enumerate(offsets):
            desired = tcp(path[i])
            desired[1,3] -= amount
            desired[2,3] += lead_z[i]
            local.start = seed.copy()
            local.start[checker.indices] = path[i]+correction
            actual = tcp(local.start[checker.indices])
            basis = checker.scene.plan_from_slot[:3,:3]
            error = basis@(desired[:3,3]-actual[:3,3])
            angle = basis@Rotation.from_matrix(desired[:3,:3]@actual[:3,:3].T).as_rotvec()
            correction += solve_palm_translation(local,error,joint_step_max=.005,delta_rotation=angle)
            path[i] += correction
            solved = tcp(path[i])
            if (np.linalg.norm(solved[:3,3]-desired[:3,3])>.000035 or
                    Rotation.from_matrix(solved[:3,:3]@desired[:3,:3].T).magnitude()>.001):
                raise Rejected("outward lift failed incremental FK check")
        commands = np.vstack((latched,latched+(path-start)))
        proof = result["outward_lift"] = dict(travel_m=float(travel),axis=first[:3,1].tolist())
        limits = np.asarray(checker.pp.joint_limits)[checker.indices]
        dt = float(hold.env.control_timestep)
        for key,origin,route in (("drive",latched,commands),("measured",start,path)):
            proof[key] = guard.shelf_arm_frames.audit(origin,route)
            velocity = np.diff(np.vstack([origin,origin,route,route[-1]]),axis=0)/dt
            if (proof[key]["status"]!="shelf_arm_frames_passed"
                    or not np.all((route>=limits[:,0]) & (route<=limits[:,1]))
                    or not np.max(abs(velocity))<=.9 or not np.max(abs(np.diff(velocity,axis=0)))<=2.5*dt):
                raise Rejected("outward lift exceeds checked arm corridor or dynamics")
    dry=os.environ.get("CONTACT_PLANE_DRY")=="1"
    if lane_lift and (dry or os.environ.get("CONTACT_PLANE_PILOT")=="1"):
        audit=result["closed_pose_audit"]
        offsets=supported_jaw_band(audit["support_plane_samples"],checker.label)
        if inward:
            offsets=sorted(set(offsets+[0.]))
        axis=support_plane_axis(audit["axis"])
        if continuous:
            result["continuous_lift"]=dict(steps=len(path),sweep_subdivisions=8)
            sweep_path=slow_interpolation(start,path,8)
            sweep_drive=np.vstack((latched,slow_interpolation(latched,commands[1:],8)))
        else:
            sweep_path,sweep_drive=path,commands
        rows=result["support_plane_sweeps"]=[]
        for shift in offsets:
            row=dict(offset_mm=shift)
            rows.append(row)
            for key,route,origin in (("measured",sweep_path,start),("drive",sweep_drive,latched)):
                try:
                    row[key]=check_lift_prefix(checker,package,route,arm_reference=origin,
                                               plane_hypotheses=(axis,[shift]))
                except Rejected as exc:
                    row[key]=dict(blocked=str(exc))
        if dry:
            raise Rejected("support-plane diagnostic only; no lift command")
        result["plane_pad_readback"]=guard.finger_readback()
        result["lift_geometry"],result["lift_command_geometry"]=verified_plane_sweeps(
            rows,result.get("loaded_wrist" if inward else "close_range_wrist_witness",{}),
            result["plane_pad_readback"],full=plane_full,expected=offsets if inward else None,
            continuous=continuous,staged=staged)
    else:
        result["lift_geometry"] = check_lift_prefix(checker, package, path)
        result["lift_command_geometry"] = check_lift_prefix(checker, package, commands, arm_reference=latched)
    result["lift_commands"] = 0
    result["status"] = "trial_lift_guarded_stop"
    result["retained_during_lift"] = []
    result["lift_force_trace"] = []
    if hasattr(guard, "audit_profile_height") and getattr(guard, "water_load_cap", None) == 50:
        fk = checker.pp.pinocchio_model
        height = observed_palm_grasp_height(checker, package, guard.audit_profile_height)
        tip = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        link = fk.get_link_names().index("l_gripper_finger_link")
        left = fk.get_link_pose(link).to_transformation_matrix()[:3,3].copy()
        wider = checker.start.copy()
        wider[checker.jaws[0]] += .001
        fk.compute_forward_kinematics(wider)
        axis = tip[:3,:3].T @ (fk.get_link_pose(link).to_transformation_matrix()[:3,3] - left) / .001
        fk.compute_forward_kinematics(checker.start)
        if not abs(np.linalg.norm(axis)-1) < .001:
            raise Rejected("unknown left pad displacement axis")
        witness = result["pad_follow_audit_only"] = dict(
            axis=axis.tolist(), height_m=height, rows=[],
            columns="tick left_m right_m bottle_axis_m left_n right_n bilateral")
        guard.pad_witness = axis, height, witness["rows"]
    if candidate.get("approach_mode_gap_lift") or result.get("stationary_proof"):
        from sapien.physx import PhysxRigidDynamicComponent
        entity, = target._objs
        rigid = entity.find_component_by_type(PhysxRigidDynamicComponent)
        com = np.r_[rigid.cmass_local_pose.p, 1.]
        audit = result["lift_contact_audit_only"] = dict(
            mass_kg=float(rigid.mass), com_local_m=com[:3].tolist(), rows=[],
            columns="actor axial_from_com_m delta_shelf_m force_shelf_n torque_shelf_nm")
        guard.lift_contact_audit = matrix(shelf)[:3,:3].T, com, audit["rows"]
    guard.begin_lift(matrix(shelf)[:3, 2])
    if inward:
        guard.audit_axis_height=observed_palm_grasp_height(checker,package,guard.inward_profile_height)
    try:
        def sequence():
            yield from np.vstack((commands, np.repeat(commands[-1:], 12, axis=0)))
            gain = result.get("water_trim_gain")
            if approved_third and os.environ.get("SIM_SHAPE_LOAD_TRIM")=="1":
                if (not result.get("three_node_verified") or result["lift_commands"]!=157
                        or not all(result["retained_during_lift"]) or guard.deck_clear_substeps<40
                        or not .023 <= guard.lift_measurement["rise_m"] < .024):
                    raise Rejected("loaded lift outside verified adjustment window")
                gain=.6
            elif not water or not gain:
                return
            measured = hold.joints_now()[4:11].copy()
            trim = loaded_joint_trim(prefix[-1], measured, gain)
            audit = result["load_correction"] = dict(measured_rad=measured.tolist(), trim_rad=trim.tolist())
            extra = slow_interpolation(commands[-1], (commands[-1] + trim)[None], 32)
            estimated = measured + (extra - commands[-1])
            limits = np.asarray(checker.pp.joint_limits)[checker.indices]
            for name, initial, nodes, origin in (
                ("drive", latched, np.vstack((commands, extra)), latched),
                ("measured", start, np.vstack((path, measured, estimated)), None),
            ):
                if np.any(nodes < limits[:, 0]) or np.any(nodes > limits[:, 1]):
                    raise Rejected("loaded adjustment exceeds arm limits")
                lane = audit[name + "_lane"] = guard.shelf_arm_frames.audit(initial, nodes)
                if lane["status"] != "shelf_arm_frames_passed":
                    raise Rejected("loaded adjustment exits shelf lane")
                audit[name] = check_lift_prefix(checker, package, nodes, arm_reference=origin)
            yield from np.vstack((extra, np.repeat(extra[-1:], 12, axis=0)))

        for q in sequence():
            result["lift_commands"] += 1
            if staged and result["lift_commands"]==14:
                # The first command latches the start, followed by twelve outward steps.
                proof=result["staged_pull"]={}
                initial_center=measured_pad_center(checker,start,checker.start[checker.jaws])
                def check_center(key):
                    now=hold.joints_now()
                    delta=measured_pad_center(checker,now[4:11],now[11:13])-initial_center
                    proof[key]=delta.tolist()
                    require_pad_travel(delta)
                pose=tcp(hold.joints_now()[4:11])
                proof["measured_delta_m"]=measured_outward_check(first,pose)
                check_center("pad_delta_m")
                if not all(result["retained_during_lift"]):
                    raise Rejected("incomplete grasp during outward travel")
                held_grip=preload_water(guard,commands[12],held_grip,50,proof,target_n=20)
                proof["loaded_delta_m"]=measured_outward_check(first,tcp(hold.joints_now()[4:11]))
                check_center("loaded_pad_delta_m")
                result["lift_held_grip_command"]=held_grip
            guard.step(q, held_grip)
            if continue_encoder:
                actual_arm=hold.joints_now()[4:11]
                if not np.all((actual_arm>=limits[:,0]) & (actual_arm<=limits[:,1])):
                    raise Rejected("measured loaded lift beyond joint limit")
            reads = guard.finger_readback()
            result["retained_during_lift"].append(guard.held())
            if extend and result["lift_commands"]==53:
                third_lift_segment(result,guard.lift_measurement)
                result["airborne_pilot_confirmed"]=True
            if continue_encoder and result["lift_commands"]==53:
                confirm_encoder_pilot(result,guard.lift_measurement)
                result["encoder_pilot_verified"]=True
            if approved_third and result["lift_commands"]==85:
                if (not all(result["retained_during_lift"]) or guard.deck_clear_substeps<40
                        or not guard.lift_measurement["rise_m"]>=.006):
                    raise Rejected("three-node lift not reproduced")
                result["three_node_verified"]=True
            if (candidate.get("approach_mode_gap_lift") and result.get("yogurt_lift_sha")
                    and result["lift_commands"] == 53
                    and (not all(result["retained_during_lift"]) or guard.deck_clear_substeps < 40
                         or guard.lift_measurement["rise_m"] < .006)):
                raise Rejected("gap lift did not reproduce the verified pilot")
            result["lift_force_trace"].append(dict(command=result["lift_commands"],
                                                   measured_jaws_m=hold.joints_now()[11:13].tolist(),
                                                   commanded_rad=q.tolist(), measured_rad=hold.joints_now()[4:11].tolist(),
                                                   motion=guard.lift_measurement, **reads))
            cap = getattr(guard, "water_load_cap", 1.5)
            if any(not .35 <= pair["force_n"] <= cap for pair in reads.values()):
                raise Rejected("load trial lost a finger or exceeded the grip-force ceiling")
            if np.max(abs(hold.joints_now()[4:11] - q)) > .025:
                raise Rejected("arm tracking departed from the verified lift prefix")
        height = float(matrix(shelf)[:3, 2] @ (matrix(target)[:3, 3] - guard.lift_start[:3, 3]))
        result["observed_lift_m"] = height
        result["clear_of_deck_substeps"] = guard.deck_clear_substeps
        if height < .006 or guard.deck_clear_substeps < 40 or not all(result["retained_during_lift"][-8:]):
            raise Rejected("trial lift did not verify supported free-space carry")
        result.update(status="trial_lift_verified", lifted=True)
    finally:
        result["lift_last_substep"] = guard.lift_measurement
        result["first_deck_clear_substep"] = guard.first_clear_substep
        capture(hold.env.get_obs(), out / "recipe_after_trial_lift.npz", include_right_head=True)


def observed_state_window(route, observed, half_window):
    route, observed = np.asarray(route, dtype=float), np.asarray(observed, dtype=float)
    if route.ndim != 2 or route.shape[1] != 7 or observed.shape != (7,) or not np.isfinite(observed).all():
        raise Rejected("the wrist trial requires a recorded seven-axis stop neighborhood")
    center = int(np.argmin(np.linalg.norm(route - observed, axis=1)))
    closest = float(np.linalg.norm(route[center] - observed))
    if closest > .04 or center < half_window or center + half_window >= len(route):
        raise Rejected("the recorded stop does not lie in the checked approach interior")
    return center, closest


def avoid_observed_arm_state(route, observed, *, half_window=24):
    center, closest = observed_state_window(route, observed, half_window)
    phase = np.linspace(0., np.pi, 2 * half_window + 1)
    window = np.sin(phase)**2
    for offset in (.06, -.06):
        trial = route.copy()
        trial[center-half_window:center+half_window+1, 6] += offset * window
        clearance = float(np.min(np.linalg.norm(trial - observed, axis=1)))
        if clearance >= .018:
            yield trial, dict(center_sample=center, first_sample=center-half_window, last_sample=center+half_window,
                              wrist_roll_offset_rad=offset, recorded_start_distance_rad=closest,
                              candidate_minimum_distance_rad=clearance)


def fit_local_bypass_pose(pose, desired, bias, low, high):
    from scipy.optimize import least_squares

    def error(arm):
        measured = pose(arm)
        return (measured[:3, 3] - desired[:3, 3],
                Rotation.from_matrix(measured[:3, :3] @ desired[:3, :3].T).as_rotvec())

    def residual(arm):
        xyz, angle = error(arm)
        return np.r_[xyz, .12 * angle, .0008 * (arm - bias)]

    fit = least_squares(residual, bias, bounds=(low, high), max_nfev=32, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    xyz, angle = error(fit.x)
    return fit.x, float(np.linalg.norm(xyz)), float(np.rad2deg(np.linalg.norm(angle)))


def avoid_observed_elbow_state(checker, route, observed, *, half_window=29, amplitudes=(.13, -.13),
                               planned_center=None):
    if planned_center is None:
        center, closest = observed_state_window(route, observed, half_window)
    else:
        center = int(planned_center)
        if center < half_window or center + half_window >= len(route):
            raise Rejected("elbow correction must stay within the planned approach interior")
        closest = float(np.linalg.norm(route[center] - observed))
    indices = checker.indices
    seed = checker.start.copy()
    fk = checker.pp.pinocchio_model
    tool = checker.pp.move_group_link_id
    elbow = fk.get_link_names().index("elbow_flex_link")
    limits = np.asarray(checker.pp.joint_limits)[indices]

    def pose(arm, link=tool):
        q = seed.copy()
        q[indices] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(link).to_transformation_matrix()

    nominal = pose(route[center])
    jac = []
    for direction in np.eye(7):
        moved = pose(route[center] + 1e-5 * direction)
        angle = Rotation.from_matrix(moved[:3, :3] @ nominal[:3, :3].T).as_rotvec()
        jac.append(np.r_[moved[:3, 3] - nominal[:3, 3], .12 * angle] / 1e-5)
    _, singular, right = np.linalg.svd(np.asarray(jac).T, full_matrices=True)
    axis = right[-1]
    if singular[-1] < .003 or np.linalg.norm(axis[:4]) < .32:
        raise Rejected("the approach does not expose a well-conditioned upper-arm redundancy")
    axis /= np.max(abs(axis))
    begin, finish = center - half_window, center + half_window
    phases = np.linspace(0., np.pi, 2 * half_window + 1)
    for direction in amplitudes:
        trial = route.copy()
        translations, rotations = [], []
        for i, weight in enumerate(np.sin(phases[1:-1])**2, begin + 1):
            original = route[i]
            desired = pose(original)
            low = np.maximum(original - .18, limits[:, 0] + 1e-7)
            high = np.minimum(original + .18, limits[:, 1] - 1e-7)
            if np.any(low >= high):
                break
            bias = np.clip(original + weight * direction * axis, low, high)

            solved, position_error, orientation_error = fit_local_bypass_pose(pose, desired, bias, low, high)
            translations.append(position_error)
            rotations.append(orientation_error)
            if translations[-1] > .00025 or rotations[-1] > .10:
                break
            trial[i] = solved
        if len(translations) != finish - begin - 1 or max(translations) > .00025 or max(rotations) > .10:
            continue
        nearest = float(np.min(np.linalg.norm(trial - observed, axis=1)))
        elbow_delta = float(np.linalg.norm(pose(trial[center], elbow)[:3, 3] - pose(route[center], elbow)[:3, 3]))
        if nearest < .025 or elbow_delta < .004:
            continue
        yield trial, dict(center_sample=center, first_sample=begin, last_sample=finish,
                          recorded_start_distance_rad=closest, candidate_minimum_distance_rad=nearest,
                          elbow_displacement_m=elbow_delta, peak_position_error_m=max(translations),
                          peak_orientation_error_deg=max(rotations), redundancy_bias_rad=direction)


def approach_envelope(count, center, half_window, wide, late_descent=False):
    if not wide:
        begin, end = center - half_window, center + half_window
        return begin, end, np.sin(np.linspace(0., np.pi, end - begin + 1))**2
    begin, end = max(0, center - 96), count - 1
    fall = end - center
    if fall < 20 or center - begin < 48:
        raise Rejected("wide route lacks space to enter and leave the elevated corridor")
    rise_fraction = np.linspace(0., 1., center - begin + 1)
    plateau = min(17, fall - 12) if late_descent else 0
    fall_fraction = np.linspace(1., 0., fall - plateau + 1)[1:]
    fraction = np.r_[rise_fraction, np.ones(plateau), fall_fraction]
    return begin, end, fraction**3 * (10. - 15. * fraction + 6. * fraction**2)


def avoid_observed_tcp_state(checker, route, observed, *, half_window=33, wide=False, rejected=None,
                             late_descent=False):
    center, closest = observed_state_window(route, observed, 20 if wide else half_window)
    indices = checker.indices
    seed = checker.start.copy()
    fk = checker.pp.pinocchio_model
    limits = np.asarray(checker.pp.joint_limits)[indices]
    vertical = checker.scene.plan_from_slot[:3, 2]
    toward_aisle = -checker.scene.plan_from_slot[:3, 1]

    def pose(arm):
        q = seed.copy()
        q[indices] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    begin, finish, weights = approach_envelope(len(route), center, half_window, wide, late_descent)
    critical_tip = pose(observed)[:3, 3]
    goal_distance = float(np.linalg.norm(pose(route[-1])[:3, 3] - critical_tip))
    corridors = ((.027, .018), (.038, .024)) if wide else ((.008, 0.), (.012, 0.))
    for lift, retreat in corridors:
        details = dict(center_sample=center, first_sample=begin, last_sample=finish, lift_m=lift,
                       late_descent=late_descent, grasp_tcp_distance_m=goal_distance,
                       staged_retreat_m=retreat, wide_approach=wide, recorded_start_distance_rad=closest)
        trial = route.copy()
        errors = []
        for i, weight in enumerate(weights[1:-1], begin + 1):
            original = route[i]
            desired = pose(original)
            aisle_weight = weight
            if late_descent and i > center:
                t = (i - center) / (finish - center)
                aisle_weight = 1. - t**3 * (10. - 15. * t + 6. * t**2)
            desired[:3, 3] += weight * lift * vertical + aisle_weight * retreat * toward_aisle
            bound = .30 if wide else .21
            low = np.maximum(original - bound, limits[:, 0] + 1e-7)
            high = np.minimum(original + bound, limits[:, 1] - 1e-7)
            if np.any(low >= high):
                details.update(reason="no joint-box overlap", failed_sample=i)
                break
            bias = np.clip(trial[i-1] + original - route[i-1], low, high)
            solved, pos, rot = fit_local_bypass_pose(pose, desired, bias, low, high)
            if pos > .00025 or rot > .10:
                details.update(reason="cannot reach the elevated Cartesian sample within joint bounds", failed_sample=i,
                               position_error_m=pos, orientation_error_deg=rot)
                break
            errors.append((pos, rot))
            trial[i] = solved
        if len(errors) != finish - begin - 1:
            if rejected is not None:
                rejected.append(details)
            continue
        distances = [float(np.linalg.norm(pose(q)[:3, 3] - critical_tip)) for q in trial[begin:finish+1]]
        nearest_index = int(np.argmin(distances))
        local_distance = distances[nearest_index]
        if local_distance < (.012 if wide else .003):
            if rejected is not None:
                rejected.append(dict(details, reason="route returns to the previously disturbed region too soon",
                                     tcp_minimum_distance_m=local_distance, nearest_tcp_sample=begin + nearest_index))
            continue
        yield trial, dict(details, tcp_minimum_distance_m=local_distance,
                          peak_position_error_m=max(x[0] for x in errors),
                          peak_orientation_error_deg=max(x[1] for x in errors))


def close_report(hold, guard, report):
    if hasattr(guard,"pad_stop"):
        report["pad_stop_audit_only"]=guard.pad_stop
    if hasattr(guard, "row_history"):
        report["row_history_audit_only"] = guard.row_history
    if hasattr(guard, "release_ticks"):
        import gzip
        from recovery_acceptance import local_righting_score
        with gzip.open(guard.release_log, "xt", encoding="utf-8") as stream:
            for row in guard.release_ticks:
                stream.write(json.dumps(row, allow_nan=False, separators=(",",":")) + "\n")
        report["release_evidence"] = dict(path=guard.release_log.name, count=len(guard.release_ticks),
                                          sha256=hashlib.sha256(guard.release_log.read_bytes()).hexdigest(),
                                          local_score=local_righting_score(guard.release_ticks))
    if getattr(guard, "sleep_events", None):
        report["sleep_events_audit_only"] = guard.sleep_events
    if getattr(guard, "target_trace", None):
        report["target_trace_audit_only"] = guard.target_trace
    if hasattr(guard, "target_motion_stop"):
        report["target_motion_stop"] = guard.target_motion_stop
    report.update(station=hold.report(), measured_jaws_m=hold.joints_now()[11:13].tolist(),
                  peak_neighbor_m=guard.peak_neighbor_m, peak_neighbor_names=guard.peak_neighbor_names,
                  peak_neighbor_contact=guard.peak_neighbor_contact,
                  peak_finger_impulse_ns=guard.peak_finger_impulse_ns)
    if guard.trace_neighbor is not None:
        report["neighbor_substep_audit"] = dict(names=sorted(guard.traced_names), samples=list(guard.trace_tail))
    if getattr(guard, "shelf_arm_stop", None) is not None:
        report["shelf_arm_stop"] = guard.shelf_arm_stop
    return report


def observed_palm_grasp_height(checker, package, height):
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(checker.start)
    palm = np.linalg.solve(checker.scene.plan_from_slot,
                           fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
    center = palm[:3, 3] + .024 * palm[:3, 2]
    axial = float(package[:3, 2] @ (center - package[:3, 3]))
    if not 0. <= axial <= height:
        raise Rejected("fresh grasp center lies outside the target's observed axial profile")
    return axial


def run_close(hold, shelf, target, before, settled, nominal, search, model, out, *, recipe, candidate, planner,
              slowdown=1, verify_occluded=False, trace_contacts=False, small_increment=False, balance_jaw=False,
              lift_proof=False, connected_refit=False, observe_station_only=False, remote_motion_only=False,
              trace_neighbor_id=None, pause_control_step=None, supported_roll_mesh=None, audit_roll_contacts=False,
              end_view_reference=None, stock_reference=None, wrist_open_center=False, measured_contact_witness=False,
              support_rise_probe=False, coupled_support_rise=False, support_wrist_follow=False,
              checked_closure_frames=False, acquire_head_views=False, rank_head_views=False, side_slide_m=None,
              slide_pose_offsets=None, slide_depth_asset=None, slide_depth_views=False, stationary_trim_only=False,
              stationary_trim_measured_family=False, shelf_cell_root=None, matched_observation_control=False,
              early_observation=False, observed_stop_arm=None, use_elbow_bypass=False, use_tcp_bypass=False,
              approach_only=False, dense_front_refit=False, wide_tcp_approach=False, late_tcp_descent=False,
              open_route_samples=300, admit_closure=None, encoder_closure=False, after_guarded_grasp=None,
              admit_approach=None, reviewed_common_window=None, reviewed_follow=None, front_water_check=False,
              continuous_water=False, water_lift_source=None, water_load_cap=None, water_target_n=None,
              water_trim_gain=None, yogurt_load=False, water_withdraw_sha=None, yogurt_lift_sha=None,
              yogurt_retreat_sha=None, righting_sha=None, return_sha=None, landing_asset=None, bridge_sha=None,
              lower_sha=None, home_sha=None, release_at_home=False, stage_sha=None, live_stage=False, yogurt_trim_sha=None,
              home_trim_sha=None, payload_sha=None,
              can_reference=None, can_load_sha=None, can_exit_sha=None, can_return_proofs=None, can_preload_n=12,
              can_land_sha=None, side_fall_entry=False, side_grip_digest=None, center_probe=False,
              stationary_deck_probe=False, side_comparison=False, quick_separation=False, ramp_separation=False,
              regrasp=False, second_proof=None, arm_trial=None):
    if arm_trial is not None and (not side_fall_entry or not approach_only or not trace_contacts
            or "rest_profile" in recipe or side_grip_digest or admit_closure or encoder_closure):
        raise Rejected("post-touch replay requires open entry only")
    side_steps={"61200293764bf5d6dbad0352b55f0d54e21b5fd2381e64de9e4a63ea7da80f01":106,
                "e7509ae6bd8eda577b8ad49a388b237d33b00346a4201111e14b79d8f9b2d8c1":105,
                "6c7446e7d6c2312dc85d44929236dc04ef054b463a6cf20ac83958198c222b4b":105}
    if recipe.get("fine_contact_sweep"):
        side_steps["1636fba727241efc53100a6f18f0f3dda6b1a8911288f0e1db143278ac0a44df"]=106
        side_steps.update(MID_GRIP_STEPS)
        from shape_skill import SHAPE_TRIALS
        side_steps.update({r.grip:r.closure_steps for r in SHAPE_TRIALS.values() if r.grip})
        side_steps["f697517bae5549d6332095fd6c4aad5137aee49a72656461d67d249b7a8af565"]=104
        side_steps["ac199249fddf3afc3042094347137ff03418a9149b5787a6e5ad690a63cff356"]=117
        side_steps["a67bfab7fc24d257cec27cdf1ec567210702e9e458432632120eaf602c273b74"]=99
        side_steps["e8080cf5ecf621d41adf0973818203ff9913936c8c48d0ec9cd8257b1c76f1b4"]=126
    if "rest_profile" in recipe and side_grip_digest:
        from fallen_transfer import REST_GRIPS
        reviewed,steps=REST_GRIPS.get(recipe.get("rest_path"),(None,None))
        if (reviewed!=side_grip_digest or can_preload_n not in (12,20) or center_probe or
                recipe.get("contact_lift") or recipe.get("contact_upright")):
            raise Rejected("unreviewed rest lift")
        side_steps[reviewed]=steps
    if side_grip_digest and not (side_fall_entry and encoder_closure and not approach_only and
            side_grip_digest in side_steps):
        raise Rejected("unverified side grip")
    if can_load_sha and (can_reference is None or observe_station_only or after_guarded_grasp or continuous_water
                         or yogurt_load or supported_roll_mesh is not None or not admit_closure):
        raise Rejected("coffee load requires a dedicated verified closure")
    if live_stage and (stage_sha or not return_sha or not bridge_sha):
        raise Rejected("live staging requires verified return without cached staging")
    if (stage_sha or live_stage) and (lower_sha or home_sha or release_at_home or not yogurt_load or not landing_asset):
        raise Rejected("staging is a held-contact probe only")
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    report = dict(status="recipe_not_admitted", approach_commands=0, closure_commands=0,
                  held_confirmed=False, task_success=False)
    if os.getenv("SIM_REGISTERED_LEVEL_PROOF"):
        if os.getenv("SIM_PAIRED_BOTTLE_SCREEN")!="1" or not side_grip_digest:
            raise Rejected("missing registered simulation evidence")
        report["rest_open_reference_m"]=recipe["measured_start_jaws_m"]
    if os.getenv("SIM_REST_IN_AIR_PROOF"):
        if not (recipe.get("rest_scene") and side_grip_digest and "rest_profile" in recipe):
            raise Rejected("missing rest simulation provenance")
        report["rest_scene"] = recipe["rest_scene"]
        if os.getenv("SIM_REST_SEAT_PREVIEW")=="1":
            report["rest_open_reference_m"]=recipe["measured_start_jaws_m"]
    if encoder_closure and (not (verify_occluded and trace_contacts and admit_closure)
                            or any((small_increment, balance_jaw, wrist_open_center, acquire_head_views,
                                    checked_closure_frames))):
        return dict(report, reason="encoder-limited closure requires a checked pad bracket without open-loop trims")
    if admit_approach is not None and not ((approach_only or reviewed_common_window) and verify_occluded
                                           and shelf_cell_root is not None):
        return dict(report, reason="reviewed approach requires fresh vision, shelf checks and the relevant proof")
    if reviewed_common_window is not None and (
            not (admit_approach and encoder_closure) or approach_only or lift_proof or after_guarded_grasp is not None
            or supported_roll_mesh is not None):
        return dict(report, reason="reviewed closure is stationary and cannot start any lift or recovery move")
    if reviewed_follow is not None and not reviewed_common_window:
        return dict(report, reason="reviewed follow requires the certified new closure")
    if after_guarded_grasp is not None and (not encoder_closure or supported_roll_mesh is not None):
        return dict(report, reason="post-grasp motion requires the admitted encoder-limited closure")
    if wrist_open_center and end_view_reference is None:
        return dict(report, reason="wrist centering requires the guarded paired end-view recipe")
    if measured_contact_witness and (not wrist_open_center or audit_roll_contacts or supported_roll_mesh is None):
        return dict(report, reason="contact witness is limited to the guarded, centered first roll")
    if support_rise_probe and not measured_contact_witness:
        return dict(report, reason="support rise requires the guarded measured-contact recipe")
    if coupled_support_rise and not support_rise_probe:
        return dict(report, reason="coupled support is only reviewed for the small rise probe")
    if support_wrist_follow and not (coupled_support_rise and recipe.get("end_depth_asset") is not None):
        return dict(report, reason="wrist follow requires the coupled rise and live depth bounds")
    if checked_closure_frames and not (support_wrist_follow and wrist_open_center and trace_contacts):
        return dict(report, reason="closure sequence requires the guarded centered wrist-follow comparison")
    if acquire_head_views and not ((support_wrist_follow or slide_depth_views) and wrist_open_center and trace_contacts):
        return dict(report, reason="paired head views require the guarded centered wrist comparison")
    if slide_depth_views and (not acquire_head_views or not rank_head_views or not measured_contact_witness
                              or side_slide_m is not None or end_view_reference is None):
        return dict(report, reason="slide visibility measurement must keep the arm fixed and use a guarded grasp")
    if rank_head_views and not acquire_head_views:
        return dict(report, reason="ranked views require the measurement-only head comparison")
    if side_slide_m is not None and (not measured_contact_witness or not verify_occluded or support_rise_probe
                                    or acquire_head_views or end_view_reference is None or slide_pose_offsets is None):
        return dict(report, reason="side slide requires a fresh visually guarded and measured bilateral grasp")
    if stationary_trim_only and (not measured_contact_witness or not verify_occluded or not trace_contacts
                                 or acquire_head_views or side_slide_m is not None or end_view_reference is None):
        return dict(report, reason="stationary trim must use a fresh guarded grasp without any motion probe")
    if stationary_trim_measured_family and (not stationary_trim_only or slide_depth_asset is None
                                           or slide_pose_offsets is None):
        return dict(report, reason="stationary trim pose family requires fresh measured shelf depth")
    reference_views = sensor_views(settled, inverse)
    water_clamp = (front_water_check and continuous_water and not approach_only and encoder_closure
                   and admit_closure is not None and not lift_proof and after_guarded_grasp is None
                   and supported_roll_mesh is None and not stationary_trim_only)
    if yogurt_load and not (lift_proof and encoder_closure and admit_closure and verify_occluded
                            and shelf_cell_root is not None and not front_water_check
                            and after_guarded_grasp is None and supported_roll_mesh is None):
        return dict(report, reason="unsupported yogurt load mode")
    if water_lift_source and not water_clamp:
        return dict(report, reason="water lift needs the reviewed encoder closure")
    if side_fall_entry:
        if not (verify_occluded and shelf_cell_root is not None and
                (approach_only or (encoder_closure and admit_closure and not lift_proof))):
            raise Rejected("side-fall entry needs checked approach and closure evidence")
        from fallen_transfer import fresh_entry
        if "rest_profile" in recipe:
            if (not trace_contacts or lift_proof or
                    not approach_only and not (admit_closure and encoder_closure)):
                raise Rejected("rest trial requires verified approach")
            from fallen_transfer import centered_side_estimate,entry_pixels
            profile=recipe["rest_profile"]
            proposal,points=centered_side_estimate(before,reference_views,nominal,profile,with_points=True)
            evidence,reference_pixels=entry_pixels(before,reference_views,profile,proposal,points)
        else:
            evidence, reference_pixels = fresh_entry(before,reference_views,nominal,model,out,inverse,arm_trial=arm_trial)
    elif front_water_check:
        from short_bottle_upright_audit import front_water_refit
        if not ((approach_only or water_clamp) and verify_occluded and shelf_cell_root is not None and end_view_reference is None):
            return dict(report, reason="water requires guarded entry or reviewed stationary closure")
        try:
            evidence, reference_pixels = front_water_refit(before, reference_views, nominal, model)
            from cola_supported_pivot import collision_support_points
            from shelf_arm_frames import cell_from_verified_shelf
            surface = cell_from_verified_shelf(shelf_cell_root, nominal)
            hull = collision_support_points(SharedExitCheck(hold.env, target, frame, planner).scene)
            refit = visual_matrix(evidence["catalog_pose"])
            dz = float(surface.floor - (hull @ refit[2, :3] + refit[2, 3]).min())
            report["front_water_raw_fit"] = evidence["catalog_pose"]
            report["front_water_floor_adjustment_m"] = dz
            if not np.isfinite(dz) or abs(dz) > .0015:
                raise Rejected("water depth refit disagrees with the calibrated deck")
            refit[2, 3] += dz
            evidence["catalog_pose"] = dict(evidence["catalog_pose"], origin_m=refit[:3, 3].tolist())
        except Rejected as exc:
            return dict(report, reason=str(exc))
        report["front_water_reference"] = evidence
    elif can_reference is not None:
        from paired_cherry_end_fit import verify_fixed_return
        fit, fixed, reference_pixels, sequence, can_mesh = can_reference
        if (not encoder_closure or lift_proof or not verify_occluded or shelf_cell_root is None
                or sequence["status"] != "axis_tracked_offline" or sequence["frames"][-1]["fit"] != fit):
            return dict(report, reason="missing coffee axis evidence")
        same = report["coffee_start"] = verify_fixed_return(fixed, reference_views, reference_pixels)
        if same["status"] != "fixed_return_depth_confirmed":
            return dict(report, reason="changed coffee observation")
        evidence = dict(catalog_pose=fit)
    elif end_view_reference is not None:
        from paired_cherry_end_fit import verify_fixed_return

        end_fit, fixed_views, reference_pixels = end_view_reference
        if (supported_roll_mesh is None or not verify_occluded or
                end_fit.get("paired_end_receipt", {}).get("status") != "paired_end_axis_refined"):
            return dict(report, reason="live end pose is only reviewed for the visually guarded supported roll")
        same = verify_fixed_return(fixed_views, reference_views, reference_pixels)
        report["end_pose_at_start"] = same
        if same["status"] != "fixed_return_depth_confirmed":
            return dict(report, reason="fixed views no longer support the same live end pose")
        evidence = dict(status=same["status"], catalog_pose=end_fit)
    else:
        evidence, reference_pixels, _ = detect_grasp_target(before, reference_views, nominal, search, model,
                                                            connected_depth_refit=connected_refit,
                                                            extend_lateral_refit=connected_refit and not dense_front_refit,
                                                            dense_front_refit=dense_front_refit)
    if "catalog_pose" not in evidence:
        return dict(report, reason="initial RGB-D refit did not verify the target")
    if "connected_depth_refit" in evidence:
        report["initial_connected_depth_refit"] = evidence["connected_depth_refit"]
    measured = hold.joints_now()
    alignment=entry_alignment(recipe,visual_matrix(evidence["catalog_pose"]),measured)
    report["station_recheck"]=alignment
    if not alignment["consistent"]:
        return dict(report, reason="fresh pose or station differs from the checked recipe", **alignment)
    route = np.asarray(candidate["approach"]["arm_path_rad"])
    if (open_route_samples not in (300, 360) or route.ndim != 2 or route.shape[1] != 7
            or not np.isfinite(route).all() or not 1 <= len(route) <= open_route_samples):
        return dict(report, reason="invalid open-arm command path")
    try:
        checker = SharedExitCheck(hold.env, target, frame, planner)
        if shelf_cell_root is not None:
            from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames

            checker.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(shelf_cell_root, nominal))
        if observed_stop_arm is None:
            route = slow_interpolation(measured[4:11], route, slowdown)
            if shelf_cell_root is not None:
                require_arm_frames(checker, measured[4:11], route, report)
            if "wheat_schedule" in recipe:
                from fallen_transfer import measured_jaw_sweeps
                stationary_close=(encoder_closure and admit_closure and not side_grip_digest
                                  and not lift_proof and not after_guarded_grasp
                                  and os.getenv("SIM_WHEAT_DETAIL")=="1" and os.getenv("CONTACT_PAD_AUDIT")=="1"
                                  and os.getenv("CONTACT_PAD_TIGHT")!="1" and out.name=="WheatBeerCan_tip")
                if not ((approach_only or stationary_close) and side_fall_entry and verify_occluded and trace_contacts
                        and shelf_cell_root is not None and slowdown==4 and len(route)==184):
                    raise Rejected("wheat preview is restricted to guarded open entry")
                package=visual_matrix(evidence["catalog_pose"])
                preopen=verify_sim_preopen(checker,package,route,recipe["sim_preopen_m"])
                if not np.array_equal(preopen,recipe["wheat_schedule"]):
                    raise Rejected("wheat drive mismatch")
                report["open_sweeps"]=[]
                for label,widths in measured_jaw_sweeps(recipe["jaw_calibration"],preopen):
                    verify_sim_preopen(checker,package,route,recipe["sim_preopen_m"],extra_widths=widths)
                    report["open_sweeps"].append(label)
                report["open_replay_samples"]=[2*len(route)]*3
                report["sim_preopen_m"]=recipe["sim_preopen_m"]
                # Repeat identical checked arm/jaw setpoints to let finger lag decay.
                repeats=np.ones(len(route),dtype=int)
                repeats[3:40:4]=2
                route=np.repeat(route,repeats,axis=0)
                preopen=np.repeat(preopen,repeats)
                report["settling_repeats"]=int(sum(repeats-1))
                require_arm_frames(checker,measured[4:11],route,report)
            else:
                report["open_replay_samples"] = verify_open_replay(checker, visual_matrix(evidence["catalog_pose"]), route)
            if "sim_preopen_m" in recipe and "wheat_schedule" not in recipe:
                preopen = verify_sim_preopen(checker, visual_matrix(evidence["catalog_pose"]), route,
                                             recipe["sim_preopen_m"])
                report["sim_preopen_m"] = recipe["sim_preopen_m"]
        else:
            if use_tcp_bypass:
                rejected = report["tcp_bypass_kinematic_rejections"] = []
                candidates = avoid_observed_tcp_state(checker, route, observed_stop_arm, wide=wide_tcp_approach,
                                                       rejected=rejected, late_descent=late_tcp_descent)
                tag = "tcp_bypass"
            elif use_elbow_bypass:
                candidates = avoid_observed_elbow_state(checker, route, observed_stop_arm)
                tag = "elbow_bypass"
            else:
                candidates = avoid_observed_arm_state(route, observed_stop_arm)
                tag = "wrist_bypass"
            variants = report[tag + "_candidates"] = []
            for proposed, row in candidates:
                variants.append(row)
                limits = np.asarray(checker.pp.joint_limits)[checker.indices]
                if np.any(proposed < limits[:, 0]) or np.any(proposed > limits[:, 1]):
                    row["reason"] = "bypass leaves the active-joint limits"
                    continue
                slow = slow_interpolation(measured[4:11], proposed, slowdown)
                padded = np.vstack((measured[4:11], slow, slow[-1]))
                dt = float(hold.env.control_timestep)
                if np.max(abs(np.diff(padded, axis=0))) / dt > .9 or np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 > 2.5:
                    row["reason"] = "bypass exceeds the original velocity or acceleration limits"
                    continue
                try:
                    require_arm_frames(checker, measured[4:11], slow, row)
                    row["open_replay_samples"] = verify_open_replay(checker, visual_matrix(evidence["catalog_pose"]), slow)
                except Rejected as exc:
                    row["reason"] = str(exc)
                    continue
                route = slow
                report["open_replay_samples"] = row["open_replay_samples"]
                report[tag] = row
                break
            else:
                raise Rejected(f"no bounded {tag} passes the original open-route checks")
    except Rejected as exc:
        return dict(report, reason=str(exc))
    report["open_speed_divisor"] = slowdown
    fractions = (.43, .62) if early_observation else (.48, .70)
    checkpoints = {int(len(route) * fraction) for fraction in fractions}
    if "wheat_schedule" in recipe:
        checkpoints={int(184*f)+report["settling_repeats"] for f in fractions}
    if verify_occluded:
        report["scheduled_visual_checkpoints"] = sorted(checkpoints)
    validated = []
    if verify_occluded:
        report["visual_checkpoints"] = validated
        ray_pixels = expand_reference_rays(reference_views, reference_pixels, evidence["catalog_pose"], model)
    try:
        guard = LiveGuard(hold, shelf, target, trace_neighbor_id=trace_neighbor_id, stock_reference=stock_reference)
        if (lower_sha or stage_sha or live_stage or can_land_sha or recipe.get("contact_hover")
                or ((os.getenv("SIM_SAKE_SEAT") or os.getenv("SIM_PEAR_SEAT")) and os.getenv("SIM_BOTTLE_HOVER_SCREEN")=="1")
                or (report.get("rest_scene") and os.getenv("SIM_REST_SEAT_PROOF"))
                or (os.getenv("SIM_AMBER_SEAT") and os.getenv("SIM_AMBER_PREVIEW"))
                or (os.getenv("SIM_WATER_SEAT") and os.getenv("SIM_PAIRED_BOTTLE_SCREEN")=="1")):
            guard.release_ticks = []
            guard.release_log = out / "release_substeps.jsonl.gz"
            guard.shelf_inverse = np.linalg.inv(matrix(shelf))
            if yogurt_load and home_sha:
                from rear_snapshot_audit import record_row
                record_row(guard)
                if os.environ.get("RECOVERY_SIDE_HD") == "1":
                    from rear_hd_record import SideView
                    guard.side_view = SideView(guard,out)
        if continuous_water:
            if not (front_water_check and (approach_only or water_clamp) and hasattr(guard, "audit_bodies")):
                raise Rejected("continuous dynamics restricted to traced water approach")
            guard.keep_front_active = True
            report["continuous_water"] = True
        guard.shelf_arm_frames = getattr(checker, "shelf_arm_frames", None)
        if admit_approach is not None:
            report["open_admission"] = admit_approach(guard, measured[4:11], route)
    except Rejected as exc:
        return dict(report, reason=str(exc))
    if observe_station_only or remote_motion_only or pause_control_step is not None:
        if remote_motion_only:
            try:
                commands, context = remote_motion_control(checker, visual_matrix(evidence["catalog_pose"]),
                                                          route, model.z[-1])
                report["remote_motion_control"] = context
                require_arm_frames(checker, measured[4:11], commands, context)
                report["remote_replay_samples"] = verify_open_replay(checker, visual_matrix(evidence["catalog_pose"]),
                                                                     commands)
            except Rejected as exc:
                return dict(report, status="remote_baseline_not_admitted", reason=str(exc))
        elif pause_control_step is not None:
            if not 1 <= pause_control_step < len(route):
                return dict(report, status="pause_baseline_not_admitted", reason="pause outside the checked route")
            first = route[:pause_control_step]
            commands = np.vstack((first, np.repeat(first[-1:], len(route) + 8 - len(first), axis=0)))
            report["paused_after_approach_commands"] = pause_control_step
        else:
            commands = np.repeat(measured[None, 4:11], len(route) + 8, axis=0)
        prefix = "remote_motion" if remote_motion_only else ("paused" if pause_control_step else "stationary")
        report["baseline_commands"] = 0
        report["status"] = f"{prefix}_baseline_guarded_stop"
        pause_arm = None
        pause_travel = 0.
        with guard:
            try:
                for q in commands:
                    report["baseline_commands"] += 1
                    guard.step(q)
                    if matched_observation_control and report["baseline_commands"] in checkpoints:
                        current = hold.env.get_obs()
                        capture(current, out / f"baseline_checkpoint_{report['baseline_commands']:03}.npz",
                                include_right_head=True)
                        mark = confirm_visible_rays(reference_views, sensor_views(current, inverse), ray_pixels,
                                                    surface_span_m=(.040, .012))
                        validated.append(dict(command=report["baseline_commands"], **mark))
                    if report["baseline_commands"] == pause_control_step:
                        pause_arm = hold.joints_now()[4:11]
                    if pause_arm is not None:
                        pause_travel = max(pause_travel, float(np.max(abs(hold.joints_now()[4:11] - pause_arm))))
                report["status"] = f"{prefix}_baseline_stable"
            except (ValueError, Rejected, RuntimeError) as exc:
                report["reason"] = str(exc)
        if pause_arm is not None:
            report["post_pause_measured_arm_travel_rad"] = max(
                pause_travel, float(np.max(abs(hold.joints_now()[4:11] - pause_arm))))
        return dict(report, station=hold.report(), peak_neighbor_m=guard.peak_neighbor_m,
                    peak_neighbor_names=guard.peak_neighbor_names, peak_neighbor_contact=guard.peak_neighbor_contact,
                    neighbor_substep_audit=dict(names=sorted(guard.traced_names), samples=list(guard.trace_tail))
                    if guard.trace_neighbor is not None else None)
    with guard:
        try:
            report["status"] = "open_approach_guarded_stop"
            for arm in np.vstack((route, np.repeat(route[-1:], 8, axis=0))):
                report["approach_commands"] += 1
                if "sim_preopen_m" in recipe:
                    guard.step(arm, float(preopen[min(report["approach_commands"],len(preopen))-1]))
                    if "wheat_schedule" in recipe:
                        desired=.02+.03*preopen[min(report["approach_commands"],len(preopen))-1]
                        jaws=hold.joints_now()[11:13]
                        report.setdefault("jaw_track_m",[]).append([float(desired),*map(float,jaws)])
                        if not np.isfinite(jaws).all() or np.max(abs(jaws-desired))>.000287:
                            raise Rejected("jaw outside calibrated sweep")
                else:
                    guard.step(arm)
                errors = abs(hold.joints_now()[4:11] - arm)
                if np.max(errors) > .025:
                    report["tracking_error_rad"] = errors.tolist()
                    raise Rejected("arm tracking departed from the checked open path")
                if verify_occluded and report["approach_commands"] in checkpoints:
                    interim = hold.env.get_obs()
                    capture(interim, out / f"recipe_checkpoint_{report['approach_commands']:03}.npz",
                            include_right_head=True)
                    current = sensor_views(interim, inverse)
                    mark = confirm_visible_rays(reference_views, current, ray_pixels,
                                                surface_span_m=(.040, .012))
                    if recipe.get("shape_wrist_check"):
                        palette = np.asarray([reference_views[c][1][y,x] for c,y,x in reference_pixels])
                        mark["wrist_profile"] = confirm_wrist_against_offsets(
                            current["wrist"], evidence["catalog_pose"], model, palette, exact_profile=True)
                        if "wheat_schedule" in recipe and os.getenv("SIM_WHEAT_DETAIL")=="1":
                            from probe_simulation import landing_observation
                            low=mark["wrist_profile"]
                            if (not low["nominal"]["passed"] or low["nominal"]["matching"]<120
                                    or not (low["score_margin"] is not None and low["score_margin"]>0)):
                                report["rejected_checkpoint"]=dict(command=report["approach_commands"],**mark)
                                raise Rejected("native wrist lacks target support")
                            detail=landing_observation(interim)
                            if detail is interim:
                                raise Rejected("missing co-located wrist depth")
                            capture(detail,out/f"wheat_detail_{report['approach_commands']:03}.npz",
                                    include_right_head=True)
                            mark["wrist_standard"]=low
                            mark["wrist_profile"]=confirm_wrist_against_offsets(
                                sensor_views(detail,inverse)["wrist"],evidence["catalog_pose"],
                                model,palette,exact_profile=True)
                        if mark["wrist_profile"]["status"] != "wrist_pose_confirmed_against_offsets":
                            if ((approach_only or (encoder_closure and admit_closure and not lift_proof))
                                    and side_fall_entry and recipe.get("sim_axial_witness")
                                    and mark["status"]=="visible_target_pose_confirmed"):
                                from full_shelf_temporal_track import axial_witness
                                mark["axial_witness"]=axial_witness(current,evidence["catalog_pose"],
                                                                     model,palette,mark["wrist_profile"])
                            if not mark.get("axial_witness",{}).get("confirmed"):
                                report["rejected_checkpoint"]=dict(command=report["approach_commands"],**mark)
                                raise Rejected("approach wrist profile is ambiguous")
                    validated.append(dict(command=report["approach_commands"], **mark))
            if np.max(abs(hold.joints_now()[4:11] - route[-1])) > .004:
                raise Rejected("arm did not settle into the checked open pose")
            at_grasp = hold.env.get_obs()
            capture(at_grasp, out / "recipe_before_close.npz", include_right_head=True)
            current = sensor_views(at_grasp, inverse)
            if can_reference is not None:
                import trimesh
                from full_shelf_temporal_track import refine_sim_landing
                if not any(v["status"] == "visible_target_pose_confirmed" for v in validated):
                    raise Rejected("no continuous visual evidence for the can")
                colors = np.asarray([reference_views[c][1][y,x] for c,y,x in reference_pixels])
                refined = report["coffee_wrist"] = refine_sim_landing(
                    current["wrist"], visual_matrix(evidence["catalog_pose"]),
                    trimesh.load(can_mesh, force="scene").to_mesh(), colors)
                if refined["status"] != "held_profile_consistent":
                    raise Rejected("near-field coffee profile ambiguous")
                observed_can = np.asarray(refined["pose"])
                fresh = dict(status="coffee_wrist_confirmed", catalog_pose=dict(
                    evidence["catalog_pose"], origin_m=observed_can[:3,3].tolist(),
                    upright=observed_can[:3,2].tolist()))
            elif end_view_reference is not None:
                same = verify_fixed_return(fixed_views, current, reference_pixels)
                fresh = dict(same, catalog_pose=end_fit) if same["status"] == "fixed_return_depth_confirmed" else same
            else:
                fresh, _, _ = observe_with_prior(before, current, nominal, search, model, evidence["catalog_pose"])
            report["post_approach_rgbd"] = fresh
            report["status"] = "grasp_pose_refit_rejected"
            if "catalog_pose" not in fresh:
                if not verify_occluded or not any(v["status"] == "visible_target_pose_confirmed" for v in validated):
                    raise Rejected("new RGB-D images do not uniquely locate the package before closure")
                colors = np.asarray([reference_views[c][1][y, x] for c, y, x in reference_pixels])
                wrist_view = sensor_views(at_grasp, inverse)["wrist"]
                witness = confirm_wrist_against_offsets(wrist_view, evidence["catalog_pose"], model, colors)
                if side_fall_entry and recipe.get("radial_rays"):
                    report["sampled_wrist_comparison"] = witness
                    witness = confirm_wrist_against_offsets(wrist_view, evidence["catalog_pose"],
                                                            model, colors, exact_profile=True)
                report["close_range_wrist_witness"] = witness
                if witness["status"] != "wrist_pose_confirmed_against_offsets":
                    if not (front_water_check and continuous_water and (approach_only or water_clamp)):
                        raise Rejected("close-range wrist depth cannot disambiguate the recent target pose")
                    from full_shelf_temporal_track import water_height_witness
                    height = water_height_witness(reference_views, current, ray_pixels, witness)
                    report["fixed_height_witness"] = height
                    if height["status"] != "water_height_confirmed":
                        raise Rejected("fixed camera and wrist do not jointly confirm the bottle")
                fresh = dict(status="recent_multiview_pose_reconfirmed", catalog_pose=evidence["catalog_pose"])
            package = visual_matrix(fresh["catalog_pose"])
            translation, angle = pose_distance(np.asarray(recipe["visual_pose_shelf"]), package)
            if translation > .0015 or angle > 1.5:
                raise Rejected("pre-closure RGB-D no longer matches the checked package pose")
            check = SharedExitCheck(hold.env, target, frame, planner)
            grasp_arm = route[-1].copy()
            preclose_name = "recipe_before_close.npz"
            closure_floor = None
            pad_radius = None
            if verify_occluded:
                axial = (observed_palm_grasp_height(check, package, model.z[-1]) if admit_approach is not None
                         else model.z[-1] * .5 + candidate["offset_m"])
                pad_radius = float(np.interp(axial, model.z, model.radius))
                if admit_approach is not None:
                    report["observed_grasp_axial_m"] = axial
                    report["observed_grasp_radius_m"] = pad_radius
            if wrist_open_center:
                report["status"] = "open_centering_guarded_stop"
                check.pp.pinocchio_model.compute_forward_kinematics(check.start)
                open_palm = check.pp.pinocchio_model.get_link_pose(check.pp.move_group_link_id).to_transformation_matrix()
                open_rel = np.linalg.solve(open_palm, check.scene.plan_from_slot @ package)
                prior = measure_pad_envelope(model.support_points(144), open_rel, (0.,))
                closure_floor = bounded_mimic_close(prior, hold.command[7], hold.joints_now()[11:13],
                                                    float(hold.env.control_timestep))[-1]
                grasp_arm, preclose_name = run_wrist_centering(
                    guard, check, frame, fresh["catalog_pose"], model, before, nominal, out, checkpoints, pad_radius, report)
                check = SharedExitCheck(hold.env, target, frame, planner)
            arm = check.start.copy()
            check.pp.pinocchio_model.compute_forward_kinematics(arm)
            palm = check.pp.pinocchio_model.get_link_pose(check.pp.move_group_link_id).to_transformation_matrix()
            if verify_occluded:
                if "wheat_schedule" in recipe:
                    measured_sweep = report["wheat_measured_sweep"] = []
                    report["wheat_arrival"] = dict(
                        commanded_rad=grasp_arm.tolist(), measured_rad=arm[check.indices].tolist(),
                        jaws_m=arm[check.jaws].tolist(), radius_m=pad_radius,
                        package_in_palm=np.linalg.solve(palm, check.scene.plan_from_slot @ package).tolist())
                    report["preclose_pad_geometry"] = verify_preclose_pads(
                        check, package, arm, pad_radius, step_m=.0001, diagnostics=measured_sweep)
                elif wrist_open_center:
                    measured_sweep = []
                    report["wrist_open_centering"]["measured_closure_sweep"] = measured_sweep
                    report["preclose_pad_geometry"] = verify_preclose_pads(
                        check, package, arm, pad_radius, step_m=.00015, diagnostics=measured_sweep)
                elif admit_approach is not None or front_water_check:
                    measured_sweep = report["reviewed_open_pad_sweep"] = []
                    report["preclose_pad_geometry"] = verify_preclose_pads(
                        check, package, arm, pad_radius, step_m=.00015, diagnostics=measured_sweep)
                else:
                    report["preclose_pad_geometry"] = verify_preclose_pads(
                        check, package, arm, pad_radius,
                        step_m=.0001 if side_fall_entry and recipe.get("fine_contact_sweep") else None)
            if approach_only:
                report["status"] = "open_approach_and_pad_geometry_verified"
                return close_report(hold, guard, report)
            if reviewed_common_window:
                from cola_endpoint_pad_audit import shared_pad_window
                live_window = report["fresh_common_pad_window"] = shared_pad_window(check, package, arm, pad_radius)
                if (live_window["status"] != "common_bilateral"
                        or np.max(abs(np.asarray(live_window["evidence"]["chosen_jaws_m"])
                                      - reviewed_common_window["chosen_jaws_m"])) > .00025):
                    raise Rejected("fresh common pad window does not match the reviewed stationary closure")
                report["common_pad_proof_sha256"] = reviewed_common_window["sha256"]
            if water_clamp or (side_fall_entry and encoder_closure):
                report["closure_admission"] = admit_closure(guard, report)
            elif admit_closure is not None:
                report["closure_admission"] = admit_closure(guard)
            rel = np.linalg.solve(palm, check.scene.plan_from_slot @ package)
            envelope = measure_pad_envelope(model.support_points(144), rel, (0.,))
            report["jaw_center_m"] = envelope.center_m
            report["jaw_contact_range_m"] = envelope.contact_range_m
            prior_drive = float(preopen[-1]) if "sim_preopen_m" in recipe else hold.command[7]
            jaw = bounded_mimic_close(envelope, prior_drive, hold.joints_now()[11:13],
                                      float(hold.env.control_timestep))
            if closure_floor is not None:
                jaw = np.maximum(jaw, closure_floor)
                report["wrist_open_centering"]["uncorrected_terminal_jaw_m"] = float(.02 + .03 * closure_floor)
            lower_bound = recipe.get("min_jaw_command_m")
            if lower_bound is not None:
                if not .030 <= lower_bound <= .034:
                    raise Rejected("the reference jaw command does not match a reviewed closure")
                jaw = np.maximum(jaw, (lower_bound - .02) / .03)
                report["comparison_min_jaw_command_m"] = lower_bound
            if acquire_head_views:
                from cherry_head_acquisition import HEAD_GOALS, informative_head_goals, sample_head_views

                report["paired_head_views"] = dict(open={})
                report["status"] = "open_head_acquisition_guarded_stop"
                goals = HEAD_GOALS
                if rank_head_views:
                    from held_neighbor_depth import catalog_palette

                    screen = SharedExitCheck(hold.env, target, frame, planner)
                    asset = recipe["end_depth_asset"]
                    goals, forecasts = informative_head_goals(screen, package, asset, catalog_palette(asset),
                                                              recipe["supported_roll_virtual_jaws_m"],
                                                              lateral_height_contrasts=slide_depth_views)
                    report["head_goal_forecasts"] = forecasts
                    if not goals:
                        report["status"] = "head_goal_screen_no_qualified_angle"
                        raise Rejected("no candidate view had sufficient projected body and contrast support")
                report["paired_head_views"]["view_goals_rad"] = goals
                sample_head_views(guard, frame, planner, package, grasp_arm, float(hold.command[7]),
                                  out, "open", report["paired_head_views"]["open"], goals=goals)
                capture(hold.env.get_obs(), out / "recipe_head_return_open.npz", include_right_head=True)
            guard.phase = "close"
            if os.environ.get("CONTACT_PAD_TIGHT")=="1":
                import sapien
                if not (side_fall_entry and encoder_closure and recipe.get("fine_contact_sweep")
                        and out.name=="WheatBeerCan_tip" and os.environ.get("CONTACT_PAD_AUDIT")=="1"):
                    raise Rejected("requires isolated can contact comparison")
                parts=[target._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)]
                parts.extend(x._objs[0] for x in hold.robot.get_links() if x.name in guard.fingers)
                shapes=[shape for body in parts for shape in body.collision_shapes]
                if len(shapes)!=3 or any(abs(s.contact_offset-.001)>1e-7 or s.rest_offset!=0 for s in shapes):
                    raise Rejected("unexpected contact comparison geometry")
                for shape in shapes:
                    shape.set_contact_offset(.0001)
                    if abs(shape.contact_offset-.0001)>1e-8:
                        raise Rejected("contact margin readback failed")
                report["closure_margin_m"]=[s.contact_offset for s in shapes]
            report["status"] = "closure_guarded_stop"
            held = []
            held_arm = grasp_arm.copy()
            held_grip = float(jaw[-1])
            if trace_contacts:
                report["closure_contact_trace"] = []
            sample_ticks = set(np.linspace(0, len(jaw), 7, dtype=int)[1:-1]) if checked_closure_frames else set()
            closure_frames = [preclose_name]
            encoder = (EncoderLimitedClose(prior_drive,
                                           [row["jaws_m"] for row in report["preclose_pad_geometry"]],
                                           float(hold.env.control_timestep)) if encoder_closure else None)
            encoder_hold = 0
            for proposed in (range(240) if encoder else jaw):
                if encoder:
                    grip, latched = encoder.advance(hold.joints_now()[11:13])
                    encoder_hold = encoder_hold + 1 if latched else 0
                    held_grip = grip
                    report["encoder_closure"] = dict(slow_mark_m=float(encoder.slow_mark_m),
                                                     floor_m=float(encoder.floor_m), latched=latched,
                                                     hold_commands=encoder_hold)
                else:
                    grip = float(proposed)
                report["closure_commands"] += 1
                guard.step(grasp_arm, float(grip))
                held.append(guard.held())
                if trace_contacts:
                    report["closure_contact_trace"].append(dict(
                        command=report["closure_commands"], commanded_jaw_m=float(.02 + .03 * grip),
                        measured_jaws_m=hold.joints_now()[11:13].tolist(), held=held[-1],
                        **guard.finger_readback()))
                if report["closure_commands"] in sample_ticks:
                    name = f"recipe_close_{report['closure_commands']:03d}.npz"
                    capture(hold.env.get_obs(), out / name, include_right_head=True)
                    closure_frames.append(name)
                if encoder and encoder_hold == 14:
                    break
            if encoder and encoder_hold < 14:
                raise Rejected("encoder-limited closure did not settle inside its command budget")
            if small_increment and small_increment_needed(report["closure_contact_trace"]):
                previous_m = float(.02 + .03 * jaw[-1])
                adaptive = recipe.get("oblique_bounded_trim", False)
                desired_m = previous_m - .00015
                if adaptive:
                    desired_m = max(previous_m - .0005, float(max(hold.joints_now()[11:13])) - .00119)
                    if not .025 <= desired_m < previous_m:
                        raise Rejected("no bounded oblique trim available")
                actual = SharedExitCheck(hold.env, target, frame, planner)
                report["increment_geometry"] = checked_jaw_increment(actual, package, desired_m)
                report["increment_requested_m"] = previous_m - desired_m
                report["increment_trace"] = []
                steps = int(np.ceil((previous_m-desired_m)/.00005)) if adaptive else 3
                latch = None
                for pos in np.r_[np.linspace(previous_m, desired_m, steps+1)[1:], [desired_m] * 12]:
                    if latch is not None:
                        pos = latch
                    report["closure_commands"] += 1
                    held_grip = float((pos - .02) / .03)
                    guard.step(held_arm, held_grip)
                    readings = guard.finger_readback()
                    held.append(guard.held())
                    report["increment_trace"].append(dict(commanded_jaw_m=float(pos), held=held[-1], **readings))
                    if adaptive and held[-1] and latch is None:
                        latch = float(pos)
                    if any(not 0 <= value["force_n"] <= 1.2 for value in readings.values()):
                        raise Rejected("trim step exceeded the 1.2 N per-finger limit")
            if balance_jaw and small_increment_needed(report["closure_contact_trace"]):
                tail = report["closure_contact_trace"][-8:]
                right_minus_left = np.mean([s["right"]["force_n"] - s["left"]["force_n"] for s in tail])
                if abs(right_minus_left) < .05:
                    raise Rejected("measured finger imbalance is not large enough to correct")
                capture(hold.env.get_obs(), out / "recipe_before_balance.npz", include_right_head=True)
                fresh_wrist = sensor_views(hold.env.get_obs(), inverse)["wrist"]
                colors = np.asarray([reference_views[c][1][y, x] for c, y, x in reference_pixels])
                report["before_balance_wrist"] = confirm_wrist_against_offsets(
                    fresh_wrist, fresh["catalog_pose"], model, colors)
                if report["before_balance_wrist"]["status"] != "wrist_pose_confirmed_against_offsets":
                    raise Rejected("wrist pose no longer supports a force-balancing correction")
                balance_plan = SharedExitCheck(hold.env, target, frame, planner)
                shift, checked = checked_force_balance(balance_plan, package, np.sign(right_minus_left))
                report["force_balance_geometry"] = checked
                report["force_balance_shift_m"] = .00015
                report["force_balance_trace"] = []
                report["force_balance_commands"] = 0
                for dq in np.vstack((shift, np.repeat(shift[-1:], 12, axis=0))):
                    report["force_balance_commands"] += 1
                    held_arm = grasp_arm + dq
                    guard.step(held_arm, held_grip)
                    readings = guard.finger_readback()
                    held.append(guard.held())
                    report["force_balance_trace"].append(dict(held=held[-1], **readings))
                    if any(not .35 <= value["force_n"] <= 1.2 or
                           value["opening_axis_angle_deg"] is None or value["opening_axis_angle_deg"] > 45.
                           for value in readings.values()):
                        raise Rejected("force balance lost an intended pad contact or exceeded its force window")
            if yogurt_load and len(held) >= 8 and all(held[-8:]):
                guard.water_jaw_start = hold.joints_now()[11:13].copy()
                target_n = 20 if candidate.get("approach_mode_gap_lift") else 12
                held_grip = preload_water(guard, held_arm, held_grip, 50, report, target_n=target_n)
                report["status"] = "yogurt_preload_complete"
                if yogurt_lift_sha:
                    report["yogurt_lift_sha"] = yogurt_lift_sha
            if water_load_cap and water_clamp and water_lift_source and len(held) >= 8 and all(held[-8:]):
                guard.water_jaw_start = hold.joints_now()[11:13].copy()
                held_grip = preload_water(guard, held_arm, held_grip, water_load_cap, report, target_n=water_target_n)
            capture(hold.env.get_obs(), out / "recipe_after_close.npz", include_right_head=True)
            closure_frames.append("recipe_after_close.npz")
            if checked_closure_frames:
                report["closure_frames"] = closure_frames
            report["held_tail"] = held[-8:]
            if len(held) >= 8 and all(held[-8:]):
                report.update(status="grasp_confirmed_without_lift", held_confirmed=True)
                if "wheat_reference" in recipe:
                    from tonic_close import record_contacts
                    from tonic_lift import guarded_departure
                    ref=recipe["wheat_reference"]
                    keys=("approach_commands","wheat_arrival","wheat_measured_sweep","closure_admission",
                          "encoder_closure","closure_contact_trace","held_tail","visual_checkpoints",
                          "close_range_wrist_witness")
                    if (not stationary_close or water_clamp or hasattr(guard,"row_observer")
                            or not guard.held() or guard.shelf_arm_frames is None
                            or any(json.loads(json.dumps(report[k]))!=ref[k] for k in keys)
                            or abs(.02+.03*held_grip-ref["closure_contact_trace"][-1]["commanded_jaw_m"])>1e-9):
                        raise Rejected("wheat closure mismatch")
                    live=sensor_views(hold.env.get_obs(),inverse)
                    fixed=confirm_visible_rays(reference_views,live,ray_pixels,surface_span_m=(.040,.012))
                    palette=np.asarray([reference_views[c][1][y,x] for c,y,x in reference_pixels])
                    wrist=confirm_wrist_against_offsets(live["wrist"],evidence["catalog_pose"],model,palette,exact_profile=True)
                    trial=report["departure"]=dict(status="checking",fixed=fixed,wrist=wrist,steps=[])
                    if (fixed["status"]!="visible_target_pose_confirmed"
                            or wrist["status"]!="wrist_pose_confirmed_against_offsets"):
                        raise Rejected("wheat post-close visual ambiguity")
                    def wheat_contacts(g,contacts):
                        record_contacts(g,contacts)
                        if any(x>.045 and g.target_names.intersection(pair) and g.fingers.intersection(pair)
                               for pair,x in contacts.items()):
                            raise Rejected("wheat finger impulse")
                    guard.tonic_ticks=[]
                    guard.row_observer=wheat_contacts
                    guard.water_load_cap=50
                    report["status"]="wheat_guarded_lift"
                    guarded_departure(guard,checker,visual_matrix(evidence["catalog_pose"]),held_arm,held_grip,out,trial,0)
                    report["status"]="wheat_lift_only"
                elif water_clamp:
                    from full_shelf_temporal_track import water_surface_rays, water_height_witness
                    live = sensor_views(hold.env.get_obs(), inverse)
                    fit = fresh["catalog_pose"]
                    surface = water_surface_rays(reference_views, ray_pixels, fit, model, colors)
                    wrist = confirm_wrist_against_offsets(live["wrist"], fit, model, colors)
                    report["water_hold_audit"] = dict(
                        wrist=wrist, added_reference_points=len(surface) - len(ray_pixels),
                        original=water_height_witness(reference_views, live, ray_pixels, wrist),
                        projected=water_height_witness(reference_views, live, surface, wrist),
                        motion_authorized=False)
                    if water_lift_source:
                        audit = report["water_hold_audit"]
                        report["status"] = "water_lift_not_admitted"
                        if (audit["projected"]["status"] != "water_height_confirmed"
                                or not report["encoder_closure"]["latched"]
                                or guard.shelf_arm_frames is None):
                            raise Rejected("held bottle lacks matched visual, jaw or shelf evidence")
                        report["water_lift_source"] = water_lift_source
                        if water_trim_gain is not None:
                            if water_load_cap != 50 or water_target_n != 12:
                                raise Rejected("joint trim requires the reviewed water load profile")
                            report["water_trim_gain"] = water_trim_gain
                        trial_lift(guard, shelf, frame, target, package, candidate, planner,
                                   held_arm, held_grip, out, report, water=True)
                        if water_withdraw_sha:
                            report["withdraw_source"] = water_withdraw_sha
                            water_withdraw(guard, frame, target, planner, candidate, package, held_grip,
                                           model, colors, live["wrist"][3], out, report)
                if stationary_trim_only:
                    from cherry_supported_roll29 import track_through_closure, tracked_package
                    from full_shelf_visual_probe import points_and_pixels

                    _, nominal_colors, _ = points_and_pixels(before, nominal)
                    tracked = track_through_closure(out, frame, model, package, nominal_colors, first_name=preclose_name)
                    report["stationary_trim_closure_track"] = tracked
                    held_package = tracked_package(tracked, model.z[-1])
                    if tracked.get("center_shift_m", np.inf) > .0005:
                        raise Rejected("closed-grasp target is outside the stationary trim pose bound")
                    family = None
                    if stationary_trim_measured_family:
                        from cherry_end_depth_guard import current_can_end_shifts
                        from cherry_supported_roll29 import measured_axial_family
                        from supported_can_roll96 import deck_bounds

                        deck_z = float(nominal[0, 2] + .004)
                        low, _ = deck_bounds(supported_roll_mesh, deck_z)
                        _, depth = current_can_end_shifts(out, inverse, supported_roll_mesh, slide_depth_asset,
                                                           deck_z, float(low[1]), model, package, held_package,
                                                           tracked, preclose_name)
                        report["stationary_trim_axial_depth"] = depth
                        if depth["status"] != "live_depth_samples":
                            raise Rejected("stationary trim axial depth did not qualify")
                        family = measured_axial_family(held_package, slide_pose_offsets, float(model.z[-1]),
                                                       depth["interval_m"])
                    measure_stationary_trim(guard, SharedExitCheck(hold.env, target, frame, planner),
                                            held_package, held_arm, held_grip, out, report, pose_family=family)
                elif acquire_head_views:
                    head_evidence = report["paired_head_views"]
                    head_evidence["held"] = {}
                    report["status"] = "held_head_acquisition_guarded_stop"
                    sample_head_views(guard, frame, planner, package, held_arm, held_grip,
                                      out, "held", head_evidence["held"], goals=goals)
                    capture(hold.env.get_obs(), out / "recipe_head_return_held.npz", include_right_head=True)
                    available = [{row["view"] for row in head_evidence[phase]["accepted"]} for phase in ("open", "held")]
                    head_evidence["paired_views"] = sorted(available[0] & available[1])
                    report["status"] = ("paired_head_views_captured" if head_evidence["paired_views"]
                                        else "head_view_pairs_unavailable")
                elif side_grip_digest:
                    if (not report["encoder_closure"]["latched"] or guard.shelf_arm_frames is None
                            or report["closure_commands"]!=side_steps[side_grip_digest]):
                        raise Rejected("side grip did not reproduce reviewed closure")
                    report["stationary_proof"]=side_grip_digest
                    if "rest_profile" in recipe and os.getenv("SIM_REST_ENCODER_PILOT"):
                        from shape_skill import REST_ENCODER_LIFTS
                        pilot=Path(os.environ["SIM_REST_ENCODER_PILOT"]).read_bytes()
                        digest=hashlib.sha256(pilot).hexdigest()
                        if digest!=REST_ENCODER_LIFTS.get(recipe["rest_path"]):
                            raise Rejected("wrong rest lift pilot")
                        prior=json.loads(pilot)["trials"][0]["active_view"]
                        if (prior["stationary_proof"]!=side_grip_digest or prior["preload_target_n"]!=can_preload_n
                                or prior["status"]!="trial_lift_verified" or prior["trajectory_sha256"]!=recipe["rest_path"]):
                            raise Rejected("rest lift pilot mismatch")
                        confirm_encoder_pilot(prior,prior["lift_last_substep"])
                        report["rest_encoder_pilot_sha"]=digest
                        report["rest_encoder_fraction"]=prior.get("rest_encoder_fraction",1.)
                        if os.getenv("SIM_REST_CARRY"):
                            lift=Path(os.environ["SIM_REST_CARRY"]).read_bytes()
                            from fallen_transfer import REST_ENTRIES
                            lift_proofs={
                                "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def":"a1dcb36dab4904e67add8a6881dad9d3bf9cd8c7ec8a42caf15333503a4d5482",
                                "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f":"c153966dab2eb4a5680754bdf20dc2b015f06baf1636488d306dc0689ad1f123",
                                "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba":"726dda5ae242723666490e6d08c2d4f49ca7bd744ca4decdeb5d1aa76bf84522",
                                "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0":"3d13af3e53a8cceb91c9e4961585c4b0a418c6acb295e47e9c089ee9a8930854",
                                REST_ENTRIES["96","BerryEnergyCan"][0]:"6d6f9027e187a6f60b7676713c3d0abe325d5419fe155cda922355aecb116c89",
                                REST_ENTRIES["29","lit"][0]:"b01edb956a90478171db342c88a4d90cc03f9e99f3156e5f6774c0ee0b6e616b",
                            }
                            if hashlib.sha256(lift).hexdigest()!=lift_proofs.get(recipe["rest_path"]):
                                raise Rejected("unknown rest carry proof")
                            view=json.loads(lift)["trials"][0]["active_view"]
                            if (view["trajectory_sha256"]!=recipe["rest_path"] or view["rest_encoder_pilot_sha"]!=digest
                                    or view["stationary_proof"]!=side_grip_digest or view["status"]!="trial_lift_verified"
                                    or view["retained_during_lift"]!=[True]*145 or view["observed_lift_m"]<.024
                                    or view["contact_verdict"]["collisions"] or view["contact_verdict"]["surface"]["hits"]):
                                raise Rejected("unmatched rest carry proof")
                            report["rest_carry_sha"]=hashlib.sha256(lift).hexdigest()
                            if os.getenv("SIM_REST_RETURN"):
                                from shared_wall_batch import rest_turn_reference
                                raw_turn=Path(os.environ["SIM_REST_RETURN"]).read_bytes()
                                turn_sha=hashlib.sha256(raw_turn).hexdigest()
                                plan=recipe["rest_path"]
                                if (REST_TURN_PROOFS.get(plan)!=turn_sha or not os.getenv("SIM_TURN_RESIDUAL")
                                        or recipe.get("contact_lift")):
                                    raise Rejected("unreviewed rest return")
                                turn,=json.loads(raw_turn)["trials"]
                                rest_reference=rest_turn_reference(turn["active_view"],plan,
                                    report["rest_carry_sha"],SHAPE_LEGS[plan])
                                report.update(return_sha=turn_sha,paired_turn_required=True)
                    guard.water_jaw_start=hold.joints_now()[11:13].copy()
                    held_grip=preload_water(guard,held_arm,held_grip,50,report,target_n=can_preload_n)
                    report["status"]="loaded_wrist_check"
                    wrist=sensor_views(hold.env.get_obs(),inverse)["wrist"]
                    colors=np.asarray([reference_views[c][1][y,x] for c,y,x in reference_pixels])
                    witness=confirm_wrist_against_offsets(wrist,fresh["catalog_pose"],model,colors,
                                                          exact_profile=recipe.get("radial_rays",False))
                    report["loaded_wrist"]=witness
                    if witness["status"]!="wrist_pose_confirmed_against_offsets":
                        raise Rejected("loaded wrist could not verify can")
                    if side_grip_digest in MID_GRIP_STEPS and os.environ.get("CONTACT_AXIAL_PULL")=="1":
                        if recipe.get("contact_lift") or center_probe:
                            raise Rejected("isolated axial pull only")
                        report["axial_opening_m"]=recipe["measured_start_jaws_m"]
                        axial_pull(guard,frame,target,planner,package,nominal,model,held_arm,held_grip,out,report,colors)
                        return report
                    if center_probe:
                        from supported_center import probe
                        guard.stationary_deck_probe=stationary_deck_probe
                        if side_comparison:
                            guard.side_comparison=report["side_comparison"]=dict(legacy_over=0,host=side_comparison)
                            guard.quick_separation=quick_separation
                            guard.ramp_separation=ramp_separation
                            guard.regrasp=regrasp
                            guard.second_proof=second_proof
                        probe(guard,frame,target,planner,package,nominal,model,held_arm,held_grip,out,report,
                              colors=colors,opening=recipe["measured_start_jaws_m"])
                    else:
                        if recipe.get("contact_lift"):
                            report["yogurt_lift_sha"]=recipe["contact_lift"]
                            report["compound_transfer"]=recipe.get("compound_transfer",False)
                            count=reviewed_leg_count(candidate["carry_preview"],compound=report["compound_transfer"],plan_sha=recipe["contact_plan_sha"])
                        if side_grip_digest in MID_GRIP_STEPS:
                            guard.inward_profile_height=float(model.z[-1])
                        trial_lift(guard,shelf,frame,target,package,candidate,planner,held_arm,held_grip,out,report)
                        if report.get("rest_carry_sha"):
                            if report["lift_commands"]!=145 or not all(report["retained_during_lift"]):
                                raise Rejected("incomplete rest lift replay")
                            report.update(contact_plan_sha=recipe["rest_path"],compound_transfer=True)
                            count=reviewed_leg_count(candidate["carry_preview"],plan_sha=recipe["rest_path"])
                            for leg in range(1,count+2):
                                water_withdraw(guard,frame,target,planner,candidate,package,held_grip,
                                               model,colors,wrist[3],out,report,corridor=leg)
                            if report.get("paired_turn_required"):
                                report["matched_turn_bias_rad"]=matched_turn_bias(rest_reference,report["retreat"][-1])
                                return_to_slot(guard,frame,target,planner,candidate,package,held_grip,
                                               model,colors,wrist[3],out,report)
                                if os.getenv("SIM_BOTTLE_HOVER_SCREEN")=="1":
                                    screen_bottle_hover(guard,frame,target,planner,model,nominal,out,
                                                        report,recipe["measured_start_jaws_m"])
                                    if os.getenv("SIM_AMBER_LEVEL"):
                                        simulate_amber_level(guard,frame,target,planner,held_grip,model,colors,nominal,out,report)
                                        if os.getenv("SIM_AMBER_PREVIEW"):
                                            preview_amber_seat(guard,frame,target,planner,model,nominal,out,report,
                                                               recipe["measured_start_jaws_m"])
                                            if os.getenv("SIM_AMBER_SEAT"):
                                                from full_shelf_visual_probe import package_asset
                                                import trimesh
                                                proof=os.environ["SIM_AMBER_SEAT"]
                                                asset=package_asset(Path(proof).resolve().parents[4]/"shelf_recovery_assets_v01","AmberLagerBottle")
                                                simulate_rest_seat(guard,frame,target,planner,held_grip,model,colors,
                                                    trimesh.load(asset,force="mesh"),float(nominal[0,2]+.004),out,report,proof)
                                    elif os.getenv("SIM_SAKE_SEAT") or os.getenv("SIM_PEAR_SEAT"):
                                        simulate_bottle_seat(guard,frame,target,planner,held_grip,model,colors,nominal,out,report)
                        if recipe.get("contact_lift"):
                            report["contact_plan_sha"]=recipe["contact_plan_sha"]
                            if recipe.get("contact_upright"):
                                report["return_sha"]=recipe["contact_upright"]
                                if recipe.get("turn_reference"):
                                    report["paired_turn_required"]=True
                                    report["stereo_required"]=recipe["turn_reference"].get("stereo_required",False)
                            for leg in range(1,count+2):
                                water_withdraw(guard,frame,target,planner,candidate,package,held_grip,
                                               model,colors,wrist[3],out,report,corridor=leg)
                            if recipe.get("contact_upright"):
                                import trimesh
                                if report.get("paired_turn_required"):
                                    report["matched_turn_bias_rad"]=matched_turn_bias(
                                        recipe["turn_reference"],report["retreat"][-1])
                                if recipe["contact_plan_sha"] in SHAPE_LEGS and recipe.get("contact_hover"):
                                    if not recipe.get("hover_reference") or os.environ.get("CONTACT_ENCODER_UNLOAD")!="1":
                                        raise Rejected("shape release needs hover reference and complete encoder exit")
                                    from shape_skill import placement_profile
                                    report["shape_release"]=True
                                    report["placement_profile"]=placement_profile(model)
                                    report["contact_barrel"]=report["placement_profile"]["barrel"]
                                asset=trimesh.load(landing_asset,force="mesh") if recipe.get("contact_hover") else None
                                if asset is not None:
                                    from full_shelf_temporal_track import prepare_landing_depth
                                    report["landing_depth"]=prepare_landing_depth(asset,model)
                                return_to_slot(guard,frame,target,planner,candidate,package,held_grip,
                                               model,colors,wrist[3],out,report,contact_mesh=asset,
                                               hover_reference=recipe.get("hover_reference"))
                                if asset is not None:
                                    from shelf_base_repair import support_mesh
                                    from wine_landing29 import dry_landing, home_from_views
                                    support=support_mesh(target)
                                    landing=np.asarray(report["return_preview"]["hover"]["pose"])
                                    deck=float(nominal[0,2]+.004)
                                    if report.get("contact_barrel",recipe.get("contact_barrel")):
                                        from supported_center import can_home
                                        report["contact_barrel"]=True
                                        home=np.mean(can_home(before,nominal,model,report),axis=1)
                                    elif report.get("shape_release"):
                                        from shape_skill import profile_home_views
                                        home=np.mean(home_from_views(profile_home_views(before),nominal,model,placement=True),axis=1)
                                    else:
                                        home=home_from_views(before,nominal,model)
                                    report["contact_three_view"]=True
                                    clearance_home=None
                                    if os.environ.get("SIM_PALM_CLEARANCE") in ("before_half","diagonal"):
                                        if (not report.get("shape_release") or report.get("contact_barrel")
                                                or not np.cos(np.deg2rad(5.))<=landing[2,2]<np.cos(np.deg2rad(3.))
                                                or recipe["contact_plan_sha"]!="31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4"):
                                            raise Rejected("unreviewed two-stage pivot")
                                        clearance_home=home
                                        diagonal=os.environ["SIM_PALM_CLEARANCE"]=="diagonal"
                                        dx,dy,yaw=pivot_settings(diagonal)
                                        report.update(palm_clearance_shift_m=dy,palm_lateral_m=dx,palm_yaw_deg=yaw,
                                                      pivot_before_half=True,diagonal_pivot=diagonal)
                                    elif os.environ.get("SIM_PALM_CLEARANCE")=="before_level":
                                        if (not report.get("shape_release") or not report.get("contact_barrel")
                                                or recipe["contact_plan_sha"]!="b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187"):
                                            raise Rejected("unreviewed early clearance plan")
                                        clearance_home=home
                                        report.update(palm_clearance_shift_m=-.006,palm_yaw_deg=20)
                                    elif os.environ.get("SIM_PALM_CLEARANCE")=="1":
                                        if (not report.get("shape_release") or not report.get("contact_barrel")
                                                or recipe["contact_plan_sha"]!="4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c"):
                                            raise Rejected("unreviewed palm clearance plan")
                                        clearance_home=home
                                        report["palm_clearance_shift_m"]=-.008
                                    elif os.environ.get("SIM_PALM_CLEARANCE")=="pivot":
                                        if (not report.get("shape_release") or report.get("contact_barrel")
                                                or recipe["contact_plan_sha"]!="b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688"):
                                            raise Rejected("unreviewed palm pivot plan")
                                        clearance_home=home
                                        report.update(palm_clearance_shift_m=-.006,palm_yaw_deg=10)
                                    landing=level_hover(guard,frame,target,planner,held_grip,model,colors,
                                                        landing,asset,deck,out,report,support,clearance_home=clearance_home)
                                    report["home"]=dict(home_xy=home.tolist(),trace=report["level"]["trace"][-1:])
                                    checker=SharedExitCheck(hold.env,target,frame,planner)
                                    checker.shelf_arm_frames=guard.shelf_arm_frames
                                    q=checker.start.copy()
                                    full_withdraw=bool((report.get("compound_transfer") or report.get("shape_release")) and
                                                       os.environ.get("CONTACT_ENCODER_UNLOAD")=="1")
                                    def precheck_drop(row):
                                        start=q[checker.indices]
                                        last=np.asarray(report["home"]["trace"][-1]["commanded_rad"])
                                        bias=last-start
                                        path=return_commands(last,np.asarray(row["lowering_arm_rad"])+bias,
                                                             float(hold.env.control_timestep))
                                        verify_descent_paths(guard,checker,landing,last,start,path,bias,
                                                             row.setdefault("precheck",{}))
                                    report["live_landing"]=dry_landing(checker,landing,q,landing,q,model,support,
                                        deck,-.25117233395576477,open_reference=recipe["measured_start_jaws_m"],
                                        precheck_drop=precheck_drop,
                                        fine_seat=(recipe["contact_plan_sha"]=="b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187"
                                                   and report.get("pretrim_level",{}).get("trim_required") is True
                                                   and os.environ.get("SIM_FINE_SEAT")=="1"),
                                        diagonal_retreat=bool(report.get("contact_barrel")),
                                        live_bilateral=bool(report.get("contact_barrel") and guard.held()),
                                        contact_conditioned=True,seek_support=True,full_exit=full_withdraw,
                                        split_exit=full_withdraw and os.environ.get("CONTACT_SPLIT_EXIT")=="1")
                                    checked_landing_row(report["live_landing"])
                                    grounded=lower_to_contact(guard,checker,landing,held_grip,frame,out,report,
                                                              asset,colors,deck,support)
                                    supported_open_exit(guard,frame,target,planner,grounded,held_grip,support,
                                                        model,nominal,before,out,report,full_exit=full_withdraw)
                elif reviewed_follow is not None:
                    reviewed_follow(guard, shelf, target, before, nominal, search, model, out,
                                    package=package, held_grip=held_grip, report=report, held_arm=held_arm)
                elif can_load_sha:
                    report.update(can_load_sha=can_load_sha, status="coffee_load_guarded_stop")
                    guard.water_jaw_start = hold.joints_now()[11:13].copy()
                    held_grip = preload_water(guard, held_arm, held_grip, 50, report, target_n=can_preload_n)
                    report["status"] = "coffee_before_lift"
                    wrist = sensor_views(hold.env.get_obs(), inverse)["wrist"]
                    loaded = report["coffee_loaded_wrist"] = refine_sim_landing(
                        wrist, package, trimesh.load(can_mesh, force="scene").to_mesh(), colors)
                    if loaded["status"] != "held_profile_consistent":
                        raise Rejected("coffee preload wrist ambiguous")
                    measured = np.asarray(loaded["pose"])
                    shift, angle = pose_distance(package, measured)
                    if not (shift <= .0015 and angle <= 3.):
                        raise Rejected("coffee moved under preload")
                    if can_exit_sha:
                        legs = reviewed_leg_count(candidate["carry_preview"], coffee=True)
                        report["can_exit_sha"] = can_exit_sha
                    trial_lift(guard, shelf, frame, target, measured, candidate, planner,
                               held_arm, held_grip, out, report)
                    if can_exit_sha:
                        mesh = trimesh.load(can_mesh, force="scene").to_mesh()
                        if can_return_proofs:
                            report["return_sha"], report["bridge_sha"] = can_return_proofs
                        for leg in range(1, legs + 2):
                            water_withdraw(guard, frame, target, planner, candidate, measured, held_grip,
                                           model, colors, wrist[3], out, report, corridor=leg, coffee_mesh=mesh)
                        if can_return_proofs:
                            if can_land_sha:
                                report["can_land_sha"] = can_land_sha
                            return_to_slot(guard, frame, target, planner, candidate, measured, held_grip,
                                           model, colors, wrist[3], out, report, coffee_mesh=mesh)
                            if can_land_sha:
                                coffee_land(guard,frame,target,planner,held_grip,before,nominal,model,mesh,
                                            colors,out,report,recipe["measured_start_jaws_m"])
                elif lift_proof or supported_roll_mesh is not None or after_guarded_grasp is not None:
                    fresh_at_hold = sensor_views(hold.env.get_obs(), inverse)["wrist"]
                    colors = np.asarray([reference_views[c][1][y, x] for c, y, x in reference_pixels])
                    report["before_lift_wrist"] = confirm_wrist_against_offsets(
                        fresh_at_hold, fresh["catalog_pose"], model, colors)
                    if report["before_lift_wrist"]["status"] != "wrist_pose_confirmed_against_offsets":
                        raise Rejected("post-close wrist did not verify the held package against offset poses")
                    if after_guarded_grasp is not None:
                        after_guarded_grasp(guard, shelf, target, before, nominal, search, model, out,
                                            package=package, held_grip=held_grip, report=report)
                    elif supported_roll_mesh is not None:
                        from cherry_supported_roll29 import (track_through_closure, tracked_package, try_supported_roll,
                                                            upright_angle, visual_slide_response)
                        from full_shelf_visual_probe import points_and_pixels

                        refit = {}
                        if end_view_reference is None:
                            current = sensor_views(hold.env.get_obs(), inverse)
                            refit, _, _ = detect_grasp_target(before, current, nominal, search, model,
                                                              connected_depth_refit=True)
                            report["supported_roll_after_closure_refit"] = refit
                        if "catalog_pose" not in refit:
                            _, nominal_colors, _ = points_and_pixels(before, nominal)
                            tracking = track_through_closure(out, frame, model, package, nominal_colors,
                                                             first_name=preclose_name)
                            if checked_closure_frames:
                                from cherry_supported_roll29 import checked_closure_sequence

                                def compare(first, last, prior):
                                    return track_through_closure(out, frame, model, prior, nominal_colors,
                                                                 first_name=first, last_name=last)

                                report["closure_first_last_track"] = tracking
                                chain = checked_closure_sequence(closure_frames, package, compare, model.z[-1])
                                report["closure_sequence_track"] = chain
                                if chain["status"] != "closure_sequence_checked":
                                    raise Rejected(chain["reason"])
                                tracking = chain["final"]
                            report["supported_roll_closure_track"] = tracking
                            held_package = tracked_package(tracking, model.z[-1])
                        else:
                            held_package = visual_matrix(refit["catalog_pose"])
                        shift, angle = pose_distance(package, held_package)
                        report["supported_roll_attachment_update"] = dict(shift_m=shift, angle_deg=angle)
                        if shift > .003 or angle > 3.:
                            raise Rejected("post-close RGB-D fit does not match the grasped target neighborhood")
                        try_supported_roll(guard, shelf, frame, target, held_package, model, nominal, planner,
                                           supported_roll_mesh, out, held_grip, report,
                                           contact_audit_only=audit_roll_contacts,
                                           audit_jaws_m=recipe.get("supported_roll_virtual_jaws_m"),
                                           measured_contact_witness=measured_contact_witness,
                                           support_rise_probe=support_rise_probe, coupled_support_rise=coupled_support_rise,
                                           support_wrist_follow=support_wrist_follow,
                                           end_depth_asset=recipe.get("end_depth_asset"), preclose_name=preclose_name,
                                           open_package=package, side_slide_m=side_slide_m,
                                           slide_pose_offsets=slide_pose_offsets, slide_depth_asset=slide_depth_asset)
                        measured_phases = ("supported_roll_prefix_executed", "supported_rise_probe_executed",
                                           "supported_side_slide_probe_executed")
                        if end_view_reference is not None and report["status"] in measured_phases:
                            unresolved = ("supported_side_slide_visual_follow_unresolved" if side_slide_m is not None else
                                          "supported_rise_probe_visual_follow_unresolved" if support_rise_probe else
                                          "supported_roll_prefix_visual_follow_unresolved")
                            after_roll = track_through_closure(
                                out, frame, model, held_package, nominal_colors,
                                first_name="recipe_after_close.npz", last_name="cherry_supported_roll_prefix.npz")
                            report["supported_roll_rgbd_follow"] = after_roll
                            try:
                                updated = tracked_package(after_roll, model.z[-1])
                            except Rejected:
                                report["status"] = unresolved
                            else:
                                if side_slide_m is not None:
                                    response = visual_slide_response(held_package, updated, model.z[-1], side_slide_m)
                                    report["supported_side_slide_visual_response"] = response
                                    report["status"] = ("supported_side_slide_visual_follow_confirmed"
                                                        if response["followed"] else unresolved)
                                else:
                                    change = upright_angle(held_package) - upright_angle(updated)
                                    report["supported_roll_visual_tilt_change_deg"] = change
                                    if not (.12 if support_rise_probe else .25) <= change <= 2.:
                                        report["status"] = unresolved
                    else:
                        if return_sha and yogurt_load:
                            guard.audit_profile_height = float(model.z[-1])
                        trial_lift(guard, shelf, frame, target, package, candidate, planner, held_arm, held_grip,
                                   out, report)
                        if yogurt_retreat_sha and yogurt_lift_sha and yogurt_load:
                            if candidate.get("approach_mode_gap_lift") and (
                                    report["retained_during_lift"] != [True]*145
                                    or not report["observed_lift_m"] >= .024
                                    or guard.deck_clear_substeps < 40):
                                raise Rejected("gap retreat did not reproduce the full lift")
                            report["yogurt_retreat_sha"] = yogurt_retreat_sha
                            if righting_sha:
                                report["righting_sha"] = righting_sha
                            if return_sha:
                                report["return_sha"] = return_sha
                                report["bridge_sha"] = bridge_sha
                            leg_count = reviewed_leg_count(candidate["carry_preview"])
                            for leg in range(1, leg_count + (2 if righting_sha else 1)):
                                if candidate.get("approach_mode_gap_lift") and leg == leg_count+1:
                                    from short_bottle_trial96 import gap_retreat_continuous
                                    if not gap_retreat_continuous(report):
                                        raise Rejected("gap turn requires uninterrupted loaded retreat")
                                water_withdraw(guard, frame, target, planner, candidate, package, held_grip,
                                               model, colors, fresh_at_hold[3], out, report, corridor=leg)
                            if return_sha:
                                lip_observer = None
                                if home_sha and os.environ.get("RECOVERY_LIP_CHECK")=="1":
                                    from rear_depth_fusion_audit import observed_return_clearance
                                    from wine_landing29 import home_from_views
                                    lip_home = home_from_views(before, nominal, model)
                                    lip_observer = lambda views: observed_return_clearance(
                                        views,model,shelf_cell_root,nominal,lip_home)
                                return_to_slot(guard, frame, target, planner, candidate, package, held_grip,
                                               model, colors, fresh_at_hold[3], out, report,observe_lip=lip_observer)
                                if report["status"] == "yogurt_held_hover" and landing_asset is not None:
                                    import trimesh
                                    from wine_landing29 import dry_landing
                                    if live_stage:
                                        verify_current_hover(report)
                                        if not getattr(hold.env.unwrapped, "_repaired_shelf_support", False):
                                            raise Rejected("corrected stock required")
                                    hover = np.asarray(report["return_preview"]["hover"]["refinement"]["pose"])
                                    mesh = trimesh.load(landing_asset, force="scene").to_mesh()
                                    support = mesh
                                    if getattr(hold.env.unwrapped, "_repaired_shelf_support", False):
                                        from shelf_base_repair import support_mesh
                                        support = support_mesh(target)
                                        report["support_hull_bounds"] = support.bounds.tolist()
                                    hover = level_hover(guard,frame,target,planner,held_grip,model,colors,hover,
                                                        mesh,float(nominal[0,2]+.004),out,report,support)
                                    live = SharedExitCheck(hold.env, target, frame, planner)
                                    live.shelf_arm_frames = guard.shelf_arm_frames
                                    if yogurt_trim_sha:
                                        if (yogurt_trim_sha!=YOGURT_TRIM_SHA or home_sha!=GAP_CENTER_SHA
                                                or stage_sha or live_stage or os.environ.get("YOGURT_RELEASE_PRECISION_DIAGNOSTIC")):
                                            raise Rejected("trim needs original solver and calibrated home")
                                        hover,held_grip = yogurt_air_trim(guard,live,hover,held_grip,np.linalg.inv(frame),
                                                                          mesh,colors,report,out)
                                        live = SharedExitCheck(hold.env,target,frame,planner)
                                        live.shelf_arm_frames = guard.shelf_arm_frames
                                    if live_stage:
                                        from wine_landing29 import home_from_views, home_scan, home_drive_check
                                        home = home_from_views(before, nominal, model) - np.array([0.,.002])
                                        route = report["stage_audit"] = dict(temporary_xy=home.tolist(),bridge=bridge_sha)
                                        initial = live.start.copy()
                                        end, terminal = home_scan(live,initial,hover,home,0,route)
                                        last = np.asarray(report["level"]["trace"][-1]["commanded_rad"])
                                        home_drive_check(live,initial,hover,last,route,float(hold.env.control_timestep))
                                        route["landing"] = dry_landing(
                                            live,end,terminal,end,terminal,model,support,
                                            float(nominal[0,2]+.004),-.25117233395576477,
                                            open_reference=recipe["measured_start_jaws_m"],contact_conditioned=True,
                                            seek_support=True,audit_pad_envelope=True)
                                        checked_landing_row(route["landing"],stage_only=True)
                                        proof_file = out/"live_stage_checked.json"
                                        proof_file.write_text(json.dumps(route,allow_nan=False))
                                        stage_sha = hashlib.sha256(proof_file.read_bytes()).hexdigest()
                                        live = SharedExitCheck(hold.env,target,frame,planner)
                                        live.shelf_arm_frames = guard.shelf_arm_frames
                                    if stage_sha:
                                        report["stage_open_stop_m"] = float(np.mean(recipe["measured_start_jaws_m"]))
                                        hover = restore_slot_depth(guard,live,frame,before,nominal,model,mesh,
                                                                   colors,hover,held_grip,out,report,stage_sha,staging=True)
                                        live = SharedExitCheck(hold.env, target, frame, planner)
                                        live.shelf_arm_frames = guard.shelf_arm_frames
                                    if home_sha:
                                        from rear_depth_fusion_audit import observed_return_clearance
                                        from wine_landing29 import home_from_views
                                        latest_views = sensor_views(hold.env.get_obs(), np.linalg.inv(frame))
                                        report["visual_rear_audit_only"] = observed_return_clearance(
                                            latest_views, model, shelf_cell_root, nominal,
                                            home_from_views(before, nominal, model))
                                        hover = restore_slot_depth(guard,live,frame,before,nominal,model,mesh,
                                                                   colors,hover,held_grip,out,report,home_sha)
                                        live = SharedExitCheck(hold.env, target, frame, planner)
                                        live.shelf_arm_frames = guard.shelf_arm_frames
                                    if home_trim_sha:
                                        hover,held_grip = home_air_trim(guard,live,hover,held_grip,np.linalg.inv(frame),
                                                                        mesh,colors,report,out,home_trim_sha)
                                        live = SharedExitCheck(hold.env,target,frame,planner)
                                        live.shelf_arm_frames = guard.shelf_arm_frames
                                    report["live_hover_arm_rad"] = live.start[live.indices].tolist()
                                    report["live_hover_jaws_m"] = live.start[live.jaws].tolist()
                                    report["live_landing"] = dry_landing(
                                        live, hover, live.start.copy(), hover, live.start.copy(), model,
                                        support,
                                        float(nominal[0,2]+.004), -.25117233395576477,
                                        open_reference=recipe["measured_start_jaws_m"],
                                        contact_conditioned=bool(lower_sha or stage_sha), seek_support=bool(lower_sha or stage_sha),
                                        audit_pad_envelope=bool(stage_sha))
                                    if lower_sha or stage_sha:
                                        report["lower_sha"] = lower_sha or stage_sha
                                        if os.environ.get("YOGURT_DESCENT_PRECISION_DIAGNOSTIC") == "1":
                                            from sapien.physx import PhysxRigidDynamicComponent
                                            if (not yogurt_trim_sha or lower_sha != GAP_CENTER_SHA
                                                    or not guard.held() or guard.deck_clear_substeps < 40
                                                    or os.environ.get("YOGURT_EXTRA_HALF_STEP_DIAGNOSTIC")):
                                                raise Rejected("precision probe requires isolated airborne descent")
                                            body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                                            report["solver_diagnostic"] = dict(
                                                stage="before_descent", mass_kg=float(body.mass),
                                                gravity_disabled=bool(body.disable_gravity),
                                                sim_hz=float(hold.env.sim_freq))
                                            release_precision_probe(body, report["solver_diagnostic"])
                                        supported_pose = lower_to_contact(
                                            guard, live, hover, held_grip, frame, out, report,
                                            mesh, colors, float(nominal[0,2]+.004), support)
                                        if release_at_home and home_sha:
                                            if payload_sha:
                                                report["payload_proof"]=payload_sha
                                            supported_open_exit(guard, frame, target, planner, supported_pose,
                                                                held_grip, support, model, nominal, before, out, report)
            else:
                report["status"] = "bilateral_hold_not_confirmed"
        except (ValueError, Rejected, RuntimeError) as exc:
            report["reason"] = str(exc)
            capture(hold.env.get_obs(), out / "recipe_guard_stop.npz", include_right_head=True)
    return close_report(hold, guard, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "aligned-stations", "recipe", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    p.add_argument("--case", choices=RECIPE_DISTURBANCES, default="CherrySodaCan")
    p.add_argument("--outer-edge", action="store_true")
    p.add_argument("--slowdown", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--verify-occluded", action="store_true")
    p.add_argument("--trace-contacts", action="store_true")
    p.add_argument("--small-increment", action="store_true")
    p.add_argument("--balance-jaw", action="store_true")
    p.add_argument("--lift-proof", action="store_true")
    p.add_argument("--supported-roll", action="store_true")
    p.add_argument("--audit-roll-contacts", action="store_true")
    p.add_argument("--observe-station-only", action="store_true")
    p.add_argument("--remote-motion-only", action="store_true")
    p.add_argument("--trace-neighbor-id")
    p.add_argument("--pause-control-step", type=int)
    p.add_argument("--diagnostic-half-timestep", action="store_true")
    p.add_argument("--shelf-joint-constraints", action="store_true")
    p.add_argument("--matched-observation-control", action="store_true")
    p.add_argument("--early-observation", action="store_true")
    p.add_argument("--observed-stop", type=Path)
    p.add_argument("--observed-stop-sha256")
    p.add_argument("--elbow-bypass", action="store_true")
    p.add_argument("--tcp-bypass", action="store_true")
    p.add_argument("--wide-tcp-approach", action="store_true")
    p.add_argument("--late-tcp-descent", action="store_true")
    p.add_argument("--approach-only", action="store_true")
    a = p.parse_args()
    if a.wide_tcp_approach and not a.tcp_bypass:
        p.error("the elevated corridor requires the audited TCP stop reference")
    if a.late_tcp_descent and not a.wide_tcp_approach:
        p.error("late descent uses the wide elevated corridor")
    if a.outer_edge and a.case != "cola":
        p.error("outer-edge impulse is only calibrated for the cola pose")
    if a.approach_only and not (a.outer_edge and a.verify_occluded and a.shelf_joint_constraints
                              and not (a.small_increment or a.balance_jaw or a.lift_proof)):
        p.error("approach-only mode requires the audited outer-edge motion and no closure options")
    if (a.small_increment or a.balance_jaw) and not (a.trace_contacts and a.verify_occluded):
        p.error("the fine grip increment requires visual and contact evidence")
    if a.small_increment and a.balance_jaw:
        p.error("choose one bounded repair, not both")
    if a.lift_proof and not a.balance_jaw:
        p.error("trial lift requires the verified balanced closure")
    if a.supported_roll and (a.case != "CherrySodaCan" or not a.balance_jaw or a.lift_proof):
        p.error("the cherry-can supported roll requires balanced closure and no trial lift")
    if a.audit_roll_contacts and not a.supported_roll:
        p.error("contact comparison requires the held-can route and stops before rolling")
    controls = (a.observe_station_only, a.remote_motion_only, a.pause_control_step is not None)
    if sum(controls) > 1:
        p.error("choose a single approach control")
    if any(controls) and (a.small_increment or a.balance_jaw or a.lift_proof):
        p.error("an approach control does not exercise closure or lift")
    if a.diagnostic_half_timestep and (a.pause_control_step is None or not a.outer_edge):
        p.error("the numerical timestep comparison is restricted to the paused outer-edge control")
    if a.matched_observation_control and not (a.shelf_joint_constraints and a.verify_occluded
                                              and a.trace_neighbor_id and any(controls)):
        p.error("matched observation requires an approach control, live depth, and a traced neighbor")
    if a.early_observation and not (a.outer_edge and a.verify_occluded and a.shelf_joint_constraints and not any(controls)):
        p.error("earlier observations require a guarded active outer-edge cola recipe")
    if bool(a.observed_stop) != bool(a.observed_stop_sha256) or a.observed_stop and not (
            a.outer_edge and a.verify_occluded and a.trace_contacts and a.shelf_joint_constraints and not any(controls)):
        p.error("the wrist bypass requires the audited outer-edge stop and live protection enabled")
    if a.elbow_bypass and a.tcp_bypass or (a.elbow_bypass or a.tcp_bypass) and not a.observed_stop:
        p.error("choose one bypass around the archived adverse arm state")
    if a.shelf_joint_constraints and any(controls) and not a.matched_observation_control:
        p.error("per-joint constraints for the new physical recipe are separate from historical controls")
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    file = a.recipe.resolve(strict=True)
    local_runs = root / "runs_96"
    archive_runs = root / "audits/recovery_v02"
    archived_stations = archive_runs / "full_shelf_aligned_36.ldGv2BjX/work/aligned_stations.json"
    if not (stations.is_relative_to(local_runs) and file.is_relative_to(local_runs)
            or stations == archived_stations and file.is_relative_to(archive_runs)):
        p.error("recipe and calibration must come from the current host installation")
    impulse = "cola_outer_edge" if a.outer_edge else RECIPE_DISTURBANCES[a.case]
    document, recipe, candidate = require_recipe(file, a.recipe_sha256, a.case, impulse,
                                                  diagnostic_open_only=a.diagnostic_half_timestep)
    expected_clock = {"sim_hz": 200, "control_hz": 20} if a.diagnostic_half_timestep else None
    if document.get("diagnostic_clock") != expected_clock:
        p.error("recipe does not match the selected numerical timestep")
    digest = hashlib.sha256(stations.read_bytes()).hexdigest()
    if digest != document["aligned_stations_sha256"]:
        p.error("current station alignment does not match the movements")
    observed_stop_arm = None
    if a.observed_stop:
        stop = a.observed_stop.resolve(strict=True)
        data = stop.read_bytes()
        if not stop.is_relative_to(local_runs) or hashlib.sha256(data).hexdigest() != a.observed_stop_sha256:
            p.error("the stop record is not a checked artifact from 96")
        trace, = json.loads(data)["trials"]
        detail = trace["active_view"]
        if (trace["case"] != "cola" or trace["impulse"] != impulse or detail["reason"] !=
                "neighbor displacement above 1.5 mm" or detail["closure_commands"]):
            p.error("the stop record is not the protected open-arm approach")
        rows = detail["neighbor_substep_audit"]["samples"]
        first = next((row for row in rows if np.linalg.norm(row["neighbor_displacement_world_m"]) > .0001), None)
        if first is None:
            p.error("the stop record lacks the first neighbor-motion witness")
        observed_stop_arm = np.asarray(first["measured_arm_rad"])
    planner = root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py"
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    IMPULSES[impulse] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", a.case, True, selected_impulse=impulse,
        scan=partial(run_close, recipe=recipe, candidate=candidate, planner=planner, slowdown=a.slowdown,
                     verify_occluded=a.verify_occluded, trace_contacts=a.trace_contacts,
                     small_increment=a.small_increment, balance_jaw=a.balance_jaw, lift_proof=a.lift_proof,
                     connected_refit=a.case == "cola", observe_station_only=a.observe_station_only,
                     remote_motion_only=a.remote_motion_only, trace_neighbor_id=a.trace_neighbor_id,
                     pause_control_step=a.pause_control_step,
                     supported_roll_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb" if a.supported_roll else None,
                     audit_roll_contacts=a.audit_roll_contacts,
                     shelf_cell_root=shelf if a.shelf_joint_constraints else None,
                     matched_observation_control=a.matched_observation_control, early_observation=a.early_observation,
                     observed_stop_arm=observed_stop_arm, use_elbow_bypass=a.elbow_bypass,
                     use_tcp_bypass=a.tcp_bypass, approach_only=a.approach_only,
                     wide_tcp_approach=a.wide_tcp_approach, late_tcp_descent=a.late_tcp_descent),
        published_shelf=shelf,
        aligned_stations=(stations, digest),
        disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION if a.outer_edge
                            else (1., .18)),
        **({"sim_config": {"sim_freq": 200, "control_freq": 20}} if a.diagnostic_half_timestep else {}))


if __name__ == "__main__":
    main()
