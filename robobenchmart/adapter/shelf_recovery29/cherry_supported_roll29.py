"""Physically verify the first shelf-supported degree of can righting."""

from itertools import islice, product

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_station import as_array, capture
from full_shelf_recovery_probe import matrix
from full_shelf_recipe_close96 import solve_palm_translation, verify_open_replay
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_supported_roll_arm96 import (FINGERS, check_support_envelope, common_closed_jaws, front_setback,
                                         lateral_pose_variant, preview_supported_release, roll_arm_path,
                                         roll_segment_fractions, slot_geometry, verify_roll_pads)
from shared_exit import SharedExitCheck
from supported_can_roll96 import deck_bounds, supported_poses


ROLL_SUBDIVISIONS = 16


def supported_roll_commands(route):
    fractions = roll_segment_fractions(ROLL_SUBDIVISIONS, smooth=True)
    start, end = route[:-1, None, :], route[1:, None, :]
    return (start + fractions[None, :, None] * (end - start)).reshape(-1, route.shape[1])


def side_slide_prefix(package, displacement):
    if not np.isfinite(displacement) or not 0. < abs(displacement) <= .002000001:
        raise Rejected("shelf-supported slide is limited to 2 mm in the reviewed lateral direction")
    n = int(np.ceil(abs(displacement) / .0005 - 1e-9))
    path = np.repeat(package[None], n + 1, axis=0)
    path[:, 0, 3] += np.linspace(0., displacement, n + 1)
    return path


def visual_slide_response(start, end, height, displacement):
    centers = [pose[:3, 3] + .5 * height * pose[:3, 2] for pose in (start, end)]
    movement = centers[1] - centers[0]
    tilt = float(np.rad2deg(np.arccos(np.clip(start[:3, 2] @ end[:3, 2], -1., 1.))))
    following = float(np.sign(displacement) * movement[0])
    return dict(visual_displacement_m=movement.tolist(), visual_following_m=following, visual_axis_change_deg=tilt,
                followed=bool(.5 * abs(displacement) <= following <= 1.5 * abs(displacement)
                              and np.linalg.norm(movement[1:]) <= .001 and tilt <= 2.))


def measured_axial_family(package, offsets, height, interval):
    poses = package @ np.asarray(offsets, dtype=float)
    low, high = np.asarray(interval, dtype=float)
    if not -.001 < low <= 0. <= high < .001 or low >= high:
        raise Rejected("measured axis interval must tighten the original envelope and include its origin")
    centers = poses[:, 0, 3] + .5 * height * poses[:, 0, 2]
    center = package[0, 3] + .5 * height * package[0, 2]
    delta = centers - center
    # Preserve each other translation and rotation, adding samples on the measured interval boundary.
    poses[:, 0, 3] += np.clip(delta, low, high) - delta
    return poses


def upright_angle(pose):
    return float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))


def tracked_package(evidence, height):
    if (evidence.get("status") != "pair_matched" or evidence["inliers"] < 35
            or not 0. <= evidence["residual_p90_m"] <= .0015
            or sum(row["matched"] >= 6 for row in evidence["view_support"].values()) < 2):
        raise Rejected("insufficient independent depth matches through closure")
    up = np.asarray(evidence["signed_axis_slot"])
    center = np.asarray(evidence["center_slot_m"])
    return visual_matrix(dict(origin_m=center - .5 * height * up, upright=up))


def track_through_closure(out, frame, model, package, nominal_colors, *,
                          first_name="recipe_before_close.npz", last_name="recipe_after_close.npz"):
    from close_refit import rgb_bins
    from closure_tracking import track_held_step

    bins = np.bincount(rgb_bins(nominal_colors), minlength=13)
    if not bins.sum():
        raise Rejected("absent target color support before disturbance")
    endpoint = dict(center_slot_m=package[:3, 3] + .5 * model.z[-1] * package[:3, 2],
                    signed_axis_slot=package[:3, 2])
    with np.load(out / first_name, allow_pickle=False) as first, np.load(out / last_name, allow_pickle=False) as last:
        return track_held_step(first, last, frame, model, endpoint, bins / bins.sum())


def checked_closure_sequence(names, initial, compare, height):
    result = dict(status="closure_sequence_rejected", sequence=[], anchors=[])
    if len(names) < 5 or len(names) != len(set(names)):
        return dict(result, reason="missing distinct synchronized closure captures")
    poses = [initial]
    try:
        for first, last in zip(names, names[1:]):
            fit = compare(first, last, poses[-1])
            result["sequence"].append(dict(first=first, last=last, fit=fit))
            advanced = tracked_package(fit, height)
            if not (0. <= fit["center_shift_m"] <= .00050 and 0. <= fit["angle_deg"] <= 1.):
                raise Rejected("object change exceeds the checked short-interval tracking window")
            poses.append(advanced)
        for index in (len(names) - 3, len(names) - 4):
            fit = compare(names[index], names[-1], poses[index])
            result["anchors"].append(dict(first=names[index], last=names[-1], fit=fit))
            anchor_pose = tracked_package(fit, height)
            center_error = np.linalg.norm((poses[-1] - anchor_pose)[:3, 3]
                                          + .5 * height * (poses[-1] - anchor_pose)[:3, 2])
            angle_error = np.rad2deg(np.arccos(np.clip(poses[-1][:3, 2] @ anchor_pose[:3, 2], -1., 1.)))
            result["anchors"][-1].update(center_error_m=float(center_error), angle_error_deg=float(angle_error))
            if not (center_error <= .00035 and angle_error <= .6):
                raise Rejected("closure end disagrees with one of the two longer anchor matches")
        final = result["sequence"][-1]["fit"].copy()
        origin_delta = (poses[-1] - initial)[:3, 3]
        axis_delta = (poses[-1] - initial)[:3, 2]
        shift = float(np.linalg.norm(origin_delta + .5 * height * axis_delta))
        angle = float(np.rad2deg(np.arccos(np.clip(poses[-1][:3, 2] @ initial[:3, 2], -1., 1.))))
        if not (shift <= .00050 and angle <= 1.):
            raise Rejected("chained closure exceeds the original close-view pose window")
        final.update(center_shift_m=shift, angle_deg=angle,
                     tracking_method="checked_sequence_and_two_anchors")
        return dict(result, status="closure_sequence_checked", final=final)
    except Rejected as exc:
        return dict(result, reason=str(exc))


def choose_roll_prefix(package, surface, deck_z, path_checker):
    attempts = []
    initial_tilt = upright_angle(package)
    # A can just past horizontal may switch the supporting end on the first turn.
    step_deg = .2 if 89.8 <= initial_tilt <= 90.2 else 1.
    for slide in (0., -.006, .006):
        samples = supported_poses(package, surface, deck_z, 1, rolling_contact=True, shift_x_m=slide,
                                  max_step_deg=step_deg)
        payload = []
        try:
            for pose, _ in islice(samples, 24):
                payload.append(pose)
                progress = initial_tilt - upright_angle(pose)
                if progress >= .9:
                    path = np.asarray(payload)
                    attempt = dict(slide_x_m=slide, predicted_change_deg=progress, max_roll_step_deg=step_deg)
                    checked = path_checker(path)
                    attempts.append(dict(attempt, geometry=checked))
                    if checked["status"] == "roll_arm_geometry_checked":
                        return path, checked, attempts
                    break
        except Rejected as exc:
            attempts.append(dict(slide_x_m=slide, max_roll_step_deg=step_deg, reason=str(exc)))
    return None, None, attempts


def supported_rise_cases(package, surface, deck_z, rise, height):
    upper = min(.65, float(np.rad2deg(np.arctan2(rise, .5 * height))))
    initial = upright_angle(package)
    payload = []
    for pose, _ in islice(supported_poses(package, surface, deck_z, 1, rolling_contact=True, max_step_deg=.1), 12):
        payload.append(pose)
        if initial - upright_angle(pose) >= upper - 1e-6:
            return np.asarray(payload)
    raise Rejected("could not bound the supported package response to the small vertical push")


def rise_response_envelope(payload, surface, progress):
    width = float(np.clip(progress, 0., 1.) * (len(payload) - 1))
    end = int(width)
    poses = list(payload[:end + 1])
    fraction = width - end
    if fraction > 1e-8:
        a, b = payload[end:end + 2]
        delta = Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()
        p = a.copy()
        p[:3, :3] = Rotation.from_rotvec(fraction * delta).as_matrix() @ a[:3, :3]
        p[:3, 3] += fraction * (b[:3, 3] - a[:3, 3])
        before = (surface @ a[2, :3] + a[2, 3]).min()
        adjusted = before - (surface @ p[2, :3] + p[2, 3]).min()
        if abs(adjusted) > .0005:
            raise Rejected("interpolated rise hypothesis cannot remain on the support plane")
        p[2, 3] += adjusted
        poses.append(p)
    return poses


def support_rise_directions(jaw_axis_slot):
    jaw = np.asarray(jaw_axis_slot, dtype=float)
    if jaw.shape != (3,) or not np.isclose(np.linalg.norm(jaw), 1., atol=1e-5):
        raise ValueError("expected a measured unit jaw axis in the shelf frame")
    horizontal = np.linalg.norm(jaw[:2])
    if horizontal < .6:
        raise Rejected("jaw axis has no safe horizontal correction within the reviewed rise budget")
    base = -jaw[2] / horizontal
    directions = [np.r_[((base + bias) / horizontal) * jaw[:2], 1.] for bias in (0., -.12, .12)
                  if abs(base + bias) <= .80]
    if not directions:
        raise Rejected("the jaw-parallel correction would exceed the horizontal motion budget")
    return directions


def support_wrist_follow_rotation(package, end, fraction):
    if not 0. < fraction <= 1.:
        raise ValueError("wrist follows at most the predicted supported rotation")
    delta = Rotation.from_matrix(end[:3, :3] @ package[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(delta)
    return delta * min(fraction, np.deg2rad(.25) / max(angle, 1e-12))


def screen_support_rise(checker, package, surface, limits, height, proxy, *, coupled_lateral=False,
                        lateral_shifts=(0., -.001, .001), wrist_follow=False, rise_lengths=None):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start
    robot = checker.pp.pinocchio_model
    indices = checker.indices
    shelf_axes = checker.scene.plan_from_slot[:3, :3]
    robot.compute_forward_kinematics(start)
    wrist = robot.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    wrist_start = wrist[:3, 3].copy()
    directions = (support_rise_directions(shelf_axes.T @ wrist[:3, 1]) if coupled_lateral
                  else [np.array([0., 0., 1.])])
    active = checker.b.agent.robot.get_active_joints()
    joint_limits = np.asarray([as_array(active[i + 4].get_limits())[0] for i in indices])
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    attempts = []
    try:
        if rise_lengths is not None and (not len(rise_lengths)
                                         or any(not np.isfinite(m) or not .00003 <= m <= .00060
                                                for m in rise_lengths)):
            raise ValueError("rise lengths must stay within the reviewed supported-motion range")
        rises = rise_lengths if rise_lengths is not None else ((.00030,) if wrist_follow else (.00060, .00030))
        for rise, follow, direction in product(rises, (.5, 1.) if wrist_follow else (0.,), directions):
            translation = rise * direction
            row = dict(status="rise_geometry_rejected", requested_rise_m=rise,
                       requested_shelf_displacement_m=translation.tolist(), checked_samples=0, proxy_samples=0)
            attempts.append(row)
            try:
                payload = supported_rise_cases(package, surface, limits[0], rise, height)
                rotation = support_wrist_follow_rotation(package, payload[-1], follow) if follow else np.zeros(3)
                row["requested_shelf_rotation_rad"] = rotation.tolist()
                row["wrist_follow_fraction"] = follow
                end = start.copy()
                end[indices] += solve_palm_translation(checker, shelf_axes @ translation, joint_step_max=.006,
                                                        delta_rotation=shelf_axes @ rotation)
                if np.any((end[indices] < joint_limits[:, 0]) | (end[indices] > joint_limits[:, 1])):
                    raise Rejected("rise endpoint exceeds recorded arm limits")
                route = np.asarray([start[indices], end[indices]])
                next_arms = np.vstack((route[:1], supported_roll_commands(route)))
                midpoints = .5 * (next_arms[:-1] + next_arms[1:])
                arms = np.vstack((route[:1], np.stack((midpoints, next_arms[1:]), axis=1).reshape(-1, len(indices))))
                for sample, arm in enumerate(arms):
                    probe = start.copy()
                    probe[indices] = arm
                    robot.compute_forward_kinematics(probe)
                    tip = robot.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
                    displacement = shelf_axes.T @ (tip[:3, 3] - wrist_start)
                    planned_rise = float(displacement[2])
                    phase = planned_rise / rise if sample else 0.
                    drag_fractions = (0., .5, 1.) if coupled_lateral and np.linalg.norm(displacement[:2]) > 1e-8 else (0.,)
                    # From no coupling to full supported response, but never pair a later object pose with the start.
                    for pose in rise_response_envelope(payload, surface, phase):
                        for shift, drag in product(lateral_shifts, drag_fractions):
                            variant = lateral_pose_variant(pose, package, shift, transport=True)
                            variant[:2, 3] += drag * displacement[:2]
                            pads = None
                            try:
                                check_support_envelope(variant, surface, limits)
                                slot_geometry(checker, variant)
                                pads, _, witness = verify_roll_pads(checker, variant, probe, tip, request, proxy)
                                if pads != set(FINGERS):
                                    raise Rejected("bilateral pad contact not supported across the rise envelope")
                            except Rejected:
                                row["first_conflict"] = dict(arm_sample=sample, wrist_rise_m=planned_rise,
                                                             tilt_change_deg=upright_angle(package) - upright_angle(pose),
                                                             lateral_m=shift, coupled_deck_fraction=drag,
                                                             pad_links=sorted(pads) if pads is not None else None)
                                raise
                            row["checked_samples"] += 1
                            row["proxy_samples"] += int(witness)
            except Rejected as exc:
                row["reason"] = str(exc)
                continue
            row.update(status="rise_geometry_checked", pose_hypotheses=len(lateral_shifts)*len(payload),
                       arm_path_rad=route.tolist())
            return payload, row, attempts
    finally:
        checker.place(package, start)
    return None, None, attempts


def screen_end_refined_rolls(checker, package, model, nominal, deck_mesh, candidates, *, extend=True):
    """Find supported continuations without requiring a free-space carry solution."""
    if not 1 <= len(candidates) <= 8:
        raise Rejected("expected a bounded set of end-refined open approaches")
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(deck_mesh, deck_z))
    surface = model.support_points(144)
    height = float(model.z[-1])
    slot_xy = nominal[:, :2].mean(axis=0)
    result = dict(status="no_end_refined_roll_prefix", candidates=[], arm_commands=0, closure_commands=0)
    viable = []
    for index, candidate in candidates:
        row = dict(candidate_index=index, approach_angle_deg=candidate["approach_angle_deg"],
                   insertion_radius_fraction=candidate.get("insertion_radius_fraction"))
        result["candidates"].append(row)
        try:
            route = np.asarray(candidate["approach"]["arm_path_rad"], dtype=float)
            row["open_replay"] = verify_open_replay(checker, package, route)
            closed = checker.start.copy()
            closed[checker.indices] = route[-1]
            closed[checker.jaws] = candidate["bilateral_checks"][0]["jaws_m"]
            closed, row["common_closure"] = common_closed_jaws(checker, package, closed, checker.start[checker.jaws])
            if closed is None:
                continue
            path, checked, attempts = choose_roll_prefix(package, surface, deck_z,
                lambda payload: roll_arm_path(checker, package, payload, closed, surface, limits, transport=True,
                                              samples_per_segment=ROLL_SUBDIVISIONS, smooth_segments=True))
            row["prefix_attempts"] = attempts
            if checked is not None:
                row.update(status="supported_prefix_geometry_checked", chosen_prefix=checked,
                           payload_prefix_shelf=path.tolist())
                viable.append((row, closed))
        except Rejected as exc:
            row["reason"] = str(exc)
    if not viable:
        return result
    result["status"] = "end_refined_roll_prefix_checked"
    result["viable_prefix_count"] = len(viable)
    if not extend:
        return result
    original_center = package[:3, 3] + height / 2. * package[:3, 2]
    slide = float(np.copysign(.006, slot_xy[0] - original_center[0]))
    payload = np.asarray([p for p, _ in supported_poses(package, surface, deck_z, 1,
                                                       rolling_contact=True, shift_x_m=slide)])
    for row, closed in viable[:2]:
        row["long_rolls"] = []
        for setback in (.006, .009):
            path = front_setback(payload, setback, lateral_first=True)
            checked = roll_arm_path(checker, package, path, closed, surface, limits, transport=True)
            entry = dict(setback_m=setback, geometry=checked)
            row["long_rolls"].append(entry)
            index = checked["checked_waypoints"] - 1
            if index < 0:
                continue
            entry["last_checked_tilt_deg"] = upright_angle(path[index])
            if 8. < entry["last_checked_tilt_deg"] <= 20.:
                q = closed.copy()
                q[checker.indices] = checked["arm_path_rad"][-1]
                entry["release"] = preview_supported_release(checker, package, path[index], q, surface, limits,
                                                             height, slot_xy, transport=True)
    return result


def pad_interior_margin(candidate):
    from cherry_contact_audit29 import PAD_WINDOW_M

    evidence = candidate.get("bilateral_checks", [])
    if len(evidence) != 3:
        return None
    offsets = []
    for check in evidence:
        pads = check.get("pad_depths_m", {})
        for finger in ("l_gripper_finger_link", "r_gripper_finger_link"):
            values = pads.get(finger, [])
            if not len(values) or not np.isfinite(values).all():
                return None
            offsets.extend(values)
    low, high = PAD_WINDOW_M
    margin = min(min(offsets) - low, high - max(offsets))
    return margin if margin >= 0. else None


def select_end_roll_candidate(screen, candidates, *, prefer_pad_interior=False, prefer_support_tilt=False,
                              comparison_angle=None):
    checked = {row["candidate_index"] for row in screen["candidates"]
               if row.get("status") == "supported_prefix_geometry_checked"}
    selected = [pair for pair in candidates if pair[0] in checked]
    if comparison_angle is not None:
        selected = [(i, row) for i, row in selected if row["approach_angle_deg"] == comparison_angle]
    if not selected:
        raise Rejected("no candidate has both a checked closure and an initial supported roll")
    if prefer_support_tilt:
        tilt = max(row["approach_angle_deg"] for _, row in selected)
        selected = [(i, row) for i, row in selected if row["approach_angle_deg"] == tilt]
    if prefer_pad_interior:
        scored = [(margin, i, row) for i, row in selected if (margin := pad_interior_margin(row)) is not None]
        if not scored:
            raise Rejected("no checked supported approach has pad margins in three visual hypotheses")
        _, i, row = min(scored, key=lambda item: (-item[0], len(item[2]["approach"]["arm_path_rad"]), item[1]))
        return i, row
    return min(selected, key=lambda pair: (len(pair[1]["approach"]["arm_path_rad"]), pair[0]))


def try_supported_roll(guard, shelf, frame, target, package, model, nominal, planner, deck_mesh,
                       out, held_grip, report, *, contact_audit_only=False, audit_jaws_m=None,
                       measured_contact_witness=False, support_rise_probe=False, coupled_support_rise=False,
                       end_depth_asset=None, preclose_name=None, open_package=None, support_wrist_follow=False,
                       side_slide_m=None, slide_pose_offsets=None, slide_depth_asset=None):
    hold = guard.hold
    supported = dict(status="supported_roll_geometry_not_admitted", arm_commands=0, force_samples=[])
    report["supported_roll"] = supported
    report["status"] = supported["status"]
    checker = SharedExitCheck(hold.env, target, frame, planner)
    if contact_audit_only:
        from cherry_contact_audit29 import audit_closed_patches

        supported["closed_contact_audit"] = audit_closed_patches(
            guard, frame, target, checker, package, planned_jaws_m=audit_jaws_m)
        report["status"] = supported["status"] = "closed_contact_audited_without_rolling"
        return
    surface = model.support_points(144)
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(deck_mesh, deck_z))
    proxy = 0.
    supported["motion_kind"] = "vertical_support_probe" if support_rise_probe else "deck_roll"
    if side_slide_m is not None:
        supported["motion_kind"] = "shelf_supported_side_slide"
    if coupled_support_rise:
        supported["motion_kind"] = "coupled_support_rise_probe"
    if measured_contact_witness:
        reads = guard.finger_readback()
        if not guard.held() or not all(row["passes_grasp_check"] and row["force_n"] <= 1.2 for row in reads.values()):
            raise Rejected("contact witness requires an observed bilateral grasp at the measured jaw opening")
        proxy = .00030
        supported["contact_witness_start_readback"] = reads
    lateral_shifts = (0., -.001, .001)
    if end_depth_asset is not None:
        if not (support_rise_probe and coupled_support_rise and open_package is not None):
            raise Rejected("the live depth interval is only reviewed for coupled support with a known preclose pose")
        try:
            from cherry_end_depth_guard import current_can_end_shifts

            lateral_shifts, depth_report = current_can_end_shifts(
                out, np.linalg.inv(frame), deck_mesh, end_depth_asset, deck_z, float(limits[1][1]), model,
                open_package, package, report.get("supported_roll_closure_track", {}), preclose_name)
        except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
            depth_report = dict(status="fallback", reason=str(exc))
        supported["live_end_depth"] = depth_report
    if support_wrist_follow:
        supported["motion_kind"] = "coupled_support_wrist_follow_probe"
        if supported.get("live_end_depth", {}).get("status") != "live_depth_samples":
            supported["reason"] = "wrist follow requires qualified before/after close depth"
            return
    try:
        if side_slide_m is not None:
            if not measured_contact_witness or slide_pose_offsets is None or support_rise_probe:
                raise Rejected("lateral slide requires the observed contact and pose family")
            path = side_slide_prefix(package, side_slide_m)
            family = package @ slide_pose_offsets
            if slide_depth_asset is not None and open_package is not None:
                from cherry_end_depth_guard import current_can_end_shifts

                _, depth = current_can_end_shifts(
                    out, np.linalg.inv(frame), deck_mesh, slide_depth_asset, deck_z, float(limits[1][1]), model,
                    open_package, package, report.get("supported_roll_closure_track", {}), preclose_name)
                supported["slide_axial_depth"] = depth
                if depth.get("status") == "live_depth_samples":
                    family = measured_axial_family(package, slide_pose_offsets, float(model.z[-1]), depth["interval_m"])
            checked = roll_arm_path(checker, package, path, checker.start.copy(), surface, limits, transport=True,
                                    samples_per_segment=ROLL_SUBDIVISIONS, smooth_segments=True,
                                    contact_proxy_m=proxy, pose_family=family)
            attempts = [dict(requested_slide_m=side_slide_m, rechecked_hypotheses=len(family), geometry=checked)]
            if checked["status"] != "roll_arm_geometry_checked":
                supported["attempts"] = attempts
                supported["reason"] = checked.get("reason", "lateral slide geometry did not pass")
                return
        elif support_rise_probe:
            path, checked, attempts = screen_support_rise(checker, package, surface, limits, model.z[-1], proxy,
                                                          coupled_lateral=coupled_support_rise,
                                                          lateral_shifts=lateral_shifts, wrist_follow=support_wrist_follow)
        else:
            path, checked, attempts = choose_roll_prefix(package, surface, deck_z,
                lambda payload: roll_arm_path(checker, package, payload, checker.start.copy(), surface, limits,
                                              transport=True, samples_per_segment=ROLL_SUBDIVISIONS,
                                              smooth_segments=True, contact_proxy_m=proxy))
    except Rejected as exc:
        supported["reason"] = str(exc)
        return
    supported["attempts"] = attempts
    if checked is None:
        if audit_jaws_m is not None:
            from cherry_contact_audit29 import audit_closed_patches

            chosen = np.asarray(audit_jaws_m, dtype=float)
            close_to_measured = chosen.shape == (2,) and np.max(abs(chosen - checker.start[checker.jaws])) <= .001
            supported["closed_contact_audit"] = audit_closed_patches(
                guard, frame, target, checker, package, planned_jaws_m=chosen if close_to_measured else None)
        return
    route = np.asarray(checked["arm_path_rad"])
    start = hold.joints_now()[4:11]
    if np.max(abs(route[0] - start)) > .00001:
        raise Rejected("supported roll no longer starts at the measured grasp")
    commands = supported_roll_commands(route)
    dt = float(hold.env.control_timestep)
    with_stops = np.vstack((start, start, commands, commands[-1]))
    if (np.max(abs(np.diff(with_stops, axis=0))) / dt > .09
            or np.max(abs(np.diff(with_stops, n=2, axis=0))) / dt**2 > .25):
        raise Rejected("supported roll exceeds the original lower-speed correction bounds")
    guard.begin_lift(frame[:3, 2])
    if not guard.lift_support or not guard.held():
        raise Rejected("supported roll lacks confirmed deck contact or bilateral grasp")
    guard.phase = "supported_roll"
    guard.require_bilateral_roll = bool(checked.get("proxy_samples"))
    supported["contact_witness_samples"] = checked.get("proxy_samples", 0)
    supported["unchanged_gripper_command_m"] = float(.02 + .03 * held_grip)
    report["status"] = supported["status"] = "supported_roll_guarded_stop"
    initial = np.linalg.solve(frame, matrix(target))
    initial_palm = np.linalg.solve(frame, matrix(guard.palm))
    try:
        for q in commands:
            supported["arm_commands"] += 1
            guard.step(q, held_grip)
            readings = guard.finger_readback()
            supported["force_samples"].append(readings)
            if any(not .35 <= side["force_n"] <= 1.5 for side in readings.values()):
                raise Rejected("supported roll could not preserve the bilateral load window")
            if guard.require_bilateral_roll and not all(side["passes_grasp_check"] for side in readings.values()):
                raise Rejected("contact-witness roll lost a confirmed finger load")
        if guard.deck_clear_substeps or not guard.held():
            raise Rejected("deck support or grasp not confirmed after the supported roll")
        report["status"] = supported["status"] = ("supported_side_slide_probe_executed" if side_slide_m is not None else
            "supported_rise_probe_executed" if support_rise_probe else "supported_roll_prefix_executed")
    finally:
        actual = np.linalg.solve(frame, matrix(target))
        actual_palm = np.linalg.solve(frame, matrix(guard.palm))
        expected_turn = upright_angle(package) - upright_angle(path[-1])
        supported.update(observed_upright_change_deg=upright_angle(initial) - upright_angle(actual),
                         commanded_upright_change_deg=0. if support_rise_probe else expected_turn,
                         nominal_rise_envelope_deg=expected_turn if support_rise_probe else None,
                         observed_wrist_z_delta_m=float(actual_palm[2, 3] - initial_palm[2, 3]),
                         observed_wrist_delta_shelf_m=(actual_palm[:3, 3] - initial_palm[:3, 3]).tolist(),
                         observed_wrist_rotation_shelf_rad=Rotation.from_matrix(
                             actual_palm[:3, :3] @ initial_palm[:3, :3].T).as_rotvec().tolist(),
                         last_guard_measurement=guard.lift_measurement, first_deck_clear_substep=guard.first_clear_substep,
                         release_commands=0)
        capture(hold.env.get_obs(), out / "cherry_supported_roll_prefix.npz", include_right_head=True)
