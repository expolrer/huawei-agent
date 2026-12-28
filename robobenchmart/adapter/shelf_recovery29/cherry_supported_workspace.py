"""Dry-screen common on-deck righting motions under the recorded visual uncertainty."""

from hashlib import sha256
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from radial_pose import axes
from recovery import Rejected
from full_shelf_recipe_close96 import verify_open_replay
from screen_supported_roll_arm96 import (FINGERS, check_support_envelope, common_closed_jaws, front_setback,
                                         roll_arm_path, slot_geometry, verify_roll_pads)
from screen_roll_release96 import near_upright_settling_samples, outward_retreat_ik, screen_upright_release
from supported_can_roll96 import deck_bounds, supported_poses


def observation_family(initial, height, evidence):
    selected = [row for row in evidence["fit"]["candidates"] if row["compatible"]]
    if not selected or not evidence["fit"]["summary"]["touches_search_boundary"]:
        raise Rejected("expected the complete boundary-touching joint RGB-D pose family")
    u, v = axes(initial[:3, 2])
    directions = np.stack((np.zeros(3), u, -u, v, -v))
    center = initial[:3, 3] + .5 * height * initial[:3, 2]

    def at(offset, rotvec):
        out = initial.copy()
        out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix() @ initial[:3, :3]
        out[:3, 3] = center + offset - .5 * height * out[:3, 2]
        return out

    family = [initial.copy()]
    for s in product((-1., 1.), repeat=3):
        family.append(at(np.array(s) * [.001, .0006, .0006], np.zeros(3)))
    for direction in directions[1:]:
        family.append(at(np.zeros(3), np.deg2rad(.6) * direction))
    for row in selected:
        offset = np.asarray(row["head_delta_m"], dtype=float)
        index = row["tilt_index"]
        if (offset.shape != (3,) or not np.isfinite(offset).all()
                or np.any(abs(offset) > [.0010001, .0006001, .0006001]) or index not in range(len(directions))):
            raise Rejected("recorded pose perturbation is outside the audited grid")
        family.append(at(offset, np.deg2rad(.35) * directions[index]))
    return np.asarray(family), len(selected)


def screen_payload_prefix(checker, family, path, surface, limits, *, progress=None):
    offsets = np.linalg.solve(family[0], family)
    report = dict(passed_waypoints=0, passed_hypothesis_checks=0, min_margin_m=None)
    for at, pose in enumerate(path):
        for i, variant in enumerate(pose @ offsets):
            try:
                margin = check_support_envelope(variant, surface, limits)
                slot_geometry(checker, variant)
            except Rejected as exc:
                return dict(report, status="supported_path_rejected", blocked_waypoint=at, hypothesis=i,
                            rejected_tilt_deg=upright_angle(variant), reason=str(exc))
            before = report["min_margin_m"]
            report["min_margin_m"] = margin if before is None else min(before, margin)
            report["passed_hypothesis_checks"] += 1
        report["passed_waypoints"] += 1
        if progress is not None and (at + 1) % 32 == 0:
            progress(dict(report, status="checking_supported_path"))
    return dict(report, status="supported_path_geometry_checked")


def upright_angle(pose):
    return float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))


def approach_observed_home(path, height, home, *, lateral):
    result = np.asarray(path, dtype=float).copy()
    target = np.asarray(home, dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all() or upright_angle(result[-1]) > .1:
        raise Rejected("home alignment needs a verified upright target and terminal pose")
    offset = target - (result[-1][:3, 3] + .5 * height * result[-1][:3, 2])[:2]
    if not lateral:
        offset[0] = 0.
    if np.linalg.norm(offset) > .015:
        raise Rejected("late home correction exceeds 15 mm")
    for pose in result:
        angle = upright_angle(pose)
        if angle >= 25. - 1e-9:
            continue
        t = np.clip(1. - angle / 25., 0., 1.)
        pose[:2, 3] += (t**3 * (10. - 15. * t + 6. * t**2)) * offset
    return result, offset


def finish_upright_slide(path, height, home):
    staged, _ = approach_observed_home(path, height, home, lateral=False)
    terminal = staged[-1]
    correction = float(home[0] - (terminal[0, 3] + .5 * height * terminal[0, 2]))
    if abs(correction) > .015:
        raise Rejected("upright lateral slide exceeds 15 mm")
    if abs(correction) <= 1e-9:
        return staged, correction
    count = int(np.ceil(abs(correction) / .00025))
    slide = np.repeat(terminal[None], count, axis=0)
    slide[:, 0, 3] += np.linspace(0., correction, count + 1)[1:]
    return np.concatenate((staged, slide)), correction


def upright_detour_suffix(terminal, height, home, setback):
    if not np.isfinite(setback) or not 0. < setback <= .006 or upright_angle(terminal) > .1:
        raise Rejected("upright detour needs a standing pose and a setback in (0, 6] mm")
    correction = np.asarray(home, dtype=float) - (terminal[:3, 3] + .5 * height * terminal[:3, 2])[:2]
    if not np.isfinite(correction).all() or abs(correction[0]) > .015 or abs(correction[1]) > 1e-8:
        raise Rejected("upright detour must start at the observed home depth")
    vertices = np.array([[0., 0.], [0., -setback], [correction[0], -setback], [correction[0], 0.]])
    segments = []
    bounds = []
    for start, end in zip(vertices, vertices[1:]):
        count = int(np.ceil(np.linalg.norm(end - start) / .00025))
        poses = np.repeat(terminal[None], count, axis=0)
        poses[:, :2, 3] += np.linspace(start, end, count + 1)[1:]
        segments.append(poses)
        bounds.append(count + (bounds[-1] if bounds else 0))
    return np.concatenate(segments), bounds


def screen_upright_detours(checker, family, path, surface, limits, height, home, row, publish):
    def checkpoint(progress):
        row["roll_geometry"] = progress
        publish("detour_roll_running")

    roll = screen_payload_prefix(checker, family, path, surface, limits, progress=checkpoint)
    row["roll_geometry"] = roll
    publish("detour_roll_finished")
    if roll["status"] != "supported_path_geometry_checked":
        return None
    row["upright_detours"] = []
    for setback in (.001, .002, .004, .006):
        suffix, bounds = upright_detour_suffix(path[-1], height, home, setback)
        trial = dict(setback_m=setback, segment_ends_exclusive=bounds, planned_waypoints=len(suffix))
        row["upright_detours"].append(trial)
        publish("detour_route_started")
        checked = screen_payload_prefix(checker, family, suffix, surface, limits)
        trial["geometry"] = checked
        if "blocked_waypoint" in checked:
            trial["blocked_segment"] = next(name for name, end in zip(("outward", "lateral", "return_depth"), bounds)
                                            if checked["blocked_waypoint"] < end)
        publish("detour_route_finished")
        if checked["status"] == "supported_path_geometry_checked":
            return np.concatenate((path, suffix))
    return None


def checked_arm_route(recorded, initial, family, height, home):
    path = np.asarray(recorded.get("checked_cartesian_route_in_shelf_frame"), dtype=float)
    saved_family = np.asarray(recorded.get("start_pose_hypotheses_in_shelf_frame"), dtype=float)
    if (recorded.get("status") != "supported_payload_geometry_checked"
            or recorded.get("complete_payload_routes") != 1
            or path.ndim != 3 or path.shape[1:] != (4, 4) or not 2 <= len(path) <= 600
            or not np.isfinite(path).all() or not np.allclose(path[:, 3], [0., 0., 0., 1.])):
        raise Rejected("expected a complete geometry-checked shelf-frame payload route")
    rotations = path[:, :3, :3]
    if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-8)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-8)):
        raise Rejected("saved payload route contains invalid rigid transforms")
    if (saved_family.shape != family.shape or not np.allclose(saved_family, family, atol=1e-7, rtol=0.)
            or not np.allclose(path[0], initial, atol=1e-7, rtol=0.)):
        raise Rejected("fresh paired RGB-D pose family does not reproduce the saved route start")
    terminal = path[-1, :3, 3] + .5 * height * path[-1, :3, 2]
    if upright_angle(path[-1]) > .1 or not np.allclose(terminal[:2], home, atol=1e-7, rtol=0.):
        raise Rejected("saved payload route does not end at the observed standing home")
    return path


def screen_recorded_arm_route(checker, initial, model, nominal, mesh, evidence, candidates, *, home,
                              recorded, progress):
    family, _ = observation_family(initial, float(model.z[-1]), evidence)
    path = checked_arm_route(recorded, initial, family, float(model.z[-1]), home)
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(mesh, deck_z))
    surface = model.support_points(144)
    report = dict(status="no_available_arm_route", checked_payload_waypoints=len(path),
                  tested_start_hypotheses=len(family), grasp_candidates=[], closure_commands=0, righting_commands=0)

    def publish(stage):
        progress(dict(report, stage=stage))

    publish("arm_route_started")
    for index, candidate in candidates:
        trial = dict(index=index, angle_deg=candidate["approach_angle_deg"],
                     insertion_fraction=candidate.get("insertion_radius_fraction"))
        report["grasp_candidates"].append(trial)
        publish("virtual_closure_started")
        approach = np.asarray(candidate["approach"]["arm_path_rad"])
        terminal = checker.start.copy()
        terminal[checker.indices] = approach[-1]
        terminal[checker.jaws] = candidate["bilateral_checks"][0]["jaws_m"]

        def checkpoint(stage, result):
            trial[stage] = result
            publish(stage)

        try:
            grasp, trial["closure"] = common_closed_jaws(
                checker, initial, terminal, checker.start[checker.jaws], pose_family=family,
                progress=lambda state: checkpoint("closure_progress", state))
        finally:
            checker.place(initial, checker.start)
        publish("virtual_closure_finished")
        if grasp is None:
            continue
        trial["open_hypotheses_checked"] = 0
        publish("open_approach_started")
        try:
            for pose in family:
                verify_open_replay(checker, pose, approach)
                trial["open_hypotheses_checked"] += 1
                if trial["open_hypotheses_checked"] % 8 == 0:
                    publish("open_approach_running")
        except Rejected as exc:
            trial["open_approach_rejection"] = str(exc)
            publish("open_approach_rejected")
            continue
        publish("arm_waypoints_started")
        checked = roll_arm_path(checker, initial, path, grasp, surface, limits, transport=True,
                                samples_per_segment=4, smooth_segments=True, pose_family=family,
                                progress=lambda state: checkpoint("arm_geometry", state))
        trial["arm_geometry"] = checked
        publish("arm_waypoints_finished")
        if checked["status"] == "roll_arm_geometry_checked":
            report.update(status="continuous_supported_arm_route_checked", chosen_grasp_index=index,
                          open_approach_rad=approach.tolist())
            break
    publish("arm_route_finished")
    return report


def arm_resume_prefix(saved, path_length, hypotheses, arm_size, receipt_sha, *, retry_support_label=None,
                      require_complete=False, retry_local_ik=False, pose_feasibility=False):
    if (saved.get("stage") not in ("arm_geometry", "arm_batch_finished")
            or saved.get("payload_receipt_sha256", receipt_sha) != receipt_sha
            or saved.get("checked_payload_waypoints") != path_length
            or saved.get("tested_start_hypotheses") != hypotheses
            or saved.get("closure_commands") != 0 or saved.get("righting_commands") != 0):
        raise Rejected("expected a partial dry-run arm checkpoint for this exact payload route")
    candidates = saved.get("grasp_candidates", [])
    if not candidates:
        raise Rejected("arm checkpoint has no admitted grasp")
    trial = candidates[-1]
    closure = trial.get("closure", {})
    previous = trial.get("arm_geometry", {})
    terminal = closure.get("terminal_trials", [])
    width = np.asarray(closure.get("chosen_jaws_m"), dtype=float)
    prefix = np.asarray(previous.get("arm_path_rad"), dtype=float)
    count = previous.get("checked_waypoints", 0)
    retry_support = (retry_support_label is not None and previous.get("status") == "roll_arm_geometry_rejected"
                     and previous.get("blocked_waypoint") == count and not previous.get("resume_boundary_rejected")
                     and previous.get("reason", "").startswith("no continuous inverse solution: ")
                     and any(retry_support_label in pair and "mixed_shelf" in pair
                             for pair in previous.get("ik_collision_pairs", [])))
    attempts = previous.get("local_ik_attempts", [])
    can_retry_local = not attempts or (pose_feasibility and attempts[-1].get("waypoint") == count
                                       and attempts[-1].get("within_pose_gate") is False
                                       and not attempts[-1].get("pose_feasibility_solver_used"))
    retry_local = (retry_local_ik and previous.get("status") == "roll_arm_geometry_rejected"
                   and previous.get("blocked_waypoint") == count and not previous.get("resume_boundary_rejected")
                   and previous.get("reason", "").startswith("no continuous inverse solution: ")
                   and previous.get("ik_collision_pairs") == [] and can_retry_local)
    valid_frontier = (previous.get("status") == "roll_arm_geometry_checked" and count == path_length
                      and saved.get("status") == "continuous_supported_arm_route_checked") if require_complete else (
                          (previous.get("status") == "checking_roll_arm_geometry" or retry_support or retry_local)
                          and isinstance(count, int) and 2 <= count < path_length)
    if (trial.get("open_hypotheses_checked") != hypotheses or closure.get("hypotheses_checked") != hypotheses
            or width.shape != (2,) or not np.isfinite(width).all() or np.any((width < .020) | (width > .050))
            or not terminal or not np.array_equal(terminal[-1].get("jaws_m"), width)
            or len(terminal[-1].get("hypotheses", [])) != hypotheses
            or any(len(row.get("pads", [])) != 2 for row in terminal[-1]["hypotheses"])
            or not valid_frontier
            or previous.get("contact_proxy_m") != 0. or previous.get("proxy_samples") != 0
            or previous.get("pose_uncertainty_frame") != "package"
            or prefix.shape != (count, arm_size)
            or not np.isfinite(prefix).all() or previous.get("checked_samples") != hypotheses * (1 + 8 * (count - 1))):
        raise Rejected("saved arm prefix is missing complete approach, closure or swept-path evidence")
    metric_fields = ("peak_pad_depth_m", "peak_waypoint_position_error_m", "min_checked_deck_margin_m")
    metrics = np.array([previous.get(key, np.nan) for key in metric_fields], dtype=float)
    if not np.isfinite(metrics).all() or np.any(metrics[:2] < 0.) or metrics[2] < .002:
        raise Rejected("saved arm prefix metrics are invalid")
    return trial, previous, prefix, width


def recorded_side_probe(recorded, saved, receipt_sha, initial, family, height, home):
    path = checked_arm_route(recorded, initial, family, height, home)
    if any(saved[key].get("preserved_waypoints", 0) < 5
           for key in ("outward_detour", "late_side_inset") if key in saved):
        raise Rejected("the previous arm certificate did not preserve the initial side slide")
    trial, _, arm, jaws = arm_resume_prefix(saved, saved.get("checked_payload_waypoints"), len(family), 7,
                                            receipt_sha)
    prefix = path[:5]
    delta = prefix[-1, 0, 3] - prefix[0, 0, 3] if len(prefix) == 5 else 0.
    if (len(arm) < 5 or not np.isclose(abs(delta), .002, rtol=0., atol=1e-8)
            or not np.allclose(prefix[:, :3, :3], initial[:3, :3], atol=1e-8, rtol=0.)
            or not np.allclose(prefix[:, 1:3, 3], initial[1:3, 3], atol=1e-8, rtol=0.)):
        raise Rejected("the checked route has no pure 2 mm lateral prefix")
    return trial["index"], arm[0], jaws, float(delta)


def rank_side_grasp_endpoints(checker, observed_grasp_pose, family, measured_jaws, candidates, progress=None,
                              *, hypothetical_inset_m=0.):
    from mplib.collision_detection.fcl import CollisionRequest

    jaws = np.asarray(measured_jaws, dtype=float)
    if jaws.shape != (2,) or not np.isfinite(jaws).all() or np.any((jaws < .030) | (jaws > .035)):
        raise Rejected("ranked side grasp requires the reviewed measured jaw range")
    if not np.isfinite(hypothetical_inset_m) or not 0. <= hypothetical_inset_m <= .00060:
        raise Rejected("hypothetical aperture comparison is limited to 0.60 mm per side")
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    report = dict(status="no_full_family_grasp_endpoint", sampled_hypotheses=len(family),
                  reference_jaws_m=jaws.tolist(), checked_jaws_m=(jaws-hypothetical_inset_m).tolist(),
                  hypothetical_inset_m=hypothetical_inset_m, candidates=[], accepted=[], arm_commands=0,
                  closure_commands=0)
    for index, candidate in candidates:
        trial = {key: candidate.get(key) for key in ("offset_m", "approach_angle_deg", "insertion_radius_fraction")}
        trial.update(index=index, checked_hypotheses=0, contact_proxy_hypotheses=0, peak_contact_depth_m=0.)
        report["candidates"].append(trial)
        pose = checker.start.copy()
        pose[checker.indices] = candidate["approach"]["arm_path_rad"][-1]
        pose[checker.jaws] = jaws - hypothetical_inset_m
        robot = checker.pp
        robot.pinocchio_model.compute_forward_kinematics(pose)
        tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
        try:
            for pose_index, package in enumerate(family):
                pads, peak, proxy = verify_roll_pads(checker, package, pose, tip, request, .00030)
                if pads != set(FINGERS):
                    trial["contact_sides_at_failure"] = sorted(pads)
                    raise Rejected("the tested jaw width does not establish both inner-pad contacts")
                trial["checked_hypotheses"] += 1
                trial["contact_proxy_hypotheses"] += int(proxy)
                trial["peak_contact_depth_m"] = max(peak, trial["peak_contact_depth_m"])
        except Rejected as exc:
            trial.update(blocked_hypothesis=pose_index, reason=str(exc))
        else:
            report["accepted"].append(index)
        finally:
            checker.place(observed_grasp_pose, checker.start)
        if progress is not None:
            progress(dict(report, stage="side_grasp_endpoint_ranked"))
    if report["accepted"]:
        report["status"] = "side_grasp_endpoints_admitted"
    if progress is not None:
        progress(dict(report, stage="side_grasp_ranking_finished"))
    return report


def preview_upright_terminus(checker, initial, family, path, closed, terminal_arm, surface, limits, height,
                             home, progress):
    fk, link = checker.pp.pinocchio_model, checker.pp.move_group_link_id

    def tip(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(link).to_transformation_matrix()

    lower = closed.copy()
    lower[checker.indices] = terminal_arm
    from_slot = checker.scene.plan_from_slot
    tip_to_can = np.linalg.solve(tip(closed), from_slot @ initial)
    terminal = np.linalg.solve(from_slot, tip(lower) @ tip_to_can)
    report = dict(status="upright_release_geometry_rejected", stage="terminal_fk", arm_commands=0,
                  terminal_fk_error_m=float(np.linalg.norm(terminal[:3, 3] - path[-1, :3, 3])))
    progress(report)
    if report["terminal_fk_error_m"] > .0008:
        return dict(report, reason="saved terminal arm no longer tracks the standing can pose")
    try:
        offsets = np.linalg.solve(initial, family)
        landing_paths = []
        for i, pose in enumerate(terminal @ offsets):
            report["checking_hypothesis"] = i
            samples = near_upright_settling_samples(pose, surface)
            for sample in samples:
                check_support_envelope(sample, surface, limits)
                slot_geometry(checker, sample)
            landing_paths.append(samples)
        centers = np.array([p[:, :3, 3] + .5 * height * p[:, :3, 2] for p in landing_paths])
        report.update(stage="terminal_outward_ik", standing_hypotheses=len(landing_paths),
                      max_sampled_home_xy_error_m=abs(centers[:, :, :2] - home).max(axis=(0, 1)).tolist())
        progress(report)
        opened = lower.copy()
        opened[checker.jaws] = checker.start[checker.jaws]
        retreat = outward_retreat_ik(checker, terminal, opened)
        report["stage"] = "terminal_open_and_retreat"
        progress(report)

        def checkpoint(checked):
            progress(dict(report, stage=checked["status"], checked_release=checked))

        checked = screen_upright_release(checker, lower, landing_paths, opened[checker.jaws], retreat,
                                         progress=checkpoint)
    except Rejected as exc:
        return dict(report, reason=str(exc))
    return dict(report, status=checked["status"], stage="terminal_release_finished", checked_release=checked,
                dry_retreat_arm_rad=retreat.tolist() if checked["status"] == "upright_release_geometry_checked" else [])


def join_arm_prefix(previous, suffix, hypotheses, total_waypoints):
    if not suffix["checked_waypoints"]:
        return dict(previous, status="roll_arm_geometry_rejected", blocked_waypoint=previous["checked_waypoints"] - 1,
                    reason=suffix["reason"], resume_boundary_rejected=True)
    path = previous["arm_path_rad"] + suffix["arm_path_rad"][1:]
    merged = dict(suffix, arm_path_rad=path, checked_waypoints=len(path),
                  checked_samples=previous["checked_samples"] + suffix["checked_samples"] - hypotheses)
    for key in ("peak_pad_depth_m", "peak_waypoint_position_error_m"):
        merged[key] = max(previous[key], suffix[key])
    key = "min_checked_deck_margin_m"
    merged[key] = min(previous[key], suffix[key])
    for key in ("support_ik_retries", "local_ik_attempts"):
        retry_log = previous.get(key, []) + [dict(row, waypoint=row["waypoint"] + previous["checked_waypoints"] - 1)
                                             for row in suffix.get(key, [])]
        if retry_log:
            merged[key] = retry_log
    if "blocked_waypoint" in merged:
        merged["blocked_waypoint"] += previous["checked_waypoints"] - 1
    elif len(path) < total_waypoints:
        merged["status"] = "checking_roll_arm_geometry"
    return merged


def earlier_outward_route(path, after, setback, *, side_clearance=None, height=None):
    if (not isinstance(after, int) or not 2 <= after <= len(path) - 12
            or not np.isfinite(setback) or not 0. < setback <= .003):
        raise Rejected("arm outward detour needs a verified prefix and a setback of at most 3 mm")
    route = np.asarray(path, dtype=float).copy()
    t = np.clip(np.arange(1, len(route) - after + 1) / 12., 0., 1.)
    weight = t**3 * (10. - 15. * t + 6. * t**2)
    route[after:, 1, 3] -= setback * weight
    if side_clearance is not None:
        if (not np.isfinite(side_clearance) or not .025 <= side_clearance <= .050
                or height is None or not np.isfinite(height) or height <= 0.):
            raise Rejected("side corridor needs a finite measured height and lateral clearance of 25 to 50 mm")
        centers = path[:, 0, 3] + .5 * height * path[:, 0, 2]
        direction = np.sign(centers[after - 1] - centers[-1])
        if direction == 0.:
            raise Rejected("the preserved route does not identify a side away from the home column")
        extra = direction * np.maximum(0., side_clearance - direction * (centers[after:] - centers[-1]))
        route[after:, 0, 3] += extra * weight
        # Rejoin the home column while still upright and at the outward depth.
        dx = float(path[-1, 0, 3] - route[-1, 0, 3])
        count = int(np.ceil(abs(dx) / .00025))
        lateral = np.repeat(route[-1:], count, axis=0)
        lateral[:, 0, 3] += np.linspace(0., dx, count + 1)[1:]
        lateral[-1, 0, 3] = path[-1, 0, 3]
        route = np.concatenate((route, lateral))
    n = int(np.ceil(setback / .00025))
    restore = np.repeat(route[-1:], n, axis=0)
    restore[:, 1, 3] += np.linspace(0., setback, n + 1)[1:]
    restore[-1] = path[-1]
    return np.concatenate((route, restore))


def inset_late_side_route(path, after, side_return_start, setback, inset):
    if (not isinstance(after, int) or not 2 <= after <= side_return_start - 14
            or not np.isfinite(inset) or not 0. < abs(inset) <= .012 or upright_angle(path[after - 1]) > 8.):
        raise Rejected("late lateral adjustment needs a verified near-upright prefix and at most 12 mm of travel")
    outward = path[side_return_start - 1]
    restore_n = int(np.ceil(setback / .00025))
    dx = float(path[-1, 0, 3] - outward[0, 3])
    if (abs(dx) < inset + .025 or upright_angle(outward) > .1
            or abs(outward[1, 3] - path[-1, 1, 3] + setback) > 1e-8):
        raise Rejected("late lateral inset requires a standing outward corridor before return depth")
    route = path[:side_return_start].copy()
    t = np.clip(np.arange(1, len(route) - after + 1) / 14., 0., 1.)
    route[after:, 0, 3] += np.sign(dx) * inset * t**3 * (10. - 15. * t + 6. * t**2)
    dx = float(path[-1, 0, 3] - route[-1, 0, 3])
    n = int(np.ceil(abs(dx) / .00025))
    lateral = np.repeat(route[-1:], n, axis=0)
    lateral[:, 0, 3] += np.linspace(0., dx, n + 1)[1:]
    lateral[-1, 0, 3] = path[-1, 0, 3]
    return np.concatenate((route, lateral, path[-restore_n:]))


def resume_recorded_arm_route(checker, initial, model, nominal, mesh, evidence, *, home, recorded, saved,
                              receipt_sha, batch, progress, retry_support_ik=False, release_preview_only=False,
                              outward_detour_m=None, side_clearance_m=None, local_ik=False, late_side_inset_m=None,
                              pose_feasibility=False):
    family, _ = observation_family(initial, float(model.z[-1]), evidence)
    path = checked_arm_route(recorded, initial, family, float(model.z[-1]), home)
    original_length = len(path)
    saved_detour = saved.get("outward_detour")
    detour = None
    if (saved_detour is not None or side_clearance_m is not None) and outward_detour_m is None:
        raise Rejected("the saved arm checkpoint requires the same outward detour")
    if outward_detour_m is not None:
        after = (saved_detour["preserved_waypoints"] if saved_detour is not None
                 else saved["grasp_candidates"][-1]["arm_geometry"]["checked_waypoints"])
        path = earlier_outward_route(path, after, outward_detour_m, side_clearance=side_clearance_m,
                                     height=float(model.z[-1]))
        detour = dict(preserved_waypoints=after, setback_m=outward_detour_m,
                      route_sha256=sha256(path.astype("<f8").tobytes()).hexdigest())
        if side_clearance_m is not None:
            detour["side_clearance_m"] = side_clearance_m
        checked_detour = saved.get("outward_detour_payload", {})
        count = len(path) - after + 1
        if saved_detour is not None and (saved_detour != detour
                or checked_detour.get("status") != "supported_path_geometry_checked"
                or checked_detour.get("passed_waypoints") != count
                or checked_detour.get("passed_hypothesis_checks") != count * len(family)):
            raise Rejected("saved outward detour geometry or checksum does not match the requested path")
    length = len(path) if saved_detour is not None else original_length
    saved_late = saved.get("late_side_inset")
    late = None
    if saved_late is not None and late_side_inset_m is None:
        raise Rejected("the saved arm checkpoint requires the same late lateral inset")
    if late_side_inset_m is not None:
        if saved_detour is None or side_clearance_m is None:
            raise Rejected("an inset needs a verified side corridor and matching outward detour")
        after = (saved_late["preserved_waypoints"] if saved_late is not None
                 else saved["grasp_candidates"][-1]["arm_geometry"]["checked_waypoints"])
        path = inset_late_side_route(path, after, original_length, outward_detour_m, late_side_inset_m)
        late = dict(preserved_waypoints=after, inset_m=late_side_inset_m,
                    route_sha256=sha256(path.astype("<f8").tobytes()).hexdigest())
        if saved_late is not None:
            proof = saved.get("late_side_inset_payload", {})
            count = len(path) - after + 1
            if (saved_late != late or proof.get("status") != "supported_path_geometry_checked"
                    or proof.get("passed_waypoints") != count or proof.get("passed_hypothesis_checks") != count * len(family)):
                raise Rejected("saved late inset geometry or checksum does not match the requested path")
            length = len(path)
    trial, previous, prefix, jaws = arm_resume_prefix(saved, length, len(family), len(checker.indices), receipt_sha,
                                                     retry_support_label=checker.label if retry_support_ik else None,
                                                     require_complete=release_preview_only, retry_local_ik=local_ik,
                                                     pose_feasibility=pose_feasibility)
    if not 1 <= batch <= 96:
        raise Rejected("the arm screening batch must be between 1 and 96 new waypoints")
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(mesh, deck_z))
    closed = checker.start.copy()
    closed[checker.indices] = prefix[0]
    closed[checker.jaws] = jaws
    if release_preview_only:
        return preview_upright_terminus(checker, initial, family, path, closed, prefix[-1], model.support_points(144),
                                        limits, float(model.z[-1]), home, progress)
    start, stop = len(prefix) - 1, min(len(prefix) + batch, len(path))
    current_trial = dict(trial)
    report = dict(saved, status="arm_route_partial", payload_receipt_sha256=receipt_sha,
                  resumed_from=len(prefix), batch_end_waypoint=stop, retry_support_ik=retry_support_ik,
                  grasp_candidates=saved["grasp_candidates"][:-1] + [current_trial])

    def publish(stage):
        progress(dict(report, stage=stage))

    def checkpoint(state):
        current_trial["arm_geometry"] = join_arm_prefix(previous, state, len(family), len(path))
        publish("arm_geometry")

    checked_prefix_change = (("outward_detour", detour) if detour is not None and saved_detour is None else
                             ("late_side_inset", late) if late is not None and saved_late is None else None)
    if checked_prefix_change is not None:
        key, route_checkpoint = checked_prefix_change

        def payload_progress(state):
            report[f"{key}_payload"] = state
            publish(f"{key}_payload_running")

        report[key] = route_checkpoint
        publish(f"{key}_payload_started")
        checked_payload = screen_payload_prefix(checker, family, path[start:], model.support_points(144), limits,
                                                progress=payload_progress)
        report[f"{key}_payload"] = checked_payload
        if checked_payload["status"] != "supported_path_geometry_checked":
            report["status"] = f"{key}_payload_rejected"
            publish(report["status"])
            return report
        report["checked_payload_waypoints"] = len(path)
        publish(f"{key}_payload_finished")
    publish("arm_resume_boundary_started")
    suffix = roll_arm_path(checker, initial, path[start:stop], closed, model.support_points(144), limits,
                           transport=True, resume_arm=prefix[-1], samples_per_segment=4, smooth_segments=True,
                           pose_family=family, progress=checkpoint, local_ik=local_ik, pose_feasibility=pose_feasibility)
    checked = join_arm_prefix(previous, suffix, len(family), len(path))
    current_trial["arm_geometry"] = checked
    report["status"] = {"roll_arm_geometry_checked": "continuous_supported_arm_route_checked",
                        "roll_arm_geometry_rejected": "arm_continuation_rejected"}.get(checked["status"], "arm_route_partial")
    publish("arm_batch_finished")
    return report


def screen_supported_workspace(checker, initial, model, nominal, mesh, evidence, candidates, *, home=None,
                               payload_only=False, progress=None, upright_slide=False, upright_detour=False):
    deck_z = float(nominal[0, 2] + .004)
    limits = (deck_z, *deck_bounds(mesh, deck_z))
    surface = model.support_points(144)
    height = float(model.z[-1])
    family, observed_count = observation_family(initial, height, evidence)
    report = dict(status="no_supported_payload_route", observed_hypotheses=observed_count,
                  tested_start_hypotheses=len(family), closure_commands=0, righting_commands=0, routes=[])
    direction = np.sign(np.mean(nominal[:, 0]) - (initial[0, 3] + .5 * height * initial[0, 2]))
    initial_angle = upright_angle(initial)
    available = []
    complete = []

    def publish(stage):
        if progress is not None:
            progress(dict(report, stage=stage))

    if upright_slide or upright_detour:
        if home is None or not payload_only:
            raise ValueError("an upright slide requires payload-only screening to an observed home")
        variants = [(direction * .006, 0., False)]
    else:
        variants = ([(s, f, None) for s, f in product((0., direction * .006), (0., .004, .008))]
                if home is None else [(direction * .006, 0., False), (direction * .006, 0., True), (0., 0., True)])
    for shift, front, lateral_home in variants:
        row = dict(lateral_m=float(shift), front_m=front, terminal_lateral_correction=lateral_home)
        report["routes"].append(row)
        publish("payload_route_started")

        def checkpoint(checked):
            row["payload_geometry"] = checked
            publish("payload_route_running")

        try:
            payload = np.asarray([p for p, _ in supported_poses(initial, surface, deck_z, 1,
                                                                rolling_contact=True, shift_x_m=shift, max_step_deg=.5)])
            payload = front_setback(payload, front, lateral_first=bool(shift))
            if upright_detour:
                payload, _ = approach_observed_home(payload, height, home, lateral=False)
                checked = screen_upright_detours(checker, family, payload, surface, limits, height, home, row, publish)
                report["complete_payload_routes"] = int(checked is not None)
                if checked is not None:
                    report["status"] = "supported_payload_geometry_checked"
                    report["checked_cartesian_route_in_shelf_frame"] = checked.tolist()
                    report["start_pose_hypotheses_in_shelf_frame"] = family.tolist()
                    report["home_xy_m"] = home.tolist()
                elif row["roll_geometry"]["passed_waypoints"] > 0:
                    report["status"] = "supported_payload_prefix_only"
                publish("payload_screen_finished")
                return report
            if upright_slide:
                payload, lateral = finish_upright_slide(payload, height, home)
                row["upright_slide_m"] = lateral
                row["terminal_pose_probe"] = screen_payload_prefix(checker, family, [payload[-1]],
                                                                   surface, limits)
                publish("terminal_pose_probed")
            elif home is not None:
                payload, correction = approach_observed_home(payload, height, home, lateral=lateral_home)
                row["terminal_correction_m"] = correction.tolist()
            row["planned_waypoints"] = len(payload)
            checked = screen_payload_prefix(checker, family, payload, surface, limits,
                                            progress=checkpoint if progress is not None else None)
        except Rejected as exc:
            row.update(status="supported_path_rejected", reason=str(exc))
            publish("payload_route_finished")
            continue
        row["payload_geometry"] = checked
        count = checked["passed_waypoints"]
        if count:
            last = payload[count - 1]
            row.update(tilt_after_checked_prefix_deg=upright_angle(last),
                       checked_righting_deg=initial_angle - upright_angle(payload[count - 1]))
            if home is not None:
                row["last_checked_xy_error_m"] = ((last[:3, 3] + .5 * height * last[:3, 2])[:2] - home).tolist()
        if count >= 2 and row["checked_righting_deg"] > .1:
            available.append((row["checked_righting_deg"], row, payload[:count]))
        if count == len(payload):
            complete.append(row)
        publish("payload_route_finished")

    if payload_only:
        report["complete_payload_routes"] = len(complete)
        report["status"] = ("supported_payload_geometry_checked" if complete else
                            "supported_payload_prefix_only" if available else "no_supported_payload_route")
        publish("payload_screen_finished")
        return report
    if not available:
        return report
    report["start_grasp_screen"] = []
    closed = None
    for index, candidate in candidates:
        trial = dict(index=index, angle_deg=candidate["approach_angle_deg"],
                     insertion_fraction=candidate.get("insertion_radius_fraction"))
        report["start_grasp_screen"].append(trial)
        terminal = checker.start.copy()
        approach = np.asarray(candidate["approach"]["arm_path_rad"])
        terminal[checker.indices] = approach[-1]
        terminal[checker.jaws] = candidate["bilateral_checks"][0]["jaws_m"]
        grasp, trial["closure"] = common_closed_jaws(checker, initial, terminal, checker.start[checker.jaws],
                                                     pose_family=family if home is not None else None)
        if grasp is None:
            continue
        if home is not None:
            try:
                for pose_index, pose in enumerate(family):
                    verify_open_replay(checker, pose, approach)
            except Rejected as exc:
                trial.update(reason=str(exc), first_open_path_conflict=pose_index)
                continue
            trial["open_path_hypotheses_checked"] = len(family)
        closed = grasp
        report["virtual_closure"] = trial["closure"]
        report["chosen_grasp_index"] = index
        break
    if closed is None:
        return dict(report, status="supported_payload_only_no_virtual_grasp")
    for _, row, route in sorted(available, key=lambda item: -item[0])[:2]:
        # Check the first real motion before spending IK on a long route.
        end = next((i for i, pose in enumerate(route) if initial_angle - upright_angle(pose) >= 2.), len(route) - 1)
        checked = roll_arm_path(checker, initial, route[:end + 1], closed, surface, limits, transport=True,
                                samples_per_segment=4, smooth_segments=True, pose_family=family)
        row["arm_prefix_geometry"] = checked
        row["arm_requested_righting_deg"] = initial_angle - upright_angle(route[end])
    report["status"] = ("supported_arm_prefix_checked" if any(
        row.get("arm_prefix_geometry", {}).get("status") == "roll_arm_geometry_checked" for row in report["routes"])
        else "supported_payload_prefix_only")
    return report
