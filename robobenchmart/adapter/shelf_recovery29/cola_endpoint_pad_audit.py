"""Reconstruct the archived cola endpoint and compare dry jaw sweeps without arm motion."""

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
from itertools import islice, product
import json
from pathlib import Path

import numpy as np

from cola_replan_body_grasp import STATIONS
from cherry_supported_roll29 import (screen_support_rise, supported_roll_commands, track_through_closure,
                                     tracked_package, upright_angle)
from cola_supported_pivot import check_payload_path, execute_supported_prefix
from close_refit import rgb_bins
from closure_tracking import CAMERAS, match_pair, track_held_step, track_rigid_pair
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_recipe_close96 import observed_palm_grasp_height, solve_palm_translation
from full_shelf_recovery_probe import matrix
from full_shelf_temporal_track import confirm_wrist_against_offsets, observe_with_prior
from full_shelf_visual_probe import IMPULSES, VIEWS, points_and_pixels, run
from payload_geometry import visual_matrix
from paired_cherry_end_fit import measure_end
from recovery import Rejected
from screen_supported_roll_arm96 import common_closed_jaws, pad_and_arm_contacts, roll_arm_path
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from supported_can_roll96 import supported_poses


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"archive SHA256 mismatch: {path.name}")
    return raw


def exact_trace_step(trace, command):
    samples = [r for r in trace["rows"] if r["command"] == command]
    if trace["audit_errors"] or len(samples) != 5:
        raise ValueError("endpoint does not contain one complete 20 Hz control step")
    if [r["substep"] for r in samples] != list(range(5 * command - 4, 5 * command + 1)):
        raise ValueError("endpoint physics trace is incomplete or out of order")
    row = samples[-1]
    q = np.array(row["measured_joints"], dtype=float)
    if q.shape != (13,) or not np.isfinite(q).all():
        raise ValueError("expected thirteen finite measured joints")
    return row, q


def endpoint_row(trace, active):
    row, q = exact_trace_step(trace, active["approach_commands"])
    if np.any((q[11:13] < .044) | (q[11:13] > .051)):
        raise ValueError("expected measured joints at a fully open endpoint")
    return row, q


def held_endpoint(trace, active, open_q):
    command = active["approach_commands"] + active["closure_commands"]
    tail = active.get("closure_contact_trace", [])[-8:]
    if (not active["held_confirmed"] or active.get("encoder_closure", {}).get("hold_commands", 0) < 14
            or len(tail) != 8 or not all(r["held"] for r in tail)
            or any(not .35 <= row[side]["force_n"] <= 1.2 or not row[side]["passes_grasp_check"]
                   for row in tail for side in ("left", "right"))):
        raise ValueError("archived closure is not a stationary, latched bilateral grasp")
    row, q = exact_trace_step(trace, command)
    if (np.max(abs(q[:11] - open_q[:11])) > .002
            or np.max(abs(q[11:13] - np.array(tail[-1]["measured_jaws_m"]))) > .00002
            or np.any((q[11:13] < .030) | (q[11:13] > .043))):
        raise ValueError("held joint readback does not match the last stationary closure command")
    return row, q


def archived_views(path, digest, inverse):
    verified_bytes(path, digest)
    with np.load(path, allow_pickle=False) as data:
        result = {}
        for key in VIEWS:
            intrinsic = data[f"{key}_intrinsic_cv"].astype(float)
            intrinsic[:2, 2] -= .5
            # Reconstruct native integer millimetres before applying the live depth conversion.
            depth_m = np.rint(data[f"{key}_depth_m"].astype(float) * 1000.) * .001
            result[key] = (depth_m, data[f"{key}_rgb"], intrinsic,
                           inverse @ data[f"{key}_world_from_camera_cv"])
        return result


def measured_closing_axis(checker, q):
    pp = checker.pp
    pp.pinocchio_model.compute_forward_kinematics(q)
    palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    return np.linalg.solve(checker.scene.plan_from_slot, palm)[:3, 1]


def compare_pad_steps(checker, package, q, radius):
    axis = measured_closing_axis(checker, q)
    rows = []
    for family, delta in (("closed_jaw_axis", axis), ("shelf_x", np.array([1., 0., 0.]))):
        for offset in (0., 1., -1.):
            pose = package.copy()
            pose[:3, 3] += .001 * offset * delta
            for step in (None, .00015):
                contacts = []
                row = dict(family=family, offset_mm=offset, max_step_m=step, status="rejected")
                rows.append(row)
                try:
                    row.update(result=checker.pad_contact(pose, q, radius, max_jaw_step_m=step,
                                                          observe_contact=contacts.append), status="bilateral")
                except Rejected as exc:
                    row["reason"] = str(exc)
                row["first_conflict"] = next((c for c in contacts if not c["fingertip"]
                                              or not isinstance(c["depth_m"], float)
                                              or not 0. <= c["depth_m"] <= .003), None)
                row["contacts"] = contacts
    checker.place(package, checker.start)
    return rows


def shared_pad_window(checker, package, q, radius):
    axis = measured_closing_axis(checker, q)
    limit = q.copy()
    opened = q[checker.jaws]
    limit[checker.jaws] = np.minimum(opened, max(.0215, radius - .0025))
    # Each sample must have safe contacts for every pose; per-pose passes are not a shared witness.
    poses = np.repeat(package[None], 3, axis=0)
    poses[:, :3, 3] += .001 * np.outer([0., 1., -1.], axis)
    result, evidence = common_closed_jaws(checker, package, limit, opened, pose_family=poses,
                                         contact_coordinates=True)
    checker.place(package, checker.start)
    return dict(status="common_bilateral" if result is not None else "common_bilateral_rejected",
                pose_family="closed_jaw_axis", evidence=evidence)


def measured_planner_joints(checker, readback):
    arm = checker.start.copy()
    indices = np.array(checker.indices)
    jaws = np.array(checker.jaws)
    if indices.shape != (7,) or jaws.shape != (2,) or len(set(np.r_[indices, jaws])) != 9:
        raise ValueError("expected seven planner arm axes and two distinct fingers")
    arm[indices] = readback[4:11]
    arm[jaws] = readback[11:13]
    return arm


def audit_slide_tracking(checker, trace, active, frame):
    pivot = active["cola_supported_pivot"]
    result = dict(status="archived_wrist_tracking_audited", arm_commands=0)
    route = np.asarray(pivot["arm_geometry"]["arm_path_rad"], dtype=float)
    wrist = pivot["wrist_tracking"]
    hold = wrist["endpoint_hold_commands"]
    count = pivot["arm_commands"]
    if (route.shape != (2, 7) or not np.isfinite(route).all() or not 0 <= hold <= 20
            or not active["held_confirmed"] or pivot["release_commands"] or len(wrist["samples"]) != count):
        raise ValueError("wrist audit requires a completed bounded hold and no release")
    joints = np.vstack((route[0], supported_roll_commands(route), np.repeat(route[-1:], hold, axis=0)))
    if len(joints) != count + 1:
        raise ValueError("archived duration is inconsistent with the checked plan")
    current = active["approach_commands"] + active["closure_commands"]
    slot_from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def tcp(q):
        checker.pp.pinocchio_model.compute_forward_kinematics(q)
        pose = checker.pp.pinocchio_model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        return (slot_from_plan @ pose)[:3, 3]

    planned, fk, observed, residual = [], [], [], []
    for k, goal in enumerate(joints):
        row, values = exact_trace_step(trace, current + k)
        palm = np.asarray(row["palm_shelf"], dtype=float)
        if (not np.allclose(row["shelf_world"], frame, rtol=0., atol=1e-5)
                or palm.shape != (4, 4) or not np.isfinite(palm).all()):
            raise ValueError("archive TCP is not in the fixed shelf frame")
        measured = measured_planner_joints(checker, values)
        commanded = measured.copy()
        commanded[checker.indices] = goal
        planned.append(tcp(commanded))
        fk.append(tcp(measured))
        observed.append(palm[:3, 3])
        residual.append(values[4:11] - goal)
    planned, fk, observed = [np.asarray(xs) - xs[0] for xs in (planned, fk, observed)]
    accuracy = np.linalg.norm(fk - observed, axis=1)
    result.update(commanded_tcp_motion_m=planned[-1].tolist(), measured_tcp_motion_m=observed[-1].tolist(),
                  measured_joint_fk_motion_m=fk[-1].tolist(),
                  end_joint_error_rad=residual[-1].tolist(),
                  max_fk_vs_observed_error_m=float(accuracy.max()),
                  endpoint_hold_tcp_motion_m=(observed[-1] - observed[-hold - 1]).tolist(),
                  model_matches_measured_tcp=bool(accuracy.max() <= .00010),
                  prefix_command_rad=joints[:17].tolist(), prefix_error_rad=np.asarray(residual[:17]).tolist())
    return result


def stationary_pad_corridor(checker, held, *, outside_band=False):
    from mplib.collision_detection.fcl import CollisionRequest

    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(checker.start)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    rows = []
    for offset in (np.linspace(-.0016, .0016, 33) if outside_band else np.linspace(-.001, .001, 21)):
        pose = held.copy()
        pose[0, 3] += offset
        contacts = []
        row = dict(shelf_x_m=float(offset), contacts=contacts)
        try:
            pads, peak = pad_and_arm_contacts(checker, pose, checker.start, palm, request, evidence=contacts)
            row.update(status="bilateral" if len(pads) == 2 else "missing_pad", pads=sorted(pads), peak_depth_m=peak)
        except Rejected as exc:
            row.update(status="contact_rejected", reason=str(exc))
        rows.append(row)
    checker.place(held, checker.start)
    return rows


def held_end_views(path, frame, package, model):
    from paired_cherry_end_fit import depth_points

    rows = []
    with np.load(path, allow_pickle=False) as data:
        for view in VIEWS:
            points, _, camera = depth_points(data, view, np.linalg.inv(frame), pixel_center=.5)
            for side, band in ((-1, model.radius[0]), (1, model.radius[-1])):
                row = dict(view=view, side=side)
                try:
                    row.update(measure_end(points, camera[:3, 3], package[:3, 3], package[:3, 2],
                                           float(model.z[-1]), float(band), side))
                    row["status"] = "end_patch_observed"
                except Rejected as exc:
                    row.update(status="end_patch_unqualified", reason=str(exc))
                rows.append(row)
    return rows


def checked_supported_commands(checker, geometry, dt):
    route = np.array(geometry["arm_path_rad"])
    commands = supported_roll_commands(route)
    padded = np.vstack((route[0], route[0], commands, commands[-1]))
    speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
    if speed > .09 or acceleration > .25:
        raise Rejected("rise exceeds the original supported motion limits")
    require_arm_frames(checker, route[0], commands, geometry)
    geometry.update(command_count=len(commands), peak_speed_rad_s=speed, peak_acceleration_rad_s2=acceleration)


def follow_support_rotation(checker, held, surface, limits, dt):
    result = dict(status="supported_follow_unqualified", contact_proxy_m=0.)
    try:
        prefix = np.asarray([p for p, _ in islice(supported_poses(
            held, surface, limits[0], 1, rolling_contact=True, max_step_deg=.10), 7)])
        deck = result["payload_sweep"] = {}
        if not check_payload_path(checker, held, prefix, surface, limits, deck, deck_faces_only=True):
            return result
        geometry = result["arm_sweep"] = roll_arm_path(
            checker, held, prefix, checker.start.copy(), surface, limits, transport=True,
            smooth_segments=True, samples_per_segment=16, contact_proxy_m=0., local_ik=True)
        if geometry["status"] != "roll_arm_geometry_checked":
            return result
        if geometry["peak_waypoint_position_error_m"] > .00010:
            raise Rejected("first supported rotation requires sub-0.10 mm pose tracking")
        checked_supported_commands(checker, geometry, dt)
        result["planned_tilt_change_deg"] = upright_angle(held) - upright_angle(prefix[-1])
        result["status"] = "supported_follow_geometry_candidate"
    except Rejected as exc:
        result["reason"] = str(exc)
    return result


def center_offsets(corridor):
    supported = [r["shelf_x_m"] for r in corridor if r["status"] == "bilateral"]
    if supported and min(supported) > 0.:
        # A shift of the palm reverses the relative shift of the observed bottle.
        first = -float(min(supported)) - .001
        return tuple(round(first - extra, 7) for extra in (0., .0002, .0004))
    return (.0004, .0005, .0006)


def counterfactual_cases(old_pose, held, old_q, measured_q, height, joints, jaws):
    poses = (old_pose, held)
    centers = [p[:3, 3] + .5 * height * p[:3, 2] for p in poses]
    for axis, center, arm, grip in product((0, 1), repeat=4):
        package = poses[axis].copy()
        package[:3, 3] = centers[center] - .5 * height * package[:3, 2]
        q = measured_q.copy()
        q[joints] = (old_q, measured_q)[arm][joints]
        q[jaws] = (old_q, measured_q)[grip][jaws]
        yield (axis, center, arm, grip), package, q


def compare_held_factors(checker, held, height, reference):
    current = checker.start.copy()
    old_q = measured_planner_joints(checker, reference["joints"])
    rows = []
    try:
        for mask, package, q in counterfactual_cases(reference["held"], held, old_q, current, height,
                                                     checker.indices, checker.jaws):
            checker.start = q
            corridor = stationary_pad_corridor(checker, package)
            rows.append(dict(new=dict(zip(("axis", "center", "arm", "jaws"), map(bool, mask))),
                             bilateral_x_m=[r["shelf_x_m"] for r in corridor if r["status"] == "bilateral"],
                             nominal=next(r for r in corridor if r["shelf_x_m"] == 0.)))
    finally:
        checker.start = current
        checker.place(held, current)
    return dict(status="isolated_factors_diagnostic", source_old_pose_sha256=reference["pose_sha256"],
                source_old_trace_sha256=reference["trace_sha256"], rows=rows)


def load_held_reference(geometry, geometry_sha, trace_path, trace_sha, station, frame):
    doc = json.loads(verified_bytes(geometry, geometry_sha))
    trial, = doc["trials"]
    view = trial["active_view"]
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or view["source_trace_sha256"] != trace_sha):
        raise ValueError("reference pose is not bound to this station and measured held trace")
    held = np.asarray(view["rise"]["held_pose_shelf"], dtype=float)
    trace = json.loads(verified_bytes(trace_path, trace_sha))
    row, q = exact_trace_step(trace, trace["rows"][-1]["command"])
    if (held.shape != (4, 4) or not np.isfinite(held).all() or not np.allclose(held[3], [0., 0., 0., 1.])
            or not np.allclose(row["shelf_world"], frame, atol=1e-5, rtol=0.)
            or np.max(abs(q[11:13] - view["rise"]["measured_held_jaws_m"])) > .00002):
        raise ValueError("reference pose and last recorded hold do not agree")
    return dict(held=held, joints=q, pose_sha256=geometry_sha, trace_sha256=trace_sha)


def held_camera_agreement(checker, archive, frame, model, preclose_pose, all_views, colors):
    bins = np.bincount(rgb_bins(colors), minlength=13)
    if not bins.sum():
        raise Rejected("target color support absent for camera agreement audit")
    half_height = .5 * model.z[-1]
    endpoint = dict(center_slot_m=preclose_pose[:3, 3] + half_height * preclose_pose[:3, 2],
                    signed_axis_slot=preclose_pose[:3, 2])
    rows = []
    with np.load(archive / "recipe_before_close.npz", allow_pickle=False) as before, np.load(
            archive / "recipe_after_close.npz", allow_pickle=False) as after:
        for omitted in CAMERAS:
            included = tuple(c for c in CAMERAS if c != omitted)
            track = track_held_step(before, after, frame, model, endpoint, bins / bins.sum(), cameras=included)
            row = dict(omitted=omitted, included=list(included), track=track)
            rows.append(row)
            try:
                package = tracked_package(track, model.z[-1])
            except Rejected as exc:
                row["reason"] = str(exc)
                continue
            delta = (package - all_views)[:3, 3] + half_height * (package - all_views)[:3, 2]
            angle = float(np.rad2deg(np.arccos(np.clip(package[:3, 2] @ all_views[:3, 2], -1., 1.))))
            row.update(delta_center_m=delta.tolist(), delta_axis_deg=angle,
                       bilateral_x_m=[r["shelf_x_m"] for r in stationary_pad_corridor(checker, package)
                                      if r["status"] == "bilateral"])
    return rows


def head_anchor_estimate(archive, frame, model, preclose_pose, colors, *, first_name="recipe_before_close.npz",
                         last_name="recipe_after_close.npz"):
    bins = np.bincount(rgb_bins(colors), minlength=13)
    if not bins.sum():
        raise Rejected("no reference color support for the fixed head cameras")
    center = preclose_pose[:3, 3] + .5 * model.z[-1] * preclose_pose[:3, 2]
    axis = preclose_pose[:3, 2]
    palette = bins / bins.sum()
    report = dict(status="head_anchor_unqualified")
    with np.load(archive / first_name, allow_pickle=False) as before, np.load(
            archive / last_name, allow_pickle=False) as after:
        local = np.linalg.inv(frame)
        inputs = {c: match_pair(before, after, c, local, model, center, axis, palette, dense=True, subpixel=True)
                  for c in CAMERAS}
        p, q = (np.concatenate([inputs[c][i] for c in ("head", "right_head")]) for i in (0, 1))
        fit = track_rigid_pair(p, q, center)
        if fit["status"] != "pair_matched":
            return None, dict(report, reason=fit.get("reason"))
        rotation, shift = fit.pop("R"), fit.pop("t")
        agreement = {}
        for c, (source, dest, stats) in inputs.items():
            residual = np.linalg.norm(source @ rotation.T + shift - dest, axis=1)
            supported = residual <= .00050
            agreement[c] = dict(stats, agreeing=int(supported.sum()),
                                residual_p90_m=float(np.quantile(residual, .9)) if residual.size else None)
        report.update(head_fit=fit, camera_residuals=agreement)
        if (fit["residual_p90_m"] > .00025 or fit["center_shift_m"] > .0015 or fit["angle_deg"] > 1.5
                or any(agreement[c]["agreeing"] < 12 or agreement[c]["residual_p90_m"] > .00030
                       for c in ("head", "right_head"))):
            return None, dict(report, reason="fixed heads do not independently support the same motion")
        output_axis = rotation @ axis
        output_center = rotation @ center + shift
        pose = dict(origin_m=(output_center - .5 * model.z[-1] * output_axis).tolist(),
                    upright=output_axis.tolist())
        k = after["wrist_intrinsic_cv"].astype(float)
        k[:2, 2] -= .5
        wrist = (after["wrist_depth_m"], after["wrist_rgb"], k, local @ after["wrist_world_from_camera_cv"])
        witness = confirm_wrist_against_offsets(wrist, pose, model, colors)
        report["held_wrist_depth_witness"] = witness
        if witness["status"] != "wrist_pose_confirmed_against_offsets" or agreement["wrist"]["agreeing"] < 12:
            return None, dict(report, reason="wrist depth does not corroborate the fixed-head pose")
    return visual_matrix(pose), dict(report, status="head_anchor_with_wrist_depth_checked")


def run_head_supported_prefix(guard, shelf, target, before, nominal, search, model, out, *, package, held_grip,
                              report, planner, published, followed_proof, held_arm=None):
    pivot = dict(status="head_supported_follow_not_admitted", arm_commands=0, release_commands=0,
                 source_geometry_sha256=followed_proof["sha256"])
    report["cola_supported_pivot"] = pivot
    frame = matrix(shelf)
    try:
        _, colors, _ = points_and_pixels(before, nominal)
        observed, audit = head_anchor_estimate(out, frame, model, package, colors)
        pivot["head_anchor"] = audit
        if observed is None:
            raise Rejected("fresh held bottle is not supported by both heads and independent wrist depth")
        checker = SharedExitCheck(guard.hold.env, target, frame, planner)
        if (np.max(abs(checker.start[checker.jaws] - followed_proof["jaws_m"])) > .00010
                or not guard.held() or any(not r["passes_grasp_check"] or not .35 <= r["force_n"] <= 1.2
                                           for r in guard.finger_readback().values())):
            raise Rejected("actual bilateral hold differs from the reviewed support-follow proof")
        old = followed_proof["held_pose_shelf"]
        center_shift = np.linalg.norm((observed - old)[:3, 3] + .5 * model.z[-1] * (observed - old)[:3, 2])
        axis_change = float(np.rad2deg(np.arccos(np.clip(observed[:3, 2] @ old[:3, 2], -1., 1.))))
        pivot.update(held_position_difference_m=float(center_shift), held_axis_difference_deg=axis_change)
        if center_shift > .00025 or axis_change > .25:
            raise Rejected("actual held bottle pose changed since the certified follow sweep")
        cell = cell_from_verified_shelf(published, nominal)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
        limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
        corridor = stationary_pad_corridor(checker, observed)
        if any(row["status"] != "bilateral" for row in corridor):
            raise Rejected("live head-anchored hold did not cover the original +/-1 mm window")
        if followed_proof.get("side_unload"):
            from cola_side_guide import screen_side_guide
            from cola_side_unload import supported_unload

            stage = pivot["live_side_guide"] = screen_side_guide(
                checker, observed, model, limits, float(guard.hold.env.control_timestep),
                mode="side-heel", timed=True)
            admitted = [c for c in stage["cases"] if c["status"] == "side_guide_timed_geometry_checked"]
            if (len(admitted) != 1 or admitted[0]["axial_offset_m"] != .018
                    or admitted[0]["jaw_opening_each_m"] != .004 or admitted[0]["checks"] < 3000
                    or admitted[0]["timed"]["unload_commands"] != 164):
                raise Rejected("fresh measurements did not reproduce the timed heel guide")
            end, jaw = supported_unload(guard, checker, shelf, target, model, out, observed=observed, colors=colors,
                                        held_grip=held_grip, held_arm=held_arm, pivot=pivot,
                                        estimate_pose=head_anchor_estimate)
            receipt = followed_proof.get("side_relocate")
            if receipt:
                from cola_side_relocate import relocate_empty

                if np.max(abs(np.asarray(pivot["physical_unload"]["jaw_delta_m"]) - receipt["jaw_delta_m"])) > .00010:
                    raise Rejected("current unloaded fingers do not match the independent release receipt")
                pivot["release_receipt_sha256"] = receipt["sha256"]
                long_mm = followed_proof.get("long_heel_mm")
                offsets = list(followed_proof.get("screen_heel_mm", []))
                opening_stop = followed_proof.get("opening_stop_sha256")
                if long_mm is not None and not opening_stop:
                    offsets.append(long_mm)
                if offsets:
                    from cola_heel_push import screen_heel_offsets
                    from dataset_station import as_array

                    env = guard.hold.env
                    checker.start = as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
                    screens = screen_heel_offsets(checker, end, model, limits, float(env.control_timestep), offsets)
                    pivot["heel_offset_comparison"] = screens
                    if long_mm is None:
                        return
                    selected = screens[-1]
                    if not opening_stop and selected["status"] != "clear_empty_sweep_and_right_pad_geometry":
                        raise Rejected(f"{long_mm} mm physical offset blocked by fresh geometry: {selected['reason']}")
                heel = relocate_empty(guard, checker, shelf, target, model, out, observed=end, colors=colors,
                                      limits=limits, jaw_command=jaw, pivot=pivot, distance_mm=long_mm or 18)
                pad = followed_proof.get("heel_pad")
                if pad:
                    from cola_heel_push import probe_heel_pad
                    from full_shelf_recipe_close96 import pose_distance

                    shift, angle = pose_distance(pad["pose"], heel)
                    if shift > .00035 or angle > .20:
                        raise Rejected("post-sweep RGB-D differs from the independent heel receipt")
                    pivot["heel_sweep_receipt_sha256"] = pad["sweep_sha256"]
                    pivot["heel_vision_receipt_sha256"] = pad["vision_sha256"]
                    if opening_stop is not None:
                        pivot["opening_stop_receipt_sha256"] = opening_stop
                    probe_heel_pad(guard, checker, shelf, target, model, out, observed=heel, colors=colors,
                                   limits=limits, jaw_command=jaw, pivot=pivot, estimate_pose=head_anchor_estimate,
                                   jaw_stabilized=opening_stop is not None)
            return
        if followed_proof.get("planar_yaw_deg") is not None:
            from cola_planar_reposition import measured_neck_turn, measured_planar_turn, screen_held_planar_seed

            expected = float(followed_proof["planar_yaw_deg"])
            stage = pivot["live_planar_stage"] = screen_held_planar_seed(
                checker, model, observed, limits, float(guard.hold.env.control_timestep),
                check_commands=checked_supported_commands)
            rows = [c for c in stage["cases"] if c["status"] == "geometry_checked" and c["mode"] == "centered_yaw"
                    and np.isclose(c["yaw_deg"], expected) and c["checked_samples"] == 297]
            if len(rows) != 1:
                raise Rejected("actual held geometry did not reproduce the certified first planar yaw")
            before_palm = np.linalg.solve(frame, matrix(guard.palm))

            def verify_planar_motion():
                pivot["status"] = "planar_rotation_visual_follow_unconfirmed"
                after_palm = np.linalg.solve(frame, matrix(guard.palm))
                motion = float(np.sign(expected) * measured_planar_turn(before_palm, after_palm))
                pivot["actual_palm_yaw_deg"] = motion
                end, audit = head_anchor_estimate(out, frame, model, observed, colors,
                                                  first_name="cola_pivot_before.npz", last_name="cola_pivot_after.npz")
                pivot["post_planar_pose"] = audit
                if end is None:
                    raise Rejected("RGB-D did not confirm the same bottle after the planar yaw")
                turned = float(np.sign(expected) * measured_neck_turn(observed, end))
                pivot["bottle_planar_turn_deg"] = turned
                drift = abs(upright_angle(end) - upright_angle(observed))
                pivot["bottle_tilt_difference_deg"] = drift
                if not .05 <= motion <= .18 or not .03 <= turned <= .16 or drift > .20:
                    raise Rejected("held bottle did not confirm the reviewed planar turn")
                pivot["status"] = "planar_rotation_bottle_follow_confirmed"

            execute_supported_prefix(guard, shelf, target, model, out, checker=checker, held_pose=observed,
                                     held_grip=held_grip, checked=rows[0]["arm_geometry"], colors=colors,
                                     pivot=pivot, planned_tilt=0., check_visual=verify_planar_motion)
            return
        if followed_proof.get("preload_bias") is not None:
            from cola_supported_slide import screen_bias_aware_prefix
            from full_shelf_recipe_close96 import measure_stationary_trim

            bias = followed_proof["preload_bias"]
            start = guard.hold.joints_now()[4:11].copy()
            if np.max(abs(start - bias["commands"][0])) > .00010:
                raise Rejected("live held arm differs from the measured bias profile")
            prep = pivot["preload"] = dict(bias_sha256=bias["sha256"])
            family = np.repeat(observed[None], 3, axis=0)
            family[:, 0, 3] += [0., -.001, .001]
            prep["initial_pad_band"] = stationary_pad_corridor(checker, observed, outside_band=True)
            measure_stationary_trim(guard, checker, observed, start, held_grip, out, prep, pose_family=family,
                                    cola_grasp=True)
            pivot["status"] = "preload_measured_motion_not_admitted"
            after, read = head_anchor_estimate(out, frame, model, observed, colors,
                                               first_name="recipe_before_stationary_trim.npz",
                                               last_name="recipe_after_stationary_trim.npz")
            prep["post_trim_pose"] = read
            delta = (after - observed)[:3, 3] + .5 * model.z[-1] * (after - observed)[:3, 2] if after is not None else None
            if delta is None or np.linalg.norm(delta) > .00050 or read["head_fit"]["angle_deg"] > 1.:
                raise Rejected("fresh depth did not verify the unchanged held instance during preload")
            prep["visual_center_shift_m"] = delta.tolist()
            checked = SharedExitCheck(guard.hold.env, target, frame, planner)
            checked.shelf_arm_frames = ShelfArmFrames(checked, cell)
            prep["measured_pad_band"] = stationary_pad_corridor(checked, after, outside_band=True)
            live = checked.start[checked.indices]
            if np.max(abs(live - start)) > .00015:
                raise Rejected("measured arm drifted while adjusting the stationary jaw")
            commands = live + (bias["commands"] - bias["commands"][0])
            prep["bias_checked_from_measured_hold"] = screen_bias_aware_prefix(
                checked, after, model.support_points(144), limits, float(guard.hold.env.control_timestep),
                start_q=checked.start, commands=commands, errors=bias["errors"], requested_m=followed_proof["slide_m"])
            return
        if followed_proof.get("slide_m") is not None:
            from cola_supported_slide import MeasuredWristSlide, isolated_arm_stiffness, screen_supported_slide

            slide = pivot["live_slide_geometry"] = screen_supported_slide(
                checker, observed, model.support_points(144), limits, float(guard.hold.env.control_timestep),
                checked_supported_commands, only_direction="jaw_tangent_toward_aisle", only_distance=.00120)
            selected = [t for t in slide["trials"] if t["status"] == "geometry_passed"]
            if len(selected) != 1 or np.linalg.norm(np.array(selected[0]["requested_m"]) - followed_proof["slide_m"]) > .00005:
                raise Rejected("live jaw tangent no longer matches the certified slide")
            direction = np.array(selected[0]["requested_m"], dtype=float) / .00120

            def check_visual():
                pivot["status"] = "supported_slide_visual_response_unconfirmed"
                end, audit = head_anchor_estimate(out, frame, model, observed, colors, first_name="cola_pivot_before.npz",
                                                  last_name="cola_pivot_after.npz")
                pivot["slide_visual_anchor"] = audit
                if end is None:
                    raise Rejected("post-slide RGB-D did not independently confirm the held bottle motion")
                shift = (end - observed)[:3, 3] + .5 * model.z[-1] * (end - observed)[:3, 2]
                travel = float(shift @ direction)
                drift = float(np.linalg.norm(shift - travel * direction))
                pivot.update(visual_center_translation_m=shift.tolist(), visual_travel_m=travel,
                             visual_cross_track_m=drift)
                if not pivot["wrist_tracking"]["endpoint_reached"]:
                    pivot["status"] = "supported_slide_wrist_endpoint_unreached"
                    raise Rejected("wrist did not reach the planned Cartesian endpoint during the bounded hold")
                if not .00030 <= travel <= .0015 or drift > .00030:
                    raise Rejected("bottle did not follow the checked displacement while retaining support")
                pivot["status"] = "supported_slide_visual_response_confirmed"

            context = (isolated_arm_stiffness(guard.hold, pivot.setdefault("arm_stiffness_comparison", {}))
                       if followed_proof.get("stiffness_comparison") else nullcontext())
            with context:
                execute_supported_prefix(guard, shelf, target, model, out, checker=checker, held_pose=observed,
                                         held_grip=held_grip, checked=selected[0]["geometry"], colors=colors,
                                         pivot=pivot, planned_tilt=0., check_visual=check_visual,
                                         wrist_slide=MeasuredWristSlide(selected[0]["requested_m"]))
            return
        follow = pivot["live_follow_geometry"] = follow_support_rotation(
            checker, observed, model.support_points(144), limits, float(guard.hold.env.control_timestep))
        planned = follow.get("planned_tilt_change_deg", 0.)
        if (follow["status"] != "supported_follow_geometry_candidate" or not .50 <= planned <= .61
                or follow["arm_sweep"]["command_count"] != 96):
            raise Rejected("fresh supported-follow recheck did not admit the bounded first rotation")
        execute_supported_prefix(guard, shelf, target, model, out, checker=checker, held_pose=observed,
                                 held_grip=held_grip, checked=follow["arm_sweep"], colors=colors, pivot=pivot,
                                 planned_tilt=planned)
    except Rejected as exc:
        pivot["reason"] = str(exc)
    finally:
        report["status"] = pivot["status"]


def compare_rise(checker, target_pose, model, nominal, published, archive, before, frame, dt, reference=None,
                 view_audit=False, head_anchor=False, slide=False, torque_mode=None):
    _, colors, _ = points_and_pixels(before, nominal)
    track = track_through_closure(archive, frame, model, target_pose, colors)
    result = dict(status="held_pose_rejected", pose_track=track, rise_trials=[], inset_proxy_m=0.)
    try:
        held = tracked_package(track, model.z[-1])
    except Rejected as exc:
        return dict(result, reason=str(exc))
    if track["center_shift_m"] > .0015 or track["angle_deg"] > 1.5:
        return dict(result, reason="tracked held pose left the reviewed approach neighborhood")
    if reference is not None:
        diag = compare_held_factors(checker, held, model.z[-1], reference)
        return dict(result, status=diag["status"], counterfactual=diag)
    if view_audit:
        return dict(result, status="paired_camera_agreement_audited", held_pose_shelf=held.tolist(),
                    all_views_bilateral_x_m=[r["shelf_x_m"] for r in stationary_pad_corridor(checker, held)
                                             if r["status"] == "bilateral"],
                    camera_checks=held_camera_agreement(checker, archive, frame, model, target_pose, held, colors))
    if head_anchor:
        observed, audit = head_anchor_estimate(archive, frame, model, target_pose, colors)
        out = dict(result, status=audit["status"], head_anchor=audit)
        if observed is None:
            return out
        corridor = stationary_pad_corridor(checker, observed)
        out["anchor_bilateral_x_m"] = [r["shelf_x_m"] for r in corridor if r["status"] == "bilateral"]
        if slide and len(out["anchor_bilateral_x_m"]) != len(corridor):
            return dict(out, status="slide_start_hold_not_qualified", static_pad_corridor=corridor)
        if len(out["anchor_bilateral_x_m"]) == len(corridor):
            cell = cell_from_verified_shelf(published, nominal)
            checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
            limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
            if torque_mode in ("side-neck", "side-heel", "side-heel-timed"):
                from cola_side_guide import screen_side_guide

                try:
                    guide = screen_side_guide(checker, observed, model, limits, dt,
                                              mode=torque_mode.removesuffix("-timed"),
                                              timed=torque_mode.endswith("-timed"))
                except Rejected as exc:
                    guide = dict(status="side_guide_start_not_admitted", reason=str(exc), arm_commands=0)
                return dict(out, status=guide["status"], side_guide=guide, held_pose_shelf=observed.tolist())
            if torque_mode in ("neck-staging", "neck-target", "planar-seed"):
                from cola_planar_reposition import screen_held_planar_seed, screen_neck_staging

                try:
                    if torque_mode in ("neck-staging", "neck-target"):
                        stage = screen_neck_staging(checker, observed, model, limits)
                    else:
                        stage = screen_held_planar_seed(checker, model, observed, limits, dt,
                                                        check_commands=checked_supported_commands)
                except Rejected as exc:
                    stage = dict(status="planar_staging_not_admitted", reason=str(exc), arm_commands=0)
                observed_stage = dict(out, status=stage["status"], planar_stage=stage, held_pose_shelf=observed.tolist())
                if torque_mode == "neck-target" and stage.get("best"):
                    from cola_contact_torque import nominal_torque_witness

                    observed_stage["contact_torque"] = nominal_torque_witness(checker, model, observed)
                return observed_stage
            if torque_mode:
                from cola_contact_torque import nominal_torque_witness, screen_contact_torque, screen_one_pad_guide

                try:
                    if torque_mode in ("pivot-clock", "asymmetric", "wide-front", "wide-oblique", "preshape-front", "preshape-oblique",
                                       "wide-reach", "aisle-preview", "shoulder-preview"):
                        trial = nominal_torque_witness(checker, model, observed)
                    elif torque_mode in ("guide", "guide-rock"):
                        trial = screen_one_pad_guide(checker, model, observed, limits, dt,
                                                   check_commands=checked_supported_commands, rock=torque_mode == "guide-rock")
                    else:
                        trial = screen_contact_torque(checker, model, observed, limits, dt, mode=torque_mode,
                                                      check_commands=checked_supported_commands)
                except Rejected as exc:
                    trial = dict(status="contact_torque_not_admitted", reason=str(exc), arm_commands=0)
                return dict(out, status=trial["status"], contact_torque=trial, held_pose_shelf=observed.tolist())
            if slide:
                from cola_supported_slide import screen_supported_slide

                trial = screen_supported_slide(checker, observed, model.support_points(144), limits, dt,
                                               checked_supported_commands)
                return dict(out, status=trial["status"], slide=trial, held_pose_shelf=observed.tolist())
            follow = follow_support_rotation(checker, observed, model.support_points(144), limits, dt)
            out["anchor_follow"] = follow
            if follow["status"] == "supported_follow_geometry_candidate":
                out.update(status="head_anchored_support_follow_checked", held_pose_shelf=observed.tolist())
        return out
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    surface = model.support_points(144)
    result.update(status="measured_rise_not_admitted", held_pose_shelf=held.tolist(),
                  measured_held_jaws_m=checker.start[checker.jaws].tolist(),
                  static_pad_corridor=stationary_pad_corridor(checker, held, outside_band=True),
                  held_end_views=held_end_views(archive / "recipe_after_close.npz", frame, held, model))
    if all(row["status"] == "bilateral" for row in result["static_pad_corridor"]
           if abs(row["shelf_x_m"]) <= .001 + 1e-12):
        result["current_held_follow"] = follow_support_rotation(checker, held, surface, limits, dt)
        checker.place(held, checker.start)
        if result["current_held_follow"]["status"] == "supported_follow_geometry_candidate":
            result["status"] = "held_support_follow_geometry_checked"
            return result
    initial = checker.start.copy()
    recentered = result["prospective_centers"] = []
    shelf_axes = checker.scene.plan_from_slot[:3, :3]
    for offset in center_offsets(result["static_pad_corridor"]):
        case = dict(shelf_shift_m=offset, status="new_center_unqualified")
        recentered.append(case)
        try:
            if abs(offset) > .0025:
                raise Rejected("prospective grasp-center sweep exceeds 2.5 mm")
            step = .016 if abs(offset) > .001 else .006
            delta = solve_palm_translation(checker, shelf_axes @ [offset, 0., 0.], joint_step_max=step)
            q = initial.copy()
            q[checker.indices] += delta
            qlimits = np.asarray(checker.pp.joint_limits)[checker.indices]
            if np.any(q[checker.indices] < qlimits[:, 0]) or np.any(q[checker.indices] > qlimits[:, 1]):
                raise Rejected("prospective grasp center exceeds the measured joint limits")
            require_arm_frames(checker, initial[checker.indices], q[None, checker.indices], case)
            checker.start = q
            corridor = stationary_pad_corridor(checker, held)
            failed = [r["shelf_x_m"] for r in corridor if r["status"] != "bilateral"]
            case["failed_shelf_x_m"] = failed
            if not failed:
                case["status"] = "new_center_static_bilateral"
                case["follow_rotation"] = follow_support_rotation(checker, held, surface, limits, dt)
                checker.place(held, q)
                prefix, geometry, trials = screen_support_rise(checker, held, surface, limits, model.z[-1],
                                                              0., coupled_lateral=True)
                case["rise_trials"] = trials
                if geometry is None:
                    prefix, geometry, trials = screen_support_rise(
                        checker, held, surface, limits, model.z[-1], 0., coupled_lateral=True,
                        rise_lengths=(.00012, .00006, .00003))
                    case["micro_rise_trials"] = trials
                if geometry and check_payload_path(checker, held, prefix, surface, limits, geometry,
                                                   deck_faces_only=True):
                    checked_supported_commands(checker, geometry, dt)
                    case["status"] = "new_center_rise_geometry_candidate"
                    case["rise_geometry"] = geometry
        except Rejected as exc:
            case["reason"] = str(exc)
        finally:
            checker.start = initial
            checker.place(held, initial)
    for coupled, follow in ((False, False), (True, False), (True, True)):
        try:
            prefix, path, trials = screen_support_rise(checker, held, surface, limits, model.z[-1], 0.,
                                                       coupled_lateral=coupled, wrist_follow=follow)
            result["rise_trials"].append(dict(coupled=coupled, wrist_follow=follow, trials=trials))
            if path is None or not check_payload_path(checker, held, prefix, surface, limits, path,
                                                      deck_faces_only=True):
                continue
            route = np.array(path["arm_path_rad"])
            commands = supported_roll_commands(route)
            padded = np.vstack((route[0], route[0], commands, commands[-1]))
            speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
            acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
            if speed > .09 or acceleration > .25:
                raise Rejected("rise exceeds the original supported motion limits")
            require_arm_frames(checker, route[0], commands, path)
            return dict(result, status="measured_rise_geometry_checked", chosen=path,
                        peak_speed_rad_s=speed, peak_acceleration_rad_s2=acceleration)
        except Rejected as exc:
            result["rise_trials"].append(dict(coupled=coupled, wrist_follow=follow, reason=str(exc)))
    return result


def require_peer_slide_station(local, peer):
    def slot(document):
        selected = [row for row in document["poses"] if (row["case"], row["level"], row["column"]) == ("cola", 2, 1)]
        if len(selected) != 1 or selected[0]["status"] != "aligned":
            raise ValueError("peer slide requires one aligned Coca-Cola station")
        return selected[0]

    if (not local["shelf_sha256"] or local["shelf_sha256"] != peer["shelf_sha256"]
            or local["desired_in_mount_m"] != peer["desired_in_mount_m"] or slot(local) != slot(peer)):
        raise ValueError("peer slide shelf asset or measured station differs")


def diagnose(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, active, q, frame,
             upright, disturbed, preclose, reference_sha, trace_sha, held_q=None, captures=None, published=None,
             counterfactual=None, view_audit=False, head_anchor=False, slide=False, peer_station_sha=None,
             wrist_trace=None, wrist_images=None, torque_mode=None, neck_unload=None):
    observation, pixels, _ = detect_grasp_target(upright, disturbed, nominal, search, model,
                                                  connected_depth_refit=True, extend_lateral_refit=True)
    fresh, _, _ = observe_with_prior(upright, preclose, nominal, search, model, observation["catalog_pose"])
    report = dict(status="endpoint_vision_rejected", source_report_sha256=reference_sha,
                  source_trace_sha256=trace_sha, arm_commands=0, closure_commands=0, vision_status=fresh["status"])
    if peer_station_sha is not None:
        report["peer_station_sha256"] = peer_station_sha
    if "catalog_pose" not in fresh:
        colors = np.asarray([disturbed[c][1][y, x] for c, y, x in pixels])
        witness = confirm_wrist_against_offsets(preclose["wrist"], observation["catalog_pose"], model, colors)
        report["witness"] = witness
        if witness["status"] != "wrist_pose_confirmed_against_offsets":
            return report
        fresh = observation
    target_pose = visual_matrix(fresh["catalog_pose"])
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    if not np.allclose(matrix(shelf), frame, rtol=0., atol=1e-5):
        raise ValueError("archive does not match the reconstructed shelf frame")
    if np.max(abs(hold.joints_now()[:4] - q[:4])) > .0015:
        raise ValueError("archive does not match the stationary base and torso joints")
    if neck_unload is not None:
        _, palette, _ = points_and_pixels(upright, nominal)
        held, witness = head_anchor_estimate(captures, frame, model, target_pose, palette)
        if held is None:
            return dict(report, status="neck_detour_held_pose_not_verified", hold=witness)
        end, witness = head_anchor_estimate(neck_unload["capture"], frame, model, held, palette,
                                             first_name="guide_before_unload.npz", last_name="guide_after_unload.npz")
        if end is None:
            return dict(report, status="neck_detour_unloaded_pose_not_verified", unload=witness)
        checker.start = measured_planner_joints(checker, neck_unload["q"])
        cell = cell_from_verified_shelf(published, nominal)
        checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
        limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
        if neck_unload["oblique_heel"]:
            from cola_heel_push import screen_oblique_heel

            screened = screen_oblique_heel(checker, end, model, limits, float(hold.env.control_timestep))
            return dict(report, status=screened["status"], unload=witness, oblique_heel=screened,
                        released_pose_shelf=end.tolist(), unload_sha256=neck_unload["sha256"])
        from cola_neck_detour import screen_neck_detours

        screened = screen_neck_detours(checker, end, model, limits, float(hold.env.control_timestep),
                                       measured_escape=neck_unload["measured_escape"],
                                       turn_outside=neck_unload["turn_outside"],
                                       front_clearance=neck_unload["front_clearance"],
                                       pad_alignment=neck_unload["pad_alignment"])
        return dict(report, status=screened["status"], unload=witness, neck_detour=screened,
                    released_pose_shelf=end.tolist(), unload_sha256=neck_unload["sha256"])
    if wrist_trace is not None:
        metrics = audit_slide_tracking(checker, wrist_trace, active, frame)
        if metrics["model_matches_measured_tcp"] and wrist_images is not None:
            from cola_supported_slide import screen_compensated_ends

            _, palette, _ = points_and_pixels(upright, nominal)
            observed, audit = head_anchor_estimate(captures, frame, model, target_pose, palette)
            metrics["compensation_anchor"] = audit
            if observed is not None:
                from cola_supported_slide import screen_bias_aware_prefix

                cell = cell_from_verified_shelf(published, nominal)
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
                p = active["cola_supported_pivot"]
                try:
                    metrics["prefix_compensation"] = screen_bias_aware_prefix(
                        checker, observed, model.support_points(144), limits, float(hold.env.control_timestep),
                        start_q=measured_planner_joints(checker, held_q), commands=np.asarray(metrics["prefix_command_rad"]),
                        errors=np.asarray(metrics["prefix_error_rad"]), requested_m=p["wrist_tracking"]["goal_m"])
                except Rejected as exc:
                    metrics["prefix_compensation"] = dict(status="bias_aware_geometry_not_admitted", reason=str(exc))
                observed, audit = head_anchor_estimate(captures, frame, model, observed, palette,
                                                       first_name="cola_pivot_before.npz", last_name="cola_pivot_after.npz")
                metrics["endpoint_anchor"] = audit
            if observed is not None:
                metrics["endpoint_image_sha256"] = list(wrist_images)
                cell = cell_from_verified_shelf(published, nominal)
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                limits = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
                p = active["cola_supported_pivot"]
                goal = np.asarray(p["arm_geometry"]["arm_path_rad"][-1])
                _, end_q = exact_trace_step(wrist_trace, active["approach_commands"] + active["closure_commands"] + p["arm_commands"])
                try:
                    metrics["compensation"] = screen_compensated_ends(
                        checker, observed, model.support_points(144), limits, float(hold.env.control_timestep),
                        start_q=measured_planner_joints(checker, held_q), goal=goal,
                        measured_q=measured_planner_joints(checker, end_q),
                        requested_m=p["wrist_tracking"]["goal_m"], check_commands=checked_supported_commands)
                except Rejected as exc:
                    metrics["compensation"] = dict(status="compensation_geometry_not_admitted", reason=str(exc))
        return dict(report, status=metrics["status"], wrist_audit=metrics)
    if held_q is not None:
        station_start = checker.start.copy()
        checker.start = measured_planner_joints(checker, held_q)
        rise = compare_rise(checker, target_pose, model, nominal, published, captures, upright, frame,
                            float(hold.env.control_timestep), reference=counterfactual, view_audit=view_audit,
                            head_anchor=head_anchor, slide=slide, torque_mode=torque_mode)
        witness = rise.get("contact_torque", {}).get("nominal_pad_geometry")
        if torque_mode and witness:
            from cola_contact_torque import offline_righting_budget

            wide = torque_mode in ("wide-front", "wide-oblique", "preshape-front", "preshape-oblique", "wide-reach",
                                   "aisle-preview", "shoulder-preview", "neck-target")
            archive_pose = np.asarray(rise["held_pose_shelf"])
            report["offline_righting_budget"] = offline_righting_budget(
                hold.env, target, shelf, witness, archive_pose, model, checker=checker,
                analysis="asymmetric" if wide else torque_mode)
            if wide:
                from cola_wide_grasp import (check_wide_grasp, preview_aisle_reposition, preview_shoulder_rise,
                                             screen_free_wrist_reach)
                from full_shelf_recipe_close96 import pose_distance

                drift, rotation = pose_distance(target_pose, archive_pose)
                if drift > .0015 or rotation > 1.5:
                    return dict(report, status="wide_grasp_fresh_pose_not_admitted")
                frontier = report["offline_righting_budget"]["staggered_pad_scan"].get("force_frontier_by_friction", [])
                matched = next((r for r in frontier if r["friction"] == .5), None)
                if matched is None:
                    return dict(report, status="wide_grasp_no_aperture_qualified_candidates")
                transform = target_pose @ np.linalg.inv(archive_pose)
                candidates = []
                for r in [matched["best_candidate"], *matched["second_best"][:2]]:
                    points = np.asarray(r["contact_shelf_m"])
                    candidates.append(dict(r, contact_shelf_m=(points @ transform[:3, :3].T + transform[:3, 3]).tolist()))
                checker.start = station_start
                cell = cell_from_verified_shelf(published, nominal)
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                try:
                    if torque_mode == "neck-target":
                        staged = report["wide_grasp"] = dict(status="neck_staging_did_not_expose_checked_grasp", cases=[])
                        for item in rise["planar_stage"]["best"]:
                            terminal = np.asarray(item["terminal_shelf_pose"])
                            fresh_to_terminal = terminal @ np.linalg.inv(target_pose)
                            points = np.asarray(candidates[0]["contact_shelf_m"])
                            choice = dict(candidates[0], contact_shelf_m=(points @ fresh_to_terminal[:3, :3].T
                                                                         + fresh_to_terminal[:3, 3]).tolist())
                            for approach in ("preshape-front", "preshape-oblique"):
                                result = check_wide_grasp(checker, terminal, [choice], mode=approach)
                                staged["cases"].append(dict(aisle_neck_gain_m=item["aisle_neck_gain_m"],
                                                            yaw_deg=item["maximum_checked_turn_deg"], result=result))
                                if result["status"] == "wide_grasp_geometry_checked":
                                    staged["status"] = "neck_staging_exposes_checked_grasp"
                                    break
                            if staged["status"] == "neck_staging_exposes_checked_grasp":
                                break
                    elif torque_mode == "wide-reach":
                        report["wide_grasp"] = screen_free_wrist_reach(checker, target_pose, candidates, held_q[4:11])
                    elif torque_mode == "aisle-preview":
                        report["wide_grasp"] = preview_aisle_reposition(checker, target_pose, model, candidates)
                    elif torque_mode == "shoulder-preview":
                        report["wide_grasp"] = preview_shoulder_rise(checker, target_pose, model, candidates)
                    else:
                        report["wide_grasp"] = check_wide_grasp(checker, target_pose, candidates, mode=torque_mode)
                except Rejected as exc:
                    report["wide_grasp"] = dict(status="wide_grasp_geometry_not_admitted", reason=str(exc))
                return dict(report, status=report["wide_grasp"]["status"], rise=rise)
        return dict(report, status=rise["status"], rise=rise)
    arm = measured_planner_joints(checker, q)
    checker.start = arm.copy()
    axial = observed_palm_grasp_height(checker, target_pose, model.z[-1])
    if "observed_grasp_axial_m" in active and abs(axial - active["observed_grasp_axial_m"]) > .0001:
        raise ValueError("end-point frame reconstruction does not match reported grasp height")
    height = axial if "observed_grasp_axial_m" in active else model.z[-1] * .5 - .019
    radius = float(np.interp(height, model.z, model.radius))
    report.update(status="archived_endpoint_compared", axial_m=axial, radius_m=radius, measured_open_jaws_m=q[11:13].tolist(),
                  command=active["approach_commands"], hypotheses=compare_pad_steps(checker, target_pose, arm, radius))
    report["common_pad_window"] = shared_pad_window(checker, target_pose, arm, radius)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "archive", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("report", "trace", "upright", "disturbed", "preclose"):
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--held-rise-postclose-sha256")
    p.add_argument("--view-audit", action="store_true")
    p.add_argument("--head-anchor-audit", action="store_true")
    p.add_argument("--supported-slide-audit", action="store_true")
    p.add_argument("--contact-torque-mode", choices=("load", "rock", "guide", "guide-rock", "pivot-clock", "asymmetric",
                                                   "wide-front", "wide-oblique", "preshape-front", "preshape-oblique",
                                                   "wide-reach", "aisle-preview", "shoulder-preview", "neck-staging", "neck-target",
                                                   "planar-seed", "side-neck", "side-heel", "side-heel-timed"))
    p.add_argument("--wrist-tracking-audit", action="store_true")
    p.add_argument("--wrist-endpoint-images-sha256", nargs=2)
    p.add_argument("--peer-slide-stations", type=Path)
    p.add_argument("--reference-held-geometry", type=Path)
    p.add_argument("--reference-held-geometry-sha256")
    p.add_argument("--reference-held-trace", type=Path)
    p.add_argument("--reference-held-trace-sha256")
    p.add_argument("--neck-unload-archive", type=Path)
    p.add_argument("--neck-unload-sha256", nargs=4, metavar=("REPORT", "TRACE", "BEFORE", "AFTER"))
    p.add_argument("--neck-measured-escape", action="store_true")
    p.add_argument("--neck-turn-outside", action="store_true")
    p.add_argument("--neck-front-clearance", action="store_true")
    p.add_argument("--neck-pad-alignment", action="store_true")
    p.add_argument("--oblique-heel-preview", action="store_true")
    p.add_argument("--host", choices=STATIONS, required=True)
    a = p.parse_args()
    if a.contact_torque_mode and not a.supported_slide_audit:
        p.error("contact torque screening requires the archived bilateral slide-audit inputs")
    host = "96" if a.oblique_heel_preview else "29"
    if (bool(a.neck_unload_archive) != bool(a.neck_unload_sha256)
            or a.neck_unload_archive and (a.host != host or not a.supported_slide_audit or a.contact_torque_mode
                                         or a.peer_slide_stations is not None)
            or (a.neck_measured_escape or a.neck_turn_outside or a.neck_front_clearance or a.neck_pad_alignment
                or a.oblique_heel_preview)
            and not a.neck_unload_archive
            or sum((a.neck_measured_escape, a.neck_turn_outside, a.neck_front_clearance, a.neck_pad_alignment,
                    a.oblique_heel_preview)) > 1):
        p.error("the contact preview requires matched local hold and unload archives and one audit mode")
    root, station = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    digest = STATIONS[a.host]
    station_bytes = verified_bytes(station, digest)
    reference_digest = digest
    if a.peer_slide_stations is not None:
        if a.host != "29" or not a.supported_slide_audit:
            p.error("96-to-29 peer input is only allowed for the motion-free slide audit")
        reference_digest = STATIONS["96"]
        peer = json.loads(verified_bytes(a.peer_slide_stations.resolve(strict=True), reference_digest))
        require_peer_slide_station(json.loads(station_bytes), peer)
    archive = a.archive.resolve(strict=True)
    reference = json.loads(verified_bytes(archive / "work/full_shelf_visual_readback.json", a.report_sha256))
    trial, = reference["trials"]
    if (reference["aligned_stations_sha256"] != reference_digest or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge"):
        p.error("archive is not the selected station and target")
    active = trial["active_view"]
    trace = json.loads(verified_bytes(archive / "activation_trace.json", a.trace_sha256))
    row, q = endpoint_row(trace, active)
    inverse = np.array(trial["shelf_from_world"])
    frame = np.array(row["shelf_world"])
    if not np.allclose(inverse @ frame, np.eye(4), rtol=0., atol=1e-5):
        p.error("archive image and actual arm frames differ")
    captures = archive / "work/cola_cola_outer_edge"
    if a.wrist_endpoint_images_sha256 is not None:
        if not a.wrist_tracking_audit:
            p.error("endpoint image hashes only apply to the archived wrist audit")
        for name, expected in zip(("cola_pivot_before.npz", "cola_pivot_after.npz"), a.wrist_endpoint_images_sha256):
            verified_bytes(captures / name, expected)
    held_q = None
    if a.held_rise_postclose_sha256:
        verified_bytes(captures / "recipe_after_close.npz", a.held_rise_postclose_sha256)
        held_row, held_q = held_endpoint(trace, active, q)
        if not np.allclose(held_row["shelf_world"], frame, rtol=0., atol=1e-5):
            p.error("held trace differs from the station frame")
    refs = [a.reference_held_geometry, a.reference_held_geometry_sha256,
            a.reference_held_trace, a.reference_held_trace_sha256]
    if any(refs) and not (all(refs) and held_q is not None):
        p.error("factor comparison requires both held archives and their hashes")
    audits = [a.view_audit, a.head_anchor_audit, a.supported_slide_audit, a.wrist_tracking_audit]
    if (any(audits) and (held_q is None or any(refs))) or sum(audits) > 1:
        p.error("camera agreement is a separate diagnostic on one held archive")
    neck_unload = None
    if a.neck_unload_archive:
        release = a.neck_unload_archive.resolve(strict=True)
        rh, rt, rb, ra = a.neck_unload_sha256
        source = json.loads(verified_bytes(release / "work/full_shelf_visual_readback.json", rh))
        case, = source["trials"]
        view = case["active_view"]
        release_state = view["cola_supported_pivot"]["physical_unload"]
        released_frame = release / "work/cola_cola_outer_edge"
        for name, sha in (("guide_before_unload.npz", rb), ("guide_after_unload.npz", ra)):
            verified_bytes(released_frame / name, sha)
        if (source["aligned_stations_sha256"] != digest or case["case"] != "cola" or case["slot"] != [2, 1, 1]
                or case["impulse"] != "cola_outer_edge" or view["source_replay"] != active["source_replay"]
                or view["status"] != "unloaded_on_original_deck_verified" or not release_state["prefix_only"]
                or release_state["arm_reposition_commands"] or release_state["finger_clear_substeps"] < 40
                or release_state["end_unsupported_substeps"] or release_state["issued_commands"] != 258):
            p.error("verified local unload at the matched station is required")
        log = json.loads(verified_bytes(release / "activation_trace.json", rt))
        cmd = view["approach_commands"] + view["closure_commands"] + release_state["issued_commands"]
        row, ending = exact_trace_step(log, cmd)
        if (not np.allclose(row["shelf_world"], frame, atol=1e-5, rtol=0.)
                or np.max(abs(ending[:11] - held_q[:11])) > .00035
                or np.max(abs(ending[11:13] - held_q[11:13] - release_state["jaw_delta_m"])) > .00002):
            p.error("unload endpoint differs from the actual measured held arm and jaw release")
        neck_unload = dict(capture=released_frame, q=ending, sha256=rh, measured_escape=a.neck_measured_escape,
                           turn_outside=a.neck_turn_outside, front_clearance=a.neck_front_clearance,
                           pad_alignment=a.neck_pad_alignment, oblique_heel=a.oblique_heel_preview)
    counterfactual = load_held_reference(*refs, digest, frame) if all(refs) else None
    upright = archived_views(captures / "upright.npz", a.upright_sha256, inverse)
    disturbed = archived_views(captures / "disturbed_080.npz", a.disturbed_sha256, inverse)
    preclose = archived_views(captures / "recipe_before_close.npz", a.preclose_sha256, inverse)
    profile = "cola_outer_edge"
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", "cola", True, profile,
            published_shelf=published,
            aligned_stations=(station, digest),
            scan=partial(diagnose, planner=a.planner.resolve(strict=True), active=active, q=q, frame=frame,
                         upright=upright, disturbed=disturbed, preclose=preclose,
                         reference_sha=a.report_sha256, trace_sha=a.trace_sha256, held_q=held_q,
                         captures=captures, published=published, counterfactual=counterfactual,
                         view_audit=a.view_audit, head_anchor=a.head_anchor_audit or a.supported_slide_audit,
                         slide=a.supported_slide_audit,
                         peer_station_sha=reference_digest if a.peer_slide_stations is not None else None,
                         wrist_trace=trace if a.wrist_tracking_audit else None,
                         wrist_images=a.wrist_endpoint_images_sha256, torque_mode=a.contact_torque_mode,
                         neck_unload=neck_unload),
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
