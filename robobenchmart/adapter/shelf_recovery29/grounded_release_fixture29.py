"""Run only the grounded release and retreat on a separately staged sim fixture."""

import argparse
from collections import deque
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import FINGERS, contact_depths, verify_sweep
from cola_side_guide import time_guide_segment
from dataset_station import as_array, capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import points_and_pixels, run, sensor_views
from full_shelf_recipe_close96 import solve_palm_translation
from payload_geometry import visual_matrix
from radial_pose import DepthView, estimate, estimate_supported_upright
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames
from wine_landing29 import separating_pad_load


STATION_SHA = "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"
COLA_STATION_SHA = "f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878"
COLA_TRIGGER_RECEIPT_SHA = "533bddd11f96988026441a2833b756979f8f24f814d8ea69317705c0f97e0e9c"


def fit_grounded(views, nominal, model, expected):
    box = np.asarray(nominal).copy()
    box[0, 2] += .012
    points, _, _ = points_and_pixels(views, box)
    origins = [frame[:3, 3] for _, _, _, frame in views.values()]
    depths = [DepthView.measured(d, k, np.linalg.inv(frame)) for d, _, k, frame in views.values()]
    _, _, fit = estimate(points, model, origins, must_start_upright=True, views=depths)
    pose = visual_matrix(fit)
    shift = float(np.linalg.norm(expected[:3, 3] - pose[:3, 3]))
    tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
    return pose, dict(origin_difference_m=shift, measured_tilt_deg=tilt, catalog_pose=fit)


def supported_camera_fit(views, nominal, profile, expected, floor):
    reference = np.eye(4)
    reference[:3, 3] = [expected[0, 3], expected[1, 3], floor]
    box = np.asarray(nominal, dtype=float).copy()
    box[0, 2] = floor + .012
    points, _, _ = points_and_pixels(views, box)
    depth = [DepthView.measured(image, k, np.linalg.inv(camera) @ reference)
             for image, _, k, camera in views.values()]
    origin, _, report = estimate_supported_upright(points - reference[:3, 3], profile, (-.006, .006), depth)
    origin += reference[:3, 3]
    return dict(report, origin_shelf_m=origin.tolist(), deck_z_m=float(floor), points=len(points),
                plan_difference_xy_m=float(np.linalg.norm(origin[:2] - expected[:2, 3])))


def grip_command(jaws):
    jaws = np.asarray(jaws, dtype=float)
    if jaws.shape != (2,) or not np.isfinite(jaws).all() or abs(jaws[0] - jaws[1]) > .000015:
        raise Rejected("recorded grip cannot be reproduced by the coupled jaw")
    normalized = float((jaws.mean() - .02) / .03)
    if not -1. <= normalized <= 1.:
        raise Rejected("opening leaves the gripper command range")
    return normalized


def wait_for_stock_rest(hold, *, window=24, maximum=180):
    """Collect a quiet stock baseline without moving the arm or the products."""
    products = list(hold.env.actors["products"].items())
    recent = deque(maxlen=window)
    peaks = []
    for tick in range(1, maximum + 1):
        hold.step()
        recent.append(np.asarray([matrix(actor) for _, actor in products]))
        if len(recent) != window:
            continue
        trajectory = np.asarray(recent)
        last = trajectory[-1]
        translations = np.linalg.norm(trajectory[..., :3, 3] - last[:, :3, 3], axis=2)
        angles = Rotation.from_matrix(
            (trajectory[..., :3, :3] @ last[:, :3, :3].swapaxes(-1, -2)).reshape(-1, 3, 3)
        ).magnitude()
        _, i = np.unravel_index(int(np.argmax(translations)), translations.shape)
        record = dict(command=tick, actor=products[i][0], peak_translation_m=float(translations.max()),
                      peak_rotation_deg=float(np.rad2deg(angles.max())))
        if not peaks or tick % 12 == 0:
            peaks.append(record)
        # Test a much tighter tolerance than the recovery collision brake.
        if record["peak_translation_m"] <= .00025 and record["peak_rotation_deg"] <= .25:
            return dict(status="quiet_stock_baseline_verified", window=window, final=record, history=peaks)
    return dict(status="stock_not_quiet", window=window, final=record, history=peaks)


def separating_mesh_load(previous_hits, hits, previous_overlap, overlap, pad_pairs):
    """Track each original part instead of the collision library's deepest feature."""
    if any(pair not in pad_pairs or not np.isfinite(depth) or not 0. <= depth <= .003
           for pair, depth in hits.items()):
        raise Rejected("opening hits a non-pad or exceeds the original contact-depth ceiling")
    if previous_hits is not None and not hits.keys() <= previous_hits.keys():
        raise Rejected("opening adds or regains a contact")
    retained = {}
    if previous_overlap is not None and overlap.keys() != previous_overlap.keys():
        raise Rejected("collision-part identity changed within a sweep")
    for finger, values in overlap.items():
        if any(not np.isfinite(r["value"]) or r["value"] < 0. for r in values):
            raise Rejected("indeterminate collision-part overlap")
        if previous_overlap is None:
            retained[finger] = values
            continue
        retained[finger] = []
        for before, after in zip(previous_overlap[finger], values, strict=True):
            if before["metric"] != after["metric"]:
                raise Rejected("collision-part overlap metric changed within a sweep")
            if after["value"] > before["value"] + (1.e-6 if before["value"] <= 1.e-6 else .0001):
                raise Rejected("opening increases or regains collision-part overlap")
            retained[finger].append(dict(metric=before["metric"], value=min(before["value"], after["value"])))
    return hits.copy(), retained


def check_live_opening(checker, observed, live, latched, physical_opening, open_end, retreat, evidence, *,
                       offsets=None, area_metric=False):
    """Require a bilateral witness and monotonic clearance for every plausible pose."""
    target = checker.label
    pads = {tuple(sorted((name, target))) for name in FINGERS}
    evidence["pose_trials"] = []
    arm = checker.indices
    evidence["requested_arm_error_rad"] = float(np.max(abs(live[arm] - latched)))
    evidence["checked_samples"] = 0
    evidence["uses_part_overlap_geometry"] = area_metric
    if area_metric:
        from wine_release_bias29 import finger_overlap_metrics, part_vertices
    if area_metric or offsets is not None:
        original_samples = np.arange(len(physical_opening))
        between = np.linspace(0., original_samples[-1], 2 * len(original_samples) - 1)
    if offsets is not None:
        offsets = np.asarray(offsets, dtype=float)
        if (offsets.shape != (len(physical_opening), 7) or not np.isfinite(offsets).all()
                or np.max(abs(offsets[[0, -1]])) > 1.e-10):
            raise ValueError("wrist bias must begin and end on the original opening pose")
        offsets = np.stack([np.interp(between, original_samples, row) for row in offsets.T], axis=1)
    if area_metric or offsets is not None:
        physical_opening = np.stack([np.interp(between, original_samples, row)
                                     for row in np.asarray(physical_opening).T], axis=1)
    if area_metric:
        initial = []
        for dx, dy in ((x, y) for x in (-.001, 0., .001) for y in (-.001, 0., .001)):
            pose = observed.copy()
            pose[:2, 3] += [dx, dy]
            for fraction in (0., .5, 1.):
                q = live.copy()
                q[arm] += fraction * (latched - live[arm])
                q[checker.jaws] = np.minimum(open_end, q[checker.jaws])
                checker.place(pose, q)
                found = contact_depths(checker.world)
                initial.append(dict(xy_m=[dx, dy], arm_fraction=fraction, bilateral=set(found) == pads))
        evidence["initial_contact_preflight"] = initial
        if not any(row["bilateral"] for row in initial):
            raise Rejected("no plausible RGB-D pose reproduces the measured bilateral contact")
    bilateral = 0
    for dx in (-.001, 0., .001):
        for dy in (-.001, 0., .001):
            pose = observed.copy()
            pose[:2, 3] += [dx, dy]
            row = dict(offset_xy_m=[dx, dy])
            evidence["pose_trials"].append(row)
            # The swept arm range includes the measured and still-latched arm targets.
            payload_parts = None
            for fraction in (0., .5, 1.):
                seed = live.copy()
                seed[arm] += fraction * (latched - live[arm])
                if offsets is not None:
                    require_arm_frames(checker, seed[arm], seed[arm] + offsets[1:], row.setdefault("shelf_frames", {}))
                previous = None
                previous_overlap = None
                for i, sample in enumerate(physical_opening):
                    q = seed.copy()
                    if offsets is not None:
                        q[arm] += offsets[i]
                    q[checker.jaws] = np.minimum(open_end, sample.mean() + live[checker.jaws] - physical_opening[0].mean())
                    if area_metric and i > 0:
                        # This hypothesis keeps the same grounded payload throughout the sweep.
                        checker.pp.robot.set_qpos(q, True)
                        checker.world.set_qpos_all(q[arm])
                    else:
                        checker.place(pose, q)
                    hits = contact_depths(checker.world)
                    evidence["checked_samples"] += 1
                    if i == 0:
                        row.setdefault("initial", []).append(dict(arm_fraction=fraction, contacts=[
                            dict(pair=list(pair), depth_m=float(depth)) for pair, depth in hits.items()]))
                        if set(hits) == pads:
                            bilateral += 1
                        # Physical hold verified both pads. An uncertain pose may predict only one.
                        # Seeding with depths still rejects unexpected, excessive, or regained contact.
                        if not area_metric:
                            previous = hits
                    try:
                        if area_metric:
                            if payload_parts is None:
                                payload_parts = part_vertices(checker.world.get_object(target))
                            overlap = finger_overlap_metrics(checker, payload_parts)
                            previous, previous_overlap = separating_mesh_load(previous, hits, previous_overlap, overlap, pads)
                        else:
                            previous = separating_pad_load(previous, hits, target)
                    except Rejected as exc:
                        row.update(rejected_sample=i, rejected_arm_fraction=fraction,
                                   rejection=str(exc),
                                   rejected_pairs=[dict(pair=list(pair), depth_m=float(depth)) for pair, depth in hits.items()])
                        if hasattr(checker, "pp"):
                            samples = []
                            for tick in sorted({0, max(0, i - 1), i}):
                                witness = seed.copy()
                                if offsets is not None:
                                    witness[arm] += offsets[tick]
                                jaw = physical_opening[tick]
                                witness[checker.jaws] = np.minimum(
                                    open_end, jaw.mean() + live[checker.jaws] - physical_opening[0].mean())
                                checker.place(pose, witness)
                                samples.append(contact_witnesses(checker, target, witness, tick))
                            row["rejected_contact_geometry"] = samples
                        raise
                if previous or (previous_overlap and any(
                        item["value"] > 1.e-6 for items in previous_overlap.values() for item in items)):
                    raise Rejected("an opening hypothesis leaves the target in contact at full width")
                verify_sweep(checker.world, seed[arm], retreat, {})
    evidence["bilateral_geometry_witnesses"] = bilateral
    if not bilateral:
        raise Rejected("no plausible RGB-D pose reproduces the measured bilateral contact")


def contact_witnesses(checker, target, joints, tick):
    from mplib.collision_detection.fcl import CollisionRequest

    model = checker.pp.pinocchio_model
    model.compute_forward_kinematics(joints)
    palm_from_plan = np.linalg.inv(model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
    records = []
    for pair in checker.world.check_collision(CollisionRequest(num_max_contacts=16, enable_contact=True)):
        if target not in (pair.link_name1, pair.link_name2):
            continue
        for point in pair.res.get_contacts():
            pos = np.asarray(point.pos, dtype=float)
            normal = np.asarray(point.normal, dtype=float)
            if pos.shape != (3,) or normal.shape != (3,) or not np.isfinite([pos, normal]).all():
                continue
            records.append(dict(pair=[pair.link_name1, pair.link_name2],
                                depth_m=float(point.penetration_depth),
                                palm_point_m=(palm_from_plan[:3, :3] @ pos + palm_from_plan[:3, 3]).tolist(),
                                palm_normal=(palm_from_plan[:3, :3] @ normal).tolist()))
    return dict(sample=tick, q_jaw_m=joints[checker.jaws].tolist(), contacts=records)


def aisle_staging_extension(checker, package, template, end, dt, outward, lift, yaw):
    """Extend the checked local exit into the aisle before switching to joint-space planning."""
    from screen_supported_roll_arm96 import bounded_local_ik

    arm = checker.indices
    seed = template.copy()
    seed[arm] = end
    fk = checker.pp.pinocchio_model

    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    start = palm(seed)
    basis = checker.scene.plan_from_slot[:3, :3]
    limits = np.asarray(checker.pp.joint_limits)
    nodes = [seed]
    checker.place(package, seed)
    for s in np.linspace(0., 1., 1 + int(np.ceil(outward / .004)))[1:]:
        desired = start.copy()
        desired[:3, 3] += basis @ [0., -outward * s, lift * s**2]
        desired[:3, :3] = Rotation.from_rotvec(basis[:, 2] * np.deg2rad(yaw) * s).as_matrix() @ start[:3, :3]
        q, fit = bounded_local_ik(palm, desired, nodes[-1], arm, limits)
        if q is None or fit["position_error_m"] > .00020 or fit["angle_error_deg"] > .15:
            raise Rejected(f"aisle exit has no continuous IK at {outward*s*1000:.1f} mm")
        nodes.append(q)
    extension = np.vstack([time_guide_segment(q0, q1, arm, checker.jaws, dt)[:, arm]
                           for q0, q1 in zip(nodes[:-1], nodes[1:])])
    require_arm_frames(checker, end, extension, {})
    verify_sweep(checker.world, end, extension, {})
    return extension


def ground_approach(checker, package, live, retreat, opening_m, dt, evidence):
    """Link the measured dataset start to the reverse empty-hand retreat."""
    arm = checker.indices
    start = live[arm].copy()
    reversed_path = retreat[-2::-1]
    if len(reversed_path) < 2:
        raise Rejected("missing the reviewed open-hand entry corridor")
    if np.max(abs(live[checker.jaws] - opening_m)) > .0008:
        raise Rejected("open jaw differs from the reviewed empty-hand corridor")
    planned = None
    evidence["staging_attempts"] = []
    for outward, lift, yaw in ((0., 0., 0.), (.028, .010, 0.), (.038, .010, -8.),
                               (.050, .018, -12.), (.040, -.006, 8.)):
        entry = dict(outward_m=outward, lift_m=lift, yaw_deg=yaw)
        evidence["staging_attempts"].append(entry)
        staging = retreat
        if outward:
            try:
                extension = aisle_staging_extension(checker, package, live, retreat[-1], dt, outward, lift, yaw)
                staging = np.vstack((retreat, extension))
                entry["checked_extension_commands"] = len(extension)
            except Rejected as exc:
                entry["reason"] = str(exc)
                continue
        preferred = live.copy()
        preferred[arm] = staging[-1]
        checker.place(package, live)
        candidate = checker.pp.plan_qpos([preferred], live.copy(), time_step=dt, planning_time=2.,
                                         rrt_range=.06, simplify=True)
        entry["connector_status"] = str(candidate.get("status"))
        if candidate.get("status") == "Success":
            planned = candidate
            reversed_path = staging[-2::-1]
            break
    if planned is None:
        raise Rejected("no exact collision-free connector to the reverse-retreat entry")
    nodes = np.vstack((start, np.asarray(planned["position"], dtype=float)))
    if nodes.ndim != 2 or nodes.shape[1] != 7 or not np.isfinite(nodes).all() or len(nodes) > 600:
        raise Rejected("planner returned an invalid staging connector")
    if np.max(abs(nodes[-1] - preferred[arm])) > .0003:
        raise Rejected("connector endpoint does not match the reviewed entry")
    nodes[-1] = preferred[arm]
    period = np.arange(len(nodes), dtype=float)
    for scale in (3, 4, 5, 6, 8):
        n = int(scale * (len(nodes) - 1))
        if n > 1500:
            break
        t = np.linspace(0., period[-1], n + 1)
        connector = np.stack([np.interp(t, period, row) for row in nodes.T], axis=1)
        padded = np.vstack((connector[:1], connector, connector[-1:]))
        speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
        acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
        if speed <= .23 and acceleration <= .75:
            break
    else:
        n = 1501
    if n > 1500:
        raise Rejected("connector cannot meet the approach dynamics within the trial budget")
    # The reversed local retreat must include the actual settled grasp endpoint.
    trail = np.vstack((connector[1:], reversed_path))
    evidence.update(connector_commands=n, local_insert_commands=len(reversed_path), peak_velocity_rad_s=speed,
                    peak_acceleration_rad_s2=acceleration)

    def screen(path, audit, priority=None):
        require_arm_frames(checker, start, path, audit)
        paced = np.vstack((start, start, path, path[-1]))
        if np.max(abs(np.diff(paced, axis=0))) / dt > .24 or (
                np.max(abs(np.diff(paced, n=2, axis=0))) / dt**2 > .85):
            raise Rejected("complete empty entry would exceed the original slowed route limits")
        audit["checked"] = []
        shifts = [(0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)]
        if priority in shifts:
            shifts.remove(priority)
            shifts.insert(0, priority)
        for dx, dy in shifts:
            pose = package.copy()
            pose[:2, 3] += [dx, dy]
            for jaws in (live[checker.jaws], np.repeat(opening_m, 2)):
                q = live.copy()
                q[checker.jaws] = jaws
                checker.place(pose, q)
                static = contact_depths(checker.world)
                if any(not (checker.label in pair and any("mixed_shelf" in x for x in pair)
                            and depth <= .0004) for pair, depth in static.items()):
                    raise Rejected("empty-hand entry begins in contact")
                report = dict(pose_shift_m=[dx, dy], jaw_positions_m=jaws.tolist())
                audit["checked"].append(report)
                verify_sweep(checker.world, start, path, static, persistent_support=static, evidence=report)

    try:
        screen(trail, evidence)
        return trail
    except Rejected:
        checked = evidence.get("checked", [])
        failed = checked[-1].get("failure") if checked else None
        if (not failed or failed["reason"] != "new_contact" or checker.label not in failed["pair"]
                or "l_gripper_finger_link" not in failed["pair"] or failed["depth_m"] > .00020):
            raise
        at = failed["sample"] // 2
        failed_shift = tuple(checked[-1]["pose_shift_m"])
        if at - n < 24 or len(trail) - at < 25:
            raise Rejected("empty-entry contact is too close to a fixed endpoint for a local bend")
    edge = package.copy()
    edge[:2, 3] += failed_shift
    checker.place(edge, live)
    limited = []
    for i in range(n, len(trail)):
        q0 = start if i == 0 else trail[i - 1]
        for u in (0.5, 1.):
            checker.world.set_qpos_all(q0 + u * (trail[i] - q0))
            if any(checker.label in pair and "l_gripper_finger_link" in pair
                   for pair in contact_depths(checker.world)):
                limited.append(i)
                break
    if not limited:
        raise Rejected("could not reproduce the local left-finger restriction")
    sections = []
    for i in limited:
        if not sections or i - sections[-1][-1] > 20:
            sections.append([i, i])
        else:
            sections[-1][1] = i
    windows = [(first, last, max(n, first - 30), min(len(trail) - 1, last + 48)) for first, last in sections]
    evidence["left_finger_restriction"] = dict(waypoints=len(limited), sections=windows)
    if any(first - lo < 16 or hi - last < 18 for first, last, lo, hi in windows):
        raise Rejected("a left-finger interval overlaps a fixed route boundary")
    evidence["local_detours"] = []
    for x, z in ((.0010, 0.), (.0015, 0.), (.0010, .00060), (.00175, .00040)):
        row = dict(x_m=x, z_m=z, contact_sections=sections)
        evidence["local_detours"].append(row)
        amended = trail.copy()
        direction = checker.scene.plan_from_slot[:3, :3] @ [x, 0., z]
        saved = checker.start.copy()
        try:
            for i in range(windows[0][2] + 1, windows[-1][3]):
                u = max(0., *(min(1., (i - lo) / (first - lo), (hi - i) / (hi - last))
                              for first, last, lo, hi in windows))
                if u == 0.:
                    continue
                amplitude = u**3 * (10. + u * (-15. + 6. * u))
                checker.start = live.copy()
                checker.start[arm] = trail[i]
                amended[i] += solve_palm_translation(checker, amplitude * direction, joint_step_max=.010)
            screen(amended, row, priority=failed_shift)
            row["status"] = "checked"
            return amended
        except Rejected as exc:
            row.update(status="rejected", reason=str(exc))
        finally:
            checker.start = saved
    raise Rejected("no small local detour clears the measured empty-hand approach")


def retime_entry_by_joint_motion(nodes, dt, max_step=.00145, max_acceleration=.50):
    """Spend more control cycles on large joint increments without inserting hard holds."""
    delta = np.max(abs(np.diff(nodes, axis=0)), axis=1)
    durations = np.maximum(1., delta / max_step)
    for _ in range(8):
        clock = np.r_[0., np.cumsum(durations)]
        if clock[-1] > 4800:
            raise Rejected("continuous retiming exceeds its route budget")
        ticks = np.linspace(0., clock[-1], int(np.ceil(clock[-1])) + 1)
        paced = np.column_stack([np.interp(ticks, clock, col) for col in nodes.T])
        speed = np.max(abs(np.diff(paced, axis=0)), axis=1)
        accel = np.max(abs(np.diff(np.vstack((paced[0], paced, paced[-1])), n=2, axis=0)), axis=1) / dt**2
        if speed.max() <= max_step * (1. + 1e-8) and accel.max() <= max_acceleration:
            return paced[1:]
        for at in ticks[accel > max_acceleration]:
            edge = np.searchsorted(clock, at, side="right") - 1
            durations[max(0, edge - 2):min(len(durations), edge + 3)] *= 1.15
    raise Rejected("no bounded time parameterization for the continuous entry")


def entry_local_clearance(checker, live, path, first, last, dt, width=.00065):
    lo, hi = first - 36, last + 36
    if not 0 <= lo < first <= last < hi < len(path) - 1:
        raise Rejected("refit would alter a fixed end of the approach")
    saved = checker.start.copy()
    amended = path.copy()
    direction = checker.scene.plan_from_slot[:3, 0] * width
    try:
        for i in range(lo + 1, hi):
            u = min(1., (i - lo) / (first - lo), (hi - i) / (hi - last))
            blend = u**3 * (10. - 15. * u + 6. * u**2)
            checker.start = live.copy()
            checker.start[checker.indices] = path[i]
            amended[i] += solve_palm_translation(checker, blend * direction, joint_step_max=.010)
    finally:
        checker.start = saved
    nodes = np.vstack((live[checker.indices], amended))
    padded = np.vstack((nodes[0], nodes, nodes[-1]))
    if (np.max(abs(np.diff(nodes, axis=0))) > .00145
            or np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 > .50):
        return retime_entry_by_joint_motion(nodes, dt)
    return amended


def review_slow_entry(checker, package, live, terminal, receipt, opening_m, dt, slowdown, evidence,
                      *, continuous_retime=False, local_refit=False, progress=None):
    arm = checker.indices
    start = live[arm].copy()
    original = np.asarray(receipt["exact_arm_commands_rad"], dtype=float)
    if (original.ndim != 2 or original.shape[1] != 7 or not 2 <= len(original) <= 1200
            or not np.isfinite(original).all() or np.max(abs(original[0] - start)) > .001
            or np.max(abs(original[-1] - terminal)) > .00030
            or np.max(abs(live[checker.jaws] - opening_m)) > .0008):
        raise Rejected("archived entry does not match the current station, terminal or jaw state")
    if not any(v.get("status") == "checked" and len(v.get("checked", [])) == 10
               and all(case.get("failure") is None and case.get("sampled") == case.get("probes")
                       for case in v["checked"]) for v in receipt["geometry"].get("local_detours", [])):
        raise Rejected("archived entry was not reviewed for all ten hypotheses")
    nodes = np.vstack((start, original))
    if continuous_retime:
        path = retime_entry_by_joint_motion(np.vstack((nodes, terminal)), dt)
    else:
        old = np.arange(len(nodes), dtype=float)
        new = np.linspace(0., old[-1], slowdown * len(original) + 1)[1:]
        path = np.column_stack([np.interp(new, old, col) for col in nodes.T])
    def screen(commands, report, stage):
        paced = np.vstack((start, start, commands, commands[-1]))
        v = float(np.max(abs(np.diff(paced, axis=0))) / dt)
        a = float(np.max(abs(np.diff(paced, n=2, axis=0))) / dt**2)
        report.update(slowdown=slowdown, continuous_retime=continuous_retime,
                      source_commands=len(original), commands=len(commands), velocity_rad_s=v,
                      acceleration_rad_s2=a, checked=[])
        if v > .13 or a > .50:
            raise Rejected("replayed entry does not meet the reduced motion limits")
        require_arm_frames(checker, start, commands, report)
        shifts = ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001))
        if local_refit:
            shifts = (shifts[3], *shifts[:3], shifts[4])
        # Recheck the new commands and their midpoints, including transitions across source vertices.
        for x, y in shifts:
            pose = package.copy()
            pose[:2, 3] += [x, y]
            for jaws in (live[checker.jaws], np.repeat(opening_m, 2)):
                q = live.copy()
                q[checker.jaws] = jaws
                checker.place(pose, q)
                static = contact_depths(checker.world)
                if any(not (checker.label in pair and any("mixed_shelf" in s for s in pair)
                            and depth <= .0004) for pair, depth in static.items()):
                    raise Rejected("the replay begins in unapproved contact")
                row = dict(pose_shift_m=[x, y], jaw_positions_m=jaws.tolist())
                report["checked"].append(row)
                try:
                    verify_sweep(checker.world, start, commands, static, persistent_support=static, evidence=row)
                finally:
                    if progress is not None:
                        progress(dict(stage=stage, commands=len(commands), audit=row))

    base = evidence.setdefault("before_clearance_refit", {}) if local_refit else evidence
    try:
        screen(path, base, "before_clearance_refit" if local_refit else "retimed_entry")
    except Rejected:
        last = base.get("checked", [])[-1] if base.get("checked") else {}
        failure = last.get("failure")
        if (not local_refit or not failure or failure["reason"] != "new_contact"
                or last["pose_shift_m"] != [0., -.001]
                or set(failure["pair"]) != {checker.label, "l_gripper_finger_link"}
                or not 0. < failure["depth_m"] <= .00020):
            raise
    else:
        return path
    at = failure["sample"] // 2
    pose = package.copy()
    pose[1, 3] -= .001
    q = live.copy()
    q[checker.jaws] = last["jaw_positions_m"]
    checker.place(pose, q)
    touches = []
    for i in range(max(1, at - 90), min(len(path), at + 91)):
        for arm_q in ((path[i - 1] + path[i]) / 2., path[i]):
            checker.world.set_qpos_all(arm_q)
            if tuple(sorted(failure["pair"])) in contact_depths(checker.world):
                touches.append(i)
                break
    if not touches or at not in touches or touches[-1] - touches[0] > 130:
        raise Rejected("the archived failure does not reproduce as a bounded local clearance interval")
    evidence["clearance_refit"] = dict(first=touches[0], last=touches[-1], blocked_samples=len(touches),
                                       shift_m=.00065)
    amended = entry_local_clearance(checker, live, path, touches[0], touches[-1], dt)
    screen(amended, evidence, "clearance_refit")
    return amended


def entry_pause_acceleration(previous, current, following, dt):
    """Peak discrete acceleration at a hold inserted into the certified command stream."""
    return float(max(np.max(abs(current - previous)), np.max(abs(following - current))) / dt**2)


def checked_trigger_prefix(checker, package, live, terminal, receipt, opening, dt, evidence, progress):
    audit = receipt["geometry"]
    q = np.asarray(receipt["exact_arm_commands_rad"], dtype=float)
    start = live[checker.indices]
    if (q.shape != (1781, 7) or not np.isfinite(q).all()
            or np.max(abs(q[0] - start)) > .001
            or not np.allclose(q[-1], terminal, atol=.000001, rtol=0.)
            or np.max(abs(live[checker.jaws] - opening)) > .0008
            or audit.get("clearance_refit", {}).get("first") != 1064):
        raise Rejected("trigger audit requires the exact clearance route and matching live station")
    archive = audit["checked"]
    if len(archive) != 10 or any(r["failure"] or r["sampled"] != 2 * len(q) for r in archive):
        raise Rejected("trigger audit source lacks complete coverage")
    path = q[:845]
    if (np.max(abs(np.diff(np.vstack((start, path)), axis=0))) > .00145 + 1e-8
            or np.max(abs(np.diff(np.vstack((start, start, path)), n=2, axis=0))) / dt**2 > .50):
        raise Rejected("trigger prefix exceeds the certified dynamics")
    require_arm_frames(checker, start, path, evidence)
    evidence.update(commands=len(path), trigger_audit_only=True, checked=[])
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        pose = package.copy()
        pose[:2, 3] += [dx, dy]
        for jaws in (live[checker.jaws], np.repeat(opening, 2)):
            joints = live.copy()
            joints[checker.jaws] = jaws
            checker.place(pose, joints)
            static = contact_depths(checker.world)
            if any(not (checker.label in pair and any("mixed_shelf" in s for s in pair)
                        and depth <= .0004) for pair, depth in static.items()):
                raise Rejected("trigger prefix begins in unapproved contact")
            row = dict(pose_shift_m=[dx, dy], jaw_positions_m=jaws.tolist())
            evidence["checked"].append(row)
            try:
                verify_sweep(checker.world, start, path, static, persistent_support=static, evidence=row)
            finally:
                progress(dict(stage="trigger_prefix", commands=len(path), audit=row))
    return path


def trigger_geometry(components, links):
    from dsynth.planning.utils import SapienPlanningWorldV2
    from cherry_contact_audit29 import pair_gap

    fcl = {name: SapienPlanningWorldV2.convert_physx_component(comp) for name, comp in components.items()}
    arm = {name: SapienPlanningWorldV2.convert_physx_component(comp) for name, comp in links.items()}
    identity = np.eye(4)
    if any(obj is None for obj in fcl.values()):
        raise ValueError("a watched bottle is missing its physical collision hull")
    return dict(front_to_second=pair_gap(fcl["front"], fcl["second"], identity),
                links_to_front={name: pair_gap(obj, fcl["front"], identity)
                                for name, obj in arm.items() if obj is not None})


def grounded_loaded_lift(checker, package, live, latched, dt, report, *, rise=.003):
    """Check a short pickup and its exact reverse with the visual bottle attached."""
    arm = checker.indices
    saved = checker.start.copy()
    seed = live.copy()
    full = [seed]
    # Keep the orientation and both measured jaw positions fixed.
    world_up = checker.scene.plan_from_slot[:3, 2]
    try:
        for _ in range(12):
            checker.start = full[-1].copy()
            q = full[-1].copy()
            q[arm] += solve_palm_translation(checker, world_up * rise / 12., joint_step_max=.020)
            full.append(q)
        path = np.vstack([time_guide_segment(a, b, arm, checker.jaws, dt)[:, arm]
                          for a, b in zip(full[:-1], full[1:])])
        report.update(lift_geometry=[], measured_start_arm_rad=seed[arm].tolist(),
                      prior_command_arm_rad=latched.tolist())
        starts = (seed[arm], latched)
        # Test the same relative lift from both the measured and prior commanded pose.
        require_arm_frames(checker, starts[0], path, report)
        require_arm_frames(checker, starts[1], path + (latched - seed[arm]),
                           report.setdefault("prior_command_envelope", {}))
        for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
            pose = package.copy()
            pose[:2, 3] += [dx, dy]
            for arm_start in starts:
                start = seed.copy()
                start[arm] = arm_start
                screening_path = path + (arm_start - seed[arm])
                checker.place(pose, start, attach=True)
                initial = contact_depths(checker.world)
                if any(not (checker.label in pair and any("mixed_shelf" in k for k in pair)
                            and depth <= .0004) for pair, depth in initial.items()):
                    raise Rejected("loaded lift begins in a non-support collision")
                checked = dict(xy_m=[dx, dy], start_arm_rad=start[arm].tolist())
                report["lift_geometry"].append(checked)
                verify_sweep(checker.world, arm_start, screening_path, initial, evidence=checked)
        return path
    finally:
        checker.start = saved
        checker.place(package, saved)


def preload_geometry(checker, package, measured, total_mm):
    """Screen only the small added jaw motion before the free-lift proof."""
    pad_pairs = {tuple(sorted((name, checker.label))) for name in FINGERS}
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        pose = package.copy()
        pose[:2, 3] += [dx, dy]
        for travel in np.linspace(0., total_mm / 1000., 9):
            q = measured.copy()
            q[checker.jaws] -= travel
            checker.place(pose, q)
            hits = contact_depths(checker.world)
            if any(pair not in pad_pairs or not 0. <= depth <= .003 for pair, depth in hits.items()):
                raise Rejected("small lift-preload adjustment would contact something outside the two pads")


def phase(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published, row,
          aisle_offset_m, control, wait_stock, support_plane, contact_envelope, lean_y, continuous_entry, area_metric,
          entry_receipt, entry_slowdown, lift_roundtrip, tracking_wait, entry_continuous_retime, entry_local_refit,
          passive_hold_commands, trigger_audit, passive_wake, awake_yaw_deg, awake_pitch_deg, reference_wake):
    from sapien import Pose
    from sapien.physx import PhysxRigidDynamicComponent

    result = dict(status="grounded_fixture_not_admitted", staged_fixture=True, recovery_success=False,
                  closure_commands=0, release_commands=0, retreat_commands=0, standing_substeps=0,
                  simulated_initialization_count=0, control=control)
    if wait_stock:
        result["stock_quiet_gate"] = wait_for_stock_rest(hold)
        if result["stock_quiet_gate"]["status"] != "quiet_stock_baseline_verified":
            return dict(result, reason="the unchanged full shelf did not settle within the baseline budget")
    frame = matrix(shelf)
    anchor = np.asarray(row["landing_pose_shelf"], dtype=float)
    original_anchor = anchor.copy()
    lower = np.asarray(row["lowering_arm_rad"][-1], dtype=float)
    jaws = np.asarray(row["release"]["opening_jaws_m"], dtype=float)
    retreat = np.asarray(row["retreat_arm_rad"], dtype=float)
    inverse = np.linalg.inv(frame)
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    if lean_y:
        bottle_body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
        chunks = []
        for shape in bottle_body.collision_shapes:
            vertices = np.asarray(shape.vertices) * np.asarray(shape.scale)
            local = shape.local_pose.to_transformation_matrix()
            chunks.append(vertices @ local[:3, :3].T + local[:3, 3])
        anchor[:3, :3] = Rotation.from_euler("y", lean_y, degrees=True).as_matrix() @ anchor[:3, :3]
        if awake_pitch_deg:
            anchor[:3, :3] = Rotation.from_euler("x", awake_pitch_deg, degrees=True).as_matrix() @ anchor[:3, :3]
            result["passive_awake_aisle_pitch_deg"] = awake_pitch_deg
        if awake_yaw_deg is not None:
            anchor[:3, :3] = anchor[:3, :3] @ Rotation.from_euler("z", awake_yaw_deg, degrees=True).as_matrix()
            result["passive_awake_yaw_deg"] = awake_yaw_deg
        anchor[2, 3] = cell.floor + .00015 - float((np.vstack(chunks) @ anchor[2, :3]).min())
        result["initial_lean_y_deg"] = lean_y
    result["fixture_aisle_offset_m"] = aisle_offset_m
    if aisle_offset_m:
        if control != "bottle":
            saved = checker.start.copy()
            resolved = []
            try:
                for arm in np.vstack((lower, retreat)):
                    checker.start = saved.copy()
                    checker.start[checker.indices] = arm
                    n = int(np.ceil(aisle_offset_m / .0005))
                    delta = checker.scene.plan_from_slot[:3, :3] @ [0., -aisle_offset_m / n, 0.]
                    for _ in range(n):
                        checker.start[checker.indices] += solve_palm_translation(checker, delta, joint_step_max=.025)
                    resolved.append(checker.start[checker.indices].copy())
            except Rejected as exc:
                return dict(result, reason=str(exc))
            finally:
                checker.start = saved
            lower, retreat = resolved[0], np.asarray(resolved[1:])
        anchor[1, 3] -= aisle_offset_m
        original_anchor[1, 3] -= aisle_offset_m
    if aisle_offset_m > .008:
        import trimesh
        from wine_deck_support29 import footprint

        body_hull = trimesh.points.PointCloud(np.vstack(chunks)).convex_hull
        com = np.asarray(bottle_body.cmass_local_pose.p, dtype=float)[None, :]
        candidate_rechecks = []
        for dx, dy in ((0., 0.), (.001, 0.), (-.001, 0.), (0., .001), (0., -.001)):
            site = anchor.copy()
            site[:2, 3] += [dx, dy]
            report = footprint(body_hull, site, cell.front, cell.floor, .0006, com)
            candidate_rechecks.append(dict(xy_variation_m=[dx, dy], **report))
        result["candidate_deck_footprint"] = candidate_rechecks
        if any(r["status"] != "support_projected" or r["com_margin_m"][0] is None
               or r["com_margin_m"][0] < .002 for r in candidate_rechecks):
            return dict(result, reason="awake landing screen requires a 2 mm deck support margin in every hypothesis")
    if lean_y and control == "execute":
        saved = checker.start.copy()
        shifted = []
        # Apply the same rigid pose correction to the jaw and withdrawal poses.
        transform = (checker.scene.plan_from_slot @ anchor @ np.linalg.inv(
            checker.scene.plan_from_slot @ original_anchor))
        angle = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
        fk = checker.pp.pinocchio_model
        try:
            for arm in np.vstack((lower, retreat)):
                checker.start = saved.copy()
                checker.start[checker.indices] = arm
                fk.compute_forward_kinematics(checker.start)
                palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
                delta = (transform @ palm)[:3, 3] - palm[:3, 3]
                shifted.append(arm + solve_palm_translation(checker, delta, joint_step_max=.015, delta_rotation=angle))
        except Rejected as exc:
            return dict(result, reason=str(exc))
        finally:
            checker.start = saved
        lower, retreat = shifted[0], np.asarray(shifted[1:])
    seed = checker.start.copy()
    seed[checker.indices], seed[checker.jaws] = lower, jaws[0]
    opened = seed.copy()
    opened[checker.jaws] = jaws[-1].mean()
    qpath = [opened.copy()]
    for goal in retreat:
        end = opened.copy()
        end[checker.indices] = goal
        qpath.extend(time_guide_segment(qpath[-1], end, checker.indices, checker.jaws, float(hold.env.control_timestep)))
    commands = np.asarray(qpath)[1:, checker.indices]
    dt = float(hold.env.control_timestep)
    # The fixture's original opening is re-timed for the coupled physical jaw.
    opening = np.linspace(jaws[0], jaws[-1], 1 + int(np.ceil(np.max(jaws[-1] - jaws[0]) / (.0016 * dt))))
    prior_pose = inverse @ matrix(target)
    passive = control != "execute"
    stage_bottle = control in ("both", "bottle", "execute")
    stage_arm = control in ("both", "arm", "execute") and not continuous_entry
    try:
        if control == "untouched":
            pass
        elif passive:
            settled_pose = anchor if stage_bottle else prior_pose
            opened_pose = opened if stage_arm else checker.start
            checker.place(settled_pose, opened_pose)
            conflicts = contact_depths(checker.world)
            bad = [list(pair) for pair, depth in conflicts.items() if (
                not (checker.label in pair and any("mixed_shelf" in x for x in pair) and depth <= .0004))]
            result["passive_initial_geometry"] = [dict(pair=list(pair), depth_m=float(depth))
                                                   for pair, depth in conflicts.items()]
            if bad:
                raise Rejected(f"conflict in the passive fixture: {bad}")
            require_arm_frames(checker, opened_pose[checker.indices], [opened_pose[checker.indices]], result)
        else:
            for point in opening:
                grip_command(point)
            require_arm_frames(checker, lower, commands, result)
            for dx, dy in ((0., 0.), (.001, 0.), (-.001, 0.), (0., .001), (0., -.001)):
                pose = anchor.copy()
                pose[:2, 3] += [dx, dy]
                previous = None
                for jaw in opening:
                    q = seed.copy()
                    q[checker.jaws] = jaw.mean()
                    checker.place(pose, q)
                    previous = separating_pad_load(previous, contact_depths(checker.world), checker.label)
                if previous:
                    raise Rejected("the virtual fingers remain in contact after opening")
                verify_sweep(checker.world, lower, commands, {})
    except Rejected as exc:
        return dict(result, reason=str(exc))

    # Only the explicitly staged beginning is set directly. The bottle is dynamic throughout the test.
    env = hold.env
    body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    if body is None or body.kinematic:
        raise ValueError("fixture requires the original dynamic bottle")
    others = [(name, item, matrix(item)[:3, 3]) for name, item in env.actors["products"].items()
              if item is not target]
    stock = {name for _, item, _ in others for name in entity_names(item)}
    target_names = entity_names(target)
    stock_before = scene_contacts(env)
    world = frame @ anchor
    quaternion = Rotation.from_matrix(world[:3, :3]).as_quat()[[3, 0, 1, 2]]
    qpos = as_array(hold.robot.get_qpos()).copy()
    qpos[0, hold.indices[4:11]], qpos[0, hold.indices[11:13]] = lower, jaws[-1].mean()
    if stage_arm:
        hold.robot.set_qpos(qpos)
        hold.robot.set_qvel(np.zeros_like(qpos))
        env.agent.controller.reset()
    if stage_bottle:
        body.entity.set_pose(Pose(world[:3, 3], quaternion))
        body.set_linear_velocity(np.zeros(3, dtype=np.float32))
        body.set_angular_velocity(np.zeros(3, dtype=np.float32))
    result["simulated_initialization_count"] = int(stage_arm or stage_bottle)
    result["staged_arm"] = stage_arm
    result["staged_bottle"] = stage_bottle
    if reference_wake:
        result["unmodified_nominal_bottle_pose_shelf"] = prior_pose.tolist()
    expected = anchor if stage_bottle else prior_pose
    deck = entity_names(shelf)
    robot = {name for link in hold.robot.get_links() for name in entity_names(link)}
    fingers = {"l_gripper_finger_link", "r_gripper_finger_link"}
    physical = dict(bilateral_run=0, deck_run=0, unassisted_run=0, max_neighbor_m=0., peak_finger_impulse_ns=0.)
    history = deque(maxlen=90)
    substep = 0
    previous_callback = env._after_simulation_step
    phase_name = "settling"
    release_initial_load = None
    release_overload_ticks = 0
    release_clear = False
    last_finger_load = {}
    lift_state = None
    palm_link = next(link for link in hold.robot.get_links() if link.name == "gripper_link")
    audit_trace, audit_errors = [], []
    awake_probe = awake_yaw_deg is not None or reference_wake
    if trigger_audit or passive_wake or awake_probe:
        from cola_near_contact_audit96 import pair_points, rigid_readback
        root = next(n[:-1] for n, actor in env.actors["products"].items() if actor is target
                    and n.endswith("CocaColaPETProxy:0:1:0:0"))
        audit_bottles = {role: env.actors["products"][root + str(index)]
                         for index, role in enumerate(("front", "second", "third"))}
        audit_bodies = {role: actor._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                        for role, actor in audit_bottles.items()}
        audit_links = {link.name: link._objs[0] for link in hold.robot.get_links()
                       if link.name in (fingers | {"gripper_link", "wrist_roll_link", "wrist_flex_link", "forearm_roll_link"})}
        watched_bottles = set().union(*(entity_names(actor) for actor in audit_bottles.values()))

    def monitor():
        nonlocal substep, last_finger_load, release_overload_ticks, release_clear
        previous_callback()
        substep += 1
        p = inverse @ matrix(target)
        observations = []
        for name, item, origin in others:
            delta = inverse[:3, :3] @ (matrix(item)[:3, 3] - origin)
            observations.append((float(np.linalg.norm(delta)), name, delta, entity_names(item)))
        distance, name, delta, observed_names = max(observations, key=lambda r: r[0])
        if distance > physical["max_neighbor_m"]:
            physical.update(max_neighbor_m=distance, max_neighbor_actor=name, max_neighbor_substep=substep,
                            max_neighbor_delta_shelf_m=delta.tolist())
        contacts = scene_contacts(env)
        trace_command = (result.get("approach_commands", 0) if phase_name == "empty_entry"
                         else result.get("passive_hold_commands", 0) if phase_name == "passive_hold_control" else 0)
        if ((trigger_audit or passive_wake) and trace_command >= 824
                or awake_probe and 1 <= trace_command <= 48):
            try:
                audit_row = dict(substep=substep, command=trace_command,
                                 joint_readback=hold.joints_now().tolist(),
                                 bottle_pose_shelf={k: (inverse @ matrix(a)).tolist() for k, a in audit_bottles.items()},
                                 dynamics={k: rigid_readback(a) for k, a in audit_bodies.items()},
                                 contacts=[row for c in env.scene.get_contacts()
                                           if (row := pair_points(c, watched_bottles, deck, robot)) is not None])
                audit_trace.append(audit_row)
                target_near_stock = any(set(pair) & target_names and set(pair) & stock for pair in contacts)
                if trace_command in (824, 832, 838) or target_near_stock:
                    if trace_command != 824 or not any("shape_gaps" in r for r in audit_trace[:-1]):
                        audit_row["shape_gaps"] = trigger_geometry(audit_bodies, audit_links)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                audit_errors.append(dict(substep=substep, issue=str(exc)))
        watched = observed_names | target_names
        points = []
        for pair in env.scene.get_contacts():
            names = tuple(sorted(getattr(body, "entity", body).name for body in pair.bodies))
            separations = [float(pt.separation) for pt in pair.points if np.isfinite(pt.separation)]
            if set(names) & watched and names in contacts:
                points.append(dict(pair=names, impulse_ns=contacts[names], initial_impulse_ns=stock_before.get(names),
                                   min_separation_m=min(separations) if separations else None))
        history.append(dict(substep=substep, phase=phase_name, displaced_actor=name,
                            displacement_shelf_m=delta.tolist(), max_neighbor_m=distance, contacts=points,
                            target_pose_shelf=p.tolist()))
        touches, supported = set(), False
        loads = {}
        for pair, impulse in contacts.items():
            names = set(pair)
            if names & robot and names & (target_names | deck | stock):
                if not (names & target_names and names & fingers and phase_name in
                        ("closing", "preload", "loaded_up", "loaded_down", "release")):
                    raise Rejected(f"unexpected robot contact: {pair}")
                touches.update(names & fingers)
                for finger in names & fingers:
                    loads[finger] = max(loads.get(finger, 0.), impulse)
                physical["peak_finger_impulse_ns"] = max(impulse, physical["peak_finger_impulse_ns"])
                if impulse > .045:
                    raise Rejected("staged fixture exceeds the original finger impulse ceiling")
            if names & target_names:
                if names & stock and not (
                        not (stage_bottle or reference_wake) and pair in stock_before
                        and impulse <= stock_before[pair] + .004):
                    raise Rejected(f"bottle contacts another product: {pair}")
                supported |= bool(names & deck)
        physical["bilateral_run"] = physical["bilateral_run"] + 1 if touches == fingers else 0
        physical["deck_run"] = physical["deck_run"] + 1 if supported else 0
        physical["unassisted_run"] = physical["unassisted_run"] + 1 if supported and not touches else 0
        if area_metric and phase_name == "release":
            if not supported:
                raise Rejected("target lost physical deck support during opening")
            if release_clear and touches:
                raise Rejected("a released finger touches the target again")
            release_clear |= physical["unassisted_run"] >= 20
            excessive = any(impulse > release_initial_load[finger] + .004 for finger, impulse in loads.items())
            release_overload_ticks = release_overload_ticks + 1 if excessive else 0
            if release_overload_ticks >= 2:
                raise Rejected("finger load increased during opening")
        last_finger_load = loads
        if phase_name in ("loaded_up", "loaded_down"):
            trial = result["loaded_roundtrip"]
            force = {finger: load / float(env.scene.timestep) for finger, load in loads.items()}
            if touches != fingers or min(force.values()) < .35 or max(force.values()) > 1.5:
                trial["last_finger_force_n"] = force
                raise Rejected("attached pickup lost the original bilateral load window")
            relative = np.linalg.solve(matrix(palm_link), matrix(target))
            slip = float(np.linalg.norm(relative[:3, 3] - lift_state[:3, 3]))
            spin = float(np.rad2deg(Rotation.from_matrix(relative[:3, :3] @ lift_state[:3, :3].T).magnitude()))
            trial["peak_in_palm_slip_m"] = max(trial["peak_in_palm_slip_m"], slip)
            trial["peak_in_palm_rotation_deg"] = max(trial["peak_in_palm_rotation_deg"], spin)
            trial["peak_rise_m"] = max(trial["peak_rise_m"], float(p[2, 3] - expected[2, 3]))
            trial["floor_clear_run"] = 0 if supported else trial["floor_clear_run"] + 1
            if slip > .0012 or spin > 2. or np.linalg.norm(p[:2, 3] - expected[:2, 3]) > .0012:
                raise Rejected("loaded bottle slipped or rotated during the pickup and set-down trial")
        else:
            if reference_wake:
                rotation = Rotation.from_matrix(expected[:3, :3].T @ p[:3, :3]).magnitude()
                angle_outside = rotation > np.deg2rad(.7)
            else:
                angle_outside = p[2, 2] < np.cos(np.deg2rad(2.))
            if np.linalg.norm(p[:3, 3] - expected[:3, 3]) > .0012 or angle_outside:
                raise Rejected("bottle moved out of the grounded fixture envelope")
        if physical["max_neighbor_m"] > .0015:
            raise Rejected("neighbor movement exceeds 1.5 mm")

    def frame_step(arm, action):
        q = hold.joints_now()[4:11].copy()
        require_arm_frames(checker, q, [arm], {})
        hold.step(arm, action)
        actual = hold.joints_now()[4:11]
        require_arm_frames(checker, q, [actual], {})
        error = np.asarray(actual) - np.asarray(arm)
        worst = float(np.max(abs(error)))
        if worst > .005:
            result["tracking_stop"] = dict(phase=phase_name, commanded_arm_rad=np.asarray(arm).tolist(),
                                           actual_arm_rad=actual.tolist(), error_rad=error.tolist())
            raise Rejected("physical arm tracking left the rechecked path")
        return worst

    env._after_simulation_step = monitor
    try:
        for _ in range(48 if lean_y or reference_wake else 12):
            if stage_arm:
                frame_step(lower, grip_command(jaws[-1]))
            else:
                hold.step()
        if passive:
            passive_result = "passive_fixture_control_completed"
            if passive_hold_commands:
                phase_name = "passive_hold_control"
                result["passive_hold_commands"] = 0
                before_wake_substep = substep
                n = 48 if awake_probe else passive_hold_commands
                for _ in range(n):
                    result["passive_hold_commands"] += 1
                    should_wake = ((passive_wake and result["passive_hold_commands"] == 835)
                                   or (awake_probe and result["passive_hold_commands"] == 1))
                    if should_wake:
                        prior_dynamics = {k: rigid_readback(c) for k, c in audit_bodies.items()}
                        if not all(r["sleeping"] for r in prior_dynamics.values()):
                            raise Rejected("the wake control requires all three bottles asleep")
                        audit_bodies["front"].wake_up()
                        result["passive_wake"] = dict(command=result["passive_hold_commands"], actor="front", before=prior_dynamics,
                            after={k: rigid_readback(c) for k, c in audit_bodies.items()})
                    hold.step()
                if awake_probe:
                    end = list(history)[-20:]
                    xyz = np.array([s["target_pose_shelf"] for s in end])
                    drift = float(np.linalg.norm(xyz[:, :3, 3] - xyz[-1, :3, 3], axis=1).max())
                    tilt = float(np.rad2deg(np.arccos(np.clip(xyz[-1, 2, 2], -1., 1.))))
                    spin = float(np.rad2deg(Rotation.from_matrix(xyz[-1, :3, :3].T @ xyz[:, :3, :3])
                                          .magnitude().max()))
                    result["passive_awake_window"] = dict(substeps=substep - before_wake_substep,
                                                          final_tilt_deg=tilt, end_drift_m=drift, end_angle_drift_deg=spin)
                    if (substep - before_wake_substep < 240 or physical["unassisted_run"] < 240
                            or (not reference_wake and tilt > 2.) or drift > .00035 or spin > .25):
                        raise Rejected("awake landing did not finish a verified stable window")
                    if reference_wake:
                        passive_result = ("reference_awake_stable_but_outside_restore_tilt" if tilt > 2.
                                          else "reference_awake_stable")
            result.update(status=passive_result, substeps=substep)
            if lean_y:
                end = list(history)[-20:]
                xyz = np.array([s["target_pose_shelf"] for s in end])
                angular = Rotation.from_matrix(xyz[-1, :3, :3].T @ xyz[:, :3, :3]).magnitude()
                result["passive_standing_window"] = dict(
                    unassisted_substeps=physical["unassisted_run"],
                    tilt_deg=float(np.rad2deg(np.arccos(np.clip(xyz[-1, 2, 2], -1., 1.)))),
                    translation_m=float(np.linalg.norm(xyz[:, :3, 3] - xyz[-1, :3, 3], axis=1).max()),
                    angle_drift_deg=float(np.rad2deg(angular.max())),
                )
            return result
        if physical["unassisted_run"] < 20:
            raise Rejected("the opened staged fixture does not establish independent deck contact")
        if continuous_entry:
            views = sensor_views(env.get_obs(), inverse)
            observed, free = fit_grounded(views, nominal, model, anchor)
            fitted = supported_camera_fit(views, nominal, model, anchor, cell.floor)
            result.update(approach_commands=0, before_entry_depth=fitted, before_entry_free_fit=free)
            if len(fitted["views"]) != len(views) or fitted["plan_difference_xy_m"] > .002 or (
                    free["measured_tilt_deg"] > 2.):
                raise Rejected("the original-station RGB-D does not confirm the checked bottle placement")
            observed[:3, 3] = fitted["origin_shelf_m"]
            live = as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
            plan = result.setdefault("continuous_entry_geometry", {})
            # Preserve the exact reversed corridor and the final grasp joint state.
            forward_retreat = np.vstack((lower, commands))
            if entry_receipt is None:
                entry = ground_approach(checker, observed, live, forward_retreat, jaws[-1].mean(), dt, plan)
            else:
                def record_geometry(row):
                    with (out / "continuous_entry_geometry.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")

                if trigger_audit:
                    entry = checked_trigger_prefix(checker, observed, live, lower, entry_receipt, jaws[-1].mean(),
                                                   dt, plan, record_geometry)
                else:
                    entry = review_slow_entry(checker, observed, live, lower, entry_receipt, jaws[-1].mean(),
                                              dt, entry_slowdown, plan, continuous_retime=entry_continuous_retime,
                                              local_refit=entry_local_refit, progress=record_geometry)
            (out / "checked_continuous_entry.json").write_text(json.dumps(
                dict(geometry=plan, exact_arm_commands_rad=entry.tolist()), allow_nan=False) + "\n", encoding="utf-8")
            if not trigger_audit:
                entry = np.vstack((entry, lower))
            phase_name = "empty_entry"
            waits = result["entry_tracking_waits"] = []
            wait_count = 0
            for i, arm in enumerate(entry):
                result["approach_commands"] += 1
                error = frame_step(arm, grip_command(jaws[-1]))
                if tracking_wait and error >= .004:
                    last = {"waypoint": i, "initial_error_rad": error, "held_errors_rad": []}
                    waits.append(last)
                    previous = live[checker.indices] if i == 0 else entry[i - 1]
                    following = entry[min(i + 1, len(entry) - 1)]
                    last["pause_acceleration_rad_s2"] = entry_pause_acceleration(previous, arm, following, dt)
                    if last["pause_acceleration_rad_s2"] > .50:
                        raise Rejected("holding this waypoint would exceed the reviewed entry acceleration")
                    for _ in range(12):
                        if wait_count >= 120:
                            raise Rejected("continuous entry exceeded its tracking wait budget")
                        wait_count += 1
                        error = frame_step(arm, grip_command(jaws[-1]))
                        last["held_errors_rad"].append(error)
                        if error < .003:
                            break
                    else:
                        raise Rejected("arm tracking did not settle at a certified waypoint")
            if trigger_audit:
                result["status"] = "trigger_prefix_completed_without_contact"
                return result
            for _ in range(6):
                frame_step(lower, grip_command(jaws[-1]))
            if physical["unassisted_run"] < 20:
                raise Rejected("empty-hand entry ended without independent bottle support")
        phase_name = "closing"
        closing = np.linspace(jaws[-1], jaws[0], 1 + int(np.ceil(np.max(jaws[-1] - jaws[0]) / .00005)))
        for jaw in closing[1:]:
            result["closure_commands"] += 1
            frame_step(lower, grip_command(jaw))
            if physical["bilateral_run"] >= 20:
                break
        capture(env.get_obs(), out / "grounded_before_open.npz", include_right_head=True)
        if physical["bilateral_run"] < 20 or physical["deck_run"] < 20:
            raise Rejected("the staged pose did not physically establish both pad contacts and deck support")
        views = sensor_views(env.get_obs(), inverse)
        observed, visual = fit_grounded(views, nominal, model, anchor)
        result["before_open_rgbd"] = visual
        if support_plane:
            # The deck guard above must first observe sustained physical support.
            grounded = supported_camera_fit(views, nominal, model, anchor, cell.floor)
            result["before_open_grounded_rgbd"] = grounded
            if len(grounded["views"]) != len(views) or grounded["coverage"] < .90:
                raise Rejected("grounded RGB-D does not have qualified evidence in all three cameras")
            observed[:3, 3] = grounded["origin_shelf_m"]
        if np.linalg.norm(observed[:3, 3] - anchor[:3, 3]) > .002 or visual["measured_tilt_deg"] > 2.:
            raise Rejected("live RGB-D does not confirm the reviewed grounded pose")
        if lift_roundtrip:
            tr = result["loaded_roundtrip"] = dict(preload_commands=0, arm_commands=0,
                peak_in_palm_slip_m=0., peak_in_palm_rotation_deg=0., peak_rise_m=0., floor_clear_run=0,
                status="not_admitted")
            sim_dt = float(env.scene.timestep)

            def loaded():
                return set(last_finger_load) == fingers and all(.35 <= f / sim_dt <= 1.5 for f in last_finger_load.values())

            if not loaded():
                phase_name = "preload"
                prior = jaw.copy()
                preload_geometry(checker, observed, as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float), .12)
                for adjustment in (.00004, .00008, .00012):
                    jaw = prior - adjustment
                    for _ in range(6):
                        tr["preload_commands"] += 1
                        frame_step(lower, grip_command(jaw))
                    if loaded():
                        break
            tr["prelift_finger_force_n"] = {name: raw / sim_dt for name, raw in last_finger_load.items()}
            if not loaded():
                raise Rejected("bounded preload cannot establish the original minimum force on both fingers")
            post_preload = supported_camera_fit(sensor_views(env.get_obs(), inverse), nominal, model, anchor, cell.floor)
            result["prelift_grounded_rgbd"] = post_preload
            if len(post_preload["views"]) != len(views) or post_preload["coverage"] < .90 or (
                    np.linalg.norm(np.asarray(post_preload["origin_shelf_m"]) - anchor[:3, 3]) > .002):
                raise Rejected("post-preload RGB-D does not confirm the original support")
            observed[:3, 3] = post_preload["origin_shelf_m"]
            live = as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
            lift = grounded_loaded_lift(checker, observed, live, lower, dt, tr)
            lift_start = live[checker.indices].copy()
            lift_state = np.linalg.solve(matrix(palm_link), matrix(target))
            phase_name = "loaded_up"
            for arm in np.vstack((lift, np.repeat(lift[-1:], 8, axis=0))):
                tr["arm_commands"] += 1
                frame_step(arm, grip_command(jaw))
            tr["hover_floor_clear_substeps"] = tr["floor_clear_run"]
            if tr["floor_clear_run"] < 20 or tr["peak_rise_m"] < .0015:
                raise Rejected("three-millimetre pickup did not physically lift the bottle")
            capture(env.get_obs(), out / "grounded_loaded_hover.npz", include_right_head=True)
            phase_name = "loaded_down"
            for arm in np.vstack((lift[-2::-1], np.repeat(lift_start[None, :], 9, axis=0))):
                tr["arm_commands"] += 1
                frame_step(arm, grip_command(jaw))
            if physical["deck_run"] < 20:
                raise Rejected("return did not re-establish physical deck support")
            tr["status"] = "loaded_lift_and_setdown_verified"
            lower = lift_start
            views = sensor_views(env.get_obs(), inverse)
            observed, visual_return = fit_grounded(views, nominal, model, anchor)
            grounded_return = supported_camera_fit(views, nominal, model, anchor, cell.floor)
            result["before_open_after_loaded_motion"] = dict(visual=visual_return, supported=grounded_return)
            observed[:3, 3] = grounded_return["origin_shelf_m"]
            if (len(grounded_return["views"]) != len(views) or grounded_return["coverage"] < .90
                    or np.linalg.norm(observed[:3, 3] - anchor[:3, 3]) > .002 or visual_return["measured_tilt_deg"] > 2.):
                raise Rejected("new RGB-D did not confirm the grounded target after loaded movement")
        result["actual_jaws_before_open_m"] = hold.joints_now()[11:13].tolist()
        physical_opening = np.linspace(jaw, jaws[-1], 1 + int(np.ceil(np.max(jaws[-1] - jaw) / (.0016 * dt))))
        live = as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
        result["live_motion_reference"] = dict(measured_planner_joints=live.tolist(),
                                               arm_indices=np.asarray(checker.indices, dtype=int).tolist(),
                                               jaw_indices=list(checker.jaws), latched_arm_rad=lower.tolist(),
                                               first_jaw_target_m=physical_opening[0].tolist(),
                                               open_jaw_target_m=jaws[-1].tolist())
        if contact_envelope:
            check_live_opening(checker, observed, live, lower, physical_opening, jaws[-1].mean(), commands,
                               result.setdefault("live_opening_geometry", {}), area_metric=area_metric)
        else:
            previous = None
            for sample in physical_opening:
                q = live.copy()
                q[checker.jaws] = np.minimum(jaws[-1].mean(), sample.mean() + live[checker.jaws] - jaw.mean())
                checker.place(observed, q)
                previous = separating_pad_load(previous, contact_depths(checker.world), checker.label)
            if previous:
                raise Rejected("live measured grasp does not clear during the opening sweep")
            checker.place(observed, opened)
            verify_sweep(checker.world, live[checker.indices], commands, {})
        if area_metric:
            if set(last_finger_load) != fingers:
                raise Rejected("missing the bilateral physical preload before release")
            release_initial_load = last_finger_load.copy()
            result["release_initial_load_ns"] = release_initial_load
        phase_name = "release"
        for jaw in physical_opening[1:]:
            result["release_commands"] += 1
            frame_step(lower, grip_command(jaw))
        for _ in range(8):
            frame_step(lower, grip_command(jaws[-1]))
        if physical["unassisted_run"] < 20:
            raise Rejected("release did not establish sustained deck contact without the fingers")
        phase_name = "retreat"
        for command in commands:
            result["retreat_commands"] += 1
            frame_step(command, grip_command(jaws[-1]))
        phase_name = "standing"
        physical["unassisted_run"] = 0
        for _ in range(8):
            frame_step(commands[-1], grip_command(jaws[-1]))
        result["standing_substeps"] = physical["unassisted_run"]
        if result["standing_substeps"] < 20:
            raise Rejected("the original slot is not independently supported after retreat")
        result["status"] = "staged_grounded_release_and_retreat_verified"
    except Rejected as exc:
        result.update(status="staged_grounded_release_guarded_stop", reason=str(exc))
    finally:
        env._after_simulation_step = previous_callback
        if trigger_audit or passive_wake or awake_probe:
            result["trigger_audit_rows"] = len(audit_trace)
            (out / "entry_trigger_audit.json").write_text(
                json.dumps(dict(offline_only=True, passive_wake=result.get("passive_wake"),
                                errors=audit_errors, rows=audit_trace), allow_nan=False) + "\n",
                encoding="utf-8")
        result.update(physical=physical, station=hold.report(), final_pose_shelf=(inverse @ matrix(target)).tolist())
        (out / "grounded_contact_trace.json").write_text(json.dumps(list(history), indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")
        capture(env.get_obs(), out / "grounded_final.npz", include_right_head=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "planner", "aligned-stations", "recipe"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    p.add_argument("--cola-jaw-receipt", type=Path)
    p.add_argument("--cola-jaw-receipt-sha256")
    p.add_argument("--aisle-offset-mm", type=float, choices=(0., 2., 4., 8., 10., 12.), default=0.)
    p.add_argument("--control", choices=("execute", "untouched", "arm", "bottle", "both"), default="execute")
    p.add_argument("--wait-stock", action="store_true")
    p.add_argument("--support-plane", action="store_true")
    p.add_argument("--contact-envelope", action="store_true")
    p.add_argument("--area-open", action="store_true")
    p.add_argument("--lean-counter-y", type=float, choices=(0., .225), default=0.)
    p.add_argument("--continuous-entry", action="store_true")
    p.add_argument("--entry-receipt", type=Path)
    p.add_argument("--entry-receipt-sha256")
    p.add_argument("--entry-slowdown", type=int, choices=(2, 3), default=2)
    p.add_argument("--entry-tracking-wait", action="store_true")
    p.add_argument("--entry-continuous-retime", action="store_true")
    p.add_argument("--entry-local-refit", action="store_true")
    p.add_argument("--entry-trigger-audit", action="store_true")
    p.add_argument("--passive-hold-commands", type=int, choices=(839,), default=0)
    p.add_argument("--passive-wake-front", action="store_true")
    p.add_argument("--passive-awake-yaw-deg", type=float, choices=(-10., 0., 10.))
    p.add_argument("--passive-awake-pitch-deg", type=float, choices=(0., .75, 1.25), default=0.)
    p.add_argument("--passive-reference-wake", action="store_true")
    p.add_argument("--lift-roundtrip", action="store_true")
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    source = json.loads(checked(a.recipe, a.recipe_sha256))
    trial, = source["trials"]
    active = trial["active_view"]
    if bool(a.cola_jaw_receipt) != bool(a.cola_jaw_receipt_sha256):
        p.error("the cola jaw receipt must be paired with its SHA256")
    if a.cola_jaw_receipt:
        if a.support_plane:
            p.error("the live support-plane refit is reviewed only for 29's wine fixture")
        if a.aisle_offset_mm == 4.:
            p.error("the four-millimetre trial belongs to 29's red wine")
        if (trial["case"], trial["slot"], source["aligned_stations_sha256"]) != ("cola", [2, 1, 1], COLA_STATION_SHA):
            p.error("expected 96's calibrated landing geometry")
        document = json.loads(checked(a.cola_jaw_receipt, a.cola_jaw_receipt_sha256))
        matched, = document["trials"]
        geometry = matched["active_view"]
        if (matched["case"], matched["slot"], geometry["status"], document["aligned_stations_sha256"]) != (
                "cola", [2, 1, 1], "grounded_jaws_and_retreat_geometry_checked", COLA_STATION_SHA):
            p.error("expected the independent cola release validation")
        row = dict(active["landing"]["attempts"][0], retreat_arm_rad=geometry["retreat_arm_rad"])
        evidence, = [r["evidence"] for r in geometry["release_checks"]
                     if r["evidence"]["status"] == "grounded_release_geometry_checked"]
        row["release"] = evidence
        station = COLA_STATION_SHA
    else:
        if a.aisle_offset_mm == 8.:
            p.error("the eight-millimetre trial belongs to 96's cola")
        if (trial["case"], trial["slot"], active["status"], source["aligned_stations_sha256"]) != (
                "GenericRedWineBottle", [4, 1, 1], "wine_landing_and_open_retreat_geometry_checked", STATION_SHA):
            p.error("expected the single checked red wine release fixture")
        row, = [r for r in active["attempts"] if r["status"] == "grounded_release_geometry_checked"]
        station = STATION_SHA
    if a.support_plane and (not a.wait_stock or a.control != "execute" or a.aisle_offset_mm != 4.):
        p.error("the support-plane test requires the reviewed settled, four-millimetre wine fixture")
    if a.contact_envelope and not a.support_plane:
        p.error("the live contact envelope requires the reviewed support-plane visual fit")
    if a.area_open and not a.contact_envelope:
        p.error("part-overlap verification requires the reviewed red wine contact envelope")
    if a.lift_roundtrip and not a.area_open:
        p.error("loaded movement is limited to the red wine release fixture with full safeguards")
    offset_candidate = a.aisle_offset_mm in (10., 12.)
    if offset_candidate and not (a.cola_jaw_receipt and a.lean_counter_y and a.control == "bottle"
                                 and a.passive_hold_commands and a.passive_awake_yaw_deg == 0.):
        p.error("the exploratory depth candidates are restricted to the no-arm awake cola test")
    if a.lean_counter_y and not (a.cola_jaw_receipt and a.control in ("bottle", "execute") and
                                 (a.aisle_offset_mm == 8. or offset_candidate) and a.wait_stock):
        p.error("the small lean requires the reviewed full-shelf cola fixture")
    if a.continuous_entry and not (a.cola_jaw_receipt and a.lean_counter_y and a.control == "execute"):
        p.error("continuous entry is tested only on the reviewed cola fixture")
    if bool(a.entry_receipt) != bool(a.entry_receipt_sha256) or a.entry_receipt and not a.continuous_entry:
        p.error("entry replay requires the verified entry receipt and continuous cola mode")
    if a.entry_tracking_wait and not a.entry_receipt:
        p.error("tracking waits require a certified, slowed continuous entry route")
    if a.entry_continuous_retime and (not a.entry_receipt or a.entry_tracking_wait):
        p.error("continuous retiming needs a certified route and cannot be combined with step holds")
    if a.entry_local_refit and not a.entry_continuous_retime:
        p.error("local clearance refitting requires the continuous entry clock")
    if a.entry_trigger_audit and (not a.continuous_entry or a.entry_receipt_sha256 != COLA_TRIGGER_RECEIPT_SHA
                                 or a.entry_continuous_retime or a.entry_tracking_wait):
        p.error("trigger audit requires the exact frozen clearance replay without retiming")
    if a.passive_hold_commands and not ((a.control == "bottle" and a.lean_counter_y and not a.continuous_entry)
                                        or a.passive_reference_wake):
        p.error("the long hold control is only for the matched cola fixture with no arm motion")
    if a.passive_wake_front and not a.passive_hold_commands:
        p.error("wake diagnostic is restricted to the matched no-arm-motion control")
    if a.passive_awake_yaw_deg is not None and (not a.passive_hold_commands or a.passive_wake_front):
        p.error("awake yaw diagnostic requires the no-arm-motion control and its own initial wake")
    if a.passive_awake_pitch_deg and not (offset_candidate and a.aisle_offset_mm == 10.
                                         and a.passive_awake_yaw_deg == 0.):
        p.error("pitch is restricted to the reviewed 10 mm no-motion wake comparison")
    if a.passive_reference_wake and not (a.cola_jaw_receipt and a.control == "untouched" and a.wait_stock
                                         and a.passive_hold_commands and not a.aisle_offset_mm
                                         and not a.lean_counter_y and a.passive_awake_yaw_deg is None
                                         and not a.passive_wake_front):
        p.error("reference wake must retain the unmodified cola slot with no robot motion")
    entry_receipt = json.loads(checked(a.entry_receipt, a.entry_receipt_sha256)) if a.entry_receipt else None
    checked(a.aligned_stations, station)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", trial["case"], True, "nudge",
        scan=partial(phase, planner=a.planner.resolve(strict=True), published=published, row=row,
                     aisle_offset_m=a.aisle_offset_mm * .001, control=a.control, wait_stock=a.wait_stock,
                     support_plane=a.support_plane, contact_envelope=a.contact_envelope,
                     lean_y=a.lean_counter_y, continuous_entry=a.continuous_entry, area_metric=a.area_open,
                     entry_receipt=entry_receipt, entry_slowdown=a.entry_slowdown,
                     lift_roundtrip=a.lift_roundtrip, tracking_wait=a.entry_tracking_wait,
                     entry_continuous_retime=a.entry_continuous_retime, entry_local_refit=a.entry_local_refit,
                     passive_hold_commands=a.passive_hold_commands, trigger_audit=a.entry_trigger_audit,
                     passive_wake=a.passive_wake_front, awake_yaw_deg=a.passive_awake_yaw_deg,
                     awake_pitch_deg=a.passive_awake_pitch_deg, reference_wake=a.passive_reference_wake),
        aligned_stations=(a.aligned_stations, station), published_shelf=published,
        disturbance=lambda *_: None)


if __name__ == "__main__":
    main()
