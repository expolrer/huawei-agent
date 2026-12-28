"""Find a positive, upward righting contact without lifting the entire bottle."""

import argparse
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from cherry_body_support29 import AISLE, UP, ideal_support_set, righting_axis, righting_lever
from cherry_visual_retarget29 import connected_wrist_branch, palm_matrix, translated_prefix, wrist_ik_goals
from cola_replan_body_grasp import STATIONS
from dataset_station import as_array
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump, detect_grasp_target
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf, require_arm_frames


def checked_wrist_seed(trace_path, trace_sha, report_path, report_sha, station_sha):
    def load_verified(path, digest):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("measured wrist reference SHA256 mismatch")
        return json.loads(raw)

    report = load_verified(report_path, report_sha)
    trial, = report["trials"]
    active = trial["active_view"]
    if (report["aligned_stations_sha256"] != station_sha or trial["case"] != "cola"
            or trial["slot"] != [2, 1, 1] or trial["impulse"] != "cola_outer_edge"
            or active["approach_commands"] != 959 or not active["held_confirmed"]
            or not active["encoder_closure"]["latched"]):
        raise ValueError("wrist reference is not the open approach from this measured station")
    trace = load_verified(trace_path, trace_sha)
    if trace["audit_errors"]:
        raise ValueError("wrist reference has an incomplete physics trace")
    samples = [r for r in trace["rows"] if r["command"] == active["approach_commands"]]
    if not samples:
        raise ValueError("missing actual open wrist readback")
    sample = max(samples, key=lambda r: r["substep"])
    pose, arm = np.asarray(sample["palm_shelf"]), np.asarray(sample["measured_joints"][4:11])
    if (pose.shape != (4, 4) or arm.shape != (7,) or not np.isfinite(pose).all() or not np.isfinite(arm).all()
            or not np.allclose(pose[3], (0., 0., 0., 1.))
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)):
        raise ValueError("measured wrist reference is not a finite rigid pose")
    return dict(arm=arm, pose=pose, trace_sha256=trace_sha, report_sha256=report_sha)


def upward_proposals(pose, model, supports, band, *, wrist_reference=None, free_wrist=False,
                     approach_from_aisle=False, opposite_flank=False, cap_contacts=None):
    fractions = {"body": (.68, .75, .82), "shoulder": (.86, .90, .94), "cap": ()}[band]
    axis = pose[:3, 2]
    tangent = AISLE - axis * (AISLE @ axis)
    tangent /= np.linalg.norm(tangent)
    down = np.cross(axis, tangent)
    down *= -1. if down[2] > 0. else 1.
    if band == "cap":
        tangent = np.cross(axis, down)
    elif opposite_flank:
        tangent = -tangent
    pivot_axis = righting_axis(pose)
    wrist_angles = (((-25., 0., 0.), (-42., 8., -12.), (-12., 18., 15.), (-55., 24., 0.))
                    if wrist_reference is None else
                    ((0., 0., 0.), (-18., 0., 0.), (18., 0., 0.), (0., 16., 0.),
                     (0., -13., 0.), (-16., 16., 10.)))
    if free_wrist:
        wrist_angles = ((0., 0., 0.),)
    axial_radial = (tuple((c["fraction"], c["radial_deg"]) for c in cap_contacts) if band == "cap"
                    else tuple(product(fractions, (12., 25., 38.))))
    for (fraction, dip), wrist in product(axial_radial, wrist_angles):
        h = model.z[-1] * fraction
        angle = np.deg2rad(dip)
        outward = np.sin(angle) * tangent + np.cos(angle) * down
        radial = float(np.interp(h, model.z, model.radius))
        aim = pose[:3, 3] + h * axis + radial * outward
        dh = .001
        slope = (np.interp(h + dh, model.z, model.radius) - np.interp(h - dh, model.z, model.radius)) / (2. * dh)
        normal = -outward + slope * axis
        normal /= np.linalg.norm(normal)
        lever = righting_lever(aim, normal, supports, pivot_axis)
        if normal[2] < .5 or lever < .09:
            continue
        yaw, pitch, clock = np.deg2rad(wrist)
        if wrist_reference is None:
            forward = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
            closing = np.cross(forward, UP)
            closing /= np.linalg.norm(closing)
            axes = Rotation.from_rotvec(clock * forward).as_matrix() @ np.column_stack(
                (np.cross(closing, forward), closing, forward))
        else:
            axes = Rotation.from_rotvec(-yaw * UP).as_matrix() @ wrist_reference
            axes = axes @ Rotation.from_euler("xz", [-pitch, clock]).as_matrix()
        if opposite_flank or band == "cap":
            precontact = aim - .006 * normal
        else:
            precontact = aim + .010 * AISLE - .002 * UP if approach_from_aisle else aim - .008 * normal
        yield dict(aim=aim, precontact=precontact, drive=normal, orientation=axes,
                   axial_fraction=fraction, radial_angle_deg=dip, wrist_deg=list(wrist),
                   aisle_side_standoff=approach_from_aisle, predicted_upward_normal=float(normal[2]),
                   predicted_righting_lever_m=lever)


def free_wrist_ik_goals(checker, pose, seed, tip, local, limits, row):
    """Separate fingertip reachability from clearance without commanding a robot."""
    indices = checker.indices
    center = seed[indices].copy()
    root = palm_matrix(checker, seed)[:3, :3].copy()
    lo, hi = limits[:, 0], limits[:, 1]
    goals, attempts = [], []
    row["tip_only_ik_attempts"] = attempts
    for elbow, roll in ((0., 0.), (.28, -.68), (-.28, .68), (.40, 1.10), (-.40, -1.10)):
        shifted = center.copy()
        shifted[3] += elbow
        shifted[-1] += roll
        shifted = np.clip(shifted, lo, hi)
        orientation = root @ Rotation.from_rotvec([0., 0., roll]).as_matrix()

        def geometry(arm):
            q = seed.copy()
            q[indices] = arm
            tf = palm_matrix(checker, q)
            return q, tf[:3, :3], tf[:3, :3] @ local + tf[:3, 3]

        def residual(arm):
            _, axes, point = geometry(arm)
            basis_bias = Rotation.from_matrix(axes.T @ orientation).as_rotvec()
            return np.r_[point - tip, .002 * basis_bias, .001 * (arm - shifted)]

        fit = least_squares(residual, shifted, bounds=(lo, hi), max_nfev=55,
                            ftol=1e-9, xtol=1e-8, gtol=1e-8)
        q, axes, point = geometry(fit.x)
        error = float(np.linalg.norm(point - tip))
        result = dict(elbow_seed_offset_rad=elbow, wrist_seed_offset_rad=roll, error_m=error,
                      status="tip_unreachable_with_this_seed", arm_rad=q[indices].tolist(),
                      forward_plan=axes[:, 2].tolist())
        attempts.append(result)
        if error > .00065:
            continue
        checker.place(pose, q)
        hits = checker.world.check_collision()
        if hits:
            result["status"] = "tip_reachable_in_collision"
            result["collision_pairs"] = [list(p) for p in sorted(
                {tuple(sorted((hit.link_name1, hit.link_name2))) for hit in hits})]
            continue
        result["status"] = "tip_reachable_without_collision"
        if all(np.max(abs(q[indices] - existing[indices])) > .035 for existing in goals):
            goals.append(q)
    row["stand_off_ik"] = "Success" if goals else "no_collision_free_position_solution"
    row["stand_off_branches"] = len(goals)
    return sorted(goals, key=lambda q: np.linalg.norm(q[indices] - center))


def raised_wrist_ik_goals(checker, pose, seed, tip, local, limits, row):
    # Position-only IK can lower the palm through the shelf even when the tip is reachable.
    plan_from_shelf = checker.scene.plan_from_slot[:3, :3]
    attempts = row["raised_palm_attempts"] = []
    results = []
    for pitch, yaw, roll in product((45., 65., 80.), (-28., 0., 28.), (-30., 30.)):
        yaw_radians, pitch_radians = np.deg2rad([yaw, pitch])
        forward = np.array([np.sin(yaw_radians) * np.cos(pitch_radians),
                            np.cos(yaw_radians) * np.cos(pitch_radians), -np.sin(pitch_radians)])
        close = np.cross(forward, UP)
        close /= np.linalg.norm(close)
        basis = Rotation.from_rotvec(np.deg2rad(roll) * forward).as_matrix() @ np.column_stack(
            (np.cross(close, forward), close, forward))
        palm_rise = -float((basis @ local)[2])
        sample = dict(pitch_down_deg=pitch, yaw_deg=yaw, roll_deg=roll, palm_rise_m=palm_rise)
        attempts.append(sample)
        if palm_rise < .012:
            sample["reason"] = "palm is not high enough above the low fingertip"
            continue
        try:
            found = wrist_ik_goals(checker, pose, seed, tip, plan_from_shelf @ basis, local, limits, sample, seeds=6)
        except Rejected as exc:
            sample["reason"] = str(exc)
            continue
        for q in found:
            if all(np.max(abs(q[checker.indices] - r[checker.indices])) >= .035 for r in results):
                results.append(q)
        if len(results) >= 4:
            break
    row["stand_off_branches"] = len(results)
    return results


def link_collision_points(checker, pose, q, link_name):
    from cola_supported_pivot import collision_support_points

    checker.place(pose, q)
    links = [obj for obj in checker.pp.robot.get_fcl_model().get_collision_objects() if obj.name == link_name]
    if len(links) != 1:
        raise Rejected(f"cannot identify one frozen collision body for {link_name}")
    link = links[0]
    mesh = collision_support_points(SimpleNamespace(shapes=link.shapes, offsets=link.shape_poses))
    tf = np.linalg.solve(palm_matrix(checker, q), link.pose.to_transformation_matrix())
    return mesh @ tf[:3, :3].T + tf[:3, 3]


def palm_collision_points(checker, pose, q):
    return link_collision_points(checker, pose, q, "gripper_link")


def palm_depth_margin(shelf_from_plan, palm_tf, hull, front):
    pose = shelf_from_plan @ palm_tf
    return float(front - np.max(hull @ pose[1, :3] + pose[1, 3]))


def palm_post_margin(shelf_from_plan, palm_tf, hull, posts):
    pose = shelf_from_plan @ palm_tf
    vertices = hull @ pose[:3, :3].T + pose[:3, 3]
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return min(float(np.maximum(a - high, low - b).max()) for a, b in posts)


def aperture_starts(checker, measured, family, limits, offsets):
    jaws = checker.jaws
    reports, admitted = [], []
    for offset in offsets:
        q = measured.copy()
        q[jaws] += offset
        witness = dict(offset_m=offset, aperture_m=q[jaws].tolist(), checked_samples=0)
        reports.append(witness)
        if (np.any(q[jaws] < limits[:, 0] + 1.e-6) or np.any(q[jaws] > limits[:, 1] - 1.e-6)):
            witness["status"] = "outside_mechanical_limits"
            continue
        count = max(2, int(np.ceil(abs(offset) / .0005)) + 1)
        for variant in family:
            for node in np.linspace(measured, q, count):
                checker.place(variant, node)
                hits = checker.world.check_collision()
                if hits:
                    witness.update(status="resize_collision",
                                   pairs=[sorted((hit.link_name1, hit.link_name2)) for hit in hits][:8])
                    break
                witness["checked_samples"] += 1
            if "status" in witness:
                break
        if "status" not in witness:
            witness["status"] = "stationary_aperture_geometry_checked"
            admitted.append((offset, q))
    return admitted, reports


def clearance_wrist_ik_goals(checker, pose, seed, tip, local, limits, row, *, exterior_front=None,
                             exterior_posts=(), park_idle_finger=False):
    # Solve the fingertip point and a minimum palm rise without pinning all wrist angles.
    indices = checker.indices
    start = seed[indices].copy()
    basis = checker.scene.plan_from_slot[:3, :3]
    up, aisle = basis @ UP, basis @ AISLE
    lo, hi = limits[:, 0], limits[:, 1]
    attempts = row["clearance_wrist_attempts"] = []
    goals = []
    if exterior_front is not None:
        hull = palm_collision_points(checker, pose, seed)
        shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def geometry(arm):
        q = seed.copy()
        q[indices] = arm
        tf = palm_matrix(checker, q)
        origin = tf[:3, 3]
        margin = None if exterior_front is None else palm_depth_margin(shelf_from_plan, tf, hull, exterior_front)
        post_margin = None if not exterior_posts else palm_post_margin(shelf_from_plan, tf, hull, exterior_posts)
        idle_direction = -np.sign(local[1]) * tf[:3, 1]
        return q, origin, origin + tf[:3, :3] @ local, margin, post_margin, idle_direction

    parked = (("up", up), ("aisle", aisle)) if park_idle_finger else (("unconstrained", None),)
    for elbow, roll, preferred_rise, (parking, direction) in product(
            (-.40, 0., .40), (-1.1, 0., 1.1), (.018, .032), parked):
        initial = start.copy()
        initial[3] += elbow
        initial[-1] += roll
        initial = np.clip(initial, lo, hi)

        def residual(arm):
            _, palm, point, margin, post_margin, idle = geometry(arm)
            penalties = [3. * max(0., .0025 - r) for r in (margin, post_margin) if r is not None]
            if direction is not None:
                penalties.append(.035 * max(0., .60 - idle @ direction))
            return np.r_[3. * (point - tip), max(0., preferred_rise - (palm - point) @ up),
                         .5 * max(0., .012 - (palm - point) @ aisle), .002 * (arm - initial), penalties]

        fit = least_squares(residual, initial, bounds=(lo, hi), max_nfev=65,
                            ftol=1e-8, xtol=1e-8, gtol=1e-8)
        q, palm, point, margin, post_margin, idle = geometry(fit.x)
        error = np.linalg.norm(point - tip)
        rise = (palm - point) @ up
        item = dict(elbow_seed_offset_rad=elbow, wrist_seed_offset_rad=roll, preferred_rise_m=preferred_rise,
                    tip_error_m=float(error), palm_rise_m=float(rise), palm_aisle_m=float((palm - point) @ aisle))
        if margin is not None:
            item["rear_of_palm_to_shelf_front_m"] = margin
        if post_margin is not None:
            item["posterior_box_separation_m"] = post_margin
        idle_alignment = None if direction is None else float(idle @ direction)
        if idle_alignment is not None:
            item.update(park_idle=parking, idle_alignment=idle_alignment)
        attempts.append(item)
        if (error > .00065 or rise < .012 or any(r is not None and r < .002 for r in (margin, post_margin))
                or (idle_alignment is not None and idle_alignment < .55)):
            item["status"] = "stand_off_constraints_unmet"
            continue
        checker.place(pose, q)
        hits = checker.world.check_collision()
        if hits:
            item["status"] = "stand_off_reachable_in_collision"
            item["collision_pairs"] = [list(p) for p in sorted(
                {tuple(sorted((c.link_name1, c.link_name2))) for c in hits})]
            continue
        item["status"] = "stand_off_reachable_without_collision"
        if all(np.max(abs(q[indices] - other[indices])) > .035 for other in goals):
            goals.append(q)
    row["stand_off_branches"] = len(goals)
    return sorted(goals, key=lambda q: np.linalg.norm(q[indices] - start))


def upward_witness(point, normal, depth, local, pose, drive, supports, height, fraction):
    axis = pose[:3, 2]
    offset = point - pose[:3, 3]
    h = float(offset @ axis)
    radial = offset - h * axis
    outward = normal if normal @ radial >= 0. else -normal
    inward = -outward
    lever = righting_lever(point, inward, supports, righting_axis(pose))
    values = dict(point_shelf_m=point.tolist(), inward_shelf=inward.tolist(), upward=float(inward[2]),
                  lever_m=lever, finger_position_m=local.tolist(), axial_fraction=h / height,
                  penetration_m=depth, drive_alignment=float(inward @ drive))
    ok = (0. <= depth <= .00065 and abs(h / height - fraction) <= .085 and abs(local[0]) <= .016
          and .024 <= local[2] <= .033 and inward[2] >= .50 and inward @ drive >= .65 and lever >= .09)
    return dict(values, accepted=bool(ok))


def first_upward_touch(checker, pose, path, side, proposal, model, surface, request):
    shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    supports = ideal_support_set(pose, surface)
    checker.place(pose, path[0])
    for k, q in enumerate(path):
        checker.world.set_qpos_all(q[checker.indices])
        collisions = checker.world.check_collision(request)
        if not collisions:
            continue
        palm_from_plan = np.linalg.inv(palm_matrix(checker, q))
        records = []
        for collision in collisions:
            names = {collision.link_name1, collision.link_name2}
            if names != {side, checker.label}:
                return dict(status="unexpected_first_contact", sample=k, pair=sorted(names))
            for hit in collision.res.get_contacts():
                p, n = np.asarray(hit.pos), np.asarray(hit.normal)
                args = np.r_[p, n, hit.penetration_depth]
                if not np.isfinite(args).all() or np.linalg.norm(n) < 1e-8:
                    return dict(status="unreadable_first_contact", sample=k)
                records.append(upward_witness(
                    shelf_from_plan[:3, :3] @ p + shelf_from_plan[:3, 3],
                    shelf_from_plan[:3, :3] @ n / np.linalg.norm(n),
                    float(hit.penetration_depth), palm_from_plan[:3, :3] @ p + palm_from_plan[:3, 3],
                    pose, proposal["drive"], supports, model.z[-1], proposal["axial_fraction"]))
        status = "upward_first_contact" if k and records and all(r["accepted"] for r in records) else "not_upward"
        return dict(status=status, sample=k, contacts=records)
    return dict(status="no_contact")


def check_contact(checker, pose, model, proposal, q, limits, family, side, record, *, exterior_front=None,
                  exterior_posts=()):
    from mplib.collision_detection.fcl import CollisionRequest

    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    start, indices = checker.start.copy(), checker.indices
    surface = model.support_points(96)
    delta = proposal["aim"] - proposal["precontact"]
    travel = checker.scene.plan_from_slot[:3, :3] @ (delta + .0025 * delta / np.linalg.norm(delta))
    try:
        contact = [q, *translated_prefix(checker, q, travel, limits, .00012)]
    finally:
        checker.start = start
    record["nominal_touch"] = first_upward_touch(checker, pose, contact, side, proposal, model, surface, request)
    if record["nominal_touch"]["status"] != "upward_first_contact":
        raise Rejected("nominal first contact does not provide upward righting support")
    prefix = np.asarray(connected_wrist_branch(checker, pose, start, q, limits, record))
    require_arm_frames(checker, start[indices], prefix[:, indices], record)
    checks = []
    record["pose_checks"] = checks
    for i, variation in enumerate(family):
        checker.place(variation, start)
        samples = np.stack(((prefix + np.vstack((start, prefix[:-1]))) * .5, prefix), axis=1)
        for node in samples.reshape((-1, len(start))):
            checker.world.set_qpos_all(node[indices])
            hits = checker.world.check_collision(request)
            if hits:
                record["failed_connector"] = dict(hypothesis=i, pair=sorted((hits[0].link_name1, hits[0].link_name2)))
                raise Rejected("open connector collides under an observed pose hypothesis")
        touch = first_upward_touch(checker, variation, contact, side, proposal, model, surface, request)
        checks.append(dict(hypothesis=i, **touch))
        if touch["status"] != "upward_first_contact":
            raise Rejected("first contact is not an upward support across the observed pose family")
    first, last = min(row["sample"] for row in checks), max(row["sample"] for row in checks)
    if exterior_front is not None:
        hull = palm_collision_points(checker, pose, q)
        shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
        sweep = contact[:last + 1]
        samples = [*sweep, *((a + b) * .5 for a, b in zip(sweep, sweep[1:]))]
        matrices = [palm_matrix(checker, node) for node in samples]
        margin = min(palm_depth_margin(shelf_from_plan, tf, hull, exterior_front) for tf in matrices)
        record["min_palm_exterior_margin_m"] = margin
        if margin < .002:
            raise Rejected("contact search brings the palm within 2 mm of the shelf front")
        if exterior_posts:
            margin = min(palm_post_margin(shelf_from_plan, tf, hull, exterior_posts) for tf in matrices)
            record["min_palm_to_post_box_separation_m"] = margin
            if margin < .002:
                raise Rejected("contact search does not preserve 2 mm separation from the fixture boxes")
    live_gate = {}
    require_arm_frames(checker, q[indices], np.asarray(contact[1:last + 1])[:, indices], live_gate)
    record.update(status="dry_upward_support_checked", earliest_touch_sample=first, latest_touch_sample=last,
                  open_approach_arm_rad=prefix[:, indices].tolist(),
                  contact_search_arm_rad=np.asarray(contact[:last + 1])[:, indices].tolist(),
                  contact_lane_check=live_gate)


def dry_cap_position_grid(checker, start_pose, model, cell, cap_contacts, limits, *, flat_mesh_witness=None,
                          post_bypass=False):
    from cola_supported_pivot import check_payload_path, collision_support_points

    hull = collision_support_points(checker.scene)
    catalog = model.support_points(144)
    bounds = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
    original = checker.start.copy()
    sign = -1. if start_pose[0, 3] + .5 * model.z[-1] * start_pose[0, 2] > .5 * (cell.x_min + cell.x_max) else 1.
    report = dict(status="no_dry_cap_relocation_path", candidates=[], arm_commands=0, closure_commands=0,
                  geometry_only=True, inward_sign=sign, lateral_first=post_bypass)
    offsets = (tuple(product((16, 20, 24), (8, 12, 16))) if post_bypass else
               tuple(product((0, 4, 8, 12), (4, 8, 12, 16))))
    for x, y in sorted(offsets, key=lambda xy: (np.hypot(*xy), xy)):
        delta = .001 * np.array([sign * x, -y, 0.])
        if post_bypass:
            corner = delta.copy()
            corner[1] = 0.
            displacements = np.vstack((np.linspace(np.zeros(3), corner, 2 * x + 1),
                                       np.linspace(corner, delta, 2 * y + 1)[1:]))
        else:
            count = int(np.ceil(np.linalg.norm(delta) / .0005))
            displacements = np.linspace(np.zeros(3), delta, count + 1)
        sweep = np.repeat(start_pose[None], len(displacements), axis=0)
        sweep[:, :3, 3] += displacements
        row = dict(delta_m=delta.tolist(), payload={}, cap_attempts=[], status="payload_not_admitted")
        report["candidates"].append(row)
        if not check_payload_path(checker, start_pose, sweep, hull, bounds, row["payload"],
                                  independently_check=catalog, take_witness=True, deck_faces_only=True,
                                  flat_mesh_witness=flat_mesh_witness, deck_plane_uncertainty=True):
            continue
        pose = sweep[-1]
        row["endpoint_shelf"] = pose.tolist()
        row["status"] = "cap_approach_not_admitted"
        hypotheses = [pose.copy() for _ in range(5)]
        for a, (dx, dy) in zip(hypotheses, ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001))):
            a[:2, 3] += dx, dy
        supports = ideal_support_set(pose, hull)
        proposals = upward_proposals(pose, model, supports, "cap", free_wrist=True, cap_contacts=cap_contacts[:3])
        plan = checker.scene.plan_from_slot
        for proposal, finger in product(proposals, (1., -1.)):
            side = "r_gripper_finger_link" if finger == 1. else "l_gripper_finger_link"
            jaw = checker.jaws[1 if finger == 1. else 0]
            local = np.array([0., finger * (original[jaw] + .00685), .031])
            tip = plan[:3, :3] @ proposal["precontact"] + plan[:3, 3]
            item = dict(finger=side, fraction=proposal["axial_fraction"], radial_deg=proposal["radial_angle_deg"],
                        contact_point_shelf_m=proposal["aim"].tolist(), contact_checks=[])
            row["cap_attempts"].append(item)
            goals = clearance_wrist_ik_goals(checker, pose, original, tip, local, limits, item)
            for q in goals[:2]:
                branch = {}
                item["contact_checks"].append(branch)
                try:
                    check_contact(checker, pose, model, proposal, q, limits, hypotheses, side, branch)
                    row["status"] = "dry_cap_contact_after_relocation_checked"
                    report.update(status=row["status"], selected=len(report["candidates"]) - 1)
                except Rejected as exc:
                    branch["reason"] = str(exc)
                finally:
                    checker.start = original.copy()
                    checker.place(start_pose, original)
                if "selected" in report:
                    return report
    checker.place(start_pose, original)
    return report


def scan(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published, band,
         wrist_seed=None, free_wrist=False, virtual_slide=None, raised_palm=False, approach_from_aisle=False,
         stage_aisle_yaw=False, stage_aisle_pull=False, opposite_flank=False, clearance_wrist=False,
         cap_contacts=None, cap_relocation_grid=False, cap_post_bypass=False, exterior_palm=False,
         exterior_post_clearance=False, park_idle_finger=False, compare_apertures=False):
    frame = matrix(shelf)
    report = dict(status="underbody_support_not_admitted", band=band, candidates=[], arm_commands=0,
                  closure_commands=0, contact_commands=0, base_and_lift_from_dataset=True, free_wrist=free_wrist,
                  raised_palm=raised_palm, approach_from_aisle=approach_from_aisle, opposite_flank=opposite_flank,
                  clearance_wrist=clearance_wrist, exterior_palm=exterior_palm, park_idle_finger=park_idle_finger)
    observation, _, _ = detect_grasp_target(before, sensor_views(settled, np.linalg.inv(frame)), nominal, search, model,
                                              connected_depth_refit=True, extend_lateral_refit=True)
    report["observation"] = observation
    if "catalog_pose" not in observation:
        return dict(report, reason="fresh depth did not confirm the designated bottle")
    pose = visual_matrix(observation["catalog_pose"])
    if virtual_slide is not None:
        shifted = np.asarray(virtual_slide["terminal_shelf_pose"], dtype=float)
        if shifted.shape != (4, 4) or not np.isfinite(shifted).all():
            return dict(report, reason="archived inboard slide is not a finite rigid pose")
        delta = shifted[:3, 3] - pose[:3, 3]
        travel = virtual_slide["supported_slide_m"]
        if (not np.allclose(shifted[:3, :3], pose[:3, :3], atol=1e-6)
                or np.linalg.norm(delta[1:]) > .0005 or not .011 <= travel <= .025
                or abs(abs(delta[0]) - travel) > .0005):
            return dict(report, reason="archived inboard slide no longer matches the fresh RGB-D pose")
        pose = shifted
        report["hypothetical_slide_m"] = travel
        report["hypothetical_slide_source_sha256"] = virtual_slide["receipt_sha256"]
    checker = SharedExitCheck(hold.env, target, frame, planner)
    cell = cell_from_verified_shelf(published, nominal)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    exterior_front = cell.front if exterior_palm else None
    exterior_posts = ()
    if exterior_post_clearance:
        from cola_neck_detour import projected_bounds
        shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
        sections = (("mixed_shelf", "_105"), ("shelving", "_46"))
        objects = [(name, obj) for match, suffix in sections for name, obj in checker.scene.obstacles
                   if match in name and name.endswith(suffix)]
        if len(objects) != len(sections):
            return dict(report, reason="fixtures in the earlier collision report are not uniquely identified")
        exterior_posts = tuple(projected_bounds(obj, shelf_from_plan) for _, obj in objects)
        report["exterior_fixtures"] = {name: bounds.tolist() for (name, _), bounds in zip(objects, exterior_posts)}
    if cap_relocation_grid:
        import trimesh

        from short_bottle_supported import verified_flat_deck_witness

        deck = trimesh.load(published / "scene/shelf_metal_lateral_gap2.glb", force="scene").to_mesh()
        witness, _ = verified_flat_deck_witness(deck, cell)
        joints = checker.b.agent.robot.get_active_joints()[4:]
        limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
        return dict(report, **dry_cap_position_grid(checker, pose, model, cell, cap_contacts, limits,
                                                    flat_mesh_witness=witness, post_bypass=cap_post_bypass))
    if stage_aisle_yaw:
        import trimesh

        from cola_supported_pivot import check_payload_path, collision_support_points, shelf_yaw_pose
        from short_bottle_supported import verified_flat_deck_witness

        start_pose = pose.copy()
        hull = collision_support_points(checker.scene)
        catalog = model.support_points(144)
        deck = trimesh.load(published / "scene/shelf_metal_lateral_gap2.glb", force="scene").to_mesh()
        witness, _ = verified_flat_deck_witness(deck, cell)
        bounds = (cell.floor, np.array([cell.x_min, cell.front]), np.array([cell.x_max, cell.back]))
        if stage_aisle_pull:
            pull = report["virtual_aisle_pull"] = dict(payload_only=True, distance_m=0., candidates=[])
            for mm in range(17):
                reached = start_pose.copy()
                reached[1, 3] -= .0005 * mm
                cut = dict(distance_m=.0005 * mm)
                pull["candidates"].append(cut)
                if not check_payload_path(checker, start_pose, [reached], hull, bounds, cut,
                                          independently_check=catalog, take_witness=True, deck_faces_only=True,
                                          flat_mesh_witness=witness, deck_plane_uncertainty=True):
                    break
                pose = reached
                pull["distance_m"] = cut["distance_m"]
            if pull["distance_m"] < .003:
                return dict(report, reason="deck-supported pull did not open at least 3 mm of aisle margin")
            start_pose = pose.copy()
        sign = -1. if start_pose[0, 2] > 0. else 1.
        turn = report["virtual_yaw_stage"] = dict(candidates=[], swept_payload_only=True, yaw_deg=0.)
        for half_degrees in range(15):
            stop = shelf_yaw_pose(start_pose, float(model.z[-1]), 0, sign * half_degrees)
            row = dict(yaw_deg=.5 * sign * half_degrees)
            turn["candidates"].append(row)
            if not check_payload_path(checker, start_pose, [stop], hull, bounds, row,
                                      independently_check=catalog, take_witness=True,
                                      deck_faces_only=True, flat_mesh_witness=witness, deck_plane_uncertainty=True):
                break
            pose = stop
            turn["yaw_deg"] = row["yaw_deg"]
        if abs(turn["yaw_deg"]) < 2.:
            return dict(report, reason="the staged shoulder gained less than two collision-checked degrees")
        turn["pose_shelf"] = pose.tolist()
        turn["shoulder_y_shift_mm"] = (pose[1, 3] - start_pose[1, 3] + .90 * model.z[-1] *
                                       (pose[1, 2] - start_pose[1, 2])) * 1000.
    surface = model.support_points(96)
    supports = ideal_support_set(pose, surface)
    family = [pose.copy() for _ in range(5)]
    family[1][0, 3] -= .001
    family[2][0, 3] += .001
    family[3][1, 3] -= .001 if exterior_palm else .0005
    family[4][1, 3] += .001 if exterior_palm else .0005
    report["pose_hypotheses"] = len(family)
    start = checker.start.copy()
    joints = checker.b.agent.robot.get_active_joints()[4:]
    limits = np.stack([as_array(joints[i].get_limits())[0] for i in checker.indices])
    plan = checker.scene.plan_from_slot
    wrist_reference, ik_start = None, start.copy()
    if wrist_seed is not None:
        ik_start[checker.indices] = wrist_seed["arm"]
        live_reference = np.linalg.solve(plan, palm_matrix(checker, ik_start))
        prior = wrist_seed["pose"]
        axis_error = Rotation.from_matrix(live_reference[:3, :3].T @ prior[:3, :3]).magnitude()
        location_error = np.linalg.norm(live_reference[:3, 3] - prior[:3, 3])
        report["wrist_reference"] = dict(trace_sha256=wrist_seed["trace_sha256"],
                                         report_sha256=wrist_seed["report_sha256"],
                                         rigid_position_error_m=float(location_error),
                                         rigid_angle_error_deg=float(np.rad2deg(axis_error)))
        if location_error > .002 or axis_error > np.deg2rad(.5):
            return dict(report, reason="reference wrist forward kinematics does not reproduce the saved frame")
        wrist_reference = live_reference[:3, :3]
    proposals = list(upward_proposals(pose, model, supports, band, wrist_reference=wrist_reference,
                                     free_wrist=free_wrist, approach_from_aisle=approach_from_aisle,
                                     opposite_flank=opposite_flank, cap_contacts=cap_contacts))
    report["proposal_count"] = len(proposals)
    opening_starts = [(0., start)]
    if compare_apertures:
        jaw_limits = np.stack([as_array(joints[j].get_limits())[0] for j in checker.jaws])
        opening_starts, aperture_reports = aperture_starts(checker, start, family, jaw_limits, (-.008, -.004, .004, .008))
        report.update(aperture_reports=aperture_reports, motion_authorized=False)
        checker.place(pose, start)
    for i, (proposal, sign, (offset, preopen)) in enumerate(product(proposals, (1., -1.), opening_starts)):
        side = "r_gripper_finger_link" if sign == 1. else "l_gripper_finger_link"
        jaw = checker.jaws[1 if sign == 1. else 0]
        row = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in proposal.items()}
        row.update(index=i, finger=side, branches=[], tip_beyond_shelf_side=bool(proposal["aim"][0] < cell.x_min
                                                                                or proposal["aim"][0] > cell.x_max))
        if compare_apertures:
            row.update(aperture_offset_m=offset, aperture_m=preopen[checker.jaws].tolist())
        report["candidates"].append(row)
        try:
            checker.start = preopen.copy()
            seeded = ik_start.copy()
            seeded[checker.jaws] = preopen[checker.jaws]
            local = np.array([0., sign * (preopen[jaw] + .00685), .031])
            tip = plan[:3, :3] @ proposal["precontact"] + plan[:3, 3]
            if clearance_wrist:
                goals = clearance_wrist_ik_goals(checker, pose, seeded, tip, local, limits, row,
                                                 exterior_front=exterior_front, exterior_posts=exterior_posts,
                                                 park_idle_finger=park_idle_finger)
            elif raised_palm:
                goals = raised_wrist_ik_goals(checker, pose, ik_start, tip, local, limits, row)
            elif free_wrist:
                goals = free_wrist_ik_goals(checker, pose, ik_start, tip, local, limits, row)
            else:
                goals = wrist_ik_goals(checker, pose, ik_start, tip, plan[:3, :3] @ proposal["orientation"],
                                       local, limits, row, seeds=12)
            for branch, q in enumerate(goals[:2]):
                item = dict(branch=branch, status="not_admitted")
                row["branches"].append(item)
                try:
                    check_contact(checker, pose, model, proposal, q, limits, family, side, item,
                                  exterior_front=exterior_front, exterior_posts=exterior_posts)
                    report["status"] = "dry_upward_support_checked"
                    report["selected"] = dict(candidate=i, branch=branch)
                    break
                except Rejected as exc:
                    item["reason"] = str(exc)
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start
            checker.place(pose, start)
            (out / "cola_underbody_progress.json").write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
        if report["status"] == "dry_upward_support_checked":
            break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--host", required=True, choices=STATIONS)
    parser.add_argument("--band", required=True, choices=("body", "shoulder"))
    parser.add_argument("--wrist-trace", type=Path)
    parser.add_argument("--wrist-trace-sha256")
    parser.add_argument("--wrist-report", type=Path)
    parser.add_argument("--wrist-report-sha256")
    parser.add_argument("--free-wrist", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    station = args.aligned_stations.resolve(strict=True)
    digest = STATIONS[args.host]
    if hashlib.sha256(station.read_bytes()).hexdigest() != digest:
        parser.error("dataset station does not match the selected host")
    references = (args.wrist_trace, args.wrist_trace_sha256, args.wrist_report, args.wrist_report_sha256)
    if any(references) and not all(references):
        parser.error("a reference requires both archives and both SHA256 digests")
    if args.free_wrist and not all(references):
        parser.error("position-only IK requires the verified measured wrist seed")
    seed = checked_wrist_seed(*references, digest) if all(references) else None
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cola_outer_edge"
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=shelf, aligned_stations=(station, digest),
            scan=partial(scan, planner=args.planner.resolve(strict=True), published=shelf, band=args.band,
                         wrist_seed=seed, free_wrist=args.free_wrist),
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
