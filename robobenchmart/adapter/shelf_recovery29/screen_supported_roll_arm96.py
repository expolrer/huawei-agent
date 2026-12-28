"""Check a held-can arm path along a shelf-supported RGB-D roll."""

import argparse
from contextlib import redirect_stdout
from functools import partial
import hashlib
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from carry_check import FINGERS
from full_shelf_contact_bump96 import bump
from full_shelf_recipe_close96 import pose_distance, require_recipe, verify_open_replay
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run
from payload_geometry import visual_matrix
from recovery import Rejected
from screen_roll_release96 import gravity_lever_m, screen_open_roll
from shared_exit import SharedExitCheck
from supported_can_roll96 import deck_bounds, screen, supported_poses


def pad_and_arm_contacts(checker, package, joints, tip, request, *, evidence=None):
    checker.place(package, joints)
    palm_from_plan = np.linalg.inv(tip)
    pads, peak = set(), 0.
    for collision in checker.world.check_collision(request):
        pair = {collision.link_name1, collision.link_name2}
        finger = (pair - {checker.label}).pop() if checker.label in pair and len(pair) == 2 else None
        contacts = collision.res.get_contacts()
        if finger not in FINGERS:
            raise Rejected(f"arm or jaw touches outside the two target pads: {sorted(pair)}")
        if not contacts:
            raise Rejected("target jaw contact cannot be resolved")
        for contact in contacts:
            depth = float(contact.penetration_depth)
            if not np.isfinite(depth) or depth < 0.:
                raise Rejected(f"{finger} exceeds the 3 mm virtual contact cap")
            z = float(palm_from_plan[2, :3] @ np.asarray(contact.pos) + palm_from_plan[2, 3])
            if evidence is not None:
                xyz = palm_from_plan[:3, :3] @ np.asarray(contact.pos) + palm_from_plan[:3, 3]
                if not np.isfinite(xyz).all():
                    raise Rejected("indeterminate finger contact position")
                evidence.append(dict(finger=finger, palm_xyz_m=xyz.tolist(), depth_m=depth,
                                     in_pad_axial_band=bool(-.024 <= z <= .026)))
            if depth > .003:
                raise Rejected(f"{finger} exceeds the 3 mm virtual contact cap")
            if -.024 <= z <= .026:
                pads.add(finger)
            peak = max(peak, depth)
    return pads, peak


def verify_roll_pads(checker, package, joints, tip, request, proxy_m):
    if not np.isfinite(proxy_m) or not 0. <= proxy_m <= .00030:
        raise ValueError("roll contact proxy is limited to 0.30 mm per finger")
    pads, peak = pad_and_arm_contacts(checker, package, joints, tip, request)
    if pads == set(FINGERS) or not proxy_m:
        return pads, peak, False
    # Actual joint limits and collision checks come first; this copy is only a pad contact witness.
    virtual = joints.copy()
    virtual[checker.jaws] -= proxy_m
    if np.any(virtual[checker.jaws] < .020):
        raise Rejected("contact witness would be below the finger travel bound")
    candidate, depth = pad_and_arm_contacts(checker, package, virtual, tip, request)
    return candidate, max(peak, depth), True


def slot_geometry(checker, package):
    hits = checker.scene.contacts(package)
    if any("mixed_shelf" not in hit["obstacle"] or hit["depth_m"] is None or hit["depth_m"] > .003 for hit in hits):
        raise Rejected(f"carried can exits the swept clearance: {hits}")
    return hits


def supported_ik_pairs(checker, target, offsets, surface, limits):
    labels = set()
    for package in target @ offsets:
        check_support_envelope(package, surface, limits)
        labels.update(row["obstacle"] for row in slot_geometry(checker, package))
    return labels


def common_closed_jaws(checker, initial, closed, opened_jaws, *, pose_family=None, progress=None,
                       contact_coordinates=False):
    from mplib.collision_detection.fcl import CollisionRequest

    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(closed)
    tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    start_jaws = closed[checker.jaws].copy()
    path = np.linspace(opened_jaws, start_jaws, 1 + max(1, int(np.ceil(np.max(abs(opened_jaws - start_jaws)) / .00015))))
    if pose_family is None:
        states = []
        for shift in (0., -.001, .001):
            pose = initial.copy()
            pose[0, 3] += shift
            states.append((dict(shift_m=shift), pose))
    else:
        poses = np.asarray(pose_family, dtype=float)
        if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2 or not np.isfinite(poses).all()
                or not np.allclose(poses[:, 3], [0., 0., 0., 1.])):
            raise Rejected("common closure requires a nonempty rigid pose family")
        states = [(dict(hypothesis=i), p) for i, p in enumerate(poses)]
    report = []
    for sample, jaws in enumerate(np.vstack((path, start_jaws - np.arange(1, 11)[:, None] * .00015))):
        q = closed.copy()
        q[checker.jaws] = jaws
        variants = []
        try:
            for identity, pose in states:
                contacts = [] if contact_coordinates else None
                if contacts is None:
                    pads, peak = pad_and_arm_contacts(checker, pose, q, tip, request)
                else:
                    pads, peak = pad_and_arm_contacts(checker, pose, q, tip, request, evidence=contacts)
                variant = dict(identity, pads=sorted(pads), depth_m=peak)
                if contacts is not None:
                    variant["finger_contacts"] = contacts
                variants.append(variant)
        except Rejected as exc:
            return None, dict(samples=sample + 1, terminal_trials=report, reason=str(exc),
                              rejected_jaws_m=jaws.tolist(), first_conflict=identity,
                              **({"conflict_finger_contacts": contacts} if contact_coordinates else {}))
        if sample >= len(path) - 1:
            report.append(dict(jaws_m=jaws.tolist(), hypotheses=variants))
        if progress is not None and (sample + 1) % 16 == 0:
            progress(dict(checked_jaw_samples=sample + 1, last_jaws_m=jaws.tolist(),
                          hypotheses_per_sample=len(states), both_pads_at_current_width=sum(
                              len(row["pads"]) == 2 for row in variants)))
        if all(len(row["pads"]) == 2 for row in variants):
            return q, dict(samples=sample + 1, terminal_trials=report, chosen_jaws_m=jaws.tolist(),
                           additional_inset_m=(start_jaws - jaws).tolist(), hypotheses_checked=len(states))
    return None, dict(samples=sample + 1, terminal_trials=report, reason="no common bilateral closure within 1.5 mm")


def lateral_pose_variant(pose, initial, shift, *, transport):
    offset = np.array([shift, 0., 0.])
    if transport:
        offset = pose[:3, :3] @ (initial[:3, :3].T @ offset)
    variant = pose.copy()
    variant[:3, 3] += offset
    return variant


def check_support_envelope(pose, surface, limits):
    deck_z, low, high = limits
    skin = surface @ pose[:3, :3].T + pose[:3, 3]
    z = skin[:, 2].min()
    if abs(z - deck_z) > .003:
        raise Rejected("swept skin no longer follows the shelf support plane")
    footprint = skin[skin[:, 2] <= z + .001, :2]
    margin = float(min((footprint - low).min(), (high - footprint).min()))
    if margin < .002:
        raise Rejected(f"swept skin support has {margin*1e3:.3f} mm deck margin, requires 2 mm")
    return margin


def front_setback(payload, meters, *, lateral_first=False):
    if not 0. <= meters <= .018 or not np.isfinite(meters):
        raise ValueError("front setback must be within the reviewed 18 mm window")
    staged = payload.copy()
    if not meters:
        return staged
    start = 0
    if lateral_first:
        turning = np.flatnonzero(np.max(abs(payload[:, :3, :3] - payload[0, :3, :3]), axis=(1, 2)) > 1e-8)
        if not len(turning) or turning[0] < 2:
            raise ValueError("lateral-first path requires a measured straight shelf-slide prefix")
        start = int(turning[0]) - 1
    staged[start:, 1, 3] -= meters
    prefix = np.repeat(payload[start:start+1], int(np.ceil(meters / .0005)) + 1, axis=0)
    prefix[:, 1, 3] -= np.linspace(0., meters, len(prefix))
    return np.vstack((payload[:start], prefix[:-1], staged[start:]))


def roll_segment_fractions(count, *, smooth=False):
    t = np.linspace(0., 1., count + 1)[1:]
    return t**3 * (10. - 15. * t + 6. * t**2) if smooth else t


def bounded_local_ik(palm, desired, cursor, indices, joint_limits, *, pose_feasibility=False,
                     reserve_travel=False):
    last = cursor[indices].copy()
    limits = np.asarray(joint_limits, dtype=float)[indices]
    low, high = np.maximum(last - .12, limits[:, 0]), np.minimum(last + .12, limits[:, 1])
    if reserve_travel and (not np.isfinite(limits).all() or not np.isfinite(last).all()
                           or not np.isfinite(desired).all() or pose_feasibility):
        raise ValueError("joint reserve needs finite bounds and direct local IK")
    if np.any(low >= high) or np.any(last < low) or np.any(last > high):
        return None, dict(reason="previous joint is outside the deterministic local IK bounds")

    def error(arm):
        q = cursor.copy()
        q[indices] = arm
        tip = palm(q)
        xyz = tip[:3, 3] - desired[:3, 3]
        angle = Rotation.from_matrix(tip[:3, :3].T @ desired[:3, :3]).as_rotvec()
        return xyz, angle

    preferred=last
    if reserve_travel:
        # Only bias redundant motion near a joint limit, never enlarge the reachable step.
        mid=limits.mean(axis=1)
        half=(limits[:,1]-limits[:,0])/2
        over=last-np.clip(last,mid-.6*half,mid+.6*half)
        preferred=last-np.clip(.2*over,-.04,.04)

    def residual(arm):
        xyz, angle = error(arm)
        return np.r_[xyz, .10 * angle, .0001 * (arm - preferred)]

    # At zero pose error the null-space preference alone has a tiny gradient.
    fit = least_squares(residual, last, bounds=(low, high), max_nfev=80, ftol=1e-10, xtol=1e-10,
                        gtol=1e-13 if reserve_travel else 1e-10)
    arm = fit.x
    xyz, angle = error(arm)
    constrained = None
    if pose_feasibility and (np.linalg.norm(xyz) > .0008 or np.linalg.norm(angle) > np.deg2rad(.5)):
        def objective(joints):
            xyz, _ = error(joints)
            return float(np.dot(xyz, xyz) / .0008**2 + .002 * np.sum((joints - last)**2))

        def feasibility(joints):
            xyz, angle = error(joints)
            return [1. - np.dot(xyz, xyz) / .000799**2, 1. - np.dot(angle, angle) / np.deg2rad(.499)**2]

        constrained = minimize(objective, arm, method="SLSQP", bounds=list(zip(low, high)),
                               constraints=({"type": "ineq", "fun": feasibility},),
                               options={"maxiter": 80, "ftol": 1e-10})
        arm = constrained.x
        xyz, angle = error(arm)
    report = dict(position_error_m=float(np.linalg.norm(xyz)), angle_error_deg=float(np.rad2deg(np.linalg.norm(angle))),
                  max_joint_step_rad=float(np.max(abs(arm - last))), active_bounds=fit.active_mask.tolist(),
                  evaluations=int(fit.nfev))
    if reserve_travel:
        report.update(reserve_rad=np.minimum(arm-limits[:,0],limits[:,1]-arm).tolist(),
                      preference_rad=(preferred-last).tolist())
        if (not np.isfinite(arm).all() or not np.isfinite(xyz).all() or not np.isfinite(angle).all()
                or np.any(arm<low) or np.any(arm>high)):
            return None,dict(reason="invalid joint reserve solution")
    if constrained is not None:
        report.update(pose_feasibility_solver_used=True, constraint_status=str(constrained.message),
                      constraint_iterations=int(constrained.nit))
    if report["position_error_m"] > .0008 or report["angle_error_deg"] > .5 or report["max_joint_step_rad"] > .12:
        return None, report
    q = cursor.copy()
    q[indices] = arm
    return q, report


def roll_arm_path(checker, initial, payload_path, closed, surface, limits, *, transport, resume_arm=None,
                  samples_per_segment=2, smooth_segments=False, contact_proxy_m=0., pose_family=None, progress=None,
                  local_ik=False, pose_feasibility=False):
    import mplib
    from mplib.collision_detection.fcl import CollisionRequest

    if contact_proxy_m:
        rotation = Rotation.from_matrix(payload_path[:, :3, :3] @ initial[:3, :3].T).magnitude()
        extent = np.linalg.norm(payload_path[:, :3, 3] - initial[:3, 3], axis=1)
        if (not transport or not smooth_segments or resume_arm is not None
                or np.max(rotation) > np.deg2rad(1.25) or np.max(extent) > .009):
            raise Rejected("the measured-contact witness is only reviewed for a short supported start")

    robot = checker.pp
    world = checker.world
    indices = checker.indices
    mask = np.ones(len(closed), dtype=bool)
    mask[indices] = False

    def palm(q):
        robot.pinocchio_model.compute_forward_kinematics(q)
        return robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()

    from_slot = checker.scene.plan_from_slot
    slot_from_plan = np.linalg.inv(from_slot)
    package_to_tip = np.linalg.solve(from_slot @ initial, palm(closed))
    tip_to_package = np.linalg.inv(package_to_tip)
    acm = world.get_allowed_collision_matrix()
    own_deck = [row["obstacle"] for row in slot_geometry(checker, initial)]
    report = dict(status="roll_arm_geometry_rejected", checked_samples=0, checked_waypoints=0,
                  pose_uncertainty_frame="package" if transport else "shelf",
                  peak_pad_depth_m=0., peak_waypoint_position_error_m=0., min_checked_deck_margin_m=None,
                  arm_path_rad=[])
    report.update(contact_proxy_m=contact_proxy_m, proxy_samples=0)
    cursor = closed.copy()
    if resume_arm is not None:
        arm = np.asarray(resume_arm, dtype=float)
        if arm.shape != (len(indices),) or not np.isfinite(arm).all():
            raise Rejected("reviewed arm prefix does not have a finite terminal command")
        cursor[indices] = arm
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    fractions = roll_segment_fractions(samples_per_segment, smooth=smooth_segments)
    family = None
    if pose_family is not None:
        poses = np.asarray(pose_family, dtype=float)
        if (not transport or poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) < 2
                or not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0., 0., 0., 1.])):
            raise Rejected("expected a nonempty transported observation family")
        family = [np.linalg.solve(initial, pose) for pose in poses]
    try:
        for index, target in enumerate(payload_path):
            desired = from_slot @ target @ package_to_tip
            if index == 0:
                q = cursor.copy()
            else:
                checker.place(initial, closed, attach=True)
                quat = Rotation.from_matrix(desired[:3, :3]).as_quat()[[3, 0, 1, 2]]
                desired_pose = mplib.Pose(p=desired[:3, 3], q=quat)

                def find_ik(allowed):
                    capture = StringIO()
                    try:
                        for label in allowed:
                            acm.set_entry(checker.label, label, True)
                        with redirect_stdout(capture):
                            status, joints = robot.IK(desired_pose, cursor.copy(), mask, n_init_qpos=8,
                                                      return_closest=True, verbose=True)
                    finally:
                        for label in allowed:
                            acm.set_entry(checker.label, label, False)
                    lines = sorted({line for line in capture.getvalue().splitlines() if line.startswith("Collision between")})
                    return status, joints, lines

                status, q, pairs = find_ik(own_deck)
                if (status != "Success" and family is not None and any(
                        checker.label in line and "mixed_shelf" in line for line in pairs)):
                    eligible = supported_ik_pairs(checker, target, np.asarray(family), surface, limits)
                    extra = sorted(label for label in eligible.difference(own_deck)
                                   if any(checker.label in line and label in line for line in pairs))
                    if extra:
                        report.setdefault("support_ik_retries", []).append(dict(waypoint=index, support_labels=extra))
                        status, q, pairs = find_ik([*own_deck, *extra])
                if status != "Success" and not pairs and local_ik:
                    local, diagnostic = bounded_local_ik(palm, desired, cursor, indices, robot.joint_limits,
                                                        pose_feasibility=pose_feasibility)
                    report.setdefault("local_ik_attempts", []).append(dict(diagnostic, waypoint=index,
                                                                          within_pose_gate=local is not None))
                    if local is not None:
                        q, status = local, "Success"
                if status != "Success":
                    report["ik_collision_pairs"] = pairs[:12]
                    raise Rejected(f"no continuous inverse solution: {status}")
                if np.max(abs(q[indices] - cursor[indices])) > .12:
                    raise Rejected("inverse solution changes branch")
            q[checker.jaws] = closed[checker.jaws]
            achieved = palm(q)
            e = np.linalg.norm(achieved[:3, 3] - desired[:3, 3])
            theta = Rotation.from_matrix(achieved[:3, :3].T @ desired[:3, :3]).magnitude()
            report["peak_waypoint_position_error_m"] = max(report["peak_waypoint_position_error_m"], float(e))
            if e > .0008 or theta > np.deg2rad(.5):
                raise Rejected("arm solution cannot track the shelf-supported package pose")
            probes = cursor + fractions[:, None] * (q - cursor) if index else (q,)
            if smooth_segments and index:
                previous = np.vstack((cursor, probes[:-1]))
                probes = np.stack(((previous + probes) / 2., probes), axis=1).reshape(-1, len(q))
            for probe in probes:
                tip = palm(probe)
                predicted = slot_from_plan @ tip @ tip_to_package
                packages = ((f"lateral offset {s*1e3:+g} mm", lateral_pose_variant(predicted, initial, s, transport=transport))
                            for s in (0., -.001, .001)) if family is None else (
                                (f"pose hypothesis {i}", predicted @ offset) for i, offset in enumerate(family))
                for label, package in packages:
                    margin = check_support_envelope(package, surface, limits)
                    prev = report["min_checked_deck_margin_m"]
                    report["min_checked_deck_margin_m"] = margin if prev is None else min(margin, prev)
                    slot_geometry(checker, package)
                    pads, penetration, used_proxy = verify_roll_pads(
                        checker, package, probe, tip, request, contact_proxy_m)
                    if pads != set(FINGERS):
                        raise Rejected(f"inner-pad contact is not bilateral at {label}")
                    report["peak_pad_depth_m"] = max(report["peak_pad_depth_m"], penetration)
                    report["checked_samples"] += 1
                    report["proxy_samples"] += int(used_proxy)
            cursor = q
            report["arm_path_rad"].append(q[indices].tolist())
            report["checked_waypoints"] += 1
            if progress is not None and (index + 1) % 8 == 0:
                progress(dict(report, status="checking_roll_arm_geometry"))
    except Rejected as exc:
        return dict(report, reason=str(exc), blocked_waypoint=index)
    finally:
        checker.place(initial, checker.start)
    return dict(report, status="roll_arm_geometry_checked", jaw_m=closed[checker.jaws].tolist())


def preview_supported_release(checker, initial, start_pose, closed, surface, limits, height, nominal_xy, *, transport):
    angle = float(np.rad2deg(np.arccos(np.clip(start_pose[2, 2], -1., 1.))))
    preview = dict(status="roll_release_geometry_rejected", release_tilt_deg=angle, settling_from_current_support=[])
    if not 8. < angle <= 20.:
        return dict(preview, reason="pose is outside the reviewed near-upright release window")
    deck_z = limits[0]
    trajectories = {}
    try:
        for shift in (0., -.001, .001):
            start = lateral_pose_variant(start_pose, initial, shift, transport=transport)
            lever = gravity_lever_m(start, surface, height)
            detail = dict(shift_m=shift, catalog_gravity_lever_m=lever, checked_poses=0)
            preview["settling_from_current_support"].append(detail)
            if lever < .001:
                raise Rejected("catalog does not provide a robust restoring lever")
            settle = []
            for package, _ in supported_poses(start, surface, deck_z, 1, rolling_contact=True, near_upright=True):
                check_support_envelope(package, surface, limits)
                slot_geometry(checker, package)
                settle.append(package)
                detail["checked_poses"] += 1
            center = settle[-1][:3, 3] + .5 * height * settle[-1][:3, 2]
            detail["predicted_final_xy_error_m"] = (center[:2] - nominal_xy).tolist()
            trajectories[shift] = settle
        preview.update(screen_open_roll(checker, closed, trajectories, checker.start[checker.jaws]))
    except Rejected as exc:
        preview["reason"] = str(exc)
    finally:
        checker.place(initial, checker.start)
    return preview


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, deck_mesh,
          recipe, candidate, transport, test_front_setback, lateral_first, bracketed_setback, preview_release):
    report = screen(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                    deck_mesh=deck_mesh, rolling_contact=True)
    if report["status"] != "deck_roll_payload_geometry_checked":
        return report
    initial = visual_matrix(report["observation"]["catalog_pose"])
    shift, angle = pose_distance(np.asarray(recipe["visual_pose_shelf"]), initial)
    report["approach_reference_error"] = dict(m=shift, deg=angle)
    try:
        if shift > .0005 or angle > .5:
            raise Rejected("fresh RGB-D pose is outside the archived grasp neighborhood")
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        opened = np.asarray(candidate["approach"]["arm_path_rad"], dtype=float)
        report["rechecked_open_samples"] = verify_open_replay(checker, initial, opened)
        closed = checker.start.copy()
        closed[checker.indices] = opened[-1]
        closed[checker.jaws] = candidate["carry_preview"]["start_closed_jaws_m"]
        closed, report["common_closure"] = common_closed_jaws(checker, initial, closed, checker.start[checker.jaws])
        if closed is None:
            return dict(report, status="roll_arm_geometry_rejected", arm_check_reason=report["common_closure"]["reason"])
        deck_z = float(nominal[0, 2] + .004)
        limits = (deck_z, *deck_bounds(deck_mesh, deck_z))
        surface = model.support_points(144)
        for row in report["checks"]:
            stack = row.get("nominal_payload_path_shelf")
            # A reversed catalog axis does not assert that the original base is down.
            if row["direction"] == 1 and stack is not None:
                if test_front_setback and not np.isclose(abs(row["slide_x_m"]), .006):
                    continue
                row["arm_checks"] = []
                setbacks = (0.,)
                if test_front_setback:
                    setbacks = (.009, .008, .010) if bracketed_setback else (.006, .012, .018)
                for setback in setbacks:
                    path = front_setback(np.asarray(stack, dtype=float), setback, lateral_first=lateral_first)
                    checked = roll_arm_path(checker, initial, path, closed, surface, limits, transport=transport)
                    checked["front_setback_m"] = setback
                    checked["lateral_first"] = lateral_first
                    row["arm_checks"].append(checked)
                    if preview_release and checked["checked_waypoints"]:
                        index = checked["checked_waypoints"] - 1
                        angle = float(np.rad2deg(np.arccos(np.clip(path[index, 2, 2], -1., 1.))))
                        if 12. <= angle <= 20.:
                            last = closed.copy()
                            last[checker.indices] = checked["arm_path_rad"][-1]
                            checked["near_upright_release"] = preview_supported_release(checker, initial, path[index], last,
                                surface, limits, float(model.z[-1]), nominal[:, :2].mean(axis=0), transport=transport)
                    if checked["status"] == "roll_arm_geometry_checked":
                        center = path[-1, :3, 3] + .5 * model.z[-1] * path[-1, :3, 2]
                        checked["final_xy_error_m"] = (center[:2] - nominal[:, :2].mean(axis=0)).tolist()
                        checked["payload_path_shelf"] = path.tolist()
                        report["status"] = checked["status"]
                        return report
        report["status"] = "roll_arm_geometry_rejected"
    except Rejected as exc:
        return dict(report, status="roll_arm_geometry_rejected", arm_check_reason=str(exc))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for file in ("root", "aligned-stations", "recipe", "out"):
        p.add_argument("--" + file, type=Path, required=True)
    p.add_argument("--recipe-sha256", required=True)
    p.add_argument("--transported-pose-uncertainty", action="store_true")
    p.add_argument("--test-front-setback", action="store_true")
    p.add_argument("--lateral-first", action="store_true")
    p.add_argument("--bracketed-setback", action="store_true")
    p.add_argument("--preview-release", action="store_true")
    a = p.parse_args()
    if a.test_front_setback and not a.transported_pose_uncertainty:
        p.error("the front-setback test requires a tracked grip-frame uncertainty envelope")
    if a.lateral_first and not a.test_front_setback:
        p.error("the lateral-first comparison requires the front-setback test")
    if a.bracketed_setback and not a.lateral_first:
        p.error("the bracketed comparison requires the measured lateral-first path")
    if a.preview_release and not a.bracketed_setback:
        p.error("near-upright release requires the measured bracketed roll prefix")
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    _, recipe, candidate = require_recipe(a.recipe, a.recipe_sha256)
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    profile = "cherry_pivot_threshold"
    IMPULSES[profile] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "CherrySodaCan", True, selected_impulse=profile,
        scan=partial(probe, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     deck_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb", recipe=recipe, candidate=candidate,
                     transport=a.transported_pose_uncertainty, test_front_setback=a.test_front_setback,
                     lateral_first=a.lateral_first, bracketed_setback=a.bracketed_setback,
                     preview_release=a.preview_release),
        published_shelf=shelf, aligned_stations=(stations, hashlib.sha256(stations.read_bytes()).hexdigest()),
        disturbance=partial(bump, speed_budget=None))
