"""Check stationary inner-pad contact before releasing the wine bottle's palm support."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from dataset_station import as_array, capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_inward_support import probe_inward_roll
from full_shelf_recovery_probe import matrix
from full_shelf_supported_grasp import (approach_guard_reference, approach_pace_ok, catalog_palm_anchor,
                                        fixed_payload_support_sweep, guarded_feedback_prefix, palm_hypotheses,
                                        screen_static_endpoint)
from full_shelf_supported_pivot import test_pivot
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline, rotate_about_point, slow_segments
from full_shelf_visual_probe import run
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import FINGERS, SharedExitCheck
from visual_closure import measure_pad_envelope
from wine_deck_step29 import STATIONS_SHA


START_SHA = "33340b6c32dd0f6f2088491516324490ab90d379fd43d07d0aae502c5108e6ac"
JAW_STEP = .00025
SINGLE_PAD_STEP = .00015
TRANSVERSE_SHA = "1de8246eb7fa7ab408809491c0dc79881f3711b212f625ae913eb17cd45b029a"
SINGLE_PAD_ROUTE_SHA = "9f75f554922a924f64e1095b1befbff364636e810a239b4f90542b97bd11712a"


def common_jaw_path(initial, finish, step=JAW_STEP):
    initial = np.asarray(initial, dtype=float)
    if initial.shape != (2,) or not np.isfinite(initial).all() or not .0 <= finish < min(initial):
        raise Rejected("invalid common bilateral jaw path")
    asymmetry = float(np.ptp(initial))
    if asymmetry >= .5 * step:
        raise Rejected("observed opening cannot enter the common gripper command within one bounded step")
    count = 1 + int(np.ceil(np.max(initial - finish) / (step - asymmetry)))
    path = np.linspace(initial, [finish, finish], count)
    path[1:] = path[1:].min(axis=1, keepdims=True)
    return path


def neck_interval(model, anchor_height):
    z, radius = np.asarray(model.z), np.asarray(model.radius)
    cap = .58 * float(radius.max())
    narrow = radius <= cap
    i = int(np.argmin(abs(z - anchor_height)))
    if not narrow[i]:
        raise Rejected("support anchor is not on the narrow neck profile")
    lo, hi = i, i
    while lo > 0 and narrow[lo - 1]:
        lo -= 1
    while hi + 1 < len(z) and narrow[hi + 1]:
        hi += 1
    return float(z[lo]), float(z[hi])


def contact_on_bottle(palm_point, bottle_from_palm, model, neck):
    xyz = bottle_from_palm[:3, :3] @ palm_point + bottle_from_palm[:3, 3]
    height = float(xyz[2])
    return dict(bottle_m=xyz.tolist(), axial_height_m=height, radial_distance_m=float(np.linalg.norm(xyz[:2])),
                catalog_radius_m=float(np.interp(height, model.z, model.radius)),
                region=("below_narrow_neck" if height < neck[0] else "above_narrow_neck" if height > neck[1]
                        else "narrow_neck"))


def candidate(checker, bottle_pose, radial_model, *, terminal=None):
    pair, variants = palm_hypotheses(checker, bottle_pose)
    anchor = catalog_palm_anchor(checker, bottle_pose, pair)
    object_plan = checker.scene.plan_from_slot @ bottle_pose
    height = float((anchor - object_plan[:3, 3]) @ object_plan[:3, 2])
    bands = np.asarray(radial_model.z)
    radii = np.interp(np.clip(height + np.array([-.008, 0., .008]), bands[0], bands[-1]), bands, radial_model.radius)
    q = checker.start.copy() if terminal is None else terminal.copy()
    jaw_min = max(0., float(radii.min()) - .0025)
    neck = neck_interval(radial_model, height)
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    plan_from_palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    # pad_contact uses radius minus 2.5 mm as the lower command limit, not as a collision shape.
    result = dict(status="stationary_pads_not_admitted", anchor_height_m=height,
                  visual_band_radii_m=radii.tolist(), minimum_scan_jaw_m=jaw_min,
                  initial_jaws_m=q[checker.jaws].tolist(), hypotheses=[], neck_interval_m=list(neck))
    if not .008 <= jaw_min < min(q[checker.jaws]) or max(radii) > .035:
        return dict(result, reason="measured support band is outside the reviewed stationary closure range")

    individual = []
    for i, (pose, cap) in enumerate(variants):
        witnesses = {}
        bottle_from_palm = np.linalg.solve(checker.scene.plan_from_slot @ pose, plan_from_palm)
        row = dict(hypothesis=i)
        result["hypotheses"].append(row)

        def record(item):
            if not item["fingertip"] or item["palm_m"] is None:
                return
            finger, = set(item["pair"]) & set(FINGERS)
            geometry = contact_on_bottle(np.asarray(item["palm_m"]), bottle_from_palm, radial_model, neck)
            if finger not in witnesses:
                witnesses[finger] = dict(first=dict(item, **geometry), optical_depth_range_m=[None, None],
                                         axial_height_range_m=[None, None], observed_regions=[])
            extent = witnesses[finger]["optical_depth_range_m"]
            z = item["palm_m"][2]
            extent[0] = min(z, extent[0]) if extent[0] is not None else z
            extent[1] = max(z, extent[1]) if extent[1] is not None else z
            axial = witnesses[finger]["axial_height_range_m"]
            h = geometry["axial_height_m"]
            axial[0] = min(h, axial[0]) if axial[0] is not None else h
            axial[1] = max(h, axial[1]) if axial[1] is not None else h
            if geometry["region"] not in witnesses[finger]["observed_regions"]:
                witnesses[finger]["observed_regions"].append(geometry["region"])

        try:
            pad = checker.pad_contact(pose, q, jaw_min + .0025, max_jaw_step_m=JAW_STEP,
                                      palm_support_max_m=cap, observe_contact=record)
            individual.append(pad)
            row["pads"] = pad
        except Rejected as exc:
            row["reason"] = str(exc)
        row["finger_witnesses"] = witnesses
    if len(individual) != len(variants):
        return result
    end = min(min(row["jaws_m"]) for row in individual)
    path = common_jaw_path(q[checker.jaws], end)
    try:
        result["common_path_checks"] = [checker.pad_contact(pose, q, jaw_min + .0025, jaw_path_m=path,
                                                           max_jaw_step_m=JAW_STEP, palm_support_max_m=cap)
                                        for pose, cap in variants]
    except Rejected as exc:
        return dict(result, reason=str(exc))
    return dict(result, status="stationary_pads_geometry_verified", jaw_path_m=path.tolist())


def axial_relocation_audit(direct):
    if "neck_interval_m" not in direct:
        return dict(status="neck_contact_band_not_verified")
    low, high = direct["neck_interval_m"]
    anchor = direct["anchor_height_m"]
    first = [row["finger_witnesses"]["r_gripper_finger_link"]["first"]["axial_height_m"]
             for row in direct["hypotheses"] if "r_gripper_finger_link" in row["finger_witnesses"]]
    if len(first) != 3:
        return dict(status="neck_contact_band_not_verified")
    need = max(0., low + .002 - min(first))
    available = max(0., high - .002 - anchor)
    return dict(status=("axial_shift_cannot_preserve_neck_support" if need > available else
                        "axial_shift_not_needed" if need == 0. else "axial_shift_candidate"),
                first_contact_heights_m=first, required_raise_m=need, available_neck_raise_m=available)


def raise_along_profile(palm, axis, radial, height, model, displacement):
    r0, r1 = np.interp([height, height + displacement], model.z, model.radius)
    goal = palm.copy()
    goal[:3, 3] += displacement * axis + (r1 - r0) * radial
    return goal


def transverse_rotation(optical_axis, bottle_axis):
    projected = optical_axis - (optical_axis @ bottle_axis) * bottle_axis
    norm = float(np.linalg.norm(projected))
    if norm < .05:
        raise Rejected("the tip axis does not determine a unique transverse turn")
    projected /= norm
    cross = np.cross(optical_axis, projected)
    angle = np.arctan2(np.linalg.norm(cross), optical_axis @ projected)
    return cross * (angle / np.linalg.norm(cross)) if angle > 1e-10 else np.zeros(3)


def transverse_reference(checker, pose, lifted_q):
    from mplib.collision_detection.fcl import CollisionRequest

    pair, variants = palm_hypotheses(checker, pose)
    checker.place(pose, lifted_q)
    support = []
    for hit in checker.world.check_collision(CollisionRequest(num_max_contacts=32, enable_contact=True)):
        if tuple(sorted((hit.link_name1, hit.link_name2))) == pair:
            support.extend(np.asarray(x.pos) for x in hit.res.get_contacts() if np.isfinite(x.pos).all())
    if not support or np.max(np.ptp(support, axis=0)) > .025:
        raise Rejected("raised terminal does not have a compact palm contact")
    point = np.median(support, axis=0)
    package = checker.scene.plan_from_slot @ pose
    axis = package[:3, 2]
    offset = point - package[:3, 3]
    height = float(offset @ axis)
    outward = offset - height * axis
    if np.linalg.norm(outward) < .008:
        raise Rejected("raised contact does not define a reliable radial direction")
    outward /= np.linalg.norm(outward)
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(lifted_q)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    rotvec = transverse_rotation(palm[:3, 2], axis)
    return pair, variants, package, point, height, outward, palm, rotvec


def aimed_terminal(palm, point, rotvec, fraction, surface, package):
    target = rotate_about_point(palm, point, Rotation.from_rotvec(rotvec * fraction).as_matrix())
    center = None
    try:
        envelope = measure_pad_envelope(surface, np.linalg.solve(target, package), (0.,))
        target[:3, 3] += np.clip(envelope.center_m, -.003, .003) * target[:3, 1]
        center = envelope.center_m
    except ValueError:
        pass
    return target, center


def terminal_transverse(checker, pose, model, lifted_q):
    result = dict(status="transverse_terminal_not_admitted", candidates=[])
    try:
        _, variants, package, point, height, outward, palm, rotvec = transverse_reference(checker, pose, lifted_q)
    except Rejected as exc:
        return dict(result, reason=str(exc))
    pair = tuple(sorted((checker.label, "gripper_link")))
    result["required_turn_deg"] = float(np.rad2deg(np.linalg.norm(rotvec)))
    radius = float(np.interp(height, model.z, model.radius))
    mask = np.ones(len(lifted_q), dtype=bool)
    mask[checker.indices] = False
    surface = model.support_points(144)
    for fraction in (.60, .80, 1.):
        target, center = aimed_terminal(palm, point, rotvec, fraction, surface, package)
        row = dict(fraction=fraction, optical_axis_agreement=float(target[:3, 2] @ package[:3, 2]),
                   catalog_center_m=center)
        result["candidates"].append(row)
        end = screen_static_endpoint(checker, pose, target, outward, pair, variants, mask, radius,
                                     jaw_center_search=True, jaw_step_m=JAW_STEP, fine_support=True)
        row["terminal"] = {k: v for k, v in end.items() if k != "terminal_q"}
        if end["status"] == "static_endpoint_checked":
            row["common_pads"] = candidate(checker, pose, model, terminal=end["terminal_q"])
            if row["common_pads"]["status"] == "stationary_pads_geometry_verified":
                result["status"] = "transverse_terminal_geometry_verified"
                result["terminal_joints_rad"] = end["terminal_q"][checker.indices].tolist()
                break
    return result


def archived_single_pad(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRANSVERSE_SHA:
        raise ValueError("transverse reference checksum differs from the checked pad witness")
    trial, = json.loads(raw)["trials"]
    candidates = trial["active_view"]["neck_handoff"]["raised_band"]["candidates"]
    if trial["slot"] != [4, 1, 1] or trial["case"] != "GenericRedWineBottle" or trial["impulse"] != "nudge":
        raise ValueError("archived single pad must come from the checked wine-bottle disturbance")
    row = candidates[0]
    terminals = row["transverse_terminal"]["candidates"][0]
    finger = "r_gripper_finger_link"
    references = []
    for endpoint in terminals["terminal"]["rejected_endpoints"]:
        first = endpoint.get("first_pad_contact", {}).get(finger, {})
        if (endpoint.get("palm_verified") and endpoint["jaw_lateral_m"] == 0. and first.get("palm_m")
                and -.024 <= first["palm_m"][2] <= .026 and 0. < first["depth_m"] <= .003):
            references.append(endpoint)
    if not references:
        raise ValueError("archived recipe lacks the valid right-finger witness")
    return dict(raise_m=row["raise_m"], fraction=terminals["fraction"], finger=finger,
                outward_m=[p["outward_m"] for p in references[:4]])


def checked_single_pad_route(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SINGLE_PAD_ROUTE_SHA:
        raise ValueError("single-pad route hash differs from the independently checked path")
    report = json.loads(raw)
    trial, = report["trials"]
    chosen, = trial["active_view"]["neck_handoff"]["raised_band"]["candidates"]
    row = chosen["single_pad"]
    path = np.asarray(row["arm_path_rad"], dtype=float)
    jaws = np.asarray(row["jaw_path_m"], dtype=float)
    if (report["aligned_stations_sha256"] != STATIONS_SHA or trial["slot"] != [4, 1, 1]
            or trial["case"] != "GenericRedWineBottle" or trial["impulse"] != "nudge"
            or row["status"] != "single_pad_route_verified" or row["arm_commands"] or row["closure_commands"]
            or row["supported_side"] != "r_gripper_finger_link" or path.shape != (246, 7) or jaws.shape != (122, 2)
            or [h["samples"] for h in row["support_sweep"]] != [492, 492, 492]
            or not np.isfinite(path).all() or not np.isfinite(jaws).all()
            or not np.allclose(path[-1], row["terminal_arm_rad"], rtol=0., atol=1e-8)
            or not np.allclose(jaws[1:, 0], jaws[1:, 1], rtol=0., atol=1e-9)
            or np.any(np.diff(jaws, axis=0) > 1e-9) or np.any(-np.diff(jaws, axis=0) > SINGLE_PAD_STEP + 1e-9)):
        raise ValueError("single-pad route does not match the previously verified right-pad experiment")
    return path, jaws, row["supported_side"]


def single_pad_endpoint(checker, pose, model, lifted_q, reference, dt):
    import mplib

    pair, variants, package, point, height, outward, palm, rotvec = transverse_reference(checker, pose, lifted_q)
    goal, center = aimed_terminal(palm, point, rotvec, reference["fraction"], model.support_points(144), package)
    quat = Rotation.from_matrix(goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
    seed = checker.start.copy()
    arm = checker.indices
    mask = np.ones(len(seed), dtype=bool)
    mask[arm] = False
    radius = float(np.interp(height, model.z, model.radius))
    group = {reference["finger"]}
    acm = checker.world.get_allowed_collision_matrix()
    rows = []
    result = dict(status="single_pad_not_admitted", geometry_only=True, arm_commands=0, closure_commands=0,
                  catalog_center_m=center, attempts=rows)
    for relief in reference["outward_m"]:
        row = dict(outward_m=relief)
        rows.append(row)
        checker.place(pose, seed)
        acm.set_entry(*pair, True)
        try:
            status, terminal = checker.pp.IK(mplib.Pose(p=goal[:3, 3] + relief * outward, q=quat), seed.copy(), mask,
                                             n_init_qpos=3, return_closest=True)
        finally:
            acm.set_entry(*pair, False)
        row["ik"] = str(status)
        if status != "Success":
            continue
        try:
            separate = [checker.pad_contact(p, terminal, radius, required_pads=group,
                                            max_jaw_step_m=SINGLE_PAD_STEP, palm_support_max_m=cap)
                        for p, cap in variants]
            row["separate_witnesses"] = separate
            common = common_jaw_path(terminal[checker.jaws], min(min(w["jaws_m"]) for w in separate), SINGLE_PAD_STEP)
            row["common_witnesses"] = [checker.pad_contact(p, terminal, radius, required_pads=group, jaw_path_m=common,
                                                           max_jaw_step_m=SINGLE_PAD_STEP, palm_support_max_m=cap)
                                       for p, cap in variants]
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        result.update(status="single_pad_endpoint_verified", terminal_arm_rad=terminal[arm].tolist(),
                      jaw_path_m=common.tolist(), supported_side=reference["finger"])

        # Keep the palm contact frame as the moving pivot while changing pose, rather than raising first.
        try:
            start_point = catalog_palm_anchor(checker, pose, pair)
            fk = checker.pp.pinocchio_model
            fk.compute_forward_kinematics(seed)
            start = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
            fk.compute_forward_kinematics(terminal)
            end = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
            local = start[:3, :3].T @ (start_point - start[:3, 3])
            end_point = end[:3, :3] @ local + end[:3, 3]
            twist = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()

            def guide(u):
                R = Rotation.from_rotvec(twist * u).as_matrix() @ start[:3, :3]
                g = start.copy()
                g[:3, :3] = R
                g[:3, 3] = start_point + u * (end_point - start_point) - R @ local
                return g

            schedule = np.linspace(0., 1., 17)[1:-1]
            nodes, result["support_keyframes"] = adaptive_support_nodes(
                checker, pose, seed, mask, guide, outward, pair, fractions=schedule, max_outward_m=.004,
                max_branch_bisections=2, refine_contact_depths=True, support_headroom_m=.000025)
            if (not nodes or not result["support_keyframes"] or "inset_m" not in result["support_keyframes"][-1]
                    or result["support_keyframes"][-1]["fraction"] != schedule[-1]
                    or np.max(abs(nodes[-1] - terminal[arm])) > .07):
                raise Rejected("no shallow palm route to the verified single-pad posture")
            keyframes = [*nodes, terminal[arm]]
            result["support_arm_keyframes_rad"] = [np.asarray(x).tolist() for x in keyframes]
            timings = (("stop_at_nodes", lambda: slow_segments(seed[arm], keyframes, dt)),
                       ("continuous", lambda: paced_support_spline(seed[arm], keyframes, dt, local_timing=True)))
            result["timing_candidates"] = []
            for name, make in timings:
                timing = dict(method=name)
                result["timing_candidates"].append(timing)
                try:
                    path = make()
                    timing["commands"] = len(path)
                    if len(path) > 360:
                        raise Rejected("single-pad transition exceeds the slow motion budget")
                    if (not np.allclose(path[-1], terminal[arm], atol=1e-8, rtol=0.) or
                            not approach_pace_ok(np.repeat(seed[arm][None], 2, axis=0),
                                                 np.vstack((path, path[-1:])), dt)):
                        raise Rejected("retiming changes the terminal or exceeds the existing velocity or acceleration bounds")
                    result["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
                    return dict(result, status="single_pad_route_verified", arm_path_rad=path.tolist())
                except Rejected as exc:
                    timing["reason"] = str(exc)
            raise Rejected("no timed route retained the checked shallow palm support")
        except Rejected as exc:
            result["transition_reason"] = str(exc)
            return result
    return result


def screen_raised_band(checker, pose, model, direct, dt, *, transverse=False, single_pad=None):
    band = direct["axial_relocation"]
    result = dict(status="raised_band_not_admitted", arm_commands=0, closure_commands=0, candidates=[])
    if band["status"] != "axial_shift_candidate":
        return dict(result, reason="finger geometry does not identify a reachable higher band during palm support")
    pair, variants = palm_hypotheses(checker, pose)
    q = checker.start.copy()
    mask = np.ones(len(q), dtype=bool)
    mask[checker.indices] = False
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    package = checker.scene.plan_from_slot @ pose
    axis = package[:3, 2]
    point = catalog_palm_anchor(checker, pose, pair)
    height = float((point - package[:3, 3]) @ axis)
    radial = point - package[:3, 3] - height * axis
    if np.linalg.norm(radial) < .008:
        return dict(result, reason="measured palm support has no reliable radial direction")
    radial /= np.linalg.norm(radial)
    minimum = band["required_raise_m"]
    maximum = min(.016, band["available_neck_raise_m"])
    if minimum > maximum:
        return dict(result, reason="required raise exceeds the local wrist and neck limits")
    if single_pad is not None and abs(single_pad["raise_m"] - minimum) > 1e-6:
        return dict(result, reason="live shoulder clearance no longer matches the checked raised endpoint")
    choices = [minimum] if single_pad is not None else sorted({minimum, min(maximum, minimum + .004)})
    for displacement in choices:
        row = dict(raise_m=displacement)
        result["candidates"].append(row)

        def lift(u):
            return raise_along_profile(palm, axis, radial, height, model, displacement * u)

        try:
            nodes, row["keyframes"] = adaptive_support_nodes(
                checker, pose, q, mask, lift, radial, pair,
                fractions=np.linspace(0., 1., int(np.ceil(displacement / .002)) + 1)[1:], max_outward_m=.004,
                max_branch_bisections=2, refine_contact_depths=True)
            if not nodes or row["keyframes"][-1]["fraction"] != 1. or "inset_m" not in row["keyframes"][-1]:
                raise Rejected("no continuous verified palm support while entering the higher band")
            path = slow_segments(q[checker.indices], nodes, dt)
            if len(path) > 180:
                raise Rejected("higher band exceeds the bounded slow-wrist timing budget")
            at_end = q.copy()
            at_end[checker.indices] = path[-1]
            if single_pad is not None:
                row["single_pad"] = single_pad_endpoint(checker, pose, model, at_end, single_pad, dt)
                return dict(result, status=row["single_pad"]["status"])
            row["pads"] = candidate(checker, pose, model, terminal=at_end)
            row["axial_relocation"] = axial_relocation_audit(row["pads"])
            if row["pads"]["status"] != "stationary_pads_geometry_verified":
                if transverse:
                    row["transverse_terminal"] = terminal_transverse(checker, pose, model, at_end)
                    if row["transverse_terminal"]["status"] == "transverse_terminal_geometry_verified":
                        return dict(result, status="raised_transverse_terminal_geometry_verified")
                raise Rejected("the raised endpoint cannot establish a common inner-pad pinch")
            try:
                row["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
            except Rejected as initial_rejection:
                row["initial_sweep_rejection"] = str(initial_rejection)
                fractions = np.linspace(0., 1., int(np.ceil(displacement / .0015)) + 1)[1:-1]
                refined, row["shallow_keyframes"] = adaptive_support_nodes(
                    checker, pose, q, mask, lift, radial, pair,
                    fractions=fractions, max_outward_m=.004, max_branch_bisections=2,
                    refine_contact_depths=True, support_headroom_m=.000035)
                if (not refined or not row["shallow_keyframes"] or "inset_m" not in row["shallow_keyframes"][-1]
                        or row["shallow_keyframes"][-1]["fraction"] != fractions[-1]
                        or np.max(abs(refined[-1] - at_end[checker.indices])) > .07):
                    raise Rejected("shallower path cannot connect to the checked closure posture") from initial_rejection
                path = slow_segments(q[checker.indices], [*refined, at_end[checker.indices]], dt)
                if len(path) > 180:
                    raise Rejected("shallower path exceeds the bounded slow-wrist timing budget")
                row["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
            return dict(result, status="raised_band_bilateral_geometry_verified", arm_path_rad=path.tolist())
        except Rejected as exc:
            row["reason"] = str(exc)
    return result


def pad_roll_candidates(anchor_palm, contacts, *, coupled_axis=False):
    contacts = np.asarray(contacts, dtype=float)
    if contacts.ndim != 2 or contacts.shape[1] != 3 or not np.isfinite(contacts).all():
        raise ValueError("pad roll requires measured fingertip contact points")
    axis = np.array([1., 0., 0.])
    if coupled_axis:
        x, y, _ = contacts.mean(axis=0) - anchor_palm
        radius = np.hypot(x, y)
        if radius < .008:
            raise Rejected("contact points do not define a reliable transverse roll axis")
        axis = np.array([y, -x, 0.]) / radius
    preferred = []
    for angle in (-8., -6., -4., -2., 2., 4., 6., 8.):
        turn = Rotation.from_rotvec(-np.deg2rad(angle) * axis)
        shifted = anchor_palm + turn.apply(contacts - anchor_palm)
        if np.max(shifted[:, 2]) <= .024 and np.min(shifted[:, 2]) >= -.022:
            preferred.append((angle, float(np.max(shifted[:, 2])), axis.tolist()))
    return sorted(preferred, key=lambda a: abs(a[0]))


def screen_pad_roll(checker, pose, model, direct, dt, *, coupled_axis=False):
    points = [row["finger_witnesses"]["r_gripper_finger_link"]["first"]["palm_m"] for row in direct.get("hypotheses", ())
              if "r_gripper_finger_link" in row.get("finger_witnesses", {})]
    if len(points) != 3:
        return dict(status="pad_roll_screen_not_admitted", reason="three consistent first-contact witnesses are required")
    pair, variants = palm_hypotheses(checker, pose)
    anchor_plan = catalog_palm_anchor(checker, pose, pair)
    q = checker.start.copy()
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    palm = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    local = palm[:3, :3].T @ (anchor_plan - palm[:3, 3])
    trials = pad_roll_candidates(local, points, coupled_axis=coupled_axis)
    rows = []
    outcome = dict(status="pad_roll_screen_not_admitted", palm_anchor_m=local.tolist(), candidates=rows,
                   arm_commands=0, closure_commands=0, coupled_axis=coupled_axis)
    axis = (checker.scene.plan_from_slot @ pose)[:3, 2]
    radial = anchor_plan - (checker.scene.plan_from_slot @ pose)[:3, 3]
    radial -= (radial @ axis) * axis
    if np.linalg.norm(radial) < .008:
        return dict(outcome, reason="support radial direction is not well defined")
    radial /= np.linalg.norm(radial)
    mask = np.ones(len(q), dtype=bool)
    mask[checker.indices] = False
    for angle, predicted_depth, axis_local in trials:
        row = dict(angle_deg=angle, predicted_first_contact_depth_m=predicted_depth, axis_palm=axis_local)
        rows.append(row)

        def aim(t):
            turn = Rotation.from_rotvec(np.deg2rad(t * angle) * (palm[:3, :3] @ axis_local)).as_matrix()
            return rotate_about_point(palm, anchor_plan, turn)

        try:
            nodes, row["keyframes"] = adaptive_support_nodes(
                checker, pose, q, mask, aim, radial, pair, max_outward_m=.003,
                max_branch_bisections=2, refine_contact_depths=True)
            if not nodes or row["keyframes"][-1]["fraction"] != 1. or "inset_m" not in row["keyframes"][-1]:
                raise Rejected("no continuous shallow palm route to the new wrist pose")
            arm_path = slow_segments(q[checker.indices], nodes, dt)
            if len(arm_path) > 120:
                raise Rejected("pad roll exceeds the slow wrist command budget")
            row["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, arm_path)
            row["checked_wrist_path_rad"] = arm_path.tolist()
            terminal = q.copy()
            terminal[checker.indices] = arm_path[-1]
            row["bilateral_screen"] = candidate(checker, pose, model, terminal=terminal)
            row["axial_relocation"] = axial_relocation_audit(row["bilateral_screen"])
            if row["bilateral_screen"]["status"] == "stationary_pads_geometry_verified":
                return dict(outcome, status="pad_roll_bilateral_geometry_verified", arm_path_rad=arm_path.tolist())
        except Rejected as exc:
            row["reason"] = str(exc)
    return outcome


def physical_close(hold, shelf, target, path, checker, *, required_pads=None):
    env = hold.env
    reference = matrix(target)
    frame = np.linalg.inv(matrix(shelf))
    axis0 = (frame @ reference)[:3, 2]
    names = entity_names(target)
    deck = entity_names(shelf)
    stock = [(x, matrix(x)[:3, 3]) for x in env.actors["products"].values() if x is not target]
    neighbors = {name for x, _ in stock for name in entity_names(x)}
    robot = {name for link in hold.robot.get_links() for name in entity_names(link)}
    initial_contacts = scene_contacts(env)
    palm_pairs = {pair for pair in initial_contacts if "gripper_link" in pair and names.intersection(pair)}
    deck_pairs = {pair for pair in initial_contacts if deck.intersection(pair) and names.intersection(pair)}
    result = dict(status="guarded_stationary_close_stop", closure_commands=0, independent_standing=False,
                  closing_force_peak_n=[0., 0.], max_neighbor_m=0.)
    if not palm_pairs or not deck_pairs:
        return dict(result, reason="palm and deck must both carry the initial bottle")
    arm = hold.joints_now()[4:11].copy()
    order = ("l_gripper_finger_link", "r_gripper_finger_link")
    required = set(FINGERS) if required_pads is None else set(required_pads)
    if not required or not required <= set(FINGERS):
        raise ValueError("closure requires a valid intended support pad")
    result["required_pads"] = sorted(required)
    palm_link = next(x for x in hold.robot.get_links() if x.name == "gripper_link")
    fk = checker.pp.pinocchio_model
    fk.compute_forward_kinematics(checker.start)
    plan_from_tip = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    world_from_tip = checker.planner.world_from_plan.to_transformation_matrix() @ plan_from_tip
    palm_from_tip = np.linalg.solve(matrix(palm_link), world_from_tip)
    previous = env._after_simulation_step
    missing = 0
    bilateral = 0
    prefix = 0
    support_run = 0
    support_peak = 0

    def monitor():
        nonlocal missing, bilateral, prefix, support_run, support_peak
        previous()
        active = scene_contacts(env)
        side_contacts = set()
        missing = 0 if palm_pairs.intersection(active) and deck_pairs.intersection(active) else missing + 1
        if missing > 4:
            raise Rejected("the palm or deck lost sustained support")
        for pair, impulse in active.items():
            pair_names = set(pair)
            if names.intersection(pair):
                if neighbors.intersection(pair) and (pair not in initial_contacts or impulse > initial_contacts[pair] + .004):
                    raise Rejected("new or increased target-neighbor contact")
            if not (robot.intersection(pair) and (names | deck | neighbors).intersection(pair)):
                continue
            if pair in palm_pairs and impulse <= .045:
                continue
            if names.intersection(pair) and set(FINGERS).intersection(pair) and impulse <= .045:
                side_contacts.update(set(FINGERS).intersection(pair))
            else:
                raise Rejected("unexpected or excessive contact during wrist-fixed closure")
        actual = matrix(target)
        axis = (frame @ actual)[:3, 2]
        rot = np.rad2deg(np.arccos(np.clip(axis @ axis0, -1., 1.)))
        if rot > .7 or np.linalg.norm(actual[:3, 3] - reference[:3, 3]) > .001:
            raise Rejected("bottle moved outside the original support window during closure")
        forces = [float(np.linalg.norm(as_array(env.scene.get_pairwise_contact_forces(link, target))))
                  for link in (env.agent.finger1_link, env.agent.finger2_link)]
        if not np.isfinite(forces).all() or max(forces) > 1.2:
            raise Rejected("finger force exceeded the reviewed stationary limit")
        result["closing_force_peak_n"] = np.maximum(result["closing_force_peak_n"], forces).tolist()
        pads = set()
        tip_from_world = np.linalg.inv(matrix(palm_link) @ palm_from_tip)
        for contact in env.scene.get_contacts():
            pair = {getattr(body, "entity", body).name for body in contact.bodies}
            fingers = pair & side_contacts
            if not fingers or not pair.intersection(names):
                continue
            for point in contact.points:
                depth = float(tip_from_world[2, :3] @ point.position + tip_from_world[2, 3])
                if -.024 <= depth <= .026 and np.linalg.norm(point.impulse) > 1e-5:
                    pads.update(fingers)
        bilateral = bilateral + 1 if pads == set(FINGERS) and min(forces) >= .35 else 0
        prefix = max(prefix, bilateral)
        supported = required <= pads and min(forces[order.index(finger)] for finger in required) >= .35
        support_run = support_run + 1 if supported else 0
        support_peak = max(support_peak, support_run)

    env._after_simulation_step = monitor
    try:
        for jaws in np.vstack((path[1:], np.repeat(path[-1:], 8, axis=0))):
            grip = float((min(jaws) - .02) / .03)
            result["closure_commands"] += 1
            hold.step(arm, grip=grip)
            shift = max(float(np.linalg.norm(matrix(x)[:3, 3] - p)) for x, p in stock)
            result["max_neighbor_m"] = max(shift, result["max_neighbor_m"])
            if shift > .0015:
                raise Rejected("neighbor displacement during wrist-fixed closure")
        if required_pads is not None:
            result["status"] = "stationary_single_pad_constraint" if support_run >= 8 else "stationary_close_without_pad_load"
        else:
            result["status"] = "stationary_bilateral_constraint" if bilateral >= 8 else "stationary_close_without_bilateral_load"
    except (Rejected, RuntimeError) as exc:
        result["reason"] = str(exc)
    finally:
        env._after_simulation_step = previous
    return dict(result, max_bilateral_substeps=prefix, final_bilateral_substeps=bilateral,
                max_required_pad_substeps=support_peak, final_required_pad_substeps=support_run, station=hold.report())


def contact_lateral_offset(palm, material_point, anchor, lateral, phase):
    if phase <= 8.:
        weight = 1.
    elif phase < 24.:
        u = (phase - 8.) / 16.
        weight = 1. - 3. * u**2 + 2. * u**3
    else:
        return np.zeros(3)
    error = float((palm[:3, :3] @ material_point + palm[:3, 3] - anchor) @ lateral)
    return np.clip(-weight * error, -.00012, .00012) * lateral


def lock_contact_prefix(checker, fit, arm, dt):
    pose = visual_matrix(fit)
    pair, _ = palm_hypotheses(checker, pose)
    anchor = catalog_palm_anchor(checker, pose, pair)
    lateral = checker.scene.plan_from_slot[:3, 0]
    seed = checker.start.copy()
    indices = checker.indices
    fk = checker.pp.pinocchio_model

    def palm_at(qarm):
        q = seed.copy()
        q[indices] = qarm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    original = palm_at(seed[indices])
    local = original[:3, :3].T @ (anchor - original[:3, 3])
    source = np.vstack((seed[indices], arm))
    interpolation = PchipInterpolator(np.arange(len(source)), source, axis=0)
    rest = np.repeat(source[:1], 2, axis=0)
    for count in (296, 320, 346):
        phases = np.linspace(0., len(arm), count + 1)[1:]
        result = interpolation(phases)
        measures = []
        for i, phase in enumerate(phases):
            if phase >= 24.:
                break
            q = result[i].copy()
            palm = palm_at(q)
            offset = contact_lateral_offset(palm, local, anchor, lateral, phase)
            jac = np.empty((6, 7))
            for k, direction in enumerate(np.eye(7)):
                shifted = palm_at(q + 1e-5 * direction)
                jac[:3, k] = (shifted[:3, 3] - palm[:3, 3]) / 1e-5
                jac[3:, k] = .1 / 1e-5 * Rotation.from_matrix(shifted[:3, :3] @ palm[:3, :3].T).as_rotvec()
            change = np.linalg.lstsq(jac, np.r_[offset, 0., 0., 0.], rcond=1e-4)[0]
            live = palm_at(q + change)
            residual = np.linalg.norm(live[:3, 3] - palm[:3, 3] - offset)
            twist = Rotation.from_matrix(live[:3, :3] @ palm[:3, :3].T).magnitude()
            if np.max(abs(change)) > .008 or residual > .000015 or twist > np.deg2rad(.02):
                break
            result[i] = q + change
            tangent = lambda p: float((p[:3, 3] + p[:3, :3] @ local - anchor) @ lateral)
            measures.append(dict(phase=float(phase), original_lateral_m=tangent(palm),
                                 adjusted_lateral_m=tangent(live), compensation_m=float(offset @ lateral)))
        if len(measures) != int(np.count_nonzero(phases < 24.)):
            continue
        if np.max(abs(result[-1] - arm[-1])) > 1e-8 or not approach_pace_ok(rest, np.vstack((result, result[-1:])), dt):
            continue
        if max(abs(m["compensation_m"]) for m in measures) < .000005:
            raise Rejected("the initial wrist route has no measurable lateral anchor motion")
        return result, dict(anchor_plan_m=anchor.tolist(), commands=count, trace=measures)
    raise Rejected("no anchor-corrected path satisfies the original pace and endpoint bounds")


def reproduce_single_pad(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, recipe,
                         adaptive=False, unload_first=False, lock_lateral=False, guard_reference=None,
                         frame_index=0, recipe_source_sha256=SINGLE_PAD_ROUTE_SHA):
    arm, archived_jaws, finger = recipe
    result = dict(status="single_pad_motion_not_admitted", source_sha256=recipe_source_sha256,
                  arm_commands=0, closure_commands=0, independent_standing=False, blocks=[], adaptive=adaptive,
                  unload_first=unload_first, lock_lateral=lock_lateral)
    dt = float(hold.env.control_timestep)
    recent = np.repeat(hold.joints_now()[None, 4:11], 2, axis=0)
    if lock_lateral:
        try:
            checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
            arm, result["lateral_anchor"] = lock_contact_prefix(checker, fit, arm, dt)
        except Rejected as exc:
            return dict(result, reason=str(exc))
    if not approach_pace_ok(recent, np.vstack((arm, arm[-1:])), dt):
        return dict(result, reason="live arm does not join the archived route within the same velocity limits")
    guard = guard_reference or approach_guard_reference(hold, target, fit)
    max_target_shape_shift = .001
    initial_visual = np.asarray(fit["origin_m"])
    unload_steps = 12 if unload_first else 0
    unload_depth = .00039 if lock_lateral else .00043
    if unload_steps:
        arm = np.vstack((np.repeat(recent[-1:], unload_steps, axis=0), arm))
    block_size = len(arm) if adaptive else 48
    for i in range(0, len(arm), block_size):
        section = arm[i:i+block_size]
        block = guarded_feedback_prefix(
            hold, shelf, target, before, nominal, search, model, out, planner=planner, fit=fit, path=section,
            command_budget=len(section), previous_commands=recent, frame_index=frame_index+i, contact_lookahead=True,
            guard_reference=guard, allow_outward_replan=adaptive, full_adaptive_route=adaptive,
            max_visual_shift_m=max_target_shape_shift if adaptive else None, initial_unload_steps=unload_steps,
            initial_unload_depth_m=unload_depth)
        result["blocks"].append(block)
        steps = sum(x.get("motion", {}).get("arm_commands", 0) for x in block["moves"])
        result["arm_commands"] += steps
        if block["status"] != "staged_feedback_prefix_verified" or steps != len(section):
            return dict(result, status="single_pad_motion_guarded_stop", reason=block.get("reason"))
        fit = block["moves"][-1]["visual_fit"]["catalog_pose"]
        if np.linalg.norm(np.asarray(fit["origin_m"]) - initial_visual) > max_target_shape_shift:
            return dict(result, status="single_pad_motion_guarded_stop", reason="target drift invalidates the archived pad geometry")
        recent = np.vstack((recent, section))[-2:]

    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    q = checker.start.copy()
    end_jaw = float(archived_jaws[-1, 0])
    terminal = block["moves"][-1]["commanded_arm_rad"][-1] if adaptive else arm[-1]
    if np.max(abs(q[checker.indices] - terminal)) > .0008 or np.max(abs(q[checker.jaws] - archived_jaws[0])) > .0005:
        return dict(result, status="single_pad_closure_not_admitted", reason="live arm or jaw has not reached the checked closure start")
    visual = visual_matrix(fit)
    try:
        pair, variants = palm_hypotheses(checker, visual)
        live = common_jaw_path(q[checker.jaws], end_jaw, SINGLE_PAD_STEP)
        height = .289
        if recipe_source_sha256 == TRANSVERSE_SHA:
            package = checker.scene.plan_from_slot @ visual
            height = float((catalog_palm_anchor(checker, visual, pair) - package[:3, 3]) @ package[:3, 2])
        radius = float(np.interp(height, np.asarray(model.z), model.radius))
        result["live_pad_checks"] = [checker.pad_contact(p, q, radius, required_pads={finger}, jaw_path_m=live,
                                                         max_jaw_step_m=SINGLE_PAD_STEP, palm_support_max_m=cap)
                                       for p, cap in variants]
    except Rejected as exc:
        return dict(result, status="single_pad_closure_not_admitted", reason=str(exc))
    report = physical_close(hold, shelf, target, live, checker, required_pads={finger})
    capture(hold.env.get_obs(), out / "after_single_pad_close29.npz", include_right_head=True)
    return dict(result, status=report["status"], closure_commands=report["closure_commands"], physical_close=report)


def split_raise_distances(total):
    if not .002 <= total <= .016:
        raise Rejected("neck relocation lies outside the reviewed axial range")
    return np.diff(np.linspace(0., total, int(np.ceil(total / .002)) + 1))


def split_neck_handoff(hold, shelf, target, before, nominal, search, model, out, *, planner, fit, reference,
                       outward_only=False):
    result = dict(status="split_approach_not_admitted", stages=[], arm_commands=0, closure_commands=0,
                  independent_standing=False, outward_only=outward_only)
    frame = matrix(shelf)
    dt = float(hold.env.control_timestep)
    origin = np.asarray(fit["origin_m"])
    guard = approach_guard_reference(hold, target, fit)

    def follow(path, row):
        block = guarded_feedback_prefix(hold, shelf, target, before, nominal, search, model, out,
                                        planner=planner, fit=fit, path=path, command_budget=len(path),
                                        allow_outward_replan=True, full_adaptive_route=True, contact_lookahead=True,
                                        guard_reference=guard, frame_index=result["arm_commands"],
                                        max_visual_shift_m=.001, max_observation_span=3)
        row["motion"] = block
        result["arm_commands"] += sum(m.get("motion", {}).get("arm_commands", 0) for m in block["moves"])
        if block["status"] != "staged_feedback_prefix_verified":
            raise Rejected(block.get("reason", "staged axial approach did not complete"))
        updated = block["moves"][-1]["visual_fit"]["catalog_pose"]
        if np.linalg.norm(np.asarray(updated["origin_m"]) - origin) > .001:
            raise Rejected("target left the original support region during split approach")
        return updated

    try:
        first_height, first_orientation = None, None
        for distance in split_raise_distances(reference["raise_m"]):
            row = dict(kind="axial_raise", requested_m=float(distance))
            result["stages"].append(row)
            checker = SharedExitCheck(hold.env, target, frame, planner)
            pose = visual_matrix(fit)
            seed = checker.start.copy()
            pair, variants, package, _, height, outward, palm, _ = transverse_reference(checker, pose, seed)
            if first_height is None:
                first_height = height
                first_orientation = palm[:3, :3].copy()
            axis = package[:3, 2]
            mask = np.ones(len(seed), dtype=bool)
            mask[checker.indices] = False
            def lift(u):
                return raise_along_profile(palm, axis, outward, height, model, distance * u)
            nodes, row["keyframes"] = adaptive_support_nodes(
                checker, pose, seed, mask, lift, outward, pair, fractions=(.5, 1.), max_outward_m=.004,
                max_branch_bisections=2, refine_contact_depths=True, support_headroom_m=.000035,
                **({"max_inward_m": 0.} if outward_only else {}))
            if not nodes or row["keyframes"][-1].get("fraction") != 1. or "inset_m" not in row["keyframes"][-1]:
                raise Rejected("no complete isolated axial lift with shallow palm support")
            start = seed[checker.indices]
            path = paced_support_spline(start, nodes, dt, local_timing=True)
            if not 1 <= len(path) <= 96 or not approach_pace_ok(np.repeat(start[None], 2, axis=0),
                                                                np.vstack((path, path[-1:])), dt):
                raise Rejected("isolated axial lift exceeds original speed or acceleration")
            row["support_sweep"] = fixed_payload_support_sweep(checker, pair, variants, path)
            fit = follow(path, row)
            readback = SharedExitCheck(hold.env, target, frame, planner)
            _, _, _, _, measured_height, _, measured_palm, _ = transverse_reference(
                readback, visual_matrix(fit), readback.start)
            lift_m = float((measured_palm[:3, 3] - palm[:3, 3]) @ axis)
            twist = Rotation.from_matrix(measured_palm[:3, :3] @ first_orientation.T).magnitude()
            row.update(measured_axial_raise_m=lift_m, measured_contact_height_m=measured_height,
                       measured_rotation_deg=float(np.rad2deg(twist)))
            if lift_m < distance - .00035 or abs(twist) > np.deg2rad(.25):
                raise Rejected("isolated lift did not track the required wrist displacement or orientation")

        if measured_height - first_height < reference["raise_m"] - .0005:
            raise Rejected("the live palm contact did not reach the required narrow-neck band")
        result["status"] = "split_axial_raise_verified"
        checker = SharedExitCheck(hold.env, target, frame, planner)
        turn = single_pad_endpoint(checker, visual_matrix(fit), model, checker.start.copy(), reference, dt)
        result["turn"] = turn
        if turn["status"] != "single_pad_route_verified":
            return result
        route = (np.asarray(turn["arm_path_rad"]), np.asarray(turn["jaw_path_m"]), turn["supported_side"])
        result["turn_execution"] = reproduce_single_pad(hold, shelf, target, before, nominal, search, model, out,
                                                        planner=planner, fit=fit, recipe=route, adaptive=True,
                                                        guard_reference=guard, frame_index=result["arm_commands"],
                                                        recipe_source_sha256=TRANSVERSE_SHA)
        result.update(status=result["turn_execution"]["status"], closure_commands=result["turn_execution"]["closure_commands"])
        result["arm_commands"] += result["turn_execution"]["arm_commands"]
    except Rejected as error:
        result["reason"] = str(error)
        if result["arm_commands"]:
            result["status"] = "split_approach_guarded_stop"
    return result


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, pad_roll=False,
          coupled_axis=False, raised_band=False, transverse=False, single_pad=None, single_pad_route=None,
          adaptive_single_pad=False, unload_single_pad=False, lock_single_pad_lateral=False, split_reference=None,
          split_outward_only=False, support_probe=None, shelf_cell_root=None):
    if shelf_cell_root is not None:
        from shelf_arm_frames import ShelfArmFrames, cell_from_verified_shelf

        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        hold.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(shelf_cell_root, nominal))
    pivot = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                       planner=planner, execute=True, max_corrections=14, precise_righting=True)
    result = dict(status=pivot["status"], prior=pivot, independent_standing=False, closure_commands=0)
    if pivot["status"] != "visual_upright_candidate_requires_supported_release":
        return result
    fit = pivot["steps"][-1]["observation"]["catalog_pose"]
    roll = probe_inward_roll(hold, shelf, target, before, nominal, search, model, out, fit=fit, planner=planner,
                             result=result, roll_steps=9, deck_mesh=None, normal_rest=False)
    if roll["status"] != "inward_roll_supported_only" or len(roll["inward_roll_steps"]) != 9:
        return roll
    evidence = out / "after_inward_roll_09.npz"
    if hashlib.sha256(evidence.read_bytes()).hexdigest() != START_SHA:
        return dict(roll, neck_handoff=dict(status="stationary_pads_not_admitted", reason="start RGB-D changed"))
    fit = roll["inward_roll_steps"][-1]["observation"]["catalog_pose"]
    if support_probe is not None:
        return dict(roll, stationary_support=support_probe(hold, shelf, target, before, nominal, search, model, out,
                                                           planner=planner, fit=fit))
    if split_reference is not None:
        return dict(roll, split_neck_handoff=split_neck_handoff(hold, shelf, target, before, nominal, search, model, out,
                                                              planner=planner, fit=fit, reference=split_reference,
                                                              outward_only=split_outward_only))
    if single_pad_route is not None:
        return dict(roll, single_pad_replay=reproduce_single_pad(hold, shelf, target, before, nominal, search, model, out,
                                                                planner=planner, fit=fit, recipe=single_pad_route,
                                                                adaptive=adaptive_single_pad, unload_first=unload_single_pad,
                                                                lock_lateral=lock_single_pad_lateral))
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    try:
        neck = candidate(checker, visual_matrix(fit), model)
        neck["axial_relocation"] = axial_relocation_audit(neck)
    except Rejected as exc:
        neck = dict(status="stationary_pads_not_admitted", reason=str(exc))
    if raised_band:
        try:
            neck["raised_band"] = screen_raised_band(SharedExitCheck(hold.env, target, matrix(shelf), planner),
                                                      visual_matrix(fit), model, neck,
                                                      float(hold.env.control_timestep), transverse=transverse,
                                                      single_pad=single_pad)
        except Rejected as exc:
            neck["raised_band"] = dict(status="raised_band_not_admitted", reason=str(exc))
    elif pad_roll:
        try:
            neck["pad_roll"] = screen_pad_roll(SharedExitCheck(hold.env, target, matrix(shelf), planner),
                                               visual_matrix(fit), model, neck, float(hold.env.control_timestep),
                                               coupled_axis=coupled_axis)
        except Rejected as exc:
            neck["pad_roll"] = dict(status="pad_roll_screen_not_admitted", reason=str(exc))
    elif neck["status"] == "stationary_pads_geometry_verified":
        neck["physical_close"] = physical_close(hold, shelf, target, np.asarray(neck["jaw_path_m"]), checker)
        capture(hold.env.get_obs(), out / "after_neck_close29.npz", include_right_head=True)
        roll["closure_commands"] = neck["physical_close"]["closure_commands"]
    return dict(roll, neck_handoff=neck)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--pad-roll-preview", action="store_true")
    modes.add_argument("--coupled-pad-roll-preview", action="store_true")
    modes.add_argument("--raised-band-preview", action="store_true")
    modes.add_argument("--transverse-terminal-preview", action="store_true")
    modes.add_argument("--single-pad-preview", type=Path)
    modes.add_argument("--single-pad-replay", type=Path)
    modes.add_argument("--single-pad-adaptive", type=Path)
    modes.add_argument("--single-pad-unload", type=Path)
    modes.add_argument("--single-pad-lateral-anchor", type=Path)
    modes.add_argument("--split-neck-handoff", type=Path)
    modes.add_argument("--split-neck-outward", type=Path)
    p.add_argument("--shelf-joint-constraints", action="store_true")
    a = p.parse_args()
    root = a.root.resolve(strict=True)
    stations = a.aligned_stations.resolve(strict=True)
    if hashlib.sha256(stations.read_bytes()).hexdigest() != STATIONS_SHA:
        p.error("requires the verified 29 station alignment")
    single = archived_single_pad(a.single_pad_preview.resolve(strict=True)) if a.single_pad_preview else None
    split_path = a.split_neck_handoff or a.split_neck_outward
    split_reference = archived_single_pad(split_path.resolve(strict=True)) if split_path else None
    source_route = a.single_pad_replay or a.single_pad_adaptive or a.single_pad_unload or a.single_pad_lateral_anchor
    single_route = checked_single_pad_route(source_route.resolve(strict=True)) if source_route else None
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=a.planner.resolve(strict=True),
                     pad_roll=a.pad_roll_preview or a.coupled_pad_roll_preview, coupled_axis=a.coupled_pad_roll_preview,
                     raised_band=a.raised_band_preview or a.transverse_terminal_preview or single is not None,
                     transverse=a.transverse_terminal_preview, single_pad=single, single_pad_route=single_route,
                     adaptive_single_pad=source_route is not None and a.single_pad_replay is None,
                     unload_single_pad=a.single_pad_unload is not None or a.single_pad_lateral_anchor is not None,
                     lock_single_pad_lateral=a.single_pad_lateral_anchor is not None, split_reference=split_reference,
                     split_outward_only=a.split_neck_outward is not None,
                     shelf_cell_root=shelf if a.shelf_joint_constraints else None),
        published_shelf=shelf,
        aligned_stations=(stations, STATIONS_SHA))
