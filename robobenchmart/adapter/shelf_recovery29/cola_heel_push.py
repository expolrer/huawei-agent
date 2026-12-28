"""Try one bounded, shelf-supported right-pad push from the verified heel station."""

import numpy as np

from cola_contact_torque import radial_contact_load
from cola_heel_vision import verify_stationary_heel
from cola_planar_reposition import angle_to_aisle_sign, measured_neck_turn, planar_pose
from cola_side_guide import time_guide_segment, yaw_lever
from cola_supported_pivot import check_payload_path
from dataset_station import as_array, capture
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from recovery import Rejected
from screen_supported_roll_arm96 import bounded_local_ik, pad_and_arm_contacts
from shelf_arm_frames import require_arm_frames


RIGHT_PAD = "r_gripper_finger_link"
DRIVE_M = .00025
OPENING_WINDOW_M = .00010
JAW_FEEDBACK_TUBE = np.array([[-.000075, .000005], [-.000005, .00010]])


def inside_right_contact_tube(jaw_shift):
    shift = np.asarray(jaw_shift, dtype=float)
    return (shift.shape == (2,) and np.isfinite(shift).all()
            and np.all(shift >= JAW_FEEDBACK_TUBE[:, 0]) and np.all(shift <= JAW_FEEDBACK_TUBE[:, 1]))


def jaw_feedback_offset(jaw_shift, previous, contact):
    """Compensate shared opening drift gradually without changing the encoder window."""
    shift = np.asarray(jaw_shift, dtype=float)
    if (shift.shape != (2,) or not np.isfinite(shift).all() or np.max(abs(shift)) > OPENING_WINDOW_M
            or not -.000075 <= previous <= 0.):
        raise Rejected("jaw feedback is outside the checked opening envelope")
    desired = -min(.000075, .85 * max(0., float(shift.max()) - .000015)) if contact else 0.
    return float(np.clip(desired, previous - .000012, previous + .000012))


def signed_turn_evidence(before, after, height):
    sign = angle_to_aisle_sign(before)
    yaw = sign * measured_neck_turn(before, after)
    shift = float(np.linalg.norm((after - before)[:3, 3] + .5 * height * (after - before)[:3, 2]))
    return dict(yaw_into_aisle_deg=yaw, center_shift_m=shift,
                moved_in_reviewed_direction=bool(.025 <= yaw <= .20 and shift <= .0005))


def probe_direction(horizontal, elevation_deg):
    if elevation_deg not in (-15., 0., 15., 30.):
        raise Rejected("unreviewed heel contact elevation")
    theta = np.deg2rad(elevation_deg)
    return np.cos(theta) * horizontal + np.array([0., 0., np.sin(theta)])


def screen_heel_push(checker, pose, bottle, limits, dt, report, *, jaw_stabilized=False, neck_side=False,
                     elevation_deg=0.):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    arm, jaw = checker.indices, checker.jaws
    qlimits = np.asarray(checker.pp.joint_limits)
    model = checker.pp.pinocchio_model
    frame = checker.scene.plan_from_slot
    inv = np.linalg.inv(frame)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    h = float(bottle.z[-1])
    sign = angle_to_aisle_sign(pose)

    def palm(q):
        model.compute_forward_kinematics(q)
        return model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    first = palm(start)
    y = (inv @ first)[:3, 1].copy()
    y[2] = 0.
    if np.linalg.norm(y) < .1 or abs(y[1]) / np.linalg.norm(y) < .90:
        raise Rejected("the heel-side pad is not aligned across the shelf")
    horizontal = (-1. if neck_side else 1.) * np.sign(y[1]) * y / np.linalg.norm(y)
    drive = probe_direction(horizontal, elevation_deg)
    driver = "l_gripper_finger_link" if neck_side else RIGHT_PAD
    pivots = (.10, .50) if neck_side else (.50, .85)
    report["driver"] = driver
    report["drive_shelf"] = drive.tolist()
    report["drive_elevation_deg"] = elevation_deg

    # Include a non-moving bottle as well as coupled translation and yaw responses.
    family = []
    for degrees, slip in ((0., 0.), (.08, 0.), (.15, 0.), (0., .00025), (.15, .00025)):
        candidate = planar_pose(pose, h, sign * degrees, .50)
        candidate[:3, 3] += horizontal * slip
        family.append(candidate)
    if not check_payload_path(checker, pose, np.asarray(family), bottle.support_points(144), limits,
                              report.setdefault("support", {}), deck_faces_only=True):
        raise Rejected("short heel response is outside the deck-staging envelope")

    def clearance(q, *, start_only=False, full_response=True):
        shapes = family if full_response else family[:1]
        tip = palm(q)
        at = inv @ tip
        witnesses = []
        for body in shapes:
            for x in (0., -.001, .001):
                variant = body.copy()
                variant[0, 3] += x
                contacts = []
                _, depth = pad_and_arm_contacts(checker, variant, q, tip, request, evidence=contacts)
                if depth > .00065 or any(not w["in_pad_axial_band"] or w["finger"] != driver for w in contacts):
                    report["rejected_pad"] = dict(max_depth_m=float(depth), contact_links=sorted(
                        {w["finger"] for w in contacts}), outside_band=sum(not w["in_pad_axial_band"] for w in contacts),
                        pose_offset_m=x)
                    raise Rejected(f"probe can contact only the shallow inner pad of {driver}")
                if start_only and contacts:
                    raise Rejected("heel approach must begin without finger contact")
                row = []
                for w in contacts:
                    p = at[:3, :3] @ w["palm_xyz_m"] + at[:3, 3]
                    normal = radial_contact_load(p, variant, bottle)
                    lever = min(yaw_lever(p, normal, variant, h, v) for v in pivots)
                    row.append((lever, float(normal @ drive), float(normal[2])))
                witnesses.append(row)
                report["geometry_checks"] += 1
        return witnesses

    nodes = [start]
    report["geometry_checks"] = 0
    try:
        clearance(start, start_only=True)
        witness = None
        for step in range(1, 54):
            travel = .00010 * step
            desired = first.copy()
            desired[:3, 3] += frame[:3, :3] @ (drive * travel)
            q, detail = bounded_local_ik(palm, desired, nodes[-1], arm, qlimits)
            report.update(last_fit=detail, last_screened_travel_m=travel)
            if q is None or detail["position_error_m"] > .00008 or detail["angle_error_deg"] > .08:
                raise Rejected("heel probe lost its measured IK branch")
            # Short approach samples and the stopped nodes are checked; exact retimed samples below.
            clearance(.5 * (nodes[-1] + q))
            rows = clearance(q)
            nodes.append(q)
            if all(rows[:3]):
                evidence = np.asarray([p for r in rows[:3] for p in r])
                lever, dot, low_normal_z = evidence.min(axis=0)
                report["last_contact_normal_z_range"] = [float(low_normal_z), float(evidence[:, 2].max())]
                if lever >= .010 and dot >= .55:
                    witness = dict(distance_m=travel, minimum_yaw_lever_m=float(lever), minimum_drive_dot=float(dot))
                    break
        if witness is None:
            raise Rejected("no 5.3 mm short approach reached all three initial inner-pad hypotheses")
        report["terminal_witness"] = witness
        commands = np.vstack((start, *[time_guide_segment(a, b, arm, jaw, dt)
                                       for a, b in zip(nodes[:-1], nodes[1:])]))
        padded = np.vstack((commands[0], commands, commands[-1]))[:, arm]
        speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
        accel = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
        report.update(approach_budget=len(commands) - 1, peak_speed_rad_s=speed, peak_accel_rad_s2=accel)
        if speed > .09 or accel > .25 or len(commands) > 250:
            raise Rejected("heel probe exceeds dynamic or command-count limit")
        require_arm_frames(checker, commands[0, arm], commands[1:, arm], report)
        report["jaw_tube_checks"] = 0
        if jaw_stabilized:
            report["jaw_tube_bounds_m"] = JAW_FEEDBACK_TUBE.tolist()
        for a, b in zip(commands[:-1], commands[1:]):
            clearance(.5 * (a + b))
            clearance(b)
            if jaw_stabilized and ((inv @ palm(b))[:3, 3] - (inv @ first)[:3, 3]) @ drive >= .0038:
                for q in (.5 * (a + b), b):
                    for left in (*JAW_FEEDBACK_TUBE[0], 0.):
                        for right in (*JAW_FEEDBACK_TUBE[1], 0.):
                            if left == right == 0.:
                                continue
                            sample = q.copy()
                            sample[jaw] += [left, right]
                            report["last_checked_jaw_tube_offset_m"] = [float(left), float(right)]
                            clearance(sample, full_response=False)
                            report["jaw_tube_checks"] += 3
        return commands[:, arm], drive, clearance
    finally:
        checker.place(pose, start)


def screen_heel_offsets(checker, pose, model, limits, dt, offsets_mm):
    from cola_side_relocate import screen_relocation

    report = []
    start = checker.start.copy()
    for mm in offsets_mm:
        row = dict(heel_offset_mm=mm, status="geometry_rejected", empty_sweep={}, right_pad={})
        report.append(row)
        try:
            commands, _, _ = screen_relocation(checker, pose, model, limits, dt, row["empty_sweep"], distance_mm=mm)
            checker.start[checker.indices] = commands[-1]
            screen_heel_push(checker, pose, model, limits, dt, row["right_pad"])
            row["status"] = "clear_empty_sweep_and_right_pad_geometry"
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.start = start.copy()
            checker.place(pose, start)
    return report


def screen_oblique_heel(checker, pose, model, limits, dt):
    from cola_side_relocate import screen_relocation

    start = checker.start.copy()
    result = dict(status="oblique_heel_preview", commands_executed=0, heel_offset_mm=54,
                  empty_sweep={}, approaches=[])
    try:
        path, _, _ = screen_relocation(checker, pose, model, limits, dt, result["empty_sweep"], distance_mm=54)
    except Rejected as exc:
        return dict(result, status="oblique_heel_empty_sweep_rejected", reason=str(exc))
    try:
        checker.start[checker.indices] = path[-1]
        for elevation in (0., 15., 30., -15.):
            row = dict(elevation_deg=elevation, status="rejected")
            result["approaches"].append(row)
            try:
                screen_heel_push(checker, pose, model, limits, dt, row, elevation_deg=elevation)
                row["status"] = "inner_pad_geometry_checked"
            except Rejected as exc:
                row["reason"] = str(exc)
    finally:
        checker.start = start
        checker.place(pose, start)
    return result


def probe_heel_pad(guard, checker, shelf, target, model, out, *, observed, colors, limits, jaw_command, pivot,
                   estimate_pose, jaw_stabilized=False):
    hold = guard.hold
    env = hold.env
    frame = matrix(shelf)
    checker.start = as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    q0 = hold.joints_now()
    report = pivot["physical_heel_pad"] = dict(status="heel_pad_not_admitted", issued_commands=0,
                                                checked_substeps=0, peak_right_force_n=0., support_loss_streak=0)
    commands, drive, check_right_pad = screen_heel_push(checker, observed, model, limits,
                                                        float(env.control_timestep), report,
                                                        jaw_stabilized=jaw_stabilized)
    prev = env._after_simulation_step
    initial_body = np.linalg.solve(frame, matrix(target))
    initial_palm = np.linalg.solve(frame, matrix(guard.palm))[:3, 3]
    support = {pair: value for pair, value in scene_contacts(env).items()
               if guard.target_names.intersection(pair) and guard.deck.intersection(pair)}
    if not support or guard.held():
        raise Rejected("heel probe requires the still-unloaded target on its old deck")
    contact_at = None
    pending_contact_capture = False
    active_right = 0
    sign = angle_to_aisle_sign(observed)
    report["status"] = pivot["status"] = "heel_pad_guarded_stop"
    capture(env.get_obs(), out / "guide_before_heel_pad.npz", include_right_head=True)

    def inspect():
        nonlocal contact_at, pending_contact_capture, active_right
        prev()
        report["checked_substeps"] += 1
        deck_seen = False
        right = False
        for pair, value in scene_contacts(env).items():
            if not guard.target_names.intersection(pair):
                continue
            if guard.robot.intersection(pair):
                if RIGHT_PAD not in pair:
                    raise Rejected("target touched a different link during the right-pad approach")
                right = True
            if guard.deck.intersection(pair):
                if pair not in support or value > support[pair] + .015:
                    raise Rejected("heel pad changed the verified deck contact or load")
                deck_seen = True
        report["support_loss_streak"] = 0 if deck_seen else report["support_loss_streak"] + 1
        if report["support_loss_streak"] > 4:
            raise Rejected("supported bottle lost deck contact in the heel probe")
        current = np.linalg.solve(frame, matrix(target))
        shift = float(np.linalg.norm(current[:3, 3] - initial_body[:3, 3]))
        tilt = abs(float(current[2, 2] - initial_body[2, 2]))
        yaw = sign * measured_neck_turn(initial_body, current)
        if shift > .00065 or tilt > .0035 or not -.05 <= yaw <= .20:
            raise Rejected("heel response exceeded the reviewed shift or angle envelope")
        right_force = float(guard.finger_readback()["right"]["force_n"])
        report["peak_right_force_n"] = max(report["peak_right_force_n"], right_force)
        if not np.isfinite(right_force) or right_force > 1.20:
            raise Rejected("heel probe exceeded the 1.20 N right-pad force limit")
        pose = np.linalg.solve(frame, matrix(guard.palm))[:3, 3]
        distance = float((pose - initial_palm) @ drive)
        report["wrist_travel_m"] = distance
        report["offline_yaw_into_aisle_deg"] = yaw
        report["offline_peak_shift_m"] = max(report.get("offline_peak_shift_m", 0.), shift)
        if np.max(abs(hold.joints_now()[11:13] - q0[11:13])) > OPENING_WINDOW_M:
            raise Rejected("jaw opening drifted during the heel probe")
        if jaw_stabilized and (right or contact_at is not None):
            drift = hold.joints_now()[11:13] - q0[11:13]
            if not inside_right_contact_tube(drift) or distance < .0038:
                report["rejected_feedback_drift_m"] = drift.tolist()
                raise Rejected("jaw feedback left the verified right-contact tube")
        if right and contact_at is None:
            contact_at = distance
            report.update(first_right_contact_substep=report["checked_substeps"], contact_at_m=contact_at)
            pending_contact_capture = True
        if right:
            active_right += 1
        if contact_at is not None and distance - contact_at > .00035:
            raise Rejected("heel probe exceeded 0.35 mm of measured travel after first contact")

    env._after_simulation_step = inspect
    jaw_trim = 0.
    report["jaw_stabilization_enabled"] = jaw_stabilized
    report["jaw_feedback_trace"] = []
    try:
        for arm in commands[1:]:
            if jaw_stabilized:
                drift = hold.joints_now()[11:13] - q0[11:13]
                if contact_at is not None:
                    if not inside_right_contact_tube(drift):
                        raise Rejected("jaw feedback input is outside the checked right-contact tube")
                    q = as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
                    check_right_pad(q)
                jaw_trim = jaw_feedback_offset(drift, jaw_trim, contact_at is not None)
                if contact_at is not None:
                    report["jaw_feedback_trace"].append(dict(measured_drift_m=drift.tolist(),
                                                             command_trim_m=jaw_trim, travel_m=report["wrist_travel_m"]))
            report["issued_commands"] += 1
            pivot["arm_commands"] += 1
            guard.step(arm, (jaw_command + jaw_trim - .02) / .03)
            if np.max(abs(hold.joints_now()[4:11] - arm)) > .004:
                raise Rejected("heel pad lost its bounded encoder tracking")
            if pending_contact_capture:
                capture(env.get_obs(), out / "guide_heel_first_contact.npz", include_right_head=True)
                pending_contact_capture = False
            if contact_at is not None and report["wrist_travel_m"] - contact_at >= DRIVE_M:
                break
    finally:
        env._after_simulation_step = prev
        capture(env.get_obs(), out / "guide_after_heel_pad.npz", include_right_head=True)
        report["right_contact_substeps"] = active_right
    if contact_at is None:
        raise Rejected("the projected heel contact did not produce physical right-pad contact")
    end, visual = estimate_pose(out, frame, model, observed, colors, first_name="guide_before_heel_pad.npz",
                                last_name="guide_after_heel_pad.npz")
    report["vision"] = visual
    if end is None:
        fixed, stationary = verify_stationary_heel(out, frame, model, observed, colors,
                                                   first_name="guide_before_heel_pad.npz",
                                                   last_name="guide_after_heel_pad.npz")
        report["stationary_after_contact"] = stationary
        if fixed is None:
            raise Rejected("RGB-D could not verify the contacted bottle pose")
        # Direct-ray agreement corroborates stasis; it must not authorize a turn.
        report["visual_response"] = signed_turn_evidence(observed, fixed, model.z[-1])
        if abs(report["visual_response"]["yaw_into_aisle_deg"]) >= .025:
            raise Rejected("direct-ray and temporal estimates disagree about the heel-pad response")
        report["status"] = pivot["status"] = "right_pad_contact_verified_yaw_unconfirmed"
        return
    report["visual_response"] = signed_turn_evidence(observed, end, model.z[-1])
    if not report["visual_response"]["moved_in_reviewed_direction"]:
        report["status"] = pivot["status"] = "right_pad_contact_verified_yaw_unconfirmed"
        return
    report["status"] = pivot["status"] = "first_supported_heel_turn_verified"
