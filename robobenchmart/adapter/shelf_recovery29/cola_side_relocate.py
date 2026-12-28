"""Move the empty fingers toward the bottle heel after sensor-verified unload."""

import numpy as np
from scipy.spatial.transform import Rotation

from cola_heel_vision import verify_stationary_heel
from cola_planar_reposition import measured_neck_turn
from cola_side_guide import guide_shifts, time_guide_segment
from cola_supported_pivot import check_payload_path
from dataset_station import as_array, capture
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from recovery import Rejected
from screen_supported_roll_arm96 import bounded_local_ik, pad_and_arm_contacts
from shelf_arm_frames import require_arm_frames


def displacement_evidence(start, end, offset):
    delta = end[:3, 3] - start[:3, 3]
    miss = float(np.linalg.norm(delta - offset))
    twist = float(np.rad2deg(Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).magnitude()))
    return dict(expected_m=np.asarray(offset).tolist(), actual_m=delta.tolist(),
                endpoint_error_m=miss, rotation_deg=twist, passed=miss <= .00065 and twist <= .20)


def heel_offset(axis, distance_mm):
    candidates = dict(guide_shifts(axis, "side-heel"))
    if distance_mm not in (18, 30, 42, 54):
        raise Rejected("heel offset is outside the bounded comparison set")
    return candidates[distance_mm / 1000.]


def screen_relocation(checker, pose, model, limits, dt, evidence, *, distance_mm=18):
    from mplib.collision_detection.fcl import CollisionRequest

    start = checker.start.copy()
    arm, jaw = checker.indices, checker.jaws
    fk = checker.pp.pinocchio_model
    qlimits = np.asarray(checker.pp.joint_limits)
    shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    offset = heel_offset(pose[:3, 2], distance_mm)
    segments = int(np.ceil(distance_mm / 2.25))
    evidence["heel_offset_mm"] = distance_mm
    if not check_payload_path(checker, pose, pose[None], model.support_points(144), limits,
                              evidence.setdefault("support", {}), deck_faces_only=True):
        raise Rejected("post-unload RGB-D does not place the bottle against the original deck")

    def palm(q):
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    def empty_clearance(q):
        for i in (-.00010, 0., .00010):
            shape = q.copy()
            shape[jaw] += i
            if np.any(shape[jaw] < qlimits[jaw, 0]) or np.any(shape[jaw] > qlimits[jaw, 1]):
                raise Rejected("empty sweep left the reviewed jaw travel")
            tip = palm(shape)
            for x in (-.001, 0., .001):
                body = pose.copy()
                body[0, 3] += x
                witnesses = []
                pad_and_arm_contacts(checker, body, shape, tip, request, evidence=witnesses)
                if witnesses:
                    raise Rejected("empty heel sweep contacts the bottle under a measured pose hypothesis")
                evidence["swept_checks"] += 1

    initial = palm(start)
    nodes = [start]
    evidence["swept_checks"] = 0
    try:
        for t in np.linspace(0., 1., segments + 1)[1:]:
            desired = initial.copy()
            desired[:3, 3] += checker.scene.plan_from_slot[:3, :3] @ (offset * t)
            q, fit = bounded_local_ik(palm, desired, nodes[-1], arm, qlimits)
            evidence["last_ik"] = fit
            if q is None or fit["position_error_m"] > .00018 or fit["angle_error_deg"] > .15:
                raise Rejected("empty heel sweep loses its measured wrist branch")
            nodes.append(q)
        commands = np.vstack((start, *[time_guide_segment(a, b, arm, jaw, dt)
                                       for a, b in zip(nodes[:-1], nodes[1:])]))
        padded = np.vstack((commands[0], commands, commands[-1]))[:, arm]
        speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
        accel = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
        evidence.update(peak_speed_rad_s=speed, peak_acceleration_rad_s2=accel, command_count=len(commands)-1,
                        jaw_readback_m=start[jaw].tolist())
        if speed > .09 or accel > .25 or len(commands) > 15 * segments:
            raise Rejected("retimed empty sweep exceeds the reviewed dynamics or step budget")
        require_arm_frames(checker, commands[0, arm], commands[1:, arm], evidence)
        empty_clearance(start)
        for a, b in zip(commands[:-1], commands[1:]):
            empty_clearance((a + b) * .5)
            empty_clearance(b)
        evidence["planned_motion"] = displacement_evidence(shelf_from_plan @ initial,
                                                            shelf_from_plan @ palm(nodes[-1]), offset)
        if not evidence["planned_motion"]["passed"]:
            raise Rejected("planned empty sweep does not reach the heel position")
    finally:
        checker.place(pose, start)
    return commands[:, arm], offset, empty_clearance


def relocate_empty(guard, checker, shelf, target, model, out, *, observed, colors, limits, jaw_command,
                   pivot, distance_mm=18):
    hold = guard.hold
    env = hold.env
    frame = matrix(shelf)
    q0 = hold.joints_now()
    checker.start = as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
    start_pose = matrix(target)
    audit = pivot["physical_relocate"] = dict(status="empty_heel_sweep_not_admitted", issued_commands=0,
                                               checked_substeps=0, peak_target_shift_m=0., support_loss_streak=0)
    previous = env._after_simulation_step
    support = {pair: impulse for pair, impulse in scene_contacts(env).items()
               if guard.target_names.intersection(pair) and guard.deck.intersection(pair)}
    if not support or guard.held() or not np.isfinite(jaw_command):
        raise Rejected("empty move requires fresh stationary unload and original deck support")
    commands, offset, check_clearance = screen_relocation(checker, observed, model, limits,
                                                           float(env.control_timestep), audit, distance_mm=distance_mm)
    before_palm = np.linalg.solve(frame, matrix(guard.palm))
    audit["status"] = "empty_heel_sweep_guarded_stop"
    pivot["status"] = audit["status"]
    capture(env.get_obs(), out / "guide_before_relocate.npz", include_right_head=True)

    def inspect():
        previous()
        audit["checked_substeps"] += 1
        touching = False
        for pair, impulse in scene_contacts(env).items():
            if not guard.target_names.intersection(pair):
                continue
            if guard.robot.intersection(pair):
                raise Rejected("the empty heel sweep recontacted the target")
            if guard.deck.intersection(pair):
                if pair not in support or impulse > support[pair] + .015:
                    raise Rejected("the target loaded a different deck contact or exceeded the support impulse bound")
                touching = True
        audit["support_loss_streak"] = 0 if touching else audit["support_loss_streak"] + 1
        if audit["support_loss_streak"] > 4:
            raise Rejected("the target lost original deck support during empty sweep")
        now = matrix(target)
        shift = float(np.linalg.norm(now[:3, 3] - start_pose[:3, 3]))
        axis = float(np.rad2deg(np.arccos(np.clip(now[:3, 2] @ start_pose[:3, 2], -1., 1.))))
        audit["peak_target_shift_m"] = max(audit["peak_target_shift_m"], shift)
        if shift > .0005 or axis > .20:
            raise Rejected("the target moved outside the unloaded RGB-D envelope")
        if np.max(abs(hold.joints_now()[11:13] - q0[11:13])) > .00010:
            raise Rejected("measured jaws drifted outside the checked fixed opening")

    env._after_simulation_step = inspect
    try:
        for arm in np.vstack((commands[1:], np.repeat(commands[-1:], 20, axis=0))):
            audit["issued_commands"] += 1
            pivot["arm_commands"] += 1
            guard.step(arm, (jaw_command - .02) / .03)
            if np.max(abs(hold.joints_now()[4:11] - arm)) > .004:
                raise Rejected("empty heel sweep left the bounded arm tracking window")
            check_clearance(as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float))
        after_palm = np.linalg.solve(frame, matrix(guard.palm))
        audit["wrist_motion"] = displacement_evidence(before_palm, after_palm, offset)
        if not audit["wrist_motion"]["passed"] or audit["support_loss_streak"]:
            raise Rejected("empty heel sweep has not reached and settled at its endpoint")
    finally:
        env._after_simulation_step = previous
        capture(env.get_obs(), out / "guide_after_relocate.npz", include_right_head=True)
    end, vision = verify_stationary_heel(out, frame, model, observed, colors, first_name="guide_before_relocate.npz",
                                        last_name="guide_after_relocate.npz", allow_foreground_occlusion=distance_mm > 18)
    audit["vision"] = vision
    if end is None:
        raise Rejected("fresh RGB-D cannot verify the bottle held its pose through the empty move")
    d = end - observed
    audit["visual_shift_m"] = float(np.linalg.norm(d[:3, 3] + .5 * model.z[-1] * d[:3, 2]))
    audit["visual_yaw_deg"] = measured_neck_turn(observed, end)
    if audit["visual_shift_m"] > .0005 or abs(audit["visual_yaw_deg"]) > .20:
        raise Rejected("RGB-D detected target motion during empty heel sweep")
    audit["status"] = pivot["status"] = "empty_heel_sweep_verified"
    return end
