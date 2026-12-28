"""Screen the start of an aisleward, shelf-supported slide with the measured hold."""

from contextlib import contextmanager

import numpy as np

from carry_check import FINGERS
from cherry_supported_roll29 import supported_roll_commands
from cola_supported_pivot import blocked_contacts, verify_deck_faces
from dataset_station import as_array
from recovery import Rejected
from screen_supported_roll_arm96 import check_support_envelope, roll_arm_path, slot_geometry, verify_roll_pads


@contextmanager
def isolated_arm_stiffness(hold, record, *, ratio=3.):
    """One temporary simulation comparison, not a change to the grasp or drive force budget."""
    arm = ("shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
           "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
    if tuple(hold.labels[4:11]) != arm or ratio != 3.:
        raise Rejected("stiffness comparison requires the original seven arm joints")
    joints = [hold.joints[name][1] for name in arm]

    def read(joint):
        values = [float(as_array(f()).reshape(-1).item()) for f in
                  (joint.get_stiffness, joint.get_damping, joint.get_force_limit)]
        mode = joint.get_drive_mode()
        if isinstance(mode, (list, tuple)):
            if len(mode) != 1:
                raise Rejected("the stiffness comparison requires one physical scene")
            mode, = mode
        return (*values, mode)

    before = [read(j) for j in joints]
    record.update(names=list(arm), before=before, restored=False)
    if any(not np.allclose(row[:3], [1000., 100., 100.], atol=1e-6, rtol=0.)
           or row[3] != "force" for row in before):
        raise Rejected("arm drive readback does not match the baseline stiffness, damping and force limit")
    expected = [(row[0] * ratio, *row[1:]) for row in before]
    record["requested"] = expected
    try:
        for joint, values in zip(joints, expected):
            joint.set_drive_properties(*values)
        verified = [read(j) for j in joints]
        record["applied"] = verified
        if verified != expected:
            raise Rejected("arm-only stiffness comparison did not read back")
        yield
    finally:
        for joint, values in zip(joints, before):
            joint.set_drive_properties(*values)
        record["restored"] = [read(j) for j in joints] == before
        if not record["restored"]:
            raise RuntimeError("the isolated simulation arm drive was not restored")


class MeasuredWristSlide:
    """Use actual TCP motion to qualify a fixed, already-swept wrist goal."""

    hold_budget = 20

    def __init__(self, target_m, *, reviewed_distance_m=.0012):
        self.target = np.asarray(target_m, dtype=float)
        self.length_m = float(np.linalg.norm(self.target))
        if (self.target.shape != (3,) or not np.isfinite(self.target).all()
                or reviewed_distance_m not in (.0012, .002, .003)
                or not np.isclose(self.length_m, reviewed_distance_m) or self.target[2] != 0.):
            raise ValueError("tracking check requires the reviewed planar slide length")
        self.axis = self.target / self.length_m
        self.samples = []
        self.at_goal = 0

    def observe(self, motion_m):
        motion = np.asarray(motion_m, dtype=float)
        if motion.shape != (3,) or not np.isfinite(motion).all():
            raise Rejected("measured wrist motion is missing or nonfinite")
        along = float(motion @ self.axis)
        lateral = float(np.linalg.norm(motion - along * self.axis))
        goal_error = float(np.linalg.norm(motion - self.target))
        self.samples.append(dict(displacement_m=motion.tolist(), along_m=along,
                                 cross_track_m=lateral, goal_error_m=goal_error))
        if lateral > .00025 or not -.00025 <= along <= self.length_m + .00025:
            raise Rejected("measured wrist left the checked slide corridor")
        self.at_goal = self.at_goal + 1 if goal_error <= .00015 else 0
        return self.at_goal >= 3


def checked_tangent_delta(frame, readings, direction):
    if (direction not in (-1., 1.) or set(readings) != {"left", "right"}
            or not all(r["passes_grasp_check"] and .5 <= r["force_n"] <= 1.5 for r in readings.values())):
        raise Rejected("tangent relocation requires the verified bilateral force window")
    left, right = (np.asarray(readings[k]["force_world_n"], dtype=float) for k in ("left", "right"))
    if (left.shape != (3,) or right.shape != (3,) or not np.isfinite([left, right]).all()
            or min(np.linalg.norm(left), np.linalg.norm(right)) < .49):
        raise Rejected("tangent relocation is missing finite bilateral force vectors")
    cosine = float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))
    if not np.isfinite(cosine) or cosine > -.98:
        raise Rejected("the two measured finger forces do not define an opposing jaw axis")
    closing = frame[:3, :3].T @ (left - right)
    closing /= np.linalg.norm(closing)
    yaw = np.deg2rad(15.)
    heading = np.array([direction * np.cos(yaw), -np.sin(yaw), 0.])
    old_projection = abs(closing[1])
    new_projection = abs(closing @ heading)
    if not old_projection >= .65 or not new_projection <= min(.4, .45 * old_projection):
        raise Rejected("new direction does not materially reduce translation along the measured jaw axis")
    return .003 * heading, dict(jaw_axis_shelf=closing.tolist(), original_projection=float(old_projection),
                                tangent_projection=float(new_projection), heading_shelf=heading.tolist())


class MeasuredWristPath:
    hold_budget = 20
    lead_hold_budget = 20
    lead_waypoint = 4

    def __init__(self, direction, closing_axis):
        if direction not in (-1., 1.):
            raise ValueError("invalid lateral direction")
        self.points = np.column_stack((direction * .0005 * np.arange(7),
                                       [0., 0., 0., 0., 0., -.00017, -.00040], np.zeros(7)))
        self.delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        if np.max(abs((self.delta / self.lengths[:, None]) @ closing_axis)) > .42:
            raise Rejected("staged motion loads the jaw axis too strongly")
        self.starts = np.r_[0., np.cumsum(self.lengths)[:-1]]
        self.length_m = float(self.lengths.sum())
        self.target = self.points[-1].copy()
        self.axis = np.array([direction, 0., 0.])
        self.samples = []
        self.at_goal = 0

    def project(self, motion):
        vector = motion - self.points[:-1]
        u = np.clip(np.einsum("ij,ij->i", vector, self.delta) / self.lengths**2, 0., 1.)
        distances = np.linalg.norm(vector - u[:, None] * self.delta, axis=1)
        i = int(np.argmin(distances))
        return float(self.starts[i] + u[i] * self.lengths[i]), float(distances[i])

    @property
    def lead_reached(self):
        return bool(self.samples and self.axis @ self.samples[-1]["displacement_m"] >= .0004)

    def observe(self, motion_m):
        motion = np.asarray(motion_m, dtype=float)
        if motion.shape != (3,) or not np.isfinite(motion).all():
            raise Rejected("measured staged wrist motion is missing or nonfinite")
        along, error = self.project(motion)
        goal = float(np.linalg.norm(motion - self.target))
        self.samples.append(dict(displacement_m=motion.tolist(), along_m=along, cross_track_m=error, goal_error_m=goal))
        if error > .00025:
            raise Rejected("measured wrist left the checked lead-then-aisle corridor")
        self.at_goal = self.at_goal + 1 if goal <= .00015 else 0
        return self.at_goal >= 3


def slide_directions(held, jaw_axis=None):
    outward = np.array([0., -1., 0.])
    yield "aisle_normal", outward
    axis = np.r_[held[:2, 2], 0.]
    norm = np.linalg.norm(axis)
    if norm > .5:
        axis /= norm
        if axis @ outward < 0.:
            axis *= -1.
        if .25 <= axis @ outward < .98:
            yield "bottle_axis_toward_aisle", axis
    if jaw_axis is not None:
        jaw = np.r_[jaw_axis[:2], 0.]
        norm = np.linalg.norm(jaw)
        if norm > .5:
            jaw /= norm
            side = outward - (outward @ jaw) * jaw
            reach = np.linalg.norm(side)
            # Keep useful aisle progress without duplicating the normal case.
            if .15 <= reach < .98:
                yield "jaw_tangent_toward_aisle", side / reach


def slide_hypotheses(held, palm_delta):
    offset = np.r_[palm_delta[:2], 0.]
    for fraction in (0., .5, 1.):
        for shift in (0., -.001, .001):
            pose = held.copy()
            pose[:3, 3] += fraction * offset + [shift, 0., 0.]
            yield fraction, shift, pose


def screen_rebased_command_jump(hold, shelf, target, planner, cell, proof, *, trim_screen=False, depth_grid=False,
                                angle_grid=False):
    """Read old references in a new scene; never send them to the simulator controller."""
    from mplib.collision_detection.fcl import CollisionRequest

    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames, require_arm_frames

    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    idx = checker.indices
    src, dst = (np.asarray(proof[k], dtype=float) for k in ("lead_path", "second_path"))
    base = checker.start.copy()
    base[checker.jaws] = proof["measured_jaws_m"]
    cfg = checker.pp.pinocchio_model
    from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def wrist(arm):
        q = base.copy()
        q[idx] = arm
        cfg.compute_forward_kinematics(q)
        tf = cfg.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        return q, tf, (from_plan @ tf)[:3, 3]

    actual = dst[0]
    previous = src[-1]
    step_one = supported_roll_commands(dst)[0]
    last_attempt = supported_roll_commands(dst)[proof["stop_command"] - 1]
    origin = wrist(actual)[2]
    old_command = wrist(previous)[2]
    first_command = wrist(step_one)[2]
    predicted = wrist(last_attempt)[2] - origin
    measured = np.asarray(proof["stop_displacement_m"])
    report = dict(status="offline_rebased_drive_discontinuity", arm_commands=0, physical_scene_modified=False,
                  source_sha256=proof["sha256"], goal_to_actual_before_replan_m=(old_command - origin).tolist(),
                  target_jump_at_first_command_m=(first_command - old_command).tolist(),
                  first_command_joint_drop_rad=(step_one - previous).tolist(),
                  jump_max_joint_rad=float(np.max(abs(step_one - previous))),
                  second_commanded_tip_displacement_at_stop_m=predicted.tolist(),
                  second_measured_at_stop_m=measured.tolist(), second_tracking_residual_m=(predicted - measured).tolist(),
                  newly_observed_lead_delta_m=(origin - wrist(src[0])[2]).tolist(),
                  guard_stop_sample=proof["stop_command"], retain_bias_screen=[])

    req = CollisionRequest(num_max_contacts=32, enable_contact=True)
    held = np.asarray(proof["observed_pose_shelf"])
    # A servo preservation proposal is not admissible merely because it removes the jump.
    residual = previous - actual
    for fraction in (0., .25, .5, 1.):
        arm = actual + fraction * residual
        row = dict(held_fraction=fraction, evaluated_arm_rad=arm.tolist(), delta_from_measured_tip_m=(wrist(arm)[2] - origin).tolist(),
                   status="retained_target_rejected", evaluations=0)
        report["retain_bias_screen"].append(row)
        try:
            poses = np.linspace(actual, arm, 9)
            require_arm_frames(checker, poses[0], poses[1:], row)
            for q_arm in poses:
                q, tip, _ = wrist(q_arm)
                for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
                    package = held.copy()
                    package[:2, 3] += [dx, dy]
                    pads, _, _ = verify_roll_pads(checker, package, q, tip, req, 0.)
                    if pads != set(FINGERS):
                        raise Rejected(f"no common bilateral pad contact for offset {(dx, dy)}")
                    row["evaluations"] += 1
            row["status"] = "retained_target_hold_geometry_checked"
        except Rejected as exc:
            row["reason"] = str(exc)
        finally:
            checker.place(held, base)
    if trim_screen:
        report["stationary_trim_endpoints"] = screen_retained_trim_endpoints(
            checker, held, base, actual, residual, req, depth_grid=depth_grid, angle_grid=angle_grid)
    return report


def contiguous_depth_window(depth_steps, valid):
    zero, = np.flatnonzero(np.isclose(depth_steps, 0.)).tolist()
    if not valid[zero]:
        return None
    lo = hi = zero
    while lo > 0 and valid[lo - 1]:
        lo -= 1
    while hi + 1 < len(valid) and valid[hi + 1]:
        hi += 1
    return [float(depth_steps[lo]), float(depth_steps[hi])]


def screen_retained_trim_endpoints(checker, held, base, actual, residual, request, *, depth_grid=False,
                                   angle_grid=False):
    from itertools import product

    from full_shelf_recipe_close96 import solve_palm_translation
    from shelf_arm_frames import require_arm_frames

    report = dict(status="no_checked_trim_endpoint", commands=0, endpoint_only=True, candidates=[])
    idx = checker.indices
    start = checker.start.copy()
    limits = np.asarray(checker.pp.joint_limits)[idx]
    cfg = checker.pp.pinocchio_model
    depth_steps = .0001 * np.arange(-10, 11)
    fixed = ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001))
    offsets = tuple(product((0., -.001, .001), depth_steps)) if depth_grid else fixed

    def tip(q):
        cfg.compute_forward_kinematics(q)
        return cfg.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    if angle_grid:
        if not depth_grid:
            raise ValueError("palm angle check requires the full depth grid")
        axes = {"shelf_vertical": checker.scene.plan_from_slot[:3, 2],
                "bottle_axis": checker.scene.plan_from_slot[:3, :3] @ held[:3, 2]}
        angles = (("nominal", 0.), *product(axes.keys(), (-.25, -.125, .125, .25)))
        candidates = product((0., 1.), (-.00015,), (.00015,), angles)
    else:
        axes = {}
        candidates = product((0., .25, .5, 1.), (0., -.00015, .00015), (0., .000075, .00015), (("nominal", 0.),))

    try:
        for fraction, centering, trim, (axis_name, degrees) in candidates:
            q = base.copy()
            q[idx] = actual + fraction * residual
            q[checker.jaws] -= trim
            row = dict(retained_fraction=fraction, centering_m=centering, jaw_trim_m=trim, cases=[],
                       status="trim_endpoint_rejected", palm_rotation_axis=axis_name, palm_rotation_deg=degrees)
            report["candidates"].append(row)
            try:
                if np.any(q[checker.jaws] < .020):
                    raise Rejected("at least one jaw would be below the checked travel range")
                if centering or degrees:
                    checker.start = q.copy()
                    rotation = None if not degrees else np.deg2rad(degrees) * axes[axis_name]
                    q[idx] += solve_palm_translation(checker, centering * tip(q)[:3, 1],
                                                    joint_step_max=.003, delta_rotation=rotation)
                if np.any(q[idx] < limits[:, 0]) or np.any(q[idx] > limits[:, 1]):
                    raise Rejected("virtual endpoint exceeds joint limits")
                require_arm_frames(checker, actual, q[None, idx], row)
                for dx, dy in offsets:
                    package = held.copy()
                    package[:2, 3] += [dx, dy]
                    case = dict(offset_xy_m=[dx, dy])
                    row["cases"].append(case)
                    try:
                        pads, depth, _ = verify_roll_pads(checker, package, q, tip(q), request, 0.)
                        case.update(pads=sorted(pads), depth_m=depth, bilateral=pads == set(FINGERS))
                    except Rejected as exc:
                        case.update(bilateral=False, reason=str(exc))
                if all(case["bilateral"] for case in row["cases"]):
                    row["status"] = "all_grid_exact_pad_checks_pass" if depth_grid else "all_five_exact_pad_checks_pass"
                    report["status"] = "dry_trim_endpoint_candidates_found"
                if depth_grid:
                    checks = np.asarray([r["bilateral"] for r in row["cases"]], dtype=bool).reshape(3, -1).all(axis=0)
                    row["contiguous_depth_window_m"] = contiguous_depth_window(depth_steps, checks)
                    if row["contiguous_depth_window_m"] is not None:
                        lo, hi = row["contiguous_depth_window_m"]
                        row["symmetric_depth_radius_m"] = min(-lo, hi)
            except Rejected as exc:
                row["reason"] = str(exc)
    finally:
        checker.start = start
        checker.place(held, base)
    if depth_grid:
        # The narrower window is a measured diagnostic, not a replacement guard.
        report["grid_diagnostic_only"] = True
        report["motion_authorized"] = False
        report["maintained_lateral_offsets_m"] = [-.001, 0., .001]
        report["best_symmetric_depth_radius_m"] = max((r.get("symmetric_depth_radius_m", 0.)
                                                       for r in report["candidates"]), default=0.)
    return report


def compensated_joint_goals(command, measured):
    command, measured = np.asarray(command, dtype=float), np.asarray(measured, dtype=float)
    if command.shape != (7,) or measured.shape != (7,) or not np.isfinite([command, measured]).all():
        raise ValueError("compensation requires two finite seven-axis joint records")
    residual = command - measured
    if np.max(abs(residual)) > .001:
        raise Rejected("measured static bias exceeds 1 mrad; do not compensate this run")
    for gain in (.35, .65, 1.):
        yield gain, command + gain * residual


def bias_aware_joint_paths(command, errors):
    command, errors = np.asarray(command, dtype=float), np.asarray(errors, dtype=float)
    if command.shape != (17, 7) or errors.shape != command.shape or not np.isfinite([command, errors]).all():
        raise ValueError("bias screening requires exactly sixteen synchronized arm commands")
    bias = errors - errors[0]
    if np.max(abs(bias)) > .002:
        raise Rejected("archived slide bias exceeds the 2 mrad screening envelope")
    for gain in (.35, .65, 1.):
        adjusted = command - gain * bias
        yield gain, adjusted, [adjusted + fraction * bias for fraction in (0., .5, 1.)]


def screen_bias_aware_prefix(checker, held, surface, limits, dt, *, start_q, commands, errors, requested_m):
    """Replan over measured tracking error from the original bilateral hold, not the slipped endpoint."""
    from mplib.collision_detection.fcl import CollisionRequest

    from shelf_arm_frames import require_arm_frames

    outcome = dict(status="bias_aware_geometry_not_admitted", trials=[], arm_commands=0)
    pp, idx = checker.pp, checker.indices
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    qlimits = np.asarray(pp.joint_limits)[idx]
    if np.max(abs(start_q[idx] - commands[0])) > .00001:
        raise Rejected("bias screen does not start from the same measured closed arm")

    def wrist(arm):
        q = start_q.copy()
        q[idx] = arm
        pp.pinocchio_model.compute_forward_kinematics(q)
        pose = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
        return q, pose

    origin = shelf_from_plan @ wrist(start_q[idx])[1]
    axis = np.asarray(requested_m) / np.linalg.norm(requested_m)
    for gain, command, hypotheses in bias_aware_joint_paths(commands, errors):
        r = dict(gain=gain, checked_samples=0, predicted_endpoints=[])
        outcome["trials"].append(r)
        try:
            padded = np.vstack((command[0], command, command[-1]))
            speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
            accel = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
            if speed > .09 or accel > .25:
                raise Rejected("bias-aware joint command exceeds the held-motion speed or acceleration limit")
            r.update(command_path_rad=command.tolist(), peak_speed_rad_s=speed, peak_acceleration_rad_s2=accel)
            for keep, branch in zip((0., .5, 1.), hypotheses):
                if np.any(branch < qlimits[:, 0]) or np.any(branch > qlimits[:, 1]):
                    raise Rejected("bias-aware response violates the checked joint travel")
                require_arm_frames(checker, branch[0], branch[1:], {})
                mids = .5 * (branch[:-1] + branch[1:])
                probes = np.vstack((branch[:1], np.stack((mids, branch[1:]), axis=1).reshape(-1, 7)))
                for i, arm in enumerate(probes):
                    q, tip = wrist(arm)
                    current = shelf_from_plan @ tip
                    motion = current[:3, 3] - origin[:3, 3]
                    along = float(motion @ axis)
                    cross = float(np.linalg.norm(motion - along * axis))
                    r["last_sample"] = dict(retained_bias=keep, sample=i, along_m=along, cross_track_m=cross)
                    if not -.00025 <= along <= .0024 or cross > .00025:
                        raise Rejected("bias-aware wrist leaves the checked geometry corridor")
                    for follow, shift, pose in slide_hypotheses(held, motion):
                        r["last_sample"].update(object_follow=follow, lateral_uncertainty_m=shift)
                        check_support_envelope(pose, surface, limits)
                        if slot_geometry(checker, pose):
                            witnesses = blocked_contacts(checker.scene, pose, sample_limit=None)
                            if not witnesses:
                                raise Rejected("bias-aware shelf contact has no readable point or normal")
                            verify_deck_faces(witnesses, limits[0])
                        pads, _, _ = verify_roll_pads(checker, pose, q, tip, request, 0.)
                        if pads != set(FINGERS):
                            r["last_sample"]["pad_links"] = sorted(pads)
                            raise Rejected("bias-aware response can lose a measured inner pad")
                        r["checked_samples"] += 1
                r["predicted_endpoints"].append(dict(retained_bias=keep, along_m=along, cross_track_m=cross))
            r.update(status="geometry_passed")
            outcome["status"] = "bias_aware_geometry_candidate"
        except Rejected as exc:
            r.update(status="geometry_rejected", reason=str(exc))
        finally:
            checker.place(held, checker.start)
    return outcome


def screen_compensated_ends(checker, held, surface, limits, dt, *, start_q, measured_q, goal, requested_m,
                            check_commands):
    """Screen position offsets without assuming the measured drive bias persists."""
    from mplib.collision_detection.fcl import CollisionRequest

    result = dict(status="compensation_geometry_not_admitted", trials=[], arm_commands=0)
    pp, idx = checker.pp, checker.indices
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    shelf_from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def wrist(q):
        pp.pinocchio_model.compute_forward_kinematics(q)
        return pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()

    origin = shelf_from_plan @ wrist(start_q)
    held_origin = shelf_from_plan @ wrist(measured_q)
    measured = measured_q[idx]
    qlimits = np.asarray(pp.joint_limits)[idx]
    axis = np.asarray(requested_m) / np.linalg.norm(requested_m)
    for gain, endpoint in compensated_joint_goals(goal, measured):
        trial = dict(gain=gain, endpoint_rad=endpoint.tolist(), checked_samples=0)
        result["trials"].append(trial)
        try:
            variants = []
            for remaining in (0., .5, 1.):
                terminal = endpoint - remaining * (goal - measured)
                route = np.stack((measured, terminal))
                if np.any(route < qlimits[:, 0]) or np.any(route > qlimits[:, 1]):
                    raise Rejected("compensation violates joint limits")
                audited = dict(arm_path_rad=route.tolist())
                check_commands(checker, audited, dt)
                samples = np.vstack((route[0], supported_roll_commands(route)))
                mids = .5 * (samples[:-1] + samples[1:])
                samples = np.vstack((samples[:1], np.stack((mids, samples[1:]), axis=1).reshape(-1, 7)))
                for i, sample in enumerate(samples):
                    q = measured_q.copy()
                    q[idx] = sample
                    tip = wrist(q)
                    now = shelf_from_plan @ tip
                    motion = now[:3, 3] - origin[:3, 3]
                    along = float(motion @ axis)
                    cross = float(np.linalg.norm(motion - along * axis))
                    trial["last_sample"] = dict(retained_bias=remaining, sample=i, along_m=along, cross_track_m=cross)
                    if not -.00025 <= along <= .0024 or cross > .00025:
                        raise Rejected("compensated response lies outside the bounded geometry corridor")
                    for follow, shift, pose in slide_hypotheses(held, now[:3, 3] - held_origin[:3, 3]):
                        trial["last_sample"].update(object_follow=follow, lateral_uncertainty_m=shift)
                        check_support_envelope(pose, surface, limits)
                        if slot_geometry(checker, pose):
                            witnesses = blocked_contacts(checker.scene, pose, sample_limit=None)
                            if not witnesses:
                                raise Rejected("compensated shelf contact has no readable point or normal")
                            verify_deck_faces(witnesses, limits[0])
                        pads, _, _ = verify_roll_pads(checker, pose, q, tip, request, 0.)
                        if pads != set(FINGERS):
                            trial["last_sample"]["pad_links"] = sorted(pads)
                            raise Rejected("compensation could lose a measured inner pad")
                        trial["checked_samples"] += 1
                variants.append(dict(retained_bias=remaining, along_m=along, cross_track_m=cross))
            trial.update(status="geometry_passed", endpoint_hypotheses=variants)
            result["status"] = "compensation_geometry_candidate"
        except Rejected as exc:
            trial.update(status="geometry_rejected", reason=str(exc))
        finally:
            checker.place(held, checker.start)
    return result


def screen_supported_slide(checker, held, surface, limits, dt, check_commands, *, only_direction=None,
                           only_distance=None):
    from mplib.collision_detection.fcl import CollisionRequest

    result = dict(status="supported_slide_not_admitted", trials=[], arm_commands=0, release_commands=0)
    start = checker.start.copy()
    robot = checker.pp.pinocchio_model
    start_from_plan = np.linalg.inv(checker.scene.plan_from_slot)

    def palm(q):
        robot.compute_forward_kinematics(q)
        return robot.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    start_palm = start_from_plan @ palm(start)
    request = CollisionRequest(num_max_contacts=32, enable_contact=True)
    result["measured_jaw_axis_shelf"] = start_palm[:3, 1].tolist()
    for label, direction in slide_directions(held, start_palm[:3, 1]):
        if only_direction is not None and label != only_direction:
            continue
        for distance in (.00030, .00060, .00120):
            if only_distance is not None and distance != only_distance:
                continue
            row = dict(direction=label, requested_m=(distance * direction).tolist(), checked_samples=0)
            result["trials"].append(row)
            end = held.copy()
            end[:3, 3] += distance * direction
            path = np.stack((held, end))
            try:
                geometry = row["geometry"] = roll_arm_path(
                    checker, held, path, start, surface, limits, transport=True, smooth_segments=True,
                    samples_per_segment=16, local_ik=True)
                if geometry["status"] != "roll_arm_geometry_checked":
                    raise Rejected(geometry["reason"])
                if geometry["peak_waypoint_position_error_m"] > .00010:
                    raise Rejected("translation cannot resolve the requested motion to 0.10 mm")
                check_commands(checker, geometry, dt)
                joints = np.asarray(geometry["arm_path_rad"])
                commands = np.vstack((joints[0], supported_roll_commands(joints)))
                midpoints = .5 * (commands[:-1] + commands[1:])
                probes = np.vstack((commands[:1], np.stack((midpoints, commands[1:]), axis=1).reshape(-1, 7)))
                row["support_margin_min_m"] = None
                for i, arm in enumerate(probes):
                    q = start.copy()
                    q[checker.indices] = arm
                    tip = palm(q)
                    current = start_from_plan @ tip
                    delta = current[:3, 3] - start_palm[:3, 3]
                    cos_angle = (np.trace(start_palm[:3, :3].T @ current[:3, :3]) - 1.) / 2.
                    if abs(delta[2]) > .00010 or np.arccos(np.clip(cos_angle, -1., 1.)) > np.deg2rad(.10):
                        raise Rejected("slide arm execution changes wrist height or orientation")
                    for fraction, shift, pose in slide_hypotheses(held, delta):
                        row["last_test"] = dict(step=i, object_follow=fraction, lateral_uncertainty_m=shift)
                        margin = check_support_envelope(pose, surface, limits)
                        last = row["support_margin_min_m"]
                        row["support_margin_min_m"] = margin if last is None else min(last, margin)
                        if slot_geometry(checker, pose):
                            witnesses = blocked_contacts(checker.scene, pose, sample_limit=None)
                            if not witnesses:
                                raise Rejected("slide shelf contact has no readable point or normal")
                            verify_deck_faces(witnesses, limits[0])
                        pads, _, _ = verify_roll_pads(checker, pose, q, tip, request, 0.)
                        if pads != set(FINGERS):
                            raise Rejected("slider loses a measured inner pad in a possible response")
                        row["checked_samples"] += 1
                row.pop("last_test")
                row["status"] = "geometry_passed"
                result["status"] = "supported_slide_geometry_candidate"
            except Rejected as exc:
                row.update(status="geometry_rejected", reason=str(exc))
            finally:
                checker.place(held, start)
    return result
