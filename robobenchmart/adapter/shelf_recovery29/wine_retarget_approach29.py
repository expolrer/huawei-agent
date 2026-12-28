"""Replan the open-gripper approach from the current vision and measured joints."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from dataset_station import capture
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import execute_checked
from full_shelf_temporal_track import observe_with_prior
from full_shelf_visual_probe import sensor_views
from full_shelf_supported_wrist import adaptive_support_nodes, paced_support_spline
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def rigid_axis_update(old, new):
    old_axis, new_axis = old[:3, 2], new[:3, 2]
    cross = np.cross(old_axis, new_axis)
    sine = np.linalg.norm(cross)
    cosine = float(old_axis @ new_axis)
    angle = np.arctan2(sine, cosine)
    if not np.isfinite(angle) or angle > np.deg2rad(3.) or np.linalg.norm(new[:3, 3] - old[:3, 3]) > .005:
        raise Rejected("fresh bottle axis or center has left the verified recovery corridor")
    # A single axis does not observe spin around itself; use only the minimum rotation.
    swing = Rotation.from_rotvec(cross * (angle / sine) if sine > 1e-12 else np.zeros(3))
    transform = np.eye(4)
    transform[:3, :3] = swing.as_matrix()
    transform[:3, 3] = new[:3, 3] - swing.apply(old[:3, 3])
    return transform


def remapped_palm(template, update, real_start, u):
    first = update @ template[0]
    index = round(u * (len(template) - 1))
    target = update @ template[index]
    # Join from the measured wrist, then converge onto the new object-relative goal.
    v = min(u / .30, 1.)
    share = 1. - v**2 * (3. - 2. * v)
    correction = Rotation.from_matrix(real_start[:3, :3] @ first[:3, :3].T).as_rotvec()
    target[:3, :3] = Rotation.from_rotvec(share * correction).as_matrix() @ target[:3, :3]
    target[:3, 3] += share * (real_start[:3, 3] - first[:3, 3])
    return target


def braking_path(recent, dt):
    speed = recent[-1] - recent[-2]
    stop = max(1, int(np.ceil(np.max(abs(speed)) / (.22 * dt**2))))
    weights = 1. - np.arange(1, stop + 1) / stop
    path = recent[-1] + np.cumsum(weights[:, None] * speed, axis=0)
    return np.vstack((path, np.repeat(path[-1:], 4, axis=0)))


def slow_observed_contact_window(start, path):
    extra = 12
    if len(path) < 31:
        raise Rejected("remaining path does not contain the reviewed contact window")
    ticks = np.arange(1, len(path) + extra + 1)
    phase = np.clip((ticks - 7.) / 36., 0., 1.)
    original_ticks = ticks - extra * phase**2 * (3. - 2. * phase)
    guide = np.vstack((start, path))
    slower = PchipInterpolator(np.arange(len(guide)), guide, axis=0)(original_ticks)
    slower[-1] = path[-1]
    return slower, original_ticks


def tail_relief_weights(count, sample_index):
    center = (sample_index - 1) / 2.
    end = count - 1
    if not max(1, end - 6) <= center < end:
        raise Rejected("only pre-terminal excess shallow contact may receive a local taper")
    start = max(0., center - 5.)
    steps = np.arange(count)
    span = np.minimum((steps - start) / (center - start), (end - steps) / (end - center))
    phase = np.clip(span, 0., 1.)
    return phase**2 * (3. - 2. * phase)


def staged_relief_weights(count):
    if count < 29:
        raise Rejected("remaining approach cannot fit the reviewed contact-relief ramp")
    steps = np.arange(count)
    ramp = np.clip(np.minimum(steps / 8., (27. - steps) / 11.), 0., 1.)
    return ramp**2 * (3. - 2. * ramp)


def restoring_relief_direction(outward, axis, shelf_x, side_deg):
    tangent = np.cross(axis, outward)
    norm = np.linalg.norm(tangent)
    if not np.isfinite(norm) or norm < 1e-8:
        raise Rejected("palm contact tangent is undefined")
    tangent /= norm
    lateral_alignment = float(tangent @ shelf_x)
    if abs(lateral_alignment) < .4 or not .1 <= abs(side_deg) <= .7:
        raise Rejected("measured lateral lean does not define a reviewed restoring direction")
    return outward - .50 * np.sign(lateral_alignment * side_deg) * tangent


def lower_support_direction(outward, axis, shelf_up):
    if float(axis @ shelf_up) < .98:
        raise Rejected("lower palm comparison requires a near-upright catalog axis")
    return outward - axis


def palm_anchor_lateral_offset(palm, local_anchor, reference, shelf_x, weight):
    """Compensate tangential travel of the predicted palm contact, not bottle pose."""
    contact = palm[:3, :3] @ local_anchor + palm[:3, 3]
    travel = float((contact - reference) @ shelf_x)
    return -shelf_x * weight * np.clip(travel, -.00008, .00008)


def checked_cartesian_relief(checker, path, pair, variants, outward, dt, weights, amplitudes, attempts,
                             *, stabilize_anchor=None):
    from full_shelf_supported_grasp import approach_pace_ok, fixed_payload_support_sweep

    max_displacement = max(amplitudes) * np.linalg.norm(outward) * np.max(weights)
    if weights[0] or weights[-1] or not 0. < max_displacement <= .00026 or min(amplitudes) <= 0.:
        raise ValueError("local contact relief must preserve both endpoints within its bounded displacement")
    seed, joints = checker.start.copy(), checker.indices
    model = checker.pp.pinocchio_model

    def fk(arm):
        q = seed.copy()
        q[joints] = arm
        model.compute_forward_kinematics(q)
        return model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    projected = []
    if stabilize_anchor is not None:
        reference, shelf_x = stabilize_anchor
        start_palm = fk(seed[joints])
        local_anchor = start_palm[:3, :3].T @ (reference - start_palm[:3, 3])
    h = 1e-5
    for i in np.flatnonzero(weights):
        nominal = fk(path[i])
        jac = np.empty((6, 7))
        for j, axis in enumerate(np.eye(7)):
            probe = fk(path[i] + h * axis)
            jac[:3, j] = (probe[:3, 3] - nominal[:3, 3]) / h
            jac[3:, j] = .1 * Rotation.from_matrix(probe[:3, :3] @ nominal[:3, :3].T).as_rotvec() / h
        direction = weights[i] * outward
        lateral = (palm_anchor_lateral_offset(nominal, local_anchor, reference, shelf_x, weights[i])
                   if stabilize_anchor is not None else np.zeros(3))
        inverse = np.linalg.pinv(jac, rcond=1e-4)
        projected.append((i, nominal, direction, lateral, inverse[:, :3]))

    for relief in amplitudes:
        trial = path.copy()
        row = dict(relief_m=relief, affected_commands=[int(i) + 1 for i, *_ in projected])
        attempts.append(row)
        try:
            if stabilize_anchor is not None:
                row["lateral_anchor_offset_peak_m"] = max(np.linalg.norm(lat) for _, _, _, lat, _ in projected)
            for i, nominal, direction, lateral, translation in projected:
                offset = relief * direction + lateral
                if np.linalg.norm(offset) > .00026:
                    raise Rejected("combined contact relief exceeds 0.26 mm")
                trial[i] += translation @ offset
                if np.max(abs(trial[i] - path[i])) > .001:
                    raise Rejected("contact relief leaves the local joint branch")
                reached = fk(trial[i])
                delta = reached[:3, 3] - nominal[:3, 3]
                twist = Rotation.from_matrix(reached[:3, :3] @ nominal[:3, :3].T).magnitude()
                if np.linalg.norm(delta - offset) > .000003 or twist > np.deg2rad(.02):
                    raise Rejected("contact relief does not reproduce the bounded Cartesian adjustment")
            recent = np.repeat(seed[joints][None], 2, axis=0)
            if not approach_pace_ok(recent, np.vstack((trial, trial[-1:])), dt):
                raise Rejected("contact relief exceeds the original velocity or acceleration bounds")
            support = fixed_payload_support_sweep(checker, pair, variants, trial)
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        return trial, support
    raise Rejected("no checked contact-relief candidate: " + attempts[-1]["reason"])


def checked_tail_relief(checker, path, pair, variants, outward, dt, failure, attempts):
    if not 0. < failure.excess_m <= .00004:
        raise failure
    weights = tail_relief_weights(len(path), failure.sample_index)
    try:
        return checked_cartesian_relief(checker, path, pair, variants, outward, dt, weights,
                                        (.000015, .00003, .000045, .00006), attempts)
    except Rejected as exc:
        raise failure from exc
    finally:
        for row in attempts:
            row["original_sample_index"] = failure.sample_index


def brake_at_checkpoint(hold, shelf, target, before, nominal, search, model, out, *, planner, feedback,
                        guard_reference, command_offset=0):
    from full_shelf_supported_grasp import approach_pace_ok, fixed_payload_support_sweep, palm_hypotheses

    rows = feedback["moves"]
    recent = np.asarray([q for row in rows for q in row["commanded_arm_rad"]][-2:])
    fit = rows[-1]["visual_fit"]["catalog_pose"]
    nominal_count = sum(len(row["commanded_arm_rad"]) for row in rows)
    dt = float(hold.env.control_timestep)
    path = braking_path(recent, dt)
    audit = dict(status="retarget_brake_not_admitted", planned_commands=len(path))
    frame = matrix(shelf)
    baseline, reference_side, stock = guard_reference
    try:
        if (len(path) > 12 or command_offset + nominal_count + len(path) > 360
                or not approach_pace_ok(recent, path, dt)):
            raise Rejected("checkpoint stop exceeds the reviewed braking window")
        checker = SharedExitCheck(hold.env, target, frame, planner)
        pair, variants = palm_hypotheses(checker, visual_matrix(fit))
        audit["predicted_support"] = fixed_payload_support_sweep(checker, pair, variants, path)
    except Rejected as exc:
        return dict(audit, reason=str(exc))
    motion = execute_checked(hold, shelf, target, path, retain_palm_contact=True, retained_pose=baseline, settle_steps=0)
    audit["motion"] = motion
    obs = hold.env.get_obs()
    name = f"retarget_after_brake_{command_offset + nominal_count:03}.npz" if command_offset else "retarget_after_brake.npz"
    capture(obs, out / name, include_right_head=True)
    seen, _, _ = observe_with_prior(before, sensor_views(obs, np.linalg.inv(frame)), nominal, search, model, fit)
    audit["visual_fit"] = seen
    fresh = seen.get("catalog_pose")
    drift = max((float(np.linalg.norm(matrix(actor)[:3, 3] - origin)) for actor, origin in stock), default=0.)
    audit["cumulative_neighbor_m"] = drift
    audit["commanded_arm_rad"] = path[:motion["arm_commands"]].tolist()
    if motion["status"] != "supported_pivot_executed" or not motion["still_supported_by_arm"] or fresh is None or drift > .0015:
        return dict(audit, status="retarget_brake_guarded_stop")
    side = float(np.rad2deg(np.arctan2(fresh["upright"][0], fresh["upright"][2])) - reference_side)
    audit["side_drift_deg"] = side
    if abs(side) > .7:
        return dict(audit, status="retarget_brake_guarded_stop", reason="lateral drift during checkpoint stop")
    audit.update(status="retarget_brake_verified", nominal_prefix_commands=nominal_count)
    return audit


def reseed_approach(hold, shelf, target, planner, old_fit, feedback, original_arm_path, radius, *, command_offset=0,
                    reanchor_support=False, staged_preventive_relief=False, restore_lateral=False, lower_support=False,
                    stabilize_palm_anchor=False):
    from full_shelf_supported_grasp import (PalmSweepRejected, approach_pace_ok, catalog_palm_anchor, check_supported_jaws,
                                           fixed_payload_support_sweep, palm_hypotheses, screen_static_endpoint)

    runs = feedback["moves"]
    executed = sum(len(row.get("commanded_arm_rad", ())) for row in runs)
    nominal_index = runs[-1].get("nominal_prefix_commands", executed)
    total = command_offset + executed
    report = dict(status="fresh_remainder_geometry_rejected", executed_before_replan=total,
                  remaining_command_budget=360 - total, nominal_prefix_commands=nominal_index, new_arm_commands=0)
    if not 1 <= nominal_index < len(original_arm_path) or not runs[-1].get("visual_fit", {}).get("catalog_pose"):
        return dict(report, reason="verified stopped prefix does not identify a remaining nominal path")
    fit = runs[-1]["visual_fit"]["catalog_pose"]
    try:
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        seed = checker.start.copy()
        joints = checker.indices
        mask = np.ones(len(seed), dtype=bool)
        mask[joints] = False
        model = checker.pp.pinocchio_model

        def fk(arm):
            q = seed.copy()
            q[joints] = arm
            model.compute_forward_kinematics(q)
            return model.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

        template = np.asarray([fk(arm) for arm in original_arm_path[nominal_index - 1:]])
        palm = fk(seed[joints])
        fresh = visual_matrix(fit)
        pair, variants = palm_hypotheses(checker, fresh)
        shelf_frame = checker.scene.plan_from_slot
        estimate = shelf_frame @ fresh
        update = rigid_axis_update(shelf_frame @ visual_matrix(old_fit), estimate)
        offset = float(np.linalg.norm((update @ template[0])[:3, 3] - palm[:3, 3]))
        report["retarget_start_offset_m"] = offset
        if offset > .003:
            raise Rejected("measured arm is outside the local object-relative route neighborhood")
        reference = catalog_palm_anchor(checker, fresh, pair) if reanchor_support else palm[:3, 3]
        outward = reference - estimate[:3, 3]
        outward -= (outward @ estimate[:3, 2]) * estimate[:3, 2]
        if np.linalg.norm(outward) < .01:
            raise Rejected("fresh visual fit does not define an outward palm direction")
        outward /= np.linalg.norm(outward)
        if reanchor_support:
            report.update(visual_contact_anchor_plan_m=reference.tolist(), outward_direction_plan=outward.tolist())

        def guide(u):
            return remapped_palm(template, update, palm, u)

        end = screen_static_endpoint(checker, fresh, guide(1.), outward, pair, variants, mask, radius,
                                     jaw_center_search=True, jaw_step_m=.00015, fine_support=command_offset > 0)
        report["terminal"] = {k: v for k, v in end.items() if k != "terminal_q"}
        if end["status"] != "static_endpoint_checked":
            raise Rejected("freshly retargeted terminal pose fails the coupled jaw check")
        lateral = end["jaw_lateral_m"]
        relief = end["outward_m"]

        def remap(u):
            goal = guide(u)
            goal[:3, 3] += u * lateral * goal[:3, 1]
            if relief < 0.:
                goal[:3, 3] += u**2 * relief * outward
            return goal

        dt = float(hold.env.control_timestep)
        samples = np.linspace(0., 1., 19 if reanchor_support else 23)[1:]
        tail_refined = np.sort(np.r_[samples, (samples[-3:-1] + samples[-2:]) / 2.])
        schedules = ((samples, .00002), (tail_refined, .00002)) if command_offset else ((samples, 0.),)
        report["path_attempts"] = []
        for fractions, headroom in schedules:
            nodes, audit = adaptive_support_nodes(checker, fresh, seed, mask, remap, outward, pair, fractions=fractions,
                max_outward_m=.009, max_branch_bisections=3, terminal_relief_m=max(0., relief), refine_contact_gaps=True,
                refine_contact_depths=command_offset > 0, support_headroom_m=headroom, pin_terminal=command_offset > 0)
            attempt = dict(intervals=len(fractions), support_headroom_m=headroom, keyframes=audit)
            report["path_attempts"].append(attempt)
            report["keyframes"] = audit
            try:
                if not nodes or audit[-1]["fraction"] != 1. or "inset_m" not in audit[-1]:
                    raise Rejected("fresh reference did not yield a continuous shallow-palm route to the verified endpoint")
                path = paced_support_spline(seed[joints], nodes, dt, local_timing=True)
                report["retargeted_commands"] = attempt["commands"] = len(path)
                if len(path) > report["remaining_command_budget"]:
                    raise Rejected("fresh remainder exceeds the original aggregate command budget")
                try:
                    support = fixed_payload_support_sweep(checker, pair, variants, path)
                except PalmSweepRejected as failure:
                    if not command_offset:
                        raise
                    attempt["original_support_rejection"] = str(failure)
                    attempt["tail_taper"] = []
                    path, support = checked_tail_relief(checker, path, pair, variants, outward, dt, failure,
                                                        attempt["tail_taper"])
                if command_offset and not reanchor_support:
                    slow, ticks = slow_observed_contact_window(seed[joints], path)
                    attempt["contact_window_retiming"] = dict(commands=len(slow), min_progress_per_tick=float(np.diff(ticks).min()))
                    if len(slow) > report["remaining_command_budget"]:
                        raise Rejected("slow contact window exceeds the original aggregate command budget")
                    rest = np.repeat(seed[joints][None], 2, axis=0)
                    if not approach_pace_ok(rest, np.vstack((slow, slow[-1:])), dt):
                        raise Rejected("slow contact window exceeds the original velocity or acceleration bounds")
                    support = fixed_payload_support_sweep(checker, pair, variants, slow)
                    path = slow
                    report["retargeted_commands"] = len(path)
                if staged_preventive_relief:
                    attempt["staged_preventive_relief"] = []
                    direction = outward
                    amplitudes = (.00012, .00018, .00024)
                    if restore_lateral:
                        direction = restoring_relief_direction(outward, estimate[:3, 2], shelf_frame[:3, 0],
                                                               runs[-1]["side_drift_deg"])
                        amplitudes = (.00012, .00017, .00022)
                        attempt["restoring_direction_plan"] = direction.tolist()
                    if lower_support:
                        direction = lower_support_direction(outward, estimate[:3, 2], shelf_frame[:3, 2])
                        amplitudes = (.00012, .00015, .00018)
                        attempt["lower_support_direction_plan"] = direction.tolist()
                    path, support = checked_cartesian_relief(checker, path, pair, variants, direction, dt,
                        staged_relief_weights(len(path)), amplitudes, attempt["staged_preventive_relief"],
                        stabilize_anchor=(reference, shelf_frame[:3, 0]) if stabilize_palm_anchor else None)
                terminal = seed.copy()
                terminal[joints] = path[-1]
                pads = check_supported_jaws(checker, terminal, radius, variants, jaw_step_m=.00015, independent=False)
            except Rejected as exc:
                attempt["reason"] = str(exc)
                continue
            report.update(open_support=support, coupled_endpoint_pads=pads)
            break
        else:
            raise Rejected(report["path_attempts"][-1]["reason"])
        recent = np.asarray([q for row in runs for q in row["commanded_arm_rad"]][-2:])
        report["requires_checked_braking_transition"] = not approach_pace_ok(recent, path[:3], dt)
        return dict(report, status="fresh_remainder_geometry_checked", arm_path_rad=path.tolist())
    except Rejected as exc:
        return dict(report, reason=str(exc))
