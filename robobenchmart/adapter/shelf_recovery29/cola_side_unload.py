"""Validate an unloaded, shelf-supported bottle before any lateral arm motion."""

import numpy as np

from cola_planar_reposition import measured_neck_turn
from dataset_station import capture
from full_shelf_recovery_probe import matrix
from full_shelf_recipe_close96 import scene_contacts
from recovery import Rejected
from screen_supported_roll_arm96 import pad_and_arm_contacts


def unload_profile(previous_command, measured, dt):
    start = np.asarray(measured, dtype=float)
    if (start.shape != (2,) or not np.isfinite(start).all() or not np.isfinite([previous_command, dt]).all()
            or not 0.001 <= dt <= .1 or not .030 <= previous_command <= .044 or start.min() < previous_command
            or start.max() - previous_command > .0012 or np.ptp(start) > .0004):
        raise Rejected("jaw preload is outside the observed stationary hold band")
    target = float(start.mean() + .004)
    if target > .048:
        raise Rejected("side-guide unload exceeds the reviewed jaw travel")
    count = int(np.ceil(1.875 * (target - previous_command) / (.00075 * dt)))
    s = np.arange(1, count + 1) / count
    return previous_command + (target - previous_command) * s**3 * (10. - 15. * s + 6. * s**2)


def check_encoder_step(q, previous, q0, initial):
    if not np.isfinite(q).all() or np.max(abs(q[4:11] - q0[4:11])) > .00035:
        raise Rejected("stationary jaw unload moved the measured arm")
    jaw = q[11:13]
    if np.any(jaw < previous - .00003):
        raise Rejected("measured jaw reversed by more than 0.03 mm in a physics substep")
    if np.any(jaw < initial - .00003):
        raise Rejected("measured jaw moved more than 0.03 mm inside its original held position")
    if np.any(jaw > initial + .00425) or np.ptp(jaw - initial) > .00035:
        raise Rejected("measured jaws exceeded the opening travel or asymmetry limit")


class FingerClearGate:
    def __init__(self):
        self.clear = 0
        self.detached = False

    def observe(self, seen, jaw_delta, clearance):
        if seen:
            if self.detached:
                raise Rejected("a finger contacted the bottle again after both fingers cleared")
            self.clear = 0
            return
        self.clear += 1
        if not self.detached and self.clear >= 4 and np.min(jaw_delta) >= .002:
            if not clearance():
                raise Rejected("zero finger force was not corroborated by checked jaw geometry")
            self.detached = True


def supported_unload(guard, checker, shelf, target, model, out, *, observed, colors, held_grip, pivot,
                     estimate_pose, held_arm):
    """Issue jaw commands only; check support, forces and encoders at every physics substep."""
    hold = guard.hold
    env = hold.env
    q0 = hold.joints_now()
    arm = np.asarray(held_arm, dtype=float)
    if arm.shape != (7,) or not np.isfinite(arm).all() or np.max(abs(arm - q0[4:11])) > .004:
        raise Rejected("original closure arm setpoint is not within its stationary encoder window")
    initial = q0[11:13].copy()
    before = matrix(target)
    frame = matrix(shelf)
    profile = unload_profile(.02 + .03 * held_grip, initial, float(env.control_timestep))
    support = {pair: impulse for pair, impulse in scene_contacts(env).items()
               if guard.target_names.intersection(pair) and guard.deck.intersection(pair)}
    if not support or not guard.held():
        raise Rejected("stationary unload needs the original deck and the verified bilateral contact")
    audit = pivot["physical_unload"] = dict(status="stationary_unload_guarded_stop", issued_commands=0,
                                             checked_substeps=0, peak_finger_force_n=0., peak_target_shift_m=0.,
                                             baseline_deck_contacts=[list(p) for p in sorted(support)],
                                             prefix_only=True, arm_reposition_commands=0)
    audit["retains_closure_arm_setpoint"] = True
    audit["initial_arm_command_error_rad"] = (arm - q0[4:11]).tolist()
    guard.shelf_arm_frames = checker.shelf_arm_frames
    capture(env.get_obs(), out / "guide_before_unload.npz", include_right_head=True)
    last = initial.copy()
    clear_gate = FingerClearGate()
    unsupported = 0
    previous = env._after_simulation_step

    def pad_clearance():
        from mplib.collision_detection.fcl import CollisionRequest
        from dataset_station import as_array

        q = as_array(env.agent.robot.get_qpos()).reshape(-1)[4:].astype(float)
        q[checker.jaws] -= .00010
        fk = checker.pp.pinocchio_model
        fk.compute_forward_kinematics(q)
        tip = fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        request = CollisionRequest(num_max_contacts=32, enable_contact=True)
        for x in (0., -.001, .001):
            pose = observed.copy()
            pose[0, 3] += x
            contacts = []
            pad_and_arm_contacts(checker, pose, q, tip, request, evidence=contacts)
            if contacts:
                return False
        return True

    def inspect():
        nonlocal last, unsupported
        previous()
        audit["checked_substeps"] += 1
        q = hold.joints_now()
        try:
            check_encoder_step(q, last, q0, initial)
        except Rejected:
            audit["rejected_encoder_step"] = dict(jaw_from_start_m=(q[11:13] - initial).tolist(),
                                                   jaw_from_previous_m=(q[11:13] - last).tolist(),
                                                   arm_from_start_rad=(q[4:11] - q0[4:11]).tolist())
            raise
        last = q[11:13].copy()
        seen, touching = set(), False
        for pair, impulse in scene_contacts(env).items():
            if not guard.target_names.intersection(pair):
                continue
            seen.update(guard.fingers.intersection(pair))
            if guard.deck.intersection(pair):
                if pair not in support or impulse > support[pair] + .015:
                    raise Rejected("stationary unload contacted a different shelf surface or increased deck impact")
                touching = True
        unsupported = 0 if touching else unsupported + 1
        if unsupported > 4:
            raise Rejected("bottle lost continuous support during stationary unload")
        clear_gate.observe(seen, last - initial, pad_clearance)
        if clear_gate.detached and "detached_at_substep" not in audit:
            audit.update(detached_at_substep=audit["checked_substeps"], verified_pad_inset_m=.00010)
        force = max(r["force_n"] for r in guard.finger_readback().values())
        audit["peak_finger_force_n"] = max(audit["peak_finger_force_n"], force)
        if not np.isfinite(force) or force > 1.5:
            raise Rejected("stationary unload exceeds the original 1.5 N per-finger force limit")
        current = matrix(target)
        shift = float(np.linalg.norm(current[:3, 3] - before[:3, 3]))
        agreement = float(np.clip(current[:3, 2] @ before[:3, 2], -1., 1.))
        audit["peak_target_shift_m"] = max(audit["peak_target_shift_m"], shift)
        if shift > .0005 or np.rad2deg(np.arccos(agreement)) > .20:
            raise Rejected("bottle moved outside the stationary unload envelope")

    env._after_simulation_step = inspect
    try:
        for command in np.r_[profile, np.repeat(profile[-1], 20)]:
            audit["issued_commands"] += 1
            guard.step(arm, (float(command) - .02) / .03)
        if (not clear_gate.detached or clear_gate.clear < 40 or unsupported
                or np.min(last - initial) < .00375 or guard.held()):
            raise Rejected("both measured jaws did not clear the bottle and settle on the checked deck")
    finally:
        env._after_simulation_step = previous
        capture(env.get_obs(), out / "guide_after_unload.npz", include_right_head=True)
        audit.update(jaw_delta_m=(last - initial).tolist(), finger_clear_substeps=clear_gate.clear,
                     end_unsupported_substeps=unsupported, peak_neighbor_m=guard.peak_neighbor_m)
    end, vision = estimate_pose(out, frame, model, observed, colors, first_name="guide_before_unload.npz",
                                last_name="guide_after_unload.npz")
    audit["vision"] = vision
    if end is None:
        raise Rejected("RGB-D did not identify the same bottle after unload")
    residual = end - observed
    audit["visual_shift_m"] = float(np.linalg.norm(residual[:3, 3] + .5 * model.z[-1] * residual[:3, 2]))
    audit["visual_yaw_deg"] = measured_neck_turn(observed, end)
    if audit["visual_shift_m"] > .0005 or abs(audit["visual_yaw_deg"]) > .20:
        raise Rejected("RGB-D saw the bottle move beyond the stationary unload tolerance")
    pivot["status"] = audit["status"] = "unloaded_on_original_deck_verified"
    return end, float(profile[-1])
