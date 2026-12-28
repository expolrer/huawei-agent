"""Start the existing DiT at a verified, open-gripper front observation pose."""

from collections import deque
import json
from pathlib import Path

import numpy as np

from depth_grasp_retime import ease_waypoints
from diagnose_depth_grasp_arrival import planner_for
from evaluate_depth_grasp_dit import rollout_prepared
from evaluate_depth_grasp_lateral_spacing import digest
from probe_depth_grasp_gravity_feed import stationary_front, STABLE_TICKS


REFERENCE = Path("/work/storage/depth/front_stop_eval_asO31R/cola/dit/trial_01/trace.json")
REFERENCE_HASH = "0cc89db60c7a1ee967b1fc8938485631f5020b148c315e18795233973bbeb1b4"
OBSERVATION_STEP = 180


def withdrawal_controller(sim, env, target, tray, audit):
    from run_depth_grasp_front_stop_vision import lift_and_withdraw

    def withdraw(cap, _controls):
        if not any(step["command_gripper"] < -.5 for step in cap.trace):
            raise sim.Rejected("DiT did not command closure before the planned exit")
        lift_and_withdraw(sim, cap, planner_for(env), target, tray.frame[:3, 1], tray.frame[:3, 2], audit)

    return withdraw


def staged_pick(sim, env, actors, origin, tray, *, ctx, rollout_seed, shared_withdrawal=False, lateral_view=False,
                held_exit_extension=0, lateral_observation_step=192):
    if actors[-1]["sku"] != "CocaColaPETProxy":
        raise ValueError("No fixed observation pose configured for this SKU")
    if digest(REFERENCE) != REFERENCE_HASH:
        raise ValueError("The verified first-pick observation trace changed")
    observation_step = lateral_observation_step if lateral_view else OBSERVATION_STEP
    prefix = json.loads(REFERENCE.read_bytes())[:observation_step]
    if any(row["contacts"] or row["phase"] != 0 or row["event"]["held"]
           or row["command_gripper"] < .5 for row in prefix):
        raise ValueError("The observation reference is not an open, precontact path")
    path = np.asarray([row["measured_arm"] for row in prefix[5::6]])
    target_q = path[-1]
    audit = dict(reference_sha256=REFERENCE_HASH, reference_step=observation_step,
                 reached_observation_pose=False, steps=0)
    obs, target, shelf, slot, body, arrival, job = actors
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.origin = origin.copy()
        cap.strict_preparation = True
        b = cap.unwrapped
        planner = planner_for(env)
        planner.sync_world()
        pp = planner.planner
        world = pp.planning_world
        def arm():
            return sim.collect.arm_state(b, cap.joint_names).astype(float)

        try:
            initial = arm()
            if lateral_view:
                grip = float(np.clip((initial[7] - .02) / .03, .5, 1.))
            else:
                grip = float(prefix[-1]["command_gripper"])
            audit["observation_gripper_command"] = grip
            origin_target = np.asarray(target.pose.sp.p).copy()
            if not lateral_view:
                if sim.check_opening_clearance(cap, planner, grip) is not None:
                    raise sim.Rejected("Cannot set the reference observing aperture from the arrival pose")
                for _ in range(12):
                    cap.tick(initial[:7], grip)
                initial = arm()
                planner.sync_world()
            trajectory = ease_waypoints(path, initial[:7], int(b.control_freq), .65, 1.75, 480)
            prior = np.vstack((initial[:7], trajectory[:-1]))
            sim.validate_contact_escape(world, np.stack(((prior + trajectory) / 2, trajectory), axis=1).reshape(-1, 7), {})
            for q in trajectory:
                cap.tick(q, grip)
            steady = 0
            front_samples = deque(maxlen=STABLE_TICKS)
            front_ready = False
            for _ in range(55):
                before = arm()[:7]
                cap.tick(target_q, grip)
                after = arm()[:7]
                error = float(np.max(np.abs(after - target_q)))
                speed = float(np.max(np.abs(after - before)) * b.control_freq)
                steady = steady + 1 if error < .002 and speed < .02 else 0
                front_samples.append((target.pose.sp.p.copy(), target.pose.sp.q.copy()))
                toe, _, lateral, tilt = tray.observed(job["actor"])
                displacement = float(np.linalg.norm(target.pose.sp.p - origin_target))
                front_ready = (stationary_front(front_samples) and displacement <= .006
                               and abs(lateral) <= .013 and tilt <= 8.)
                ready = displacement <= .002 if lateral_view else front_ready
                if steady >= 3 and ready:
                    break
            audit.update(steps=len(cap.events), tracking_error_rad=error, speed_rad_s=speed,
                         target_shift_m=displacement, toe_gap_m=toe,
                         front_stationary=stationary_front(front_samples), front_tilt_deg=tilt)
            if steady < 3 or not ready:
                raise sim.Rejected("Observation pose or parked front object did not settle")
            obs = cap.obs
            audit["reached_observation_pose"] = True
        except ValueError as exc:
            return dict(reached_grasp=False, held_clear=False, error=f"staging: {exc}",
                        end_reason="guard_rejected", staging=audit)
    ctx["policy"].reset()
    staged = (obs, target, shelf, slot, body, arrival, dict(job, rollout_seed=rollout_seed))
    withdraw = (withdrawal_controller(sim, env, target, tray, audit.setdefault("common_withdrawal", {}))
                if shared_withdrawal else None)
    result = rollout_prepared(sim, env, ctx["policy"], staged, ctx["controls"], guard_origin=origin,
                              after_stable_grasp=withdraw,
                              held_exit_extension=held_exit_extension)
    result["staging"] = audit
    return result

def choose_front_view(sim, env, actors, origin, tray, *, ctx, rollout_seed,
                      held_exit_extension=0, lateral_observation_step=192, shared_withdrawal=False):
    """Choose a calibrated open observation pose from the actual front image."""
    from run_depth_grasp_front_stop_vision import PickVision, calibrated_stop

    obs, target, shelf, slot, body, arrival, job = actors
    observer = PickVision(job, calibrated_stop(tray))
    cap = sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body)
    frame = cap.read(np.zeros(8, dtype=np.float32))
    detection = observer.read(frame)
    lateral = detection["fit"][0] if "fit" in detection else None
    use_lateral_view = lateral is not None and lateral < -.009 and job["sku"] == "CocaColaPETProxy"
    if use_lateral_view:
        result = staged_pick(sim, env, actors, origin, tray, ctx=ctx, rollout_seed=rollout_seed,
                             lateral_view=True, held_exit_extension=held_exit_extension,
                             lateral_observation_step=lateral_observation_step,
                             shared_withdrawal=shared_withdrawal)
    else:
        ctx["policy"].reset()
        prepared = (*actors[:-1], dict(job, rollout_seed=rollout_seed))
        withdrawal_audit = {}
        withdraw = withdrawal_controller(sim, env, target, tray, withdrawal_audit) if shared_withdrawal else None
        result = rollout_prepared(sim, env, ctx["policy"], prepared, ctx["controls"], guard_origin=origin,
                                  held_exit_extension=held_exit_extension, after_stable_grasp=withdraw)
        if shared_withdrawal:
            result["staging"] = dict(common_withdrawal=withdrawal_audit)
    result.setdefault("staging", {}).update(
        selected_observation_view="lateral" if use_lateral_view else "arrival",
        startup_fit_lateral_m=lateral, startup_camera_lock=detection["lock"])
    return result


def planned_pregrasp_pick(sim, env, actors, origin, tray, *, ctx, rollout_seed, shared_withdrawal=False,
                          close_ready=False, anchored_close_ticks=0):
    """Reach a verified open pose using depth; DiT starts from that observation."""
    from run_depth_grasp_front_stop_vision import visual_pick

    pregrasp = visual_pick(sim, env, actors, origin, tray,
                           stop_at_pregrasp=not close_ready, stop_before_close=close_ready)
    audit = pregrasp.pop("visual")
    obs = pregrasp.pop("staged_observation", None)
    if obs is None:
        pregrasp["staging"] = dict(assisted_pregrasp=audit)
        return pregrasp

    _, target, shelf, slot, body, arrival, job = actors
    staged = (obs, target, shelf, slot, body, arrival, dict(job, rollout_seed=rollout_seed))
    ctx["policy"].reset()

    withdraw = (withdrawal_controller(sim, env, target, tray, audit.setdefault("withdrawal", {}))
                if shared_withdrawal else None)
    result = rollout_prepared(sim, env, ctx["policy"], staged, ctx["controls"], guard_origin=origin,
                              after_stable_grasp=withdraw,
                              anchored_close_ticks=anchored_close_ticks)
    result["staging"] = dict(assisted_pregrasp=audit)
    return result
