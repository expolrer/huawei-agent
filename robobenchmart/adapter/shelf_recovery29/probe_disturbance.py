"""Generate a sensor-only recovery observation and independently score the pose fit."""

import argparse
from contextlib import nullcontext
from itertools import islice, product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from archived_fixture import build_fixtures
from dataset_station import ARM, FINGERS, STATION, archive_profile, as_array, capture, dataset_reset
from probe_simulation import gpu_render_cpu_readback, open_scene
from recovery import (Rejected, cluster_indices, color_ranked_component, color_signature, foreground,
                      plan, plan_from_fit)


CASES = ("cola", "CherrySodaCan")
IMPULSES = {
    "tip": ((0., -.10, 0.), (6., 0., 0.)),
    "strong_tip": ((0., -.19, 0.), (9., 0., 0.)),
    "inward_tip": ((0., .10, 0.), (-8.5, 0., 0.)),
    "side_tip": ((.045, .03, 0.), (-2., 7.5, 0.)),
    "can_side_tip": ((.075, .015, 0.), (0., 16., 0.)),
    "can_outward_left": ((-.064, -.025, 0.), (0., -14., 0.)),
    "can_outward_right": ((.046, -.055, 0.), (0., 13., 0.)),
}


def measure_pose(actor):
    return np.asarray(actor.pose.sp.to_transformation_matrix(), dtype=float)


def tilt_degrees(r):
    return float(np.rad2deg(np.arccos(np.clip(r[2, 2], -1., 1.))))


class StationHold:
    def __init__(self, env):
        self.env = env.unwrapped
        self.robot = self.env.agent.robot
        self.base = self.env.agent.base_link
        self.joints = {joint.name: (i, joint) for i, joint in enumerate(self.robot.get_active_joints())}
        labels = STATION + ARM + FINGERS
        self.indices = [self.joints[name][0] for name in labels]
        self.labels = labels
        self.start = self.joints_now()
        self.base_p = self.base.pose.sp.p.copy()
        self.base_orientation = Rotation.from_quat(np.roll(self.base.pose.sp.q, -1))
        self.samples = 0
        self.recorder = None
        self.errors = np.zeros(4)
        self.env.agent.controller.reset()
        self.command = np.r_[self.start[4:11], np.clip((self.start[11:13].mean() - .02) / .03, -1., 1.),
                             self.start[:2], self.start[3], 0., 0.].astype(np.float32)
        if self.command.shape != self.env.action_space.shape:
            raise ValueError("archived hold command does not match the action space")

    def joints_now(self):
        return as_array(self.robot.get_qpos())[0, self.indices].copy()

    def step(self, arm=None, grip=None, *, head=None):
        command = self.command.copy()
        if arm is not None:
            arm = np.asarray(arm, dtype=float)
            if arm.shape != (7,) or not np.isfinite(arm).all():
                raise ValueError("invalid seven-axis observation command")
            command[:7] = arm
        if grip is not None:
            if arm is None or not np.isfinite(grip) or not -1. <= grip <= 1.:
                raise ValueError("invalid guarded gripper command")
            command[7] = grip
        if head is not None:
            controller = self.env.agent.controller
            body = controller.controllers["body"]
            start, end = controller.action_mapping["body"]
            names = tuple(body.config.joint_names)
            expected = ("head_pan_joint", "head_tilt_joint", "torso_lift_joint")
            head = np.asarray(head, dtype=float)
            if (names != expected or end - start != len(expected) or body.config.use_delta
                    or body.config.normalize_action or not np.isclose(command[start + 2], self.start[3])
                    or head.shape != (2,) or not np.isfinite(head).all()
                    or abs(head[0]) > .40 or not -.22 <= head[1] <= .30):
                raise ValueError("head-only command does not match the verified controller")
            command[start:start + 2] = head
        mode = self.env._obs_mode
        self.env._obs_mode = "none"
        try:
            self.env.step(command)
        finally:
            self.env._obs_mode = mode
        self.samples += 1
        error = np.abs(self.joints_now() - self.start)
        arm_error = np.abs(self.joints_now()[4:11] - command[:7]).max()
        base_error = np.linalg.norm(self.base.pose.sp.p - self.base_p)
        current = Rotation.from_quat(np.roll(self.base.pose.sp.q, -1))
        angle = np.rad2deg((self.base_orientation.inv() * current).magnitude())
        self.errors = np.maximum(self.errors, [error[:4].max(), base_error, angle, arm_error])
        limit = .015 if arm is None else .075
        if (not np.isfinite(self.errors).all() or np.any(self.errors[:3] > [.00025, .00025, .03])
                or arm_error > limit):
            measured = dict(zip(self.labels, self.joints_now().tolist()))
            raise RuntimeError(f"archived station did not stay fixed: {self.report()}, observed={measured}")
        if self.recorder is not None:
            self.recorder.frame(self.env, self.samples)

    def report(self):
        return dict(zip(("station_joint_max_abs", "base_max_m", "base_max_deg", "arm_tracking_max_rad"),
                        self.errors.tolist()), physics_steps=self.samples)


def pause_at_rest(hold, tray, actor, steps, observe=None):
    samples = []
    for _ in range(steps):
        hold.step()
        if len(samples) == 24:
            samples.pop(0)
        samples.append(measure_pose(actor))
        if observe is not None:
            observe()
    tray.check_waiting_stock()
    tail = np.asarray(samples)
    max_translation = float(np.linalg.norm(tail[:, :3, 3] - tail[-1, :3, 3], axis=1).max())
    max_rotation = float(np.rad2deg(Rotation.from_matrix(
        tail[-1, :3, :3].T @ tail[:, :3, :3]).magnitude()).max())
    return {"last_pose": tail[-1], "stable": max_translation <= .002 and max_rotation <= 1.5,
            "tail_translation_m": max_translation, "tail_rotation_deg": max_rotation}


def record(env, actor, out, prefix, calibrate_empty=False, *, include_right_head=False):
    from sapien.render import RenderBodyComponent

    report = capture(env.unwrapped.get_obs(), out / f"{prefix}.npz", include_right_head=include_right_head)
    if not calibrate_empty:
        return report
    body = actor._objs[0].find_component_by_type(RenderBodyComponent)
    if body is None:
        raise RuntimeError("could not isolate the simulator calibration render component")
    enabled = body.is_enabled
    if not (enabled() if callable(enabled) else enabled):
        raise RuntimeError("target was already hidden before calibration")
    physical = measure_pose(actor).copy()
    body.disable()
    try:
        capture(env.unwrapped.get_obs(), out / f"{prefix}_empty.npz", include_right_head=include_right_head)
    finally:
        body.enable()
    if not np.array_equal(physical, measure_pose(actor)):
        raise RuntimeError("empty-view calibration changed the physical actor")
    return report


def test_unheld_side_support(env, hold, tray, target, rigid, frame, model, candidate, out):
    """Simulation-only placement to test the intermediate support, not a recovery trial."""
    from intermediate_support import score_side_rest

    b = env.unwrapped
    before = {name: (obj, measure_pose(obj)) for name, obj in b.actors["products"].items() if obj is not target}
    names = {getattr(part, "entity", part).name for part in target._objs}
    target.set_pose(tray.sim.pose(frame @ np.asarray(candidate["hover_pose_slot"])))
    rigid.linear_velocity = np.zeros(3, dtype=np.float32)
    rigid.angular_velocity = np.zeros(3, dtype=np.float32)
    samples = []
    failure = None
    for _ in range(64):
        hold.step()
        contacts = set()
        for contact in b.scene.get_contacts():
            a, c = (getattr(body, "entity", body).name for body in contact.bodies)
            if a in names:
                contacts.add(c)
            elif c in names:
                contacts.add(a)
        pose_slot = np.linalg.solve(frame, measure_pose(target))
        samples.append(dict(pose_slot=pose_slot.tolist(), contacts=sorted(contacts),
                            only_deck_contact=bool(contacts) and all("feed_level_dock" in n for n in contacts)))
        if contacts and not samples[-1]["only_deck_contact"]:
            failure = "target touched something other than the measured deck"
            break
        moved = [name for name, (obj, initial) in before.items()
                 if np.linalg.norm(measure_pose(obj)[:3, 3] - initial[:3, 3]) > .002]
        if moved:
            failure = dict(non_target_moved=moved)
            break
    score = (dict(status="side_rest_guard_stopped", reason=failure) if failure else
             score_side_rest(samples, model))
    capture(b.get_obs(), out / "side_rest_observed_rgbd.npz", include_right_head=True)
    return dict(score=score, trace=samples, stand=hold.report(), sim_setup="diagnostic placement with no robot contact")


def run_guarded_motion(hold, tray, target, path, grip=None, check_hold=False, carrying=False, *, head_path=None,
                       capture_steps=None, observe_step=None, contact_audit=None, pivot_guide=None, exiting_guide=False,
                       strict_departure=False, stationary_dwell=False, short_departure=False,
                       separation_witness=None, witnessed_supports=(), departure_joint_cap=.006,
                       retain_grasp_contact=False):
    b = hold.env
    path = np.asarray(path, dtype=float)
    if strict_departure and (not carrying or not check_hold or contact_audit is None or pivot_guide is not None):
        raise ValueError("strict departure requires audited held motion without another support guard")
    if bool(witnessed_supports) != (separation_witness is not None) or (witnessed_supports and not short_departure):
        raise ValueError("physical separation witnesses are only for an audited short departure")
    if (path.ndim != 2 or path.shape[1] != 7 or not np.isfinite(path).all()
            or not 1 <= len(path) <= (720 if strict_departure else 360)
            or np.max(abs(path[0] - hold.joints_now()[4:11])) > .006):
        raise ValueError("verified observation path does not belong to the current station")
    if stationary_dwell and (not strict_departure or len(path) > 8 or head_path is not None
                             or np.any(path != path[0]) or np.shape(grip) != (len(path),)
                             or np.any(np.asarray(grip) != -1.)):
        raise ValueError("static control must repeat the same closed-grasp command for at most eight ticks")
    if retain_grasp_contact and (len(path)>8 or np.any(path!=path[0]) or head_path is not None or carrying
                                 or np.shape(grip)!=(len(path),) or np.any(np.asarray(grip)!=grip[0])):
        raise ValueError("existing grasp contact is only allowed during a bounded stationary recapture")
    if short_departure and (not strict_departure or stationary_dwell or len(path) > 48 or head_path is not None
                            or departure_joint_cap not in (.006, .016)
                            or np.max(abs(path - path[0])) > departure_joint_cap + .0001
                            or np.shape(grip) != (len(path),)
                            or np.any(np.asarray(grip) != -1.)):
        raise ValueError("short departure must be a bounded, held-only prefix")
    robot = {getattr(s, "entity", s).name for l in b.agent.robot.get_links() for s in l._objs}
    fingers = {getattr(s, "entity", s).name for l in b.agent.robot.get_links() for s in l._objs
               if l.name in ("l_gripper_finger_link", "r_gripper_finger_link")}
    object_names = {getattr(s, "entity", s).name for s in target._objs}
    if len(fingers) != 2:
        raise ValueError("simulator does not expose the two intended finger bodies")
    existing_grasp_links = set()
    if retain_grasp_contact:
        for contact in b.scene.get_contacts():
            a, z = (getattr(s,"entity",s).name for s in contact.bodies)
            if z in fingers:
                a,z=z,a
            if a in fingers and z in object_names and any(np.linalg.norm(p.impulse)>0. for p in contact.points):
                existing_grasp_links.add(a)
    obstacles = set(tray.fixture_names)
    supports = obstacles | {getattr(s, "entity", s).name for s in tray.shelf._objs}
    for item in [tray.shelf, *b.actors["products"].values()]:
        obstacles.update(getattr(s, "entity", s).name for s in item._objs)
    origin = measure_pose(target)
    before = hold.report()
    attempts = 0
    original_hook = b._after_simulation_step
    caught = []
    hold_samples = []

    def payload_contacts():
        result = {}
        for contact in b.scene.get_contacts():
            x, y = (getattr(s, "entity", s).name for s in contact.bodies)
            if y in object_names:
                x, y = y, x
            if x in object_names and y in obstacles and y not in object_names:
                impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points), default=0.)
                if impulse > 5e-4:
                    result[y] = max(result.get(y, 0.), impulse)
        return result

    def departure_contacts():
        result = {}
        for contact in b.scene.get_contacts():
            x, y = (getattr(s, "entity", s).name for s in contact.bodies)
            if y in object_names:
                x, y = y, x
            if x not in object_names or y not in obstacles or y in object_names or not contact.points:
                continue
            impulse = max(float(np.linalg.norm(p.impulse)) for p in contact.points)
            depth = max(0., -min(float(p.separation) for p in contact.points))
            if impulse > 5e-4 or depth > 1e-4:
                old_impulse, old_depth = result.get(y, (0., 0.))
                result[y] = max(impulse, old_impulse), max(depth, old_depth)
        return result

    departure = None
    separation_trace = []
    if strict_departure:
        from finger_support import CarriedDepartureGuard

        departure = CarriedDepartureGuard(departure_contacts(), supports, trace=stationary_dwell or short_departure,
                                          witnesses_required=witnessed_supports)
        if departure.unsupported:
            contact_audit["strict_departure"] = departure.report()
            return dict(status="strict_departure_not_armed", detail="existing non-support payload contact")
    allowed = {name: max(.004, 4 * impulse) for name, impulse in payload_contacts().items()
               if name in supports} if carrying and departure is None else {}
    guide_guard = None
    if exiting_guide and pivot_guide is None:
        raise ValueError("guide exit needs the named starting support and closed-grasp guard")
    if pivot_guide is not None:
        from finger_support import GuideContactGuard

        if (pivot_guide != "cola_guide_right_dock" or pivot_guide not in supports or not check_hold
                or carrying or head_path is not None or contact_audit is None):
            raise ValueError("supported turn needs the original guide, closed grasp, and impulse audit")
        guide_guard = GuideContactGuard(pivot_guide, payload_contacts(), exit_mode=exiting_guide)
        if guide_guard.limit is None:
            contact_audit["guide_guard"] = guide_guard.report()
            return dict(status="guide_turn_not_armed", detail="existing single guide contact was not confirmed")
    contact_peaks = {}
    substeps = 0

    def log_contact(kind, a, b, impulse, contact=None):
        key = (kind, a, b)
        changed = key not in contact_peaks or impulse > contact_peaks[key]["peak_impulse_ns"]
        if key not in contact_peaks:
            contact_peaks[key] = dict(kind=kind, body=a, obstacle=b, first_substep=substeps,
                                      peak_substep=substeps, peak_impulse_ns=impulse)
        elif impulse > contact_peaks[key]["peak_impulse_ns"]:
            contact_peaks[key].update(peak_impulse_ns=impulse, peak_substep=substeps)
        if changed and contact is not None and kind == "payload_support":
            point = max(contact.points, key=lambda p: np.linalg.norm(p.impulse))
            for name in ("position", "normal", "impulse"):
                value = getattr(point, name, None)
                if value is not None:
                    contact_peaks[key]["peak_point_" + name + "_world"] = np.asarray(value).tolist()

    def monitor():
        nonlocal substeps
        original_hook()
        substeps += 1
        for contact in b.scene.get_contacts():
            x, y = (getattr(s, "entity", s).name for s in contact.bodies)
            if y in robot:
                x, y = y, x
            impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points), default=0.)
            if contact_audit is not None and impulse > 0.:
                if x in object_names and y in obstacles and y not in object_names:
                    log_contact("payload_support" if y in supports else "payload_product", x, y, impulse, contact)
                elif y in object_names and x in obstacles and x not in object_names:
                    log_contact("payload_support" if x in supports else "payload_product", y, x, impulse, contact)
                elif x in robot and (y in robot or (y in obstacles and y not in object_names)):
                    log_contact("arm_collision", x, y, impulse)
            if (check_hold and x in fingers or x in existing_grasp_links) and y in object_names:
                continue
            if x in robot and (y in obstacles or y in robot) and impulse > 5e-4:
                caught.append(dict(link=x, obstacle=y, impulse=impulse))
                raise RuntimeError(f"observation contact protection: {caught[-1]}")
        if departure is not None:
            active = departure_contacts()
            witnesses = separation_witness() if separation_witness is not None else {}
            if witnesses:
                separation_trace.append(dict(substep=substeps, witnesses=witnesses))
            refusal = departure.check(active, {name: row["clear"] for name, row in witnesses.items()})
            if refusal is not None:
                caught.append(dict(reason=refusal, substep=substeps, contacts=active))
                raise RuntimeError(refusal)
        elif carrying:
            current = payload_contacts()
            for name, impulse in current.items():
                if name not in allowed or impulse > allowed[name]:
                    caught.append(dict(payload_contact=name, impulse=impulse))
                    raise RuntimeError(f"carried object contact protection: {caught[-1]}")
            for name in set(allowed) - set(current):
                del allowed[name]
        if guide_guard is not None:
            current = payload_contacts()
            refusal = guide_guard.check(current)
            if refusal is not None:
                caught.append(dict(guide=pivot_guide, payload_contacts_ns=current, substep=substeps))
                raise RuntimeError(refusal)

    b._after_simulation_step = monitor
    try:
        grips = np.full(len(path), hold.command[7]) if grip is None else np.asarray(grip, dtype=float)
        heads = [None] * len(path) if head_path is None else np.asarray(head_path, dtype=float)
        if grips.shape != (len(path),):
            raise ValueError("gripper motion does not match the verified joint route")
        if head_path is not None and np.shape(heads) != (len(path), 2):
            raise ValueError("head motion does not match the verified joint route")
        for arm, jaw, head in zip(path, grips, heads):
            attempts += 1
            hold.step(arm, jaw, head=head)
            if check_hold:
                hold_samples.append(bool(as_array(b.agent.is_grasping(target)).item()))
                if (carrying or head_path is not None or guide_guard is not None) and not hold_samples[-1]:
                    raise RuntimeError("grasp sensor lost the carried package")
            if capture_steps and attempts in capture_steps:
                capture(b.get_obs(), capture_steps[attempts], include_right_head=True)
            if observe_step is not None:
                observe_step(attempts)
        if carrying and allowed:
            raise RuntimeError("carried object did not clear initial support contact")
        if departure is not None and not (stationary_dwell or short_departure) and not departure.report()["free_at_end"]:
            raise RuntimeError("carried bottle did not separate from all starting supports")
        if guide_guard is not None:
            if exiting_guide and not guide_guard.report()["free_hold_verified"]:
                raise RuntimeError("no verified free hold at the end of the guide exit")
            if not exiting_guide and not guide_guard.report()["support_present_at_end"]:
                raise RuntimeError("right guide was not supporting at the end of the turn")
    except RuntimeError as error:
        return dict(status="guarded_stop", detail=str(error), completed_before_stop=attempts-1,
                    contacts=caught, initial_hold=before, final_hold=hold.report(), grasp_sensor=hold_samples)
    finally:
        b._after_simulation_step = original_hook
        if contact_audit is not None:
            contact_audit.update(physics_substeps=substeps, peak_contacts=list(contact_peaks.values()),
                                 halt_contact_threshold_ns=.0005)
            if guide_guard is not None:
                contact_audit["guide_guard"] = guide_guard.report()
            if departure is not None:
                contact_audit["strict_departure"] = departure.report()
            if separation_witness is not None:
                contact_audit["physical_separation_trace"] = separation_trace
    return dict(status="motion_reached", commanded_steps=attempts, contacts=caught,
                target_origin_motion_m=float(np.linalg.norm(measure_pose(target)[:3, 3] - origin[:3, 3])),
                initial_hold=before, final_hold=hold.report(), grasp_sensor=hold_samples)


def apply_probe_feedback(hold, tray, target, decision, out, grip, *, arm_command=None, retry_checked=None):
    """Act on feedback while keeping the dataset station and the grasp command fixed."""
    from grasp_feedback import handle_feedback, sample_finger_load
    from neighbor_impact import protect_payload_neighbors

    def observe_stationary():
        measured=hold.joints_now()[4:11]
        locked = measured if arm_command is None else np.asarray(arm_command,dtype=float)
        photos = []

        def photo(tick):
            p = out / f"feedback_pause_frame_{tick:02}.npz"
            capture(hold.env.get_obs(), p, include_right_head=True)
            photos.append(dict(file=p.name, control_tick=hold.samples))

        if hold.recorder is not None:
            hold.recorder.phase = "feedback_pause_reobserve"
        photo(0)
        if locked.shape!=(7,) or not np.isfinite(locked).all() or np.max(abs(locked-measured))>.006:
            return dict(status="stationary_command_unverified",frames=photos)
        with sample_finger_load(hold.env) as loads, protect_payload_neighbors(hold.env,target) as safety:
            motion = run_guarded_motion(hold,tray,target,np.repeat(locked[None,:],6,axis=0),
                                        grip=np.full(6,grip),observe_step=photo,retain_grasp_contact=True)
        return dict(status="captured_stationary_frames" if motion["status"]=="motion_reached" else "observation_guarded_stop",
                    frames=photos,motion=motion,finger_force=loads,product_guard=safety)

    return handle_feedback(decision,observe_stationary=observe_stationary,retry_checked=retry_checked)


def retry_after_missed_grasp(hold, tray, target, checker, detached_poses, retreat_goal, reobserve_and_close):
    """Only open and retreat if one detached-object route clears every fresh visual pose."""
    from carry_check import verify_sweep
    from local_righting import sweep_open_jaws
    from neighbor_impact import protect_payload_neighbors

    full = checker.start.copy()
    poses = [np.asarray(p,dtype=float) for p in detached_poses]
    goal = np.asarray(retreat_goal,dtype=float)
    if (len(poses)<2 or any(p.shape!=(4,4) or not np.isfinite(p).all() for p in poses)
            or goal.shape!=(7,) or not np.isfinite(goal).all()):
        return dict(status="retry_needs_fresh_visual_pose_and_retreat",retry_executed=False)
    end_jaw = .045
    opens = [sweep_open_jaws(checker,p,full,end_jaw=end_jaw) for p in poses]
    if any(r["status"]!="opening_clear" for r in opens):
        return dict(status="retry_opening_not_clear",retry_executed=False,opening=opens)
    ready = full.copy()
    ready[checker.jaws] = end_jaw
    goal_full = ready.copy()
    goal_full[checker.indices] = goal
    checker.place(poses[0],ready,attach=False)
    pp = checker.pp
    route = pp.plan_qpos([goal_full],ready.copy(),time_step=hold.env.control_timestep,
                         planning_time=1.5,rrt_range=.06,simplify=True)
    if route["status"]!="Success":
        return dict(status="retry_retreat_unresolved",retry_executed=False,reason=route["status"])
    arm = np.asarray(route["position"],dtype=float)
    if (arm.ndim!=2 or arm.shape[1]!=7 or not 1<=len(arm)<=360 or not np.isfinite(arm).all()
            or np.max(abs(arm[0]-ready[checker.indices]))>.006 or np.max(abs(arm[-1]-goal))>.006):
        return dict(status="retry_retreat_invalid",retry_executed=False)
    try:
        for p in poses:
            checker.place(p,ready,attach=False)
            verify_sweep(checker.world,ready[checker.indices],arm,{})
    except Rejected as error:
        return dict(status="retry_retreat_not_clear",retry_executed=False,reason=str(error))

    grip = (end_jaw-.02)/.03
    values = np.r_[np.linspace((float(full[checker.jaws].mean())-.02)/.03,grip,18),np.full(8,grip)]
    if not np.all((-1.<=values)&(values<=1.)) or np.ptp(full[checker.jaws])>.002:
        return dict(status="retry_jaw_state_not_reproducible",retry_executed=False)
    fixed = hold.joints_now()[4:11]
    with protect_payload_neighbors(hold.env,target) as safety:
        opening = run_guarded_motion(hold,tray,target,np.repeat(fixed[None,:],len(values),axis=0),grip=values)
        if (opening["status"]!="motion_reached" or np.max(abs(hold.joints_now()[11:13]-end_jaw))>.0015
                or np.max(abs(hold.joints_now()[4:11]-arm[0]))>.006):
            return dict(status="retry_opening_guarded_stop",retry_executed=False,opening=opening,product_guard=safety)
        withdraw = run_guarded_motion(hold,tray,target,arm,grip=np.full(len(arm),grip))
    if withdraw["status"]!="motion_reached":
        return dict(status="retry_retreat_guarded_stop",retry_executed=False,opening=opening,retreat=withdraw,product_guard=safety)
    attempt = reobserve_and_close()
    return dict(status="retry_relocalized",retry_executed=True,opening=opening,retreat=withdraw,
                product_guard=safety,relocalization_and_close=attempt)


def retry_round_package(hold, tray, target, frame, frozen_file, out, asset, model, palette, measured,
                        poses, retreat_goal, lane_x, *, require_visibility=False, pitched_clearance=False):
    """Retreat once, rebuild the target surface from current frames, then reuse the shared close."""
    from close_refit import depth_points
    from closure_tracking import CAMERAS, target_support
    from shared_exit import SharedExitCheck, preview_shared_exit

    if (measured["tracking"]["status"]!="pair_matched" or len(poses)<2
            or (out/"feedback_retry").exists()):
        return dict(status="retry_fresh_pose_unavailable_or_already_attempted",retry_executed=False)
    moved = np.asarray(measured["object_delta_m"],dtype=float)
    visual = measured["tracking"]
    center = np.asarray(visual["center_slot_m"],dtype=float)
    axis = np.asarray(visual["signed_axis_slot"],dtype=float)
    if (not np.isfinite([*moved,*center,*axis]).all() or np.linalg.norm(moved)>.003
            or not np.isclose(np.linalg.norm(axis),1.,atol=.002) or visual["angle_deg"]>4.):
        return dict(status="retry_pose_not_stationary",retry_executed=False)
    envelope = [np.asarray(p,dtype=float).copy() for p in poses]
    if any(p.shape!=(4,4) or not np.isfinite(p).all() for p in envelope):
        return dict(status="retry_pose_envelope_invalid",retry_executed=False)
    for p in envelope:
        p[:3,3]+=moved

    def reobserve_and_close():
        retry_out=out/"feedback_retry"
        retry_out.mkdir()
        capture(hold.env.get_obs(),retry_out/"after.npz",include_right_head=True)
        slot_from_world=np.linalg.inv(frame)
        support=[]
        counts={}
        with np.load(retry_out/"after.npz",allow_pickle=False) as obs:
            for camera in CAMERAS:
                xyz,rgb,_=depth_points(obs,camera,slot_from_world,pixel_center=.5)
                keep=target_support(model,xyz,rgb,center,axis,palette,tolerance=.008)
                counts[camera]=int(keep.sum())
                if counts[camera]>=18:
                    support.append(xyz[keep])
        if len(support)<2:
            return dict(status="retry_target_reobservation_not_confirmed",qualified_pixels=counts)
        points=np.concatenate(support)
        points=points[np.unique(np.floor(points/.0025).astype(int),axis=0,return_index=True)[1]]
        if len(points)<48:
            return dict(status="retry_target_reobservation_not_confirmed",qualified_pixels=counts)
        np.savez_compressed(retry_out/"visual_points.npz",after=points)
        try:
            plan=preview_shared_exit(hold.env,target,frame,asset,retry_out,frozen_file,lane_x,
                                     axial=True,reverse_entry=True,avoid_gate=True,high_clearance=True,
                                     require_visibility=require_visibility,pitched_clearance=pitched_clearance)
        except Rejected as error:
            return dict(status="retry_shared_approach_refused",reason=str(error),qualified_pixels=counts)
        if plan["status"]!="shared_dry_run_validated":
            return dict(status="retry_shared_approach_refused",plan=plan,qualified_pixels=counts)
        closed=execute_shared_close(hold,tray,target,frame,plan,retry_out)
        return dict(status=closed["status"],closure=closed,qualified_pixels=counts)

    checker=SharedExitCheck(hold.env,target,frame,frozen_file)
    return retry_after_missed_grasp(hold,tray,target,checker,envelope,retreat_goal,reobserve_and_close)


def execute_observation(hold, tray, target, path, out, waypoint, frame, scan_name="pregrasp_scan.npz", *,
                        grip=None, include_right_head=False, verified_start=None, capture_steps=None):
    path = np.asarray(path, dtype=float)
    if verified_start is not None:
        anchor = np.asarray(verified_start, dtype=float)
        if anchor.shape != (7,) or not np.isfinite(anchor).all():
            raise ValueError("invalid verified joint handoff")
        handoff_error = float(np.max(abs(hold.joints_now()[4:11] - anchor)))
        if handoff_error > .006:
            return dict(status="joint_handoff_rejected", measured_start_error_rad=handoff_error)
        # Reissue the already verified rest-to-rest boundary before advancing.
        # The first moving waypoint need not coincide with the resting joint pose.
        path = np.vstack((anchor, path))
    path = np.vstack((path, np.repeat(path[-1:], 8, axis=0)))
    commands = None if grip is None else np.full(len(path), grip)
    result = run_guarded_motion(hold, tray, target, path, grip=commands, capture_steps=capture_steps)
    if result["status"] != "motion_reached":
        return result
    b = hold.env
    scan = capture(b.get_obs(), out / scan_name, include_right_head=include_right_head)
    endpoint = frame[:3, :3] @ waypoint["xyz"] + frame[:3, 3]
    palm = next(link for link in b.agent.robot.get_links() if link.name == "gripper_link")
    error = float(np.linalg.norm(palm.pose.sp.p - endpoint))
    return dict(result, status="observation_pose_reached" if error <= .012 else "endpoint_tracking_failed",
                measured_endpoint_error_m=error, scan=scan, closed_gripper=False)


def turn_after_guide_unload(env, hold, tray, target, frame, out, frozen_file, asset, model, palette,
                            previous_pose, previous_observation, previous_palm, palm, samples, commands, impulse,
                            *, moving_pivot=False, outboard_relief=False, prelift_before_turn=False,
                            free_hold_after_lift=False, home_depth_m=None, lateral=None, hold_lift_m=None,
                            free_bank_preview=False, free_turn_clearance=False, free_aisle_first=False,
                            free_coupled_egress=False, free_return_over_guide=False, free_return_yaw=False,
                            free_landing_band=False, free_support_region=False, free_rim_landing=False,
                            free_opening_height=False, grasp_feedback_probe=False):
    from closure_tracking import audit_supported_step_track
    from finger_support import guide_turn_prefix
    from held_cell_sweep import scene_primitives
    from local_righting import preview_unloaded_turn
    from radial_pose import upright_to
    from shared_exit import SharedExitCheck

    guard = impulse["guide_guard"]
    history = [r["guide_impulse_ns"] for r in guard["physics_trace"]]
    initial = guard["initial_impulses_ns"][guard["guide"]]
    if len(history) < 5 or history[-1] > initial or np.median(history[-5:]) > .95 * initial:
        return dict(status="sustained_unloading_not_confirmed")
    updated = audit_supported_step_track(out, frame, asset, previous_observation, palette, samples, len(commands))
    result = dict(status="unloaded_pose_unresolved", observation=updated, synchronized_frames=samples)
    if updated["status"] != "post_step_pose_cross_checked":
        return result
    fits = [("visual_consensus", updated)]
    fits += [(f"visual_anchor_{r['anchor_tick']}", r) for r in updated["cross_check"]["direct_matches"]
             if r["status"] == "pair_matched"]
    fits.append(("visual_incremental", updated["incremental"]["final"]))
    hypotheses = []
    for label, estimate in fits:
        axis = np.asarray(estimate["signed_axis_slot"])
        pose = np.eye(4)
        pose[:3, :3] = upright_to(axis)
        pose[:3, 3] = np.asarray(estimate["center_slot_m"]) - .5 * model.z[-1] * axis
        hypotheses.append((label, pose))
    delta = np.linalg.solve(frame, palm.pose.sp.to_transformation_matrix() @ np.linalg.inv(previous_palm) @ frame)
    hypotheses.append(("measured_palm_no_slip", delta @ previous_pose))
    checker = SharedExitCheck(env, target, frame, frozen_file)
    fixtures = scene_primitives(checker.scene)
    if outboard_relief:
        candidates = ((.0004, 0., .0012), (.00065, 0., .00115), (.0008, 0., .0011))
    else:
        candidates = ((0., 0., .0009), (-.0008, 0., .0008), (-.0012, 0., .0006)) if moving_pivot else (None,)
    attempted = []
    prelift_heights = (.0025, .004) if prelift_before_turn else (0.,)
    if hold_lift_m is not None:
        prelift_heights = (hold_lift_m,)
    for prelift, relief in product(prelift_heights, candidates):
        geom = guide_turn_prefix(checker.scene, hypotheses[0][1], model, fixtures, relief_slot_m=relief,
                                 allow_outboard_relief=outboard_relief, prelift_m=prelift)
        turn = preview_unloaded_turn(checker, model, hypotheses, geom, commands[-1])
        attempted.append(dict(relief_slot_m=geom.get("relief_slot_m"), prelift_m=prelift,
                              status=turn["status"], trials=turn["trials"]))
        if turn["status"] == "unloaded_turn_verified":
            break
    result["direction_candidates"] = attempted
    result.update(status=turn["status"], geometry=geom, preview=turn)
    if turn["status"] != "unloaded_turn_verified":
        return result
    path = np.asarray(turn["arm_path"])
    lead_ticks = turn.get("lead_ticks", 0)
    if free_hold_after_lift:
        if not lead_ticks:
            return dict(result, status="no_verified_lead_for_free_hold")
        path = np.vstack((path[:lead_ticks], np.repeat(path[lead_ticks-1:lead_ticks], 14, axis=0)))
    else:
        path = np.vstack((path, np.repeat(path[-1:], 8, axis=0)))
    start = np.linalg.solve(frame, measure_pose(target))
    contacts = {}
    marker_samples = []
    free_frames = [dict(tick=0, file="after_guide_unload_rgbd.npz", jaws_m=hold.joints_now()[11:13].tolist())]
    if lead_ticks:
        anchor = np.asarray(turn["anchor_slot_m"])
        palm_marker = np.linalg.solve(palm.pose.sp.to_transformation_matrix(), frame @ np.r_[anchor, 1.])

        def observe_marker(tick):
            moved = np.linalg.solve(frame, palm.pose.sp.to_transformation_matrix() @ palm_marker)
            dz = float(moved[2] - anchor[2])
            marker_samples.append(dict(tick=tick, relative_height_m=dz,
                                       phase="prelift" if tick <= lead_ticks else
                                       ("free_hold" if free_hold_after_lift else "turn")))
            if free_hold_after_lift:
                name = f"after_guide_exit_{tick:03}.npz"
                capture(hold.env.get_obs(), out / name, include_right_head=True)
                free_frames.append(dict(tick=tick, file=name, jaws_m=hold.joints_now()[11:13].tolist()))
            if tick == lead_ticks and dz < .00015:
                raise RuntimeError("guide contact marker did not rise before turning")
            if tick > lead_ticks and dz < -.0001:
                raise RuntimeError("guide contact marker dipped below its starting height")

    if hold.recorder is not None:
        hold.recorder.phase = "guarded_guide_exit" if free_hold_after_lift else "guarded_turn_after_unload"
        hold.recorder.frame(hold.env, hold.samples, force=True)
    move = run_guarded_motion(hold, tray, target, path, grip=np.full(len(path), -1.),
                              check_hold=True, contact_audit=contacts, pivot_guide=guard["guide"],
                              observe_step=observe_marker if lead_ticks else None, exiting_guide=free_hold_after_lift)
    end = np.linalg.solve(frame, measure_pose(target))
    result.update(status=move["status"], execution=move, impulse_audit=contacts,
                  independent_tilt_improvement_deg=tilt_degrees(start[:3, :3])-tilt_degrees(end[:3, :3]),
                  independent_object_delta_slot_m=(end[:3, 3]-start[:3, 3]).tolist(),
                  held_at_end=bool(as_array(hold.env.agent.is_grasping(target)).item()))
    if lead_ticks:
        result["measured_wrist_marker_height"] = marker_samples
    if free_hold_after_lift:
        result["executed_segment"] = "lead_and_hold_only"
        result["free_hold_rgbd"] = capture(hold.env.get_obs(), out / "after_free_hold_rgbd.npz",
                                          include_right_head=True)
        if move["status"] == "motion_reached" and contacts.get("guide_guard", {}).get("free_hold_verified"):
            from local_righting import check_attached_righting, inspect_righting

            observed = audit_supported_step_track(out, frame, asset, updated, palette, free_frames, len(path))
            free_pose = dict(status="free_hold_visual_pose_unresolved", observation=observed, motion_authorized=False)
            result["free_righting_preview"] = free_pose
            if free_bank_preview and "cross_check" in observed:
                from free_hold_pose_bank import pose_bank
                from local_righting import preview_free_righting_bank

                bank = pose_bank(out, frame, model, updated, observed, palette)
                free_checker = SharedExitCheck(env, target, frame, frozen_file)
                feedback_options = dict(aisle_upright_only=True,lateral_neighbor="GrapeSodaCan:0:1:9:0_112",
                                        lateral_observation_only=True,lift_before_relief=True) if grasp_feedback_probe else {}
                checked = preview_free_righting_bank(
                    free_checker, model, bank, lateral, home_depth_m, path[-1],
                    guide_clearance_search=free_turn_clearance, aisle_first=free_aisle_first,
                    coupled_egress=free_coupled_egress, return_over_guide=free_return_over_guide,
                    screen_return_yaw=free_return_yaw, search_landing_band=free_landing_band,
                    search_support_region=free_support_region, screen_rim_landing=free_rim_landing,
                    measure_opening=free_opening_height,**feedback_options)
                free_pose.update(status=checked["status"], bank=bank, bank_preview=checked)
            elif observed["status"] == "post_step_pose_cross_checked":
                axis = np.asarray(observed["signed_axis_slot"])
                pose = np.eye(4)
                pose[:3, :3] = upright_to(axis)
                pose[:3, 3] = np.asarray(observed["center_slot_m"]) - .5 * model.z[-1] * axis
                free_checker = SharedExitCheck(env, target, frame, frozen_file)
                route = inspect_righting(free_checker.scene, model, pose, lateral, home_depth_m, [0., 0., .006])
                free_pose["payload_route"] = route
                try:
                    arm = check_attached_righting(free_checker, pose, model, route, free_checker.start)
                    free_pose.update(status=arm["status"], arm=arm)
                except Rejected as error:
                    free_pose.update(status="free_righting_arm_rejected", detail=str(error))
    else:
        capture(hold.env.get_obs(), out / "after_unloaded_turn_rgbd.npz", include_right_head=True)
    if hold.recorder is not None:
        hold.recorder.frame(hold.env, hold.samples, force=True)
    return result


def execute_grasp(hold, tray, target, approach, frame, out, *, audit_insertion_frames=False):
    insertion = approach.get("insertion") or {}
    if insertion.get("status") != "insertion_validated_without_execution":
        return dict(status="insertion_not_admitted")
    waypoint = dict(approach["chosen"], xyz=approach["chosen"]["grasp_xyz"])
    snapshots = {}
    if audit_insertion_frames:
        n = len(insertion["arm_path"])
        snapshots = {max(1, round(n * fraction)): out / f"before_close_mid_{i}.npz"
                     for i, fraction in enumerate((.47, .63), 1)}
    if hold.recorder is not None:
        hold.recorder.phase = "insertion"
    arrived = execute_observation(hold, tray, target, insertion["arm_path"], out, waypoint, frame,
                                  scan_name="before_close_rgbd.npz", capture_steps=snapshots)
    if arrived["status"] != "observation_pose_reached" or arrived["target_origin_motion_m"] > .003:
        return dict(status="guarded_stop_before_closure", arrival=arrived)
    fixed_arm = np.asarray(insertion["arm_path"][-1])
    jaw = np.r_[np.linspace(hold.command[7], -1., 17), np.full(10, -1.)]
    audit_before = measure_pose(target) if audit_insertion_frames else None
    if hold.recorder is not None:
        hold.recorder.phase = "closure"
    closure = run_guarded_motion(hold, tray, target, np.repeat(fixed_arm[None, :], len(jaw), axis=0),
                                 grip=jaw, check_hold=True)
    confirmed = closure["status"] == "motion_reached" and all(closure["grasp_sensor"][-6:])
    if hold.recorder is not None:
        hold.recorder.phase = "held_static_check" if confirmed else "closure_failed"
    capture(hold.env.get_obs(), out / "after_close_rgbd.npz")
    result = dict(status="grasp_confirmed_without_lift" if confirmed else "grasp_not_confirmed",
                  arrival=arrived, closure=closure)
    if audit_insertion_frames:
        from closure_roll_audit import axial_change

        result["mid_insertion_rgbd"] = [p.name for p in snapshots.values()]
        result["independent_simulator_axial_change_deg"] = axial_change(audit_before, measure_pose(target))
    return result


def _check_visual_centering_route(hold, target, frame, pose, slot_from_palm, offset, frozen_file):
    import mplib
    from pregrasp_check import stretch
    from shared_exit import SharedExitCheck

    checker = SharedExitCheck(hold.env, target, frame, frozen_file)
    pp, world, ids = checker.pp, checker.world, checker.indices
    start = checker.start.copy()
    checker.place(pose, start)
    if world.check_collision():
        raise Rejected("open jaw starts the visual centering move in collision")
    fk = pp.pinocchio_model
    fk.compute_forward_kinematics(start)
    palm = fk.get_link_pose(pp.move_group_link_id)
    move_slot = slot_from_palm[:3, 1] * offset
    delta = checker.scene.plan_from_slot[:3, :3] @ move_slot
    mask = np.ones(len(start), dtype=bool)
    mask[ids] = False
    q = start.copy()
    route = []
    for progress in np.linspace(.2, 1., 5):
        goal = mplib.Pose(p=np.asarray(palm.p) + progress * delta, q=palm.q)
        status, solved = pp.IK(goal, q.copy(), mask, n_init_qpos=12, return_closest=True)
        if status != "Success" or np.max(np.abs(solved[ids] - q[ids])) > .035:
            raise Rejected(f"visual centering IK refused at {progress:.1f}: {status}")
        q = np.asarray(solved, dtype=float)
        fk.compute_forward_kinematics(q)
        if np.linalg.norm(fk.get_link_pose(pp.move_group_link_id).p - goal.p) > .0008:
            raise Rejected("visual centering FK misses the waypoint")
        route.append(q[ids])
    timed = stretch(np.asarray(route), start[ids], float(hold.env.control_timestep), budget=60)
    path = np.vstack((start[ids], timed, np.repeat(timed[-1:], 10, axis=0)))
    for a, z in zip(path[:-1], path[1:]):
        for fraction in (.25, .5, .75, 1.):
            world.set_qpos_all(a + fraction * (z - a))
            if world.check_collision():
                raise Rejected("visual centering arm sweep is in collision")
    return path, move_slot


def _visual_pad_readout(out, filename, frame, seed, asset, vertices):
    from dataclasses import asdict
    from metric_depth_refit import robust_depth_refit
    from visual_closure import measure_pad_envelope

    metric = robust_depth_refit(out, frame, seed, asset, filename, pixel_center=.5)
    if metric["status"] != "mesh_depth_diagnostic_supported":
        raise Rejected("head and wrist data did not support the bottle fit")
    # Fixed Fetch wrist camera installation in the archived simulator.
    palm_from_cv = np.eye(4)
    palm_from_cv[:3, :3] = (Rotation.from_euler("ZYX", [0., -np.pi / 2, np.pi]).as_matrix()
                            @ np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]))
    palm_from_cv[:3, 3] = (.1, 0., -.1)
    with np.load(out / filename, allow_pickle=False) as obs:
        slot_from_palm = np.linalg.solve(frame, obs["wrist_world_from_camera_cv"]) @ np.linalg.inv(palm_from_cv)
    pose = np.asarray(metric["slot_pose"])
    envelope = measure_pad_envelope(vertices, np.linalg.solve(slot_from_palm, pose), np.arange(-180, 180, 10))
    return pose, slot_from_palm, envelope, dict(asdict(envelope), holdout=metric["new_holdout"], capture=filename)


def _execute_centered_cola_grasp(hold, tray, target, approach, frame, out, seed, asset, frozen_file):
    import trimesh
    from visual_closure import bounded_mimic_close

    insertion = approach["insertion"]
    waypoint = dict(approach["chosen"], xyz=approach["chosen"]["grasp_xyz"])
    if hold.recorder is not None:
        hold.recorder.phase = "insertion"
    arrival = execute_observation(hold, tray, target, insertion["arm_path"], out, waypoint, frame,
                                  scan_name="before_close_rgbd.npz", include_right_head=True)
    if arrival["status"] != "observation_pose_reached" or arrival["target_origin_motion_m"] > .003:
        return dict(status="guarded_stop_before_closure", arrival=arrival)
    note = dict(status="visual_centering_started")
    refused = dict(status="visual_centering_rejected", arrival=arrival, jaw_centering=note)
    try:
        vertices = trimesh.load(asset, force="scene").to_mesh().vertices.copy()
        vertices[:, 2] -= vertices[:, 2].min()
        pose, slot_from_palm, envelope, note["initial"] = _visual_pad_readout(
            out, "before_close_rgbd.npz", frame, seed, asset, vertices)
        if abs(envelope.center_m) > .006 or np.ptp(envelope.center_range_m) > .001:
            raise Rejected("visual centering is too large or uncertain")
        last_insertion = np.asarray(insertion["arm_path"][-1])
        last_arm = last_insertion
        if abs(envelope.center_m) >= .0005:
            path, shift = _check_visual_centering_route(
                hold, target, frame, pose, slot_from_palm, envelope.center_m, frozen_file)
            handoff = checked_hover_handoff(path, last_insertion, hold.joints_now()[4:11],
                                             hold.env.control_timestep)
            note.update(handoff=handoff, planned_shift_slot_m=shift.tolist())
            if hold.recorder is not None:
                hold.recorder.phase = "vision_jaw_centering"
            movement = run_guarded_motion(hold, tray, target, path, grip=np.full(len(path), hold.command[7]))
            note["motion"] = movement
            if movement["status"] != "motion_reached" or movement["target_origin_motion_m"] > .00025:
                raise Rejected("visual centering did not finish without pushing the bottle")
            capture(hold.env.get_obs(), out / "centered_before_close_rgbd.npz", include_right_head=True)
            error_before = abs(envelope.center_m)
            _, _, envelope, note["verified"] = _visual_pad_readout(
                out, "centered_before_close_rgbd.npz", frame, seed, asset, vertices)
            if abs(envelope.center_m) > .5 * error_before:
                raise Rejected("visual centering did not converge")
            last_arm = path[-1]
        else:
            note["verified"] = note["initial"]
        jaw = bounded_mimic_close(envelope, hold.command[7], hold.joints_now()[11:13],
                                  float(hold.env.control_timestep))
    except (Rejected, ValueError) as error:
        note.update(status="visual_centering_or_closure_rejected", reason=str(error))
        return refused
    note.update(status="visual_jaw_center_verified", terminal_jaw_m=float(.02 + .03 * jaw[-1]),
                command_count=len(jaw), held_arm_command_rad=last_arm.tolist())
    if hold.recorder is not None:
        hold.recorder.phase = "slow_vision_bounded_closure"
    closure = run_guarded_motion(hold, tray, target, np.repeat(last_arm[None, :], len(jaw), axis=0),
                                 grip=jaw, check_hold=True)
    held = closure["status"] == "motion_reached" and all(closure["grasp_sensor"][-6:])
    capture(hold.env.get_obs(), out / "after_close_rgbd.npz", include_right_head=True)
    if hold.recorder is not None:
        hold.recorder.phase = "held_static_check" if held else "closure_failed"
    return dict(status="grasp_confirmed_without_lift" if held else "grasp_not_confirmed",
                arrival=arrival, jaw_centering=note, closure=closure)


def execute_centered_cola_grasp(hold, tray, target, approach, frame, out, seed, asset, frozen_file):
    from neighbor_impact import protect_payload_neighbors

    with protect_payload_neighbors(hold.env, target) as guard:
        result = _execute_centered_cola_grasp(hold, tray, target, approach, frame, out, seed, asset, frozen_file)
    return dict(result, product_guard=guard)


def execute_shared_close(hold, tray, target, frame, report, out, *, audit_signed=False, trace_closure=False):
    """Execute approach and closure only after one route cleared both visual poses."""
    approach = report.get("approach") or {}
    insertion = approach.get("insertion") or {}
    predicted = approach.get("predicted_extraction") or {}
    checked = {row["hypothesis"] for row in predicted.get("pose_checks", [])
               if row.get("bilateral_pad_evidence")}
    if (report.get("status") != "shared_dry_run_validated" or not predicted.get("gate_bypass")
            or not predicted.get("high_clearance") or checked != {0, 1}
            or insertion.get("status") != "insertion_validated_without_execution"):
        return dict(status="closure_not_admitted")
    opening = np.asarray(report["virtual_start_jaws_m"], dtype=float)
    if opening.shape != (2,) or not np.isfinite(opening).all() or abs(opening[0] - opening[1]) > .0005:
        raise Rejected("invalid shared grasp opening")
    grip = float(np.clip((opening.mean() - .02) / .03, -1., 1.))
    arm_start = hold.joints_now()[4:11]
    command = np.r_[np.linspace(hold.command[7], grip, 16), np.repeat(grip, 8)]
    prepare = run_guarded_motion(hold, tray, target, np.repeat(arm_start[None, :], len(command), axis=0),
                                 grip=command)
    evidence = dict(status="guarded_stop_before_closure", jaw_preparation=prepare)
    gap_error = float(np.max(np.abs(hold.joints_now()[11:13] - opening)))
    evidence["pre_opening_joint_error_m"] = gap_error
    if prepare["status"] != "motion_reached" or gap_error > .0015:
        return evidence
    chosen = approach["chosen"]
    if hold.recorder is not None:
        hold.recorder.phase = "approach"
        hold.recorder.candidate = (frame[:3, :3] @ chosen["grasp_xyz"] + frame[:3, 3],
                                   frame[:3, :3] @ np.asarray(chosen["basis"])[:, 0])
    seen = execute_observation(hold, tray, target, approach["arm_path"], out, chosen, frame,
                               scan_name="shared_pregrasp_rgbd.npz", grip=grip)
    evidence["pregrasp"] = seen
    if seen["status"] != "observation_pose_reached" or seen["target_origin_motion_m"] > .0015:
        return evidence
    goal = dict(chosen, xyz=chosen["grasp_xyz"])
    if hold.recorder is not None:
        hold.recorder.phase = "insertion"
    arrived = execute_observation(hold, tray, target, insertion["arm_path"], out, goal, frame,
                                  scan_name="shared_before_close_rgbd.npz", grip=grip, include_right_head=True,
                                  verified_start=approach["arm_path"][-1])
    evidence["arrival"] = arrived
    if arrived["status"] != "observation_pose_reached" or arrived["target_origin_motion_m"] > .0015:
        return evidence
    jaw = np.r_[np.linspace(grip, -1., 19), np.full(12, -1.)]
    final = np.asarray(insertion["arm_path"][-1])
    if hold.recorder is not None:
        hold.recorder.phase = "closure"
    before_close = measure_pose(target) if audit_signed else None
    samples = []
    independent_samples = []

    def sample(tick, file=None):
        if file is None:
            file = f"closure_trace_{tick:03}.npz"
            capture(hold.env.get_obs(), out / file, include_right_head=True)
        samples.append(dict(tick=tick, file=file, jaws_m=hold.joints_now()[11:13].tolist()))
        independent_samples.append(np.linalg.solve(frame, measure_pose(target)).tolist())

    if trace_closure:
        sample(0, "shared_before_close_rgbd.npz")
    close = run_guarded_motion(hold, tray, target, np.repeat(final[None, :], len(jaw), axis=0),
                               grip=jaw, check_hold=True, observe_step=sample if trace_closure else None)
    held = close["status"] == "motion_reached" and all(close["grasp_sensor"][-8:])
    if hold.recorder is not None:
        hold.recorder.phase = "held" if held else "closure_failed"
        hold.recorder.frame(hold.env, hold.samples, force=True)
    evidence.update(status="grasp_confirmed_without_lift" if held else "grasp_not_confirmed",
                    closure=close, measured_jaws_m=hold.joints_now()[11:13].tolist(),
                    held_contact_audit=audit_resting_contacts(hold, tray, target))
    capture(hold.env.get_obs(), out / "shared_closed_rgbd.npz", include_right_head=True)
    if trace_closure:
        evidence.update(closure_sensor_samples=samples, independent_closure_pose_samples=independent_samples)
        (out / "closure_sensor_samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    if audit_signed:
        before_slot, after_slot = (np.linalg.solve(frame, pose) for pose in (before_close, measure_pose(target)))
        evidence["independent_closure_axes"] = dict(
            before_axis_slot=before_slot[:3, 2].tolist(), after_axis_slot=after_slot[:3, 2].tolist(),
            axis_change_deg=float(np.rad2deg(np.arccos(np.clip(before_slot[:3, 2] @ after_slot[:3, 2], -1., 1.)))),
            center_origin_motion_m=float(np.linalg.norm(before_slot[:3, 3] - after_slot[:3, 3])))
    return evidence


def observe_held_head(env, hold, tray, target, frame, frozen_file, poses, out):
    from post_close import checked_head_scan

    snapshots = []
    steps = []
    for i, pan in enumerate((-.27, .27), 1):
        trial = checked_head_scan(env, target, frame, frozen_file, poses, .22, pan)
        steps.append(trial)
        if trial["status"] != "head_scan_path_verified":
            continue
        head = np.asarray(trial.pop("head_path"), dtype=float)
        arm = hold.joints_now()[4:11]
        start = measure_pose(target)
        forward = np.vstack((head, np.repeat(head[-1:], 16, axis=0)))
        go = run_guarded_motion(hold, tray, target, np.repeat(arm[None, :], len(forward), axis=0),
                                np.full(len(forward), -1.), check_hold=True, head_path=forward)
        trial["go"] = go
        if go["status"] != "motion_reached":
            return dict(status="head_scan_guarded_stop", scans=[], attempts=steps)
        fn = f"shared_held_head_{i}.npz"
        capture(hold.env.get_obs(), out / fn, include_right_head=True)
        q = as_array(hold.robot.get_qpos())[0]
        idx = [hold.joints[name][0] for name in ("head_pan_joint", "head_tilt_joint")]
        error = float(np.max(np.abs(q[idx] - head[-1])))
        back = np.vstack((head[::-1], np.repeat(head[:1], 16, axis=0)))
        returned = run_guarded_motion(hold, tray, target, np.repeat(arm[None, :], len(back), axis=0),
                                      np.full(len(back), -1.), check_hold=True, head_path=back)
        final = measure_pose(target)
        turn = float(np.rad2deg(Rotation.from_matrix(start[:3, :3].T @ final[:3, :3]).magnitude()))
        drift = go["target_origin_motion_m"] + returned.get("target_origin_motion_m", 0.)
        trial.update(return_motion=returned, head_tracking_error_rad=error,
                     target_origin_motion_m=drift, target_turn_deg=turn)
        if returned["status"] != "motion_reached" or drift > .0015 or turn > 1.:
            return dict(status="head_scan_guarded_stop", scans=[], attempts=steps)
        if error <= .015:
            snapshots.append(fn)
    return dict(status="head_scan_verified" if snapshots else "head_scan_unavailable",
                scans=snapshots, attempts=steps)


def preview_close_view(hold, tray, target, approach, frame, out):
    """Measure the package from the open jaw, then reset by reversing verified motion."""
    insertion = approach.get("insertion") or {}
    if insertion.get("status") != "insertion_validated_without_execution":
        return dict(status="no_close_view_path")
    seen = execute_observation(hold, tray, target, approach["arm_path"], out, approach["chosen"], frame,
                               scan_name="preview_pregrasp_rgbd.npz")
    result = dict(status="close_view_failed", look=seen)
    if seen["status"] != "observation_pose_reached":
        return result
    waypoint = dict(approach["chosen"], xyz=approach["chosen"]["grasp_xyz"])
    near = execute_observation(hold, tray, target, insertion["arm_path"], out, waypoint, frame,
                               scan_name="preview_near_rgbd.npz")
    result["near"] = near
    if near["status"] != "observation_pose_reached":
        return result
    returns = []
    for path in (insertion["arm_path"], approach["arm_path"]):
        reverse = np.asarray(path, float)[::-1]
        returned = run_guarded_motion(hold, tray, target, np.vstack((reverse, np.repeat(reverse[-1:], 8, axis=0))))
        returns.append(returned)
        if returned["status"] != "motion_reached":
            return dict(result, return_segments=returns)
    initial_error = float(np.max(np.abs(hold.joints_now()[4:11] - hold.start[4:11])))
    target_motion = sum(item["target_origin_motion_m"] for item in (seen, near, *returns))
    result.update(return_segments=returns, returned_arm_error_rad=initial_error,
                  accumulated_target_motion_m=target_motion)
    if initial_error <= .003 and target_motion <= .0015:
        result["status"] = "close_view_verified"
    return result


def preview_recovery_views(env, hold, tray, target, frame, out, frozen_file, roi=None, asset=None):
    from active_view import choose_view, end_depth_support, unsigned_end_axis
    from radial_pose import RadialProfile

    reference = "before" if roi is not None else "after"
    capture_name = "upright_start" if roi is not None else "after"
    if reference == "after":
        with np.load(out / "visual_points.npz", allow_pickle=False) as saved:
            points = saved["after"]
    with np.load(out / f"{capture_name}.npz", allow_pickle=False) as obs:
        camera = obs["wrist_world_from_camera_cv"]
        if reference == "before":
            with np.load(out / f"{capture_name}_empty.npz", allow_pickle=False) as empty:
                clouds = [foreground(obs[c + "_depth_m"], empty[c + "_depth_m"], obs[c + "_intrinsic_cv"],
                                     np.linalg.solve(frame, obs[c + "_world_from_camera_cv"]), roi)
                          for c in ("head", "wrist")]
            cloud = np.concatenate(clouds)
            groups = cluster_indices(cloud)
            if len(groups) != 1:
                return dict(status="no_verified_view", scans=[], detail="upright target not isolated")
            points = cloud[groups[0]]
    scans = []
    reports = []
    stopped = False
    axis = None
    axis_evidence = None
    if reference == "after" and asset is not None:
        try:
            axis = unsigned_end_axis(out, frame, asset)
            axis_evidence = dict(center_slot_m=axis[0].tolist(), unsigned_axis_slot=axis[1].tolist(),
                                 length_m=float(axis[2]))
        except Rejected as error:
            axis_evidence = dict(detail=str(error))
    for index, side in enumerate((-1, 1), 1):
        choice = choose_view(env, frame, points, camera, frozen_file, side, axis)
        reports.append(choice)
        if choice["status"] != "view_path_verified":
            continue
        path = np.asarray(choice["arm_path"], dtype=float)
        before = measure_pose(target)
        forward = run_guarded_motion(hold, tray, target, np.vstack((path, np.repeat(path[-1:], 8, axis=0))))
        choice["outward_motion"] = forward
        if forward["status"] != "motion_reached":
            stopped = True
            break
        name = f"{reference}_recovery_view_{index}.npz"
        capture(hold.env.get_obs(), out / name)
        with np.load(out / name, allow_pickle=False) as obs:
            measured = obs["wrist_world_from_camera_cv"]
        expected = np.asarray(choice["world_from_camera_cv"])
        error = float(np.linalg.norm(expected[:3, 3] - measured[:3, 3]))
        angle = float(np.rad2deg(Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude()))
        move = run_guarded_motion(hold, tray, target, np.vstack((path[::-1], np.repeat(path[:1], 8, axis=0))))
        choice.update(return_motion=move, wrist_tracking_error_m=error, wrist_tracking_error_deg=angle)
        if move["status"] != "motion_reached":
            stopped = True
            break
        after = measure_pose(target)
        turn = float(np.rad2deg(Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).magnitude()))
        arm_error = float(np.max(np.abs(hold.joints_now()[4:11] - hold.start[4:11])))
        drift = forward["target_origin_motion_m"] + move["target_origin_motion_m"]
        choice.update(returned_arm_error_rad=arm_error, target_turn_deg=turn, target_motion_m=drift)
        if arm_error > .003 or drift > .0015 or turn > 1.:
            stopped = True
            break
        # Use the camera at the returned state to apply camera-to-palm extrinsics.
        rest = out / f"{reference}_returned_view_station_{index}.npz"
        capture(hold.env.get_obs(), rest)
        with np.load(rest, allow_pickle=False) as obs:
            camera = obs["wrist_world_from_camera_cv"]
        if error <= .012 and angle <= 3.:
            choice["scan"] = name
            if axis is not None:
                radius = float(RadialProfile.from_glb(asset).radius.max())
                choice["end_depth_support"] = end_depth_support(out, frame, name, axis, radius)
            scans.append(name)
    if stopped:
        return dict(status="guarded_stop", scans=[], retained_scan_evidence=scans, attempts=reports)
    return dict(status="view_capture_verified" if scans else "no_verified_view", scans=scans, attempts=reports,
                unsigned_axis_check=axis_evidence)


def execute_extraction(hold, tray, target, frame, plan, out):
    if plan.get("status") != "extraction_path_validated":
        return dict(status="extraction_not_admitted")
    reports = {}
    for phase in ("lift", "withdraw"):
        path = np.asarray(plan[f"{phase}_path"], dtype=float)
        commands = np.vstack((path, np.repeat(path[-1:], 6, axis=0)))
        reports[phase] = run_guarded_motion(hold, tray, target, commands, grip=np.full(len(commands), -1.),
                                            check_hold=True, carrying=True)
        if reports[phase]["status"] != "motion_reached":
            return dict(status="extraction_stopped", phase=phase, reports=reports)
    points = (tray.sim.cloud(target) - frame[:3, 3]) @ frame[:3, :3]
    clearance = float(-points[:, 1].max())
    capture(hold.env.get_obs(), out / "withdrawn_rgbd.npz")
    return dict(status="extracted_while_held" if clearance >= .015 else "shelf_clearance_not_met",
                measured_shelf_clearance_m=clearance, reports=reports)


def audit_resting_contacts(hold, tray, target):
    names = {getattr(s, "entity", s).name for s in target._objs}
    closed = {tray.gates[name][0].name for name in tray.closed}
    evidence = []
    for contact in hold.env.scene.get_contacts():
        a, b = (getattr(s, "entity", s).name for s in contact.bodies)
        if b in names:
            a, b = b, a
        if a not in names or b in names or not contact.points:
            continue
        impulse = max(float(np.linalg.norm(p.impulse)) for p in contact.points)
        depth = max(0., -min(float(p.separation) for p in contact.points))
        supported = b in closed and (impulse > 1e-5 or depth > 1e-5)
        evidence.append(dict(other=b, max_impulse=impulse, penetration_m=depth, closed_gate=supported))
    return evidence


def checked_hover_handoff(path, previous_command, measured, dt):
    path, previous, measured = (np.asarray(x, dtype=float) for x in (path, previous_command, measured))
    if (path.ndim != 2 or path.shape[1] != 7 or not 1 <= len(path) <= 720
            or previous.shape != (7,) or measured.shape != (7,)
            or not all(np.isfinite(x).all() for x in (path, previous, measured))
            or not np.isfinite(dt) or dt <= 0.):
        raise Rejected("invalid closed-grasp hover handoff")
    error = float(np.max(np.abs(path[0] - measured)))
    padded = np.vstack((previous, previous, path, path[-1]))
    velocity = float(np.max(np.abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(np.abs(np.diff(padded, n=2, axis=0))) / dt**2)
    if error > .006 or velocity > .9 or acceleration > 2.5:
        raise Rejected(f"closed-grasp handoff not admitted: {error:.6f} rad, "
                       f"{velocity:.6f} rad/s, {acceleration:.6f} rad/s2")
    return dict(start_error_rad=error, peak_velocity_rad_s=velocity, peak_acceleration_rad_s2=acceleration)


def execute_cola_hover_trial(hold, tray, target, frame, arm_report, previous_command, out):
    """Execute only the fresh, verified closed-grasp path in the simulator."""
    if not arm_report or arm_report["status"] != "arm_hover_preview_verified":
        return dict(status="hover_trial_not_admitted", reason="no fully swept nominal arm path")
    b = hold.env
    if not bool(as_array(b.agent.is_grasping(target)).item()):
        return dict(status="hover_trial_not_admitted", reason="grasp sensor not holding at start")
    path = np.asarray(arm_report["arm_hover_path"])
    try:
        handoff = checked_hover_handoff(path, previous_command, hold.joints_now()[4:11], b.control_timestep)
    except Rejected as error:
        return dict(status="hover_trial_not_admitted", reason=str(error))
    palm = next(link for link in b.agent.robot.get_links() if link.name == "gripper_link")
    before = measure_pose(target)
    palm_from_payload_before = np.linalg.solve(palm.pose.sp.to_transformation_matrix(), before)
    neighbors = {name: (obj, measure_pose(obj)) for name, obj in b.actors["products"].items() if obj is not target}
    samples = []
    local_from_world = np.linalg.inv(frame)

    def independently_score(tick):
        actual = measure_pose(target)
        relative = np.linalg.solve(palm.pose.sp.to_transformation_matrix(), actual)
        slip_m = float(np.linalg.norm(relative[:3, 3] - palm_from_payload_before[:3, 3]))
        slip_deg = float(np.rad2deg(Rotation.from_matrix(
            relative[:3, :3] @ palm_from_payload_before[:3, :3].T).magnitude()))
        neighbor_delta = {name: float(np.linalg.norm(measure_pose(obj)[:3, 3] - start[:3, 3]))
                          for name, (obj, start) in neighbors.items()}
        worst_neighbor = max(neighbor_delta.values(), default=0.)
        local = local_from_world @ actual
        samples.append(dict(tick=tick, actor_pose_slot=local.tolist(), slip_m=slip_m, slip_deg=slip_deg,
                            max_neighbor_shift_m=worst_neighbor))
        if slip_m > .005 or slip_deg > 5.:
            raise RuntimeError("independent simulator slip guard")
        if worst_neighbor > .002:
            raise RuntimeError("independent simulator neighbor displacement guard")

    if hold.recorder is not None:
        hold.recorder.phase = "cola_held_righting"
        hold.recorder.frame(b, hold.samples, force=True)
    begin = hold.samples
    contact_audit = {}
    motion = run_guarded_motion(hold, tray, target, path, grip=np.full(len(path), -1.),
                                check_hold=True, carrying=True, strict_departure=True,
                                contact_audit=contact_audit, observe_step=independently_score)
    terminal = local_from_world @ measure_pose(target)
    tilt = tilt_degrees(terminal[:3, :3])
    held = bool(as_array(b.agent.is_grasping(target)).item())
    status = ("held_upright_hover_reached" if motion["status"] == "motion_reached" and held and tilt <= 8.
              else "held_upright_hover_not_verified")
    if hold.recorder is not None:
        hold.recorder.phase = status
        hold.recorder.frame(b, hold.samples, force=True)
    capture(b.get_obs(), out / "after_cola_held_righting_rgbd.npz", include_right_head=True)
    return dict(status=status, motion=motion, contact_audit=contact_audit, handoff=handoff,
                commanded_path_steps=len(path), phase_ticks=[begin, hold.samples],
                independent_terminal_payload_pose_slot=terminal.tolist(), independent_terminal_tilt_deg=tilt,
                held_at_end=held, independent_trace=samples, simulated_only=True, release_commanded=False)


def observe_cola_static_hold(hold, tray, target, closed_command, out):
    if not bool(as_array(hold.env.agent.is_grasping(target)).item()):
        return dict(status="static_control_not_admitted")
    command = np.asarray(closed_command, dtype=float)
    begin = hold.samples
    if hold.recorder is not None:
        hold.recorder.phase = "cola_static_closed_control"
        hold.recorder.frame(hold.env, begin, force=True)
    contacts = {}
    path = np.repeat(command[None, :], 8, axis=0)
    result = run_guarded_motion(hold, tray, target, path, grip=np.full(len(path), -1.),
                                check_hold=True, carrying=True, strict_departure=True,
                                stationary_dwell=True, contact_audit=contacts)
    if hold.recorder is not None:
        hold.recorder.frame(hold.env, hold.samples, force=True)
    capture(hold.env.get_obs(), out / "after_cola_static_hold_rgbd.npz", include_right_head=True)
    return dict(status="static_control_passed" if result["status"] == "motion_reached" else
                "static_control_guard_stopped", motion=result, contact_audit=contacts,
                phase_ticks=[begin, hold.samples], arm_command_rad=command.tolist(), release_commanded=False)


def closed_delta_handoff(previous, measured, desired, *, steps=16):
    previous, measured, desired = (np.asarray(q, dtype=float) for q in (previous, measured, desired))
    if (not all(q.shape == (7,) and np.isfinite(q).all() for q in (previous, measured, desired))
            or not 8 <= steps <= 24 or np.max(abs(desired - measured)) > .012):
        raise Rejected("invalid bounded closed-grasp adjustment")
    t = np.linspace(0., 1., steps)
    blend = (t**3 * (10. - 15. * t + 6. * t**2))[:, None]
    moves = blend * (desired - measured)
    return previous + moves, measured + moves


def retimed_closed_launch(full_path, previous, measured, *, arc_cap=.006, steps=40):
    path, previous, measured = (np.asarray(q, dtype=float) for q in (full_path, previous, measured))
    if (path.ndim != 2 or path.shape[1] != 7 or not len(path)
            or previous.shape != (7,) or measured.shape != (7,)
            or not all(np.isfinite(q).all() for q in (path, previous, measured))
            or not .0003 <= arc_cap <= .016 or not 16 <= steps <= 48):
        raise Rejected("invalid whole path for closed-grasp launch")
    nodes = np.vstack((measured, path))
    arc = np.r_[0., np.cumsum(np.max(abs(np.diff(nodes, axis=0)), axis=1))]
    keep = np.r_[True, np.diff(arc) > 0.]
    limit = min(arc_cap, float(arc[-1]))
    if limit < .0003:
        raise Rejected("whole path has no measurable launch movement")
    time = np.linspace(0., 1., steps)
    travel = limit * time**3 * (10. - 15. * time + 6. * time**2)
    virtual = np.column_stack([np.interp(travel, arc[keep], q[keep]) for q in nodes.T])
    return previous + (virtual - measured), virtual, limit


def verify_closed_launch_models(checker, payload_start, commands, virtual, previous, neighbor_gap, gate_gap=None,
                                *, require_neighbor_gain=False, bound_payload_motion=False):
    from carry_check import contact_depths, verify_sweep
    from local_righting import carried_edge_min_gap

    pp, ix = checker.pp, checker.indices
    measured = checker.start.copy()
    commanded = measured.copy()
    commanded[ix] = previous
    plan_from_slot = checker.scene.plan_from_slot
    audited = []
    for name, anchor, path in (("measured_relative", measured, virtual), ("command_relative", commanded, commands)):
        checker.place(payload_start, anchor, attach=True)
        if contact_depths(checker.world):
            raise Rejected(f"{name}: closed joint model starts in contact")
        count = verify_sweep(checker.world, anchor[ix], path, {})
        pp.pinocchio_model.compute_forward_kinematics(anchor)
        initial_palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
        attachment = np.linalg.solve(initial_palm, plan_from_slot @ payload_start)
        complete = anchor.copy()

        def payload_at(q):
            complete[ix] = q
            pp.pinocchio_model.compute_forward_kinematics(complete)
            palm = pp.pinocchio_model.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
            return np.linalg.solve(plan_from_slot, palm @ attachment)

        edges = tuple(zip(np.vstack((anchor[ix], path[:-1])), path))
        min_gap = min(carried_edge_min_gap(a, b, payload_at, neighbor_gap) for a, b in edges)
        if min_gap < .00010:
            raise Rejected(f"{name}: launch neighbor clearance below 0.10 mm ({min_gap:.8f} m)")
        row = dict(model=name, swept_samples=count, min_neighbor_gap_m=min_gap)
        if bound_payload_motion:
            payloads = [payload_at(a + t * (b - a)) for a, b in edges for t in (0., .25, .50, .75, 1.)]
            offsets = [np.linalg.norm(p[:3, 3] - payload_start[:3, 3]) for p in payloads]
            angles = [np.rad2deg(Rotation.from_matrix(p[:3, :3] @ payload_start[:3, :3].T).magnitude())
                      for p in payloads]
            if max(offsets) > .0035 or max(angles) > 1.:
                raise Rejected(f"{name}: launch exceeds 3.5 mm or 1 degree")
            row.update(max_payload_offset_m=float(max(offsets)), max_payload_rotation_deg=float(max(angles)))
        if require_neighbor_gain:
            initial_neighbor = float(neighbor_gap(payload_at(anchor[ix])))
            end_neighbor = float(neighbor_gap(payload_at(path[-1])))
            if (not np.isfinite([initial_neighbor, end_neighbor]).all()
                    or min_gap < initial_neighbor - 1e-6 or end_neighbor < initial_neighbor + .00012):
                raise Rejected(f"{name}: launch lacks sustained neighbor clearance gain "
                               f"(start {initial_neighbor:.8f} m, min {min_gap:.8f} m, end {end_neighbor:.8f} m)")
            row.update(initial_neighbor_gap_m=initial_neighbor, end_neighbor_gap_m=end_neighbor)
        if gate_gap is not None:
            initial_gate = float(gate_gap(payload_at(anchor[ix])))
            min_gate = min(carried_edge_min_gap(a, b, payload_at, gate_gap) for a, b in edges)
            if not np.isfinite(initial_gate) or initial_gate <= 0. or min_gate < initial_gate - 1e-6:
                raise Rejected(f"{name}: launch would reduce rear gate clearance "
                               f"({initial_gate:.8f} m to {min_gate:.8f} m)")
            row.update(initial_gate_gap_m=initial_gate, min_gate_gap_m=min_gate)
        audited.append(row)
    return audited


def cola_gate_separation_witness(hold, tray, target, frame, checker, *, record_sprite=False):
    """Observe exact simulated geometry independently of the RGB-D motion plan."""
    from local_righting import mesh_clearance

    name = "cola_gate_2"
    gate_entities = [tray.gates[obj][0] for obj in tray.closed if tray.gates[obj][0].name == name]
    labels = [n for n, _ in checker.scene.obstacles if n == name or n.startswith(name + "_")]
    if len(gate_entities) != 1 or len(labels) != 1:
        raise Rejected("physical rear gate cannot be mapped to its exact static geometry")
    actor_names = {getattr(s, "entity", s).name for s in target._objs}
    distance = mesh_clearance(checker.scene, labels)
    slot_from_world = np.linalg.inv(frame)
    sprite_name = None
    sprite_distance = None
    if record_sprite:
        sprite_labels = [n for n, _ in checker.scene.obstacles if "SpritePETProxy:0:1:1:0_" in n]
        sprites = [getattr(s, "entity", s).name for actor in hold.env.actors["products"].values()
                   for s in actor._objs if "SpritePETProxy:0:1:1:0" in getattr(s, "entity", s).name]
        if len(sprite_labels) != 1 or len(sprites) != 1:
            raise Rejected("cannot map the front neighbor to the simulator collision scene")
        sprite_name = sprites[0]
        sprite_distance = mesh_clearance(checker.scene, sprite_labels)

    def pose_distance():
        return float(distance(slot_from_world @ measure_pose(target)))

    initial_gap = pose_distance()
    if not np.isfinite(initial_gap):
        raise Rejected("starting simulator gate distance is unresolved")
    required_gap = max(0., initial_gap) + .0005

    def sample():
        raw = {n: [] for n in (name, sprite_name) if n is not None}
        for contact in hold.env.scene.get_contacts():
            a, b = (getattr(body, "entity", body).name for body in contact.bodies)
            if b in actor_names:
                a, b = b, a
            if a in actor_names and b in raw:
                raw[b].extend(float(point.separation) for point in contact.points)
        physical = raw[name]
        if physical and not np.isfinite(physical).all():
            physical = [0.]
        gap = pose_distance()
        manifold_min = min(physical, default=None)
        report = {name: dict(scene_distance_m=gap if np.isfinite(gap) else None,
                             required_scene_distance_m=required_gap, initial_scene_distance_m=initial_gap,
                             manifold_min_separation_m=manifold_min,
                             clear=bool(np.isfinite(gap) and gap >= required_gap
                                        and (manifold_min is None or manifold_min > .0001)))}
        if sprite_distance is not None:
            neighbor = float(sprite_distance(slot_from_world @ measure_pose(target)))
            raw_neighbor = [value for value in raw[sprite_name] if np.isfinite(value)]
            report[sprite_name] = dict(scene_distance_m=neighbor if np.isfinite(neighbor) else None,
                                       manifold_min_separation_m=min(raw_neighbor, default=None), clear=False)
        return report

    return (name,), sample


def execute_cola_launch_trial(env, hold, tray, target, frame, arm, payload_start, sources, prior, out,
                              neighbor_gap, gate_gap=None, verify_gate_separation=False, protect_neighbor=False,
                              partial_entry=None):
    from shared_exit import SharedExitCheck

    if (not arm or arm["status"] != "arm_hover_preview_verified") and not partial_entry:
        return dict(status="launch_not_admitted", reason="no fully swept whole route")
    if not bool(as_array(hold.env.agent.is_grasping(target)).item()):
        return dict(status="launch_not_admitted", reason="grasp sensor not holding")
    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
    measured = checker.start[checker.indices]
    source = "closest_reachable_clearance_prefix" if partial_entry else "fully_swept_whole_route"
    confirmed = []
    try:
        if partial_entry:
            entry_q = np.asarray(partial_entry["entry_arm_q"], dtype=float)
            if entry_q.ndim != 2 or entry_q.shape[1] != checker.start.size:
                raise Rejected("arm-aware prefix does not match the current station joints")
            full_path = entry_q[:, checker.indices]
        else:
            full_path = arm["arm_hover_path"]
        for cap in ((.006, .009, .012, .016) if partial_entry else (.006,)):
            try:
                commands, virtual, travel = retimed_closed_launch(full_path, prior, measured, arc_cap=cap,
                                                                  steps=48 if partial_entry else 40)
                handoff = checked_hover_handoff(commands, prior, hold.joints_now()[4:11],
                                                 hold.env.control_timestep)
                audits = verify_closed_launch_models(checker, payload_start, commands, virtual, prior,
                                                      neighbor_gap, gate_gap, require_neighbor_gain=protect_neighbor,
                                                      bound_payload_motion=bool(partial_entry))
            except Rejected as error:
                confirmed.append(dict(arc_cap_rad=cap, reason=str(error)))
                continue
            break
        else:
            return dict(status="launch_not_admitted", source=source, screened_prefixes=confirmed,
                        reason=confirmed[-1]["reason"])
        witnessed, witness = (cola_gate_separation_witness(hold, tray, target, frame, checker,
                                                            record_sprite=protect_neighbor)
                              if verify_gate_separation else ((), None))
    except Rejected as error:
        return dict(status="launch_not_admitted", reason=str(error))
    if hold.recorder is not None:
        hold.recorder.phase = "cola_retained_grip_launch"
        hold.recorder.frame(hold.env, hold.samples, force=True)
    before = np.linalg.solve(frame, measure_pose(target))
    contact_audit = {}
    motion = run_guarded_motion(hold, tray, target, commands, grip=np.full(len(commands), -1.),
                                check_hold=True, carrying=True, strict_departure=True, short_departure=True,
                                contact_audit=contact_audit, separation_witness=witness,
                                witnessed_supports=witnessed, departure_joint_cap=.016 if partial_entry else .006)
    after = np.linalg.solve(frame, measure_pose(target))
    capture(hold.env.get_obs(), out / "after_cola_launch_rgbd.npz", include_right_head=True)
    if hold.recorder is not None:
        hold.recorder.frame(hold.env, hold.samples, force=True)
    return dict(status="launch_completed" if motion["status"] == "motion_reached" else "launch_guard_stopped",
                motion=motion, contact_audit=contact_audit, handoff=handoff, launch_arc_rad=travel, audits=audits,
                source=source, screened_prefixes=confirmed,
                actual_offset_slot_m=(after[:3, 3] - before[:3, 3]).tolist(),
                actual_tilt_change_deg=tilt_degrees(after[:3, :3]) - tilt_degrees(before[:3, :3]),
                held_at_end=bool(as_array(hold.env.agent.is_grasping(target)).item()), release_commanded=False)


def probe_cola_micro_departure(env, hold, tray, target, frame, oriented, sources, prior, out, neighbor_gap):
    from carry_check import verify_sweep
    from local_righting import closed_escape_connector
    from shared_exit import SharedExitCheck

    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
    try:
        measured, connect = closed_escape_connector(checker, oriented, neighbor_gap=neighbor_gap)
    except Rejected as error:
        return dict(status="micro_departure_start_not_admitted", reason=str(error))
    ix = checker.indices
    trials = []
    for offset in ((-.00030, -.00045, .00070), (0., -.00045, .00075),
                   (-.00020, -.00055, .00045)):
        pose = oriented.copy()
        pose[:3, 3] += offset
        q, evidence = connect(pose, measured)
        row = dict(offset_slot_m=list(offset), static_edge=evidence)
        trials.append(row)
        if q is None:
            continue
        try:
            commands, virtual = closed_delta_handoff(prior, measured[ix], q[ix])
            handoff = checked_hover_handoff(commands, prior, hold.joints_now()[4:11],
                                             hold.env.control_timestep)
            row["virtual_swept_samples"] = verify_sweep(checker.world, measured[ix], virtual, {})
        except Rejected as error:
            row["handoff_rejected"] = str(error)
            continue
        break
    else:
        return dict(status="micro_departure_path_not_admitted", trials=trials)

    if hold.recorder is not None:
        hold.recorder.phase = "cola_micro_departure"
        hold.recorder.frame(hold.env, hold.samples, force=True)
    before = np.linalg.solve(frame, measure_pose(target))
    contact_audit = {}
    motion = run_guarded_motion(hold, tray, target, commands, grip=np.full(len(commands), -1.),
                                check_hold=True, carrying=True, strict_departure=True, contact_audit=contact_audit)
    terminal = np.linalg.solve(frame, measure_pose(target))
    capture(hold.env.get_obs(), out / "after_cola_micro_departure_rgbd.npz", include_right_head=True)
    return dict(status="micro_departure_verified" if motion["status"] == "motion_reached" else
                "micro_departure_guard_stopped", trials=trials, handoff=handoff, motion=motion,
                contact_audit=contact_audit, actual_offset_slot_m=(terminal[:3, 3] - before[:3, 3]).tolist(),
                actual_tilt_change_deg=tilt_degrees(terminal[:3, :3]) - tilt_degrees(before[:3, :3]),
                held_at_end=bool(as_array(hold.env.agent.is_grasping(target)).item()), release_commanded=False)


def probe_local_cola_unload(env, hold, tray, target, frame, oriented, model, sources, prior, out,
                            gate_gap, neighbor_gap):
    from local_righting import closed_escape_connector, search_local_cola_unload
    from shared_exit import SharedExitCheck

    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
    try:
        q, connector = closed_escape_connector(checker, oriented, neighbor_gap=neighbor_gap,
                                                entry_gate_gap=gate_gap, preserve_neighbor=True)
        search = search_local_cola_unload(checker.scene, oriented, model, gate_gap, neighbor_gap, q, connector)
    except Rejected as error:
        return dict(status="local_unload_start_unresolved", reason=str(error))
    executions = []
    for row in search["candidates"]:
        trial = execute_cola_launch_trial(env, hold, tray, target, frame, None, oriented, sources, prior, out,
                                        neighbor_gap, gate_gap=gate_gap, verify_gate_separation=True,
                                        protect_neighbor=True, partial_entry=row)
        executions.append(trial)
        if trial["status"] != "launch_not_admitted":
            return dict(status=trial["status"], search=search, launch_trial=trial, screened=executions)
    return dict(status="local_unload_not_admitted", search=search, screened=executions)


def observe_cola_after_unload(env, target, frame, oriented, model, asset, fit, sources, out, trial):
    from bottle_roll import estimate_texture_roll
    from clearance_audit import scene_geometry
    from close_refit import template_colors
    from metric_depth_refit import robust_depth_refit
    from relative_clearance import depth_visibility, nearest_witnesses, static_head_pair_motion

    if trial.get("status") != "launch_completed":
        return dict(status="post_unload_not_observed", reason="short unload did not complete")
    after_file = "after_cola_launch_rgbd.npz"
    local = np.linalg.inv(frame)
    with np.load(out / "visual_points.npz", allow_pickle=False) as cloud, \
            np.load(out / "after.npz", allow_pickle=False) as original, \
            np.load(out / "relative_gap_rgbd.npz", allow_pickle=False) as before, \
            np.load(out / after_file, allow_pickle=False) as after:
        palette = template_colors(original, cloud["after"], local)
        tracking = static_head_pair_motion(before, after, frame, oriented, model, palette)
    report = dict(temporal_tracking=tracking, capture=after_file, motion_authorized=False)
    try:
        metric = robust_depth_refit(out, frame, fit, asset, after_file, pixel_center=.5)
        report["fresh_target_fit"] = metric
        if metric["status"] != "mesh_depth_diagnostic_supported":
            return dict(report, status="fresh_target_fit_unresolved")
        pose = np.asarray(metric["slot_pose"])
        roll = estimate_texture_roll(out, frame, asset, pose, filenames=(after_file,))
    except Rejected as error:
        return dict(report, status="fresh_target_fit_unresolved", reason=str(error))
    report["fresh_roll"] = {k: roll[k] for k in ("status", "best", "independent_camera_count", "nonlocal_peak_margin")
                            if k in roll}
    if roll.get("best") is None:
        return dict(report, status="fresh_target_roll_unobserved")
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_euler("z", roll["best"]["degrees"], degrees=True).as_matrix()
    report["fresh_target_pose_slot"] = pose.tolist()
    report["fresh_pose_disagreement"] = None
    own = tracking["target"]
    if own["status"] == "pair_matched":
        temporal_rotation, temporal_t = np.asarray(own["rotation"]), np.asarray(own["translation_m"])
        temporal = np.eye(4)
        temporal[:3, :3], temporal[:3, 3] = temporal_rotation, temporal_t
        tracked_pose = temporal @ oriented
        delta = Rotation.from_matrix(pose[:3, :3] @ tracked_pose[:3, :3].T).magnitude()
        report["fresh_pose_disagreement"] = dict(origin_m=float(np.linalg.norm(
            pose[:3, 3] - tracked_pose[:3, 3])), rotation_deg=float(np.rad2deg(delta)))
    scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
    labels = {name for name, _ in scene.obstacles if "cola_gate_2_" in name or "SpritePETProxy:0:1:1:0_" in name}
    pairs = nearest_witnesses(scene, pose, labels)
    with np.load(out / after_file, allow_pickle=False) as after:
        for pair in pairs:
            pair["same_rgbd_views"] = {}
            if pair["closest_slot_m"] is None:
                continue
            for cam in ("head", "right_head", "wrist"):
                extr = np.linalg.solve(after[cam + "_world_from_camera_cv"], frame)
                pair["same_rgbd_views"][cam] = depth_visibility(
                    np.asarray(pair["closest_slot_m"]), extr, after[cam + "_intrinsic_cv"], after[cam + "_depth_m"])
    report["simulation_geometry_and_camera_witnesses"] = pairs
    agreement = report["fresh_pose_disagreement"]
    neighbor = tracking["front_neighbor"]
    failures = []
    if (agreement is None or agreement["origin_m"] > .003 or agreement["rotation_deg"] > 5.
            or own.get("independent_head_views", 0) < 2):
        failures.append("target temporal and fresh depth poses not cross-checked in both head views")
    if roll["status"] != "texture_roll_supported":
        failures.append("fresh texture roll inconsistent across independent cameras")
    if (neighbor.get("independent_head_views", 0) < 2
            or neighbor.get("center_shift_m", np.inf) > .002):
        failures.append("front neighbor motion not confirmed in both head views")
    for pair in pairs:
        if not any(view["two_surface_rays_resolved"] for view in pair["same_rgbd_views"].values()):
            failures.append(f"closest surfaces not resolved in RGB-D: {pair['obstacle']}")
    if len(pairs) != 2:
        failures.append("both nearby collision witnesses could not be matched")
    return dict(report, status="post_unload_visual_replan_ready" if not failures else "post_unload_clearance_unresolved",
                gating_reasons=failures)


def profile_plan(out, world_from_slot, before, after, last_frame, asset, lateral, scans=(), before_scans=()):
    from radial_pose import DepthView, RadialProfile, estimate, estimate_supported_upright, upright_to

    profile = RadialProfile.from_glb(asset)
    slot_from_world = np.linalg.inv(world_from_slot)
    fits = []
    scan_counts = {}
    for label, points, upright in (("before", before, True), (last_frame, after, False)):
        with np.load(out / f"{label}.npz", allow_pickle=False) as obs:
            transforms = [slot_from_world @ obs[c + "_world_from_camera_cv"] for c in ("head", "wrist")]
            views = [DepthView.measured(obs[c + "_depth_m"], obs[c + "_intrinsic_cv"], np.linalg.inv(t))
                     for c, t in zip(("head", "wrist"), transforms)]
            centers = [t[:3, 3] for t in transforms]
            additions = before_scans if upright else scans
            if additions:
                from active_view import fuse_wrist

                points, centers, views, counts, _ = fuse_wrist(out, world_from_slot, asset, additions, label)
                scan_counts.update(counts)
            try:
                try:
                    fit = estimate(points, profile, centers, upright, views)
                except Rejected:
                    if not upright:
                        raise
                    fit = estimate_supported_upright(points, profile, lateral, views)
                fits.append(fit)
            except Rejected as error:
                error.args = (f"{label}: {error}",)
                raise
    (initial_origin, _, initial_evidence), (origin, axis, evidence) = fits
    # The archived landing surface is the origin of the measured tray frame.
    # The recipe never uses an actor transform as the goal or the grasp point.
    if abs(initial_origin[2]) > .012:
        raise Rejected("upright depth and tray support height disagree")
    if np.shape(lateral) != (2,) or not -.01 <= lateral[0] <= lateral[1] <= .01:
        raise Rejected("invalid archived lateral landing band")
    if abs(initial_origin[0] - np.clip(initial_origin[0], *lateral)) > .012:
        raise Rejected("observed upright origin disagrees with the archived lane")
    home = np.r_[np.clip(initial_origin[0], *lateral), initial_origin[1], 0.]
    h = profile.z[-1]
    radius = profile.radius.max()
    r = upright_to(axis)
    center = home + [0., 0., h / 2]
    fit = dict(method="partial_catalog_surface_with_free_space", before=initial_evidence, after=evidence,
               radius_m=radius, height_m=h, landing_origin_m=home.tolist(), lateral_band_m=list(lateral),
               active_view_rgbd_points=scan_counts)
    return plan_from_fit(profile.support_points() + home, center, np.array([radius, radius, h / 2]),
                         [center, center], .100, .30, r, origin - r @ home, fit)


def vision(out, world_from_slot, roi, checked_frames, results=None, asset=None, lateral=(0., 0.)):
    slot_from_world = np.linalg.inv(world_from_slot)
    evidence = {}
    inputs = {}
    after_roi = roi.copy()
    signature = None
    for name in ("before", *checked_frames):
        views = []
        colors = []
        with np.load(out / f"{name}.npz", allow_pickle=False) as frame, \
                np.load(out / "before_empty.npz", allow_pickle=False) as empty:
            for label in ("head", "wrist"):
                key = label + "_"
                latest = frame[key + "world_from_camera_cv"]
                reference = empty[key + "world_from_camera_cv"]
                cam_angle = Rotation.from_matrix(reference[:3, :3].T @ latest[:3, :3]).magnitude()
                if (np.linalg.norm(latest[:3, 3] - reference[:3, 3]) > .0001
                        or cam_angle > np.deg2rad(.01)
                        or not np.allclose(frame[key + "intrinsic_cv"], empty[key + "intrinsic_cv"],
                                           atol=1e-5, rtol=0)):
                    return dict(status="empty_view_calibration_mismatch", observations=evidence)
                p, pixels = foreground(frame[key + "depth_m"], empty[key + "depth_m"], frame[key + "intrinsic_cv"],
                                       slot_from_world @ latest, roi if name == "before" else after_roi,
                                       with_pixels=True)
                views.append(p)
                colors.append(frame[key + "rgb"][pixels])
                evidence[f"{name}_{label}_foreground"] = len(p)
        try:
            points, rgb = np.concatenate(views), np.concatenate(colors)
            if name == "before":
                groups = cluster_indices(points)
                if len(groups) != 1:
                    raise Rejected("upright calibration must isolate exactly one target")
                inputs[name] = points[groups[0]]
                signature = color_signature(rgb[groups[0]])
            else:
                selected, scores = color_ranked_component(points, rgb, signature)
                evidence[f"{name}_color_components"] = scores
                if selected is None:
                    raise Rejected("pre-contact packaging does not uniquely identify the displaced target")
                inputs[name] = selected
        except Rejected as error:
            return dict(status="rejected", detail=str(error), observations=evidence)
        evidence[f"{name}_component_points"] = len(inputs[name])
        if name == "before":
            # A toppled package can extend into the neighbouring lane, even with
            # its foot still at the original slot. Size the search from the prior scan.
            height = float(np.ptp(inputs[name][:, 2]))
            after_roi[0, :2] -= height
            after_roi[1, :2] += height
            evidence["expanded_roi_slot_m"] = after_roi.tolist()
    last = inputs[checked_frames[-1]]
    np.savez_compressed((results or out) / "visual_points.npz", before=inputs["before"], after=last,
                        world_from_slot=world_from_slot, roi=roi)
    comparisons = []
    for label in checked_frames[:-1]:
        earlier = inputs[label]
        q90 = max(float(np.quantile(cKDTree(last).query(earlier)[0], .90)),
                  float(np.quantile(cKDTree(earlier).query(last)[0], .90)))
        drift = float(np.linalg.norm(earlier.mean(0) - last.mean(0)))
        comparisons.append(dict(frame=label, symmetric_nn_q90_m=q90, centroid_delta_m=drift))
    evidence["stationarity"] = comparisons
    if any(x["symmetric_nn_q90_m"] > .004 or x["centroid_delta_m"] > .002 for x in comparisons):
        return dict(status="waiting_for_stillness", observations=evidence)
    prior = inputs["before"]
    center = (prior.min(0) + prior.max(0)) / 2
    try:
        if asset is not None:
            # A low point-cloud residual alone cannot identify the top of a
            # partly occluded round package.
            result = profile_plan(out, world_from_slot, prior, last, checked_frames[-1], asset, lateral)
        else:
            result = plan(prior, last, [center, center], max_opening=.100, withdraw=.30)
    except Rejected as error:
        return dict(status="rejected", detail=str(error), observations=evidence,
                    candidate_hypotheses=getattr(error, "hypotheses", []))
    out_result = dict(status=result["status"], observations=evidence, fit=result["fit"])
    if result["status"] == "planned":
        r, t = result["observed_object_transform"]
        out_result.update(home_center_slot_m=result["home_center"].tolist(), estimated_r=r.tolist(),
                          estimated_t=t.tolist(), gripper_width_m=result["width_m"],
                          waypoints=[{"stage": s, "xyz": x.tolist(), "basis": q.tolist()}
                                     for s, x, q in result["waypoints"]])
    return out_result


def run(args):
    out = args.out.resolve()
    assets = args.assets.resolve(strict=True)
    calibration = args.calibration.resolve(strict=True)
    sources = args.fixture_sources.resolve(strict=True)
    profile = archive_profile(calibration, args.case)
    with gpu_render_cpu_readback(), open_scene(assets, args.case, out,
                                              args.render_backend) as (env, _):
        station = dataset_reset(env, profile)
        tray, target_name, source_hashes = build_fixtures(env, args.case, out / "scene" / "scene_items.csv",
                                                        sources, profile["fixture"])
        target = tray.actors[target_name]
        hold = StationHold(env)
        frame_audit = None
        cola_roll_audit = None
        micro_motion_audit = None
        reference_cameras = None
        if args.cola_frame_audit:
            from scene_alignment_audit import mount_extrinsics

            reference_cameras = mount_extrinsics(env)
        frame = tray.frame.copy()
        frame[:3, 3] += frame[:3, :3] @ np.array([tray.middle_x, tray.stop_y, tray.dock_z])
        if args.shared_record_video or args.original_case_evidence:
            from recovery_video import RecoveryVideo

            hold.recorder = RecoveryVideo(out, float(hold.env.control_timestep), target, np.linalg.inv(frame))
        half = tray.width / 2 + .010
        roi = np.array([[-half, -.17, .006], [half, tray.dock_end - tray.stop_y + .012, .37]])
        before = pause_at_rest(hold, tray, target, 42)
        if not before["stable"] or tilt_degrees(frame[:3, :3].T @ before["last_pose"][:3, :3]) > 8:
            raise RuntimeError("the original upright item did not settle against the tray stop")
        before_views = None
        if (args.active_view_only or args.shared_exit_preview or args.can_tip_track
                or (args.local_righting_probe and args.case == "CherrySodaCan")):
            record(env, target, out, "upright_start", calibrate_empty=True)
            before_views = preview_recovery_views(env, hold, tray, target, frame, out,
                                                  sources / "frame_consistent_planner.py", roi)
            if before_views["status"] == "guarded_stop":
                (out / "upright_view_stop.json").write_text(json.dumps(before_views, indent=2) + "\n")
                raise Rejected("guarded stop during the upright view; no disturbance applied")
            before = pause_at_rest(hold, tray, target, 24)
            if not before["stable"] or tilt_degrees(frame[:3, :3].T @ before["last_pose"][:3, :3]) > 8:
                raise Rejected("upright reference changed during camera observation")
        capture_before = record(env, target, out, "before", calibrate_empty=True,
                                include_right_head=args.can_tip_track)
        tip_ticks = set(range(1, 23)) | {28, 36, 50, 72, 84, 96}
        tip_start = hold.samples
        tip_files = [(0, "before.npz")]
        tip_truth = {0: np.linalg.solve(frame, before["last_pose"])[:3, 2]}

        def capture_tip():
            tick = hold.samples - tip_start
            if tick in tip_ticks:
                filename = f"tip_{tick:03}.npz"
                capture(hold.env.get_obs(), out / filename, include_right_head=True)
                tip_files.append((tick, filename))
                tip_truth[tick] = np.linalg.solve(frame, measure_pose(target))[:3, 2]
        impact = None
        if args.original_case_evidence:
            from neighbor_impact import NeighborImpact

            impact = NeighborImpact(env, target)
        other_start = ({name: (obj, measure_pose(obj)) for name, obj in hold.env.actors["products"].items()
                        if obj is not target} if args.natural_tip_audit else {})
        phase_frames = {"trigger": [hold.samples, hold.samples]}
        if hold.recorder is not None:
            hold.recorder.phase = "trigger_and_observe"
            hold.recorder.frame(hold.env, hold.samples, force=True)
        linear, angular = IMPULSES[args.impulse]
        rigid = target._objs[0].find_component_by_type(tray.sim.sapien.physx.PhysxRigidDynamicComponent)
        if rigid is None or rigid.kinematic:
            raise RuntimeError("the targeted fixture requires a dynamic rigid object")
        # A repeatable velocity impulse models the bump; PhysX determines every later pose.
        after_frames = ("after_0", "after_1", "after")
        with impact.during_disturbance() if impact is not None else nullcontext():
            rigid.linear_velocity = (frame[:3, :3] @ linear).astype(np.float32)
            rigid.angular_velocity = (frame[:3, :3] @ angular).astype(np.float32)
            for label, steps in zip(after_frames, (72, 12, 12)):
                after = pause_at_rest(hold, tray, target, steps, capture_tip if args.can_tip_track else None)
                capture_after = record(env, target, out, label)
        phase_frames["observe"] = [phase_frames["trigger"][1], hold.samples]
        asset_name = {"cola": "CocaColaPETProxy", "CherrySodaCan": "CherrySodaCan"}[args.case]
        asset = assets / "shelf" / "scene" / "bottles" / f"{asset_name}.glb"
        tip_track = None
        toe_transfer = None
        lane_transfer = None
        signed_righting = None
        if args.can_tip_track:
            from tip_axis_tracking import audit_tip_track

            tip_track = audit_tip_track(out, frame, roi, asset, tip_files,
                                        lateral=profile["observed_campaign_lateral_offset_m"])
            independent = [
                dict(tick=r["tick"], signed_axis_error_deg=float(np.rad2deg(np.arccos(np.clip(
                    np.asarray(r["signed_axis"]) @ tip_truth[r["tick"]], -1., 1.)))))
                for r in tip_track["tracked"]]
            tip_track.update(observation_ticks=[tick for tick, _ in tip_files],
                             independent_axis_audit=independent, used_for_control=False)
            if args.can_toe_transfer or args.can_lane_transfer or args.can_signed_righting:
                if tip_track["status"] != "signed_axis_tracked":
                    missing = dict(status="no_signed_visual_pose", motion_authorized=False)
                    toe_transfer = missing if args.can_toe_transfer else None
                    lane_transfer = missing if args.can_lane_transfer else None
                    signed_righting = missing if args.can_signed_righting else None
                else:
                    from clearance_audit import lane_transfer_screen, scene_geometry
                    from radial_pose import RadialProfile, upright_to

                    own = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
                    model = RadialProfile.from_glb(asset)
                    axis = np.asarray(tip_track["final"]["signed_axis"], dtype=float)
                    middle = np.asarray(tip_track["final"]["center"], dtype=float)
                    observed = np.eye(4)
                    observed[:3, :3] = upright_to(axis)
                    observed[:3, 3] = middle - .5 * model.z[-1] * axis
                    if args.can_toe_transfer:
                        from finger_support import screen_side_to_bottom
                        from held_cell_sweep import scene_primitives

                        toe_transfer = screen_side_to_bottom(own, observed, model, scene_primitives(own))
                    if args.can_lane_transfer:
                        lane_transfer = lane_transfer_screen(own, observed, model)
                    if args.can_signed_righting:
                        from local_righting import descend_to_dock, inspect_righting

                        home_y = float(tip_track["tracked"][0]["center"][1])
                        signed_righting = inspect_righting(
                            own, model, observed, profile["observed_campaign_lateral_offset_m"],
                            home_y, [0., 0., .006])
                        signed_righting.update(home_depth_rgbd_m=home_y, motion_authorized=False)
                        if signed_righting["status"] == "geometry_path_found":
                            hover = np.asarray(signed_righting["waypoints"][-1]["payload_pose_slot"])
                            descent = descend_to_dock(own, hover, float(model.radius[0]),
                                                      tray.width / 2, tray.dock_end - tray.stop_y)
                            poses = descent.pop("poses", [])
                            descent["poses_slot"] = [pose.tolist() for pose in poses]
                            signed_righting["placement_geometry"] = descent
        prediction = vision(out, frame, roi, after_frames, asset=asset,
                            lateral=profile["observed_campaign_lateral_offset_m"])
        if args.natural_tip_audit:
            from intermediate_support import front_band
            from radial_pose import RadialProfile

            model = RadialProfile.from_glb(asset)
            posed = np.linalg.solve(frame, after["last_pose"])
            center = (posed @ [0., 0., model.z[-1] / 2., 1.])[:3]
            y0, y1 = front_band(float(model.radius.max()))
            tilt = tilt_degrees(posed[:3, :3])
            contacts = audit_resting_contacts(hold, tray, target)
            neighbor_contact = [c for c in contacts if ("food." in c["other"] or c["closed_gate"])
                                and c["max_impulse"] > .0005]
            moved = [name for name, (obj, initial) in other_start.items()
                     if np.linalg.norm(measure_pose(obj)[:3, 3] - initial[:3, 3]) > .002]
            obs = prediction.get("observations") or {}
            adequate_view = min(obs.get("after_head_foreground", 0), obs.get("after_wrist_foreground", 0)) >= 18
            report = dict(case=args.case, impulse=args.impulse, linear_slot_mps=linear, angular_slot_radps=angular,
                          initial_pose_slot=np.linalg.solve(frame, before["last_pose"]).tolist(),
                          final_pose_slot=posed.tolist(), final_center_slot_m=center.tolist(),
                          final_tilt_deg=tilt, stable=after["stable"],
                          in_front_detector_envelope=bool(abs(center[0]) <= .013 and y0 <= center[1] <= y1),
                          resting_contacts=contacts, neighbor_or_gate_contact=neighbor_contact,
                          non_target_moved=moved, has_head_and_wrist_foreground=adequate_view,
                          station=station, hold=hold.report(), perception=prediction, fixture=tray.report(),
                          use_of_actor_pose="independent outcome audit only", robot_recovery_executed=False)
            report["candidate_for_grasp_preview"] = bool(
                after["stable"] and tilt >= 55. and report["in_front_detector_envelope"]
                and not neighbor_contact and not moved and adequate_view and prediction["status"] == "planned")
            (out / "natural_tip_audit.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        if args.intermediate_support_probe:
            from clearance_audit import scene_geometry
            from intermediate_support import screen_side_rest
            from radial_pose import RadialProfile

            scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
            model = RadialProfile.from_glb(asset)
            report = screen_side_rest(scene, model, profile["observed_campaign_lateral_offset_m"])
            candidates = report["candidates"]
            if candidates:
                report["physics_test"] = test_unheld_side_support(
                    env, hold, tray, target, rigid, frame, model, candidates[0], out)
            report.update(robot_recovery_executed=False, downstream_pick_executed=False,
                          station=station, source_hashes=source_hashes)
            (out / "intermediate_support_probe.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        if args.local_righting_probe:
            from active_view import unsigned_end_axis
            from clearance_audit import scene_geometry
            from local_righting import check_arm_righting, inspect_righting, screen_raised_grips, screen_supported_turn
            from payload_geometry import visual_matrix
            from radial_pose import RadialProfile
            from shared_exit import SharedExitCheck, make_poses

            if not after["stable"] or not (out / "visual_points.npz").is_file():
                raise Rejected("righting preview needs a stable visually identified target")
            scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
            model = RadialProfile.from_glb(asset)
            lateral = profile["observed_campaign_lateral_offset_m"]
            visual = []
            arm_preview = []
            raised_grip_endpoints = None
            upright_grip_reference = None
            fit_error = None
            try:
                if args.case == "CherrySodaCan":
                    middle, axis, height = unsigned_end_axis(out, frame, asset)
                    starts = make_poses(middle, axis, height)
                    home_y = None
                else:
                    fit = prediction.get("fit") or {}
                    if fit.get("method") != "partial_catalog_surface_with_free_space":
                        raise Rejected("no catalog-supported fallen bottle pose")
                    starts = [visual_matrix(fit["after"])]
                    home_y = fit["landing_origin_m"][1]
                initial_motion = [0., 0., .006] if args.local_arm_plan else None
                visual = [inspect_righting(scene, model, pose, lateral, home_y, initial_motion) for pose in starts]
                if args.local_raised_grip_probe:
                    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
                    with np.load(out / "visual_points.npz", allow_pickle=False) as points:
                        raised_grip_endpoints = screen_raised_grips(checker, starts, model, points["after"], lateral)
                if args.upright_grip_reference:
                    from upright_grip_reference import screen_reversed_reference

                    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
                    upright_grip_reference = screen_reversed_reference(checker, starts, model, args.upright_grip_reference)
                if args.local_arm_plan:
                    old_plan = json.loads(args.local_arm_plan.read_text())
                    checker = SharedExitCheck(env, target, frame, sources / "frame_consistent_planner.py")
                    for i, (pose, route) in enumerate(zip(starts, visual)):
                        results = []
                        if args.local_supported_turn:
                            arm_preview.append(dict(hypothesis=i, supported_turn=screen_supported_turn(
                                checker, pose, model, lateral, old_plan, i)))
                            continue
                        if args.local_middle_yaw and i == 0:
                            arm_preview.append(dict(hypothesis=i, attempts=[],
                                                    status="previously_verified_no_repeat"))
                            continue
                        yaws = [0., -28., 28., -52., 52.] if args.local_yaw_search else [0.]
                        variants = [(yaw, None, home_y, None) for yaw in yaws]
                        if args.local_moving_turn:
                            rotations = [-28., -52., 0.] if i == 0 else [28., 0., 48.]
                            offsets = ((-.025, -.055, .012), (-.045, -.065, .020),
                                       (-.020, -.090, .018), (-.030, -.105, .024),
                                       (.012, -.082, .013), (-.018, -.040, .032))
                            variants = [(rotations[n % len(rotations)], v, home_y, None) for n, v in enumerate(offsets)]
                        if args.local_landing_search:
                            variants = [(-52., (-.045, -.065, .020), home_y, None)] if i == 0 else [
                                (0., (.012, -.082, .013), .028, (0., -.012)),
                                (0., (.012, -.082, .013), .043, (0., -.012)),
                                (0., (.012, -.082, .013), .034, (-.010, -.008)),
                                (28., (-.030, -.105, .024), .028, (.009, -.011)),
                            ]
                        if args.local_middle_yaw:
                            variants = [(yaw, (-.025, -.055, .012), y, (0., -.009))
                                        for yaw, y in ((8., .0355), (14., .0355), (20., .0355),
                                                       (14., .031), (14., .041))]
                        for yaw, translation, landing_y, landing_approach in variants:
                            candidate = (route if yaw == 0 and translation is None and landing_approach is None else
                                         inspect_righting(scene, model, pose, lateral, landing_y, initial_motion,
                                                          final_yaw=yaw, turn_translation=translation,
                                                          landing_approach_xy=landing_approach))
                            try:
                                checked = check_arm_righting(checker, pose, model, candidate, old_plan, i,
                                                             screen_terminal=args.local_middle_yaw)
                            except Rejected as error:
                                checked = dict(status="arm_path_not_checked", detail=str(error))
                            checked["upright_yaw_deg"] = yaw
                            checked["turn_translation_m"] = translation
                            checked["landing_depth_m"] = landing_y
                            checked["landing_approach_xy_m"] = landing_approach
                            if not checked.get("segments"):
                                checked["catalog_failure"] = candidate.get("status")
                            results.append(checked)
                            if checked["status"] == "arm_hover_preview_verified":
                                checked["payload_route"] = candidate
                                break
                        arm_preview.append(dict(hypothesis=i, attempts=results))
            except Rejected as error:
                fit_error = str(error)
            oracle = inspect_righting(scene, model, np.linalg.solve(frame, after["last_pose"]), lateral)
            receipt = dict(case=args.case, scope="local payload-only geometry",
                           input_error=fit_error, visual_hypotheses=visual,
                           raised_grip_endpoints=raised_grip_endpoints,
                           upright_grip_reference=upright_grip_reference,
                           arm_pose_gate=arm_preview, archived_grasp_plan=str(args.local_arm_plan) if args.local_arm_plan else None,
                           independent_oracle_not_used_for_visual_plan=oracle,
                           station=station, phase_frames=phase_frames, source_hashes=source_hashes,
                           robot_righting_executed=False, downstream_pick_executed=False)
            (out / "local_righting_probe.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"Saved local righting comparison: {out / 'local_righting_probe.json'}", flush=True)
            return
        if args.audit_clearance:
            from clearance_audit import payload_clearance, scene_geometry
            from close_refit import refine

            if prediction["status"] != "planned" or not after["stable"]:
                raise Rejected("clearance audit needs a stable item and a valid visual pose")
            fits = {"far_rgbd": prediction["fit"]}
            scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
            near_status = "not_requested"
            refit_rejected = None
            if args.audit_near_from:
                source = args.audit_near_from.resolve(strict=True)
                with np.load(source / "after.npz", allow_pickle=False) as archived, \
                        np.load(out / "after.npz", allow_pickle=False) as current:
                    same_view = all(np.allclose(archived[c + "_" + field], current[c + "_" + field],
                                               atol=tol, rtol=0, equal_nan=True)
                                    for c in ("head", "wrist")
                                    for field, tol in (("world_from_camera_cv", .00005), ("depth_m", .0005)))
                if same_view:
                    try:
                        fits["near_rgbd"] = refine(out, frame, fits["far_rgbd"], asset,
                                                   source / "preview_near_rgbd.npz", geometry=scene)
                        constrained = fits["near_rgbd"].get("shelf_constrained_after")
                        if constrained is not None:
                            fits["shelf_constrained_rgbd"] = dict(fits["near_rgbd"], after=constrained)
                        refit_rejected = fits["near_rgbd"].get("shelf_refit_rejected")
                        near_status = "matched_archived_scene"
                    except Rejected as error:
                        near_status = str(error)
                else:
                    near_status = "archived_depth_or_camera_mismatch"
            audit = payload_clearance(scene, frame, after["last_pose"], fits)
            audit.update(physical_contacts=audit_resting_contacts(hold, tray, target),
                         archived_near_status=near_status, hold=hold.report(), station=station,
                         shelf_refit_rejected=refit_rejected,
                         source_hashes=source_hashes, impulse=args.impulse)
            (out / "clearance_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
            print(f"Saved static clearance comparison: {out / 'clearance_audit.json'}", flush=True)
            return
        approach = None
        observed_approach = None
        executed_grasp = None
        extraction_plan = None
        executed_extraction = None
        payload_fit = None
        resting_contacts = []
        preview_look = None
        active_view = None
        shared_exit = None
        shared_closed = None
        if args.shared_exit_preview and after["stable"] and (out / "visual_points.npz").is_file():
            from clearance_audit import scene_geometry
            from shared_exit import preview_shared_exit

            frozen_file = sources / "frame_consistent_planner.py"
            lateral = profile["observed_campaign_lateral_offset_m"]
            visible = args.shared_visible_grasp or args.shared_pitched_exit
            high_clearance = args.shared_high_clearance or visible
            selection_begin = hold.samples
            if hold.recorder is not None:
                hold.recorder.phase = "select_grasp"
            bypass = args.shared_gate_bypass or high_clearance
            reverse = args.shared_reverse_entry or bypass
            try:
                shared_exit = preview_shared_exit(env, target, frame, asset, out, frozen_file, float(np.mean(lateral)),
                                                  narrow=args.shared_narrow_jaw, overhead=args.shared_overhead,
                                                  oblique=args.shared_oblique,
                                                  axial=args.shared_axis_descent or reverse, reverse_entry=reverse,
                                                  avoid_gate=bypass, high_clearance=high_clearance,
                                                  require_visibility=visible, pitched_clearance=args.shared_pitched_exit,
                                                  textured_visibility=args.shared_textured_visibility,
                                                  temporal_grasp_track=tip_track if args.can_recenter_grasp else None,
                                                  temporal_jaw_only=args.can_jaw_axis_only,
                                                  temporal_jaw_fraction=args.can_jaw_axis_fraction,
                                                  upper_grasp_track=tip_track if args.can_upper_grasp else None,
                                                  upper_palm_inboard=args.can_upper_inboard)
            except Rejected as error:
                shared_exit = dict(status="shared_depth_geometry_rejected", detail=str(error))
            # Independently diagnose the simulator at the measured resting pose.
            # Neither the pose nor the contacts below enter the shared route check.
            world = scene_geometry(env, target, frame, frozen_file)
            shared_exit["independent_static_contacts"] = world.contacts(np.linalg.solve(frame, after["last_pose"]))
            shared_exit["independent_physical_contacts"] = audit_resting_contacts(hold, tray, target)
            phase_frames["select_grasp"] = [selection_begin, hold.samples]
            if args.execute_shared_close:
                (out / "shared_preclosure_plan.json").write_text(json.dumps(shared_exit, indent=2) + "\n")
                close_context = nullcontext()
                if args.can_grasp_feedback:
                    from grasp_feedback import load_window, sample_finger_load

                    close_context = sample_finger_load(hold.env)
                with close_context as loads:
                    shared_closed = execute_shared_close(hold, tray, target, frame, shared_exit, out,
                                                         audit_signed=args.can_tip_track, trace_closure=args.can_closure_trace)
                if loads is not None:
                    shared_closed["independent_finger_load"] = dict(loads=loads,summary=load_window(loads))
                endpoint = None
                if args.can_closure_trace and shared_closed.get("closure_sensor_samples"):
                    from closure_tracking import audit_closure_track, audit_held_endpoint

                    closure_trace = audit_closure_track(
                        out, frame, asset, tip_track, shared_closed["closure_sensor_samples"],
                        dense=args.can_held_cell_audit or args.can_recenter_grasp or args.can_held_righting)
                    independent = np.asarray(shared_closed["independent_closure_pose_samples"])
                    actual_axis = independent[:, :3, 2]
                    axis_error_by_tick = [dict(tick=r["tick"], angle_error_deg=float(np.rad2deg(np.arccos(np.clip(
                        np.asarray(r["signed_axis_slot"]) @ actual_axis[r["tick"]], -1., 1.)))))
                        for r in closure_trace.get("trace", [])]
                    physical_shift = np.linalg.norm(independent[:, :3, 3] - independent[0, :3, 3], axis=1)
                    onset = np.flatnonzero(physical_shift > .002)
                    closure_trace.update(independent_axis_errors=axis_error_by_tick, motion_authorized=False,
                                         independent_first_shift_over_2mm_tick=int(onset[0]) if len(onset) else None)
                    shared_closed["temporal_closure_track"] = closure_trace
                    if args.can_held_cell_audit or args.can_recenter_grasp or args.can_held_righting:
                        endpoint = audit_held_endpoint(
                            out, frame, asset, tip_track, shared_closed["closure_sensor_samples"], closure_trace)
                        shared_closed["held_endpoint_check"] = endpoint
                if args.can_held_righting:
                    held_preview = dict(status="held_righting_not_checked", motion_authorized=False)
                    shared_closed["held_righting_preview"] = held_preview
                    if shared_closed["status"] != "grasp_confirmed_without_lift":
                        held_preview["reason"] = shared_closed["status"]
                    elif (endpoint or {}).get("status") != "held_endpoint_cross_checked":
                        held_preview["reason"] = (endpoint or {}).get("reason", "no cross-checked RGB-D endpoint")
                    else:
                        from local_righting import check_attached_righting, inspect_righting
                        from radial_pose import RadialProfile, upright_to
                        from shared_exit import SharedExitCheck

                        checker = SharedExitCheck(env, target, frame, frozen_file)
                        model = RadialProfile.from_glb(asset)
                        axis = np.asarray(endpoint["signed_axis_slot"], dtype=float)
                        center = np.asarray(endpoint["center_slot_m"], dtype=float)
                        pose = np.eye(4)
                        pose[:3, :3] = upright_to(axis)
                        pose[:3, 3] = center - .5 * model.z[-1] * axis
                        home_y = float(tip_track["tracked"][0]["center"][1])
                        actual_joints = checker.start.copy()
                        try:
                            route = inspect_righting(
                                checker.scene, model, pose, lateral, home_y, [0., 0., .006])
                            held_preview.update(payload_route=route, closed_pose_slot=pose.tolist(),
                                                closed_grip_joints=actual_joints.tolist())
                            arm = check_attached_righting(checker, pose, model, route, actual_joints)
                            held_preview.update(status=arm["status"], arm=arm)
                        except Rejected as error:
                            held_preview.update(status="held_righting_rejected", reason=str(error))
                        if args.can_separating_step:
                            from local_righting import preview_held_departure

                            neighbor, = (n for n, _ in checker.scene.obstacles if "GrapeSodaCan:0:1:9:1_" in n)
                            variants = [r for r in endpoint["direct_matches"] if r["status"] == "pair_matched"]
                            variants.append(shared_closed["temporal_closure_track"]["final"])
                            poses = [pose]
                            for estimate in variants:
                                up = np.asarray(estimate["signed_axis_slot"])
                                candidate = np.eye(4)
                                candidate[:3, :3] = upright_to(up)
                                candidate[:3, 3] = np.asarray(estimate["center_slot_m"]) - .5 * model.z[-1] * up
                                poses.append(candidate)
                            departing = preview_held_departure(
                                checker, model, poses, neighbor,
                                overlap_bound_m=args.modeled_start_overlap_mm / 1000.)
                            departing["modeled_neighbor"] = neighbor
                            shared_closed["separating_step"] = departing
                            if args.execute_separating_step and departing["status"] == "separating_step_verified":
                                if hold.recorder is not None:
                                    hold.recorder.phase = "guarded_separating_step"
                                path = np.asarray(departing["arm_path"])
                                path = np.vstack((path, np.repeat(path[-1:], 10, axis=0)))
                                contact_audit = {}
                                before_pose = np.linalg.solve(frame, measure_pose(target))
                                palm = next(link for link in hold.robot.get_links() if link.name == "gripper_link")
                                before_palm = palm.pose.sp.to_transformation_matrix().copy()
                                step_samples = [dict(tick=0, file="shared_closed_rgbd.npz",
                                                     jaws_m=hold.joints_now()[11:13].tolist())]

                                def observe_departure(tick):
                                    name = f"separating_step_{tick:03}.npz"
                                    capture(hold.env.get_obs(), out / name, include_right_head=True)
                                    step_samples.append(dict(tick=tick, file=name,
                                                             jaws_m=hold.joints_now()[11:13].tolist()))

                                departing["execution"] = run_guarded_motion(
                                    hold, tray, target, path, grip=np.full(len(path), -1.),
                                    check_hold=True, carrying=True, contact_audit=contact_audit,
                                    observe_step=observe_departure if args.can_supported_step_pivot else None)
                                after_pose = np.linalg.solve(frame, measure_pose(target))
                                departing["independent_execution_audit"] = dict(
                                    target_delta_slot_m=(after_pose[:3, 3] - before_pose[:3, 3]).tolist(),
                                    target_axis_change_deg=float(np.rad2deg(np.arccos(np.clip(
                                        before_pose[:3, 2] @ after_pose[:3, 2], -1., 1.)))),
                                    **contact_audit)
                                departing["after_contacts"] = audit_resting_contacts(hold, tray, target)
                                departing["after_rgbd"] = capture(
                                    hold.env.get_obs(), out / "after_separating_step_rgbd.npz", include_right_head=True)
                                if args.probe_static_guide_hold:
                                    actual = departing["execution"]
                                    static = dict(status="static_hold_not_admitted", commands_changed=False)
                                    departing["static_guide_hold"] = static
                                    if actual.get("detail") == "carried object did not clear initial support contact":
                                        hold_q = path[-1].copy()
                                        measured_q = hold.joints_now()[4:11]
                                        static["prior_goal_to_measured_max_rad"] = float(
                                            np.max(abs(hold_q - measured_q)))
                                        if static["prior_goal_to_measured_max_rad"] <= .006:
                                            if hold.recorder is not None:
                                                hold.recorder.phase = "unchanged_guide_hold"
                                                hold.recorder.frame(hold.env, hold.samples, force=True)
                                            bias_audit = {}
                                            hold_path = np.repeat(hold_q[None, :], 12, axis=0)
                                            held = run_guarded_motion(
                                                hold, tray, target, hold_path, grip=np.full(len(hold_path), -1.),
                                                check_hold=True, contact_audit=bias_audit,
                                                pivot_guide="cola_guide_right_dock")
                                            final_pose = np.linalg.solve(frame, measure_pose(target))
                                            static.update(
                                                status=held["status"], controller=held, hold_goal_rad=hold_q.tolist(),
                                                impulse_audit=bias_audit,
                                                measured_target_delta_slot_m=(
                                                    final_pose[:3, 3] - after_pose[:3, 3]).tolist(),
                                                measured_tilt_change_deg=(
                                                    tilt_degrees(final_pose[:3, :3])-tilt_degrees(after_pose[:3, :3])),
                                                grasp_confirmed_at_end=bool(as_array(
                                                    hold.env.agent.is_grasping(target)).item()))
                                            if hold.recorder is not None:
                                                hold.recorder.frame(hold.env, hold.samples, force=True)
                                if args.can_supported_step_pivot:
                                    from closure_tracking import audit_supported_step_track
                                    from finger_support import guide_turn_prefix, top_faces
                                    from held_cell_sweep import scene_primitives
                                    from local_righting import (
                                        audit_supported_turn_variants, continuous_turn_commands, preview_guide_unload)

                                    palette = np.asarray(tip_track["final"]["color_signature"])
                                    updated = audit_supported_step_track(
                                        out, frame, asset, endpoint, palette, step_samples, len(path))
                                    continuation = dict(post_step_observation=updated, motion_authorized=False,
                                                        synchronized_frames=step_samples)
                                    departing["supported_pivot_preview"] = continuation
                                    if updated["status"] != "post_step_pose_cross_checked":
                                        continuation["status"] = "post_step_visual_pose_unresolved"
                                    elif not bool(as_array(hold.env.agent.is_grasping(target)).item()):
                                        continuation["status"] = "post_step_grasp_not_confirmed"
                                    else:
                                        post_checker = SharedExitCheck(env, target, frame, frozen_file)
                                        scene = post_checker.scene
                                        up = np.asarray(updated["signed_axis_slot"])
                                        post = np.eye(4)
                                        post[:3, :3] = upright_to(up)
                                        post[:3, 3] = np.asarray(updated["center_slot_m"]) - model.z[-1] * .5 * up
                                        continuation["independent_axis_error_deg"] = float(np.rad2deg(np.arccos(
                                            np.clip(up @ after_pose[:3, 2], -1., 1.))))
                                        fixtures = scene_primitives(scene)
                                        turn = guide_turn_prefix(scene, post, model, fixtures)
                                        continuation.update(status=turn["status"], geometry=turn)
                                        endpoint_checks = updated["cross_check"]["direct_matches"]
                                        estimates = [(f"visual_anchor_{r['anchor_tick']}", r) for r in endpoint_checks
                                                     if r["status"] == "pair_matched"]
                                        estimates.append(("visual_incremental", updated["incremental"]["final"]))
                                        hypotheses = [("visual_consensus", post)]
                                        for label, estimate in estimates:
                                            direction = np.asarray(estimate["signed_axis_slot"])
                                            candidate = np.eye(4)
                                            candidate[:3, :3] = upright_to(direction)
                                            candidate[:3, 3] = (np.asarray(estimate["center_slot_m"])
                                                               - model.z[-1] * .5 * direction)
                                            hypotheses.append((label, candidate))
                                        palm_delta = np.linalg.solve(
                                            frame, palm.pose.sp.to_transformation_matrix() @ np.linalg.inv(before_palm) @ frame)
                                        hypotheses.append(("measured_palm_no_slip", palm_delta @ pose))
                                        for row in [] if args.execute_guide_unload else turn.get("trials", []):
                                            checks = []
                                            for sample in row.get("samples", []):
                                                if sample["angle_deg"] not in (3., 6.):
                                                    continue
                                                route = dict(status="geometry_path_found", waypoints=[
                                                    dict(phase="supported_turn", payload_pose_slot=sample["pose_slot"])])
                                                try:
                                                    arm = check_attached_righting(
                                                        post_checker, post, model, route, post_checker.start,
                                                        pivot_support=row["guide"])
                                                except Rejected as error:
                                                    arm = dict(status="arm_righting_rejected", detail=str(error))
                                                checked = dict(angle_deg=sample["angle_deg"], nominal_arm=arm)
                                                if arm["status"] == "arm_hover_preview_verified":
                                                    checked["same_joint_turn"] = audit_supported_turn_variants(
                                                        post_checker, model, arm["arm_paths"][0], hypotheses,
                                                        row["guide"], row["anchor_slot_m"])
                                                checks.append(checked)
                                            row["turn_variants"] = checks
                                        if args.execute_guide_unload:
                                            anchors = [r for r in turn.get("trials", []) if "anchor_slot_m" in r]
                                            if not anchors:
                                                continuation["guide_unload"] = dict(status="guide_anchor_unresolved")
                                            else:
                                                anchor = min(anchors, key=lambda r: abs(r["source_surface_gap_m"]))
                                                guide_label = anchor["guide"]
                                                normal, = (basis[:, 2] for label, _, basis, _ in
                                                           top_faces(fixtures, ("cola_guide_right_dock_",))
                                                           if label == guide_label)
                                                unload = preview_guide_unload(
                                                    post_checker, model, hypotheses, guide_label, anchor["anchor_slot_m"],
                                                    normal, path[-1])
                                                continuation["guide_unload"] = unload
                                                if unload["status"] == "guide_unload_verified":
                                                    commands = np.asarray(unload["arm_path"])
                                                    commands = np.vstack((commands, np.repeat(commands[-1:], 8, axis=0)))
                                                    impulse_audit = {}
                                                    at_start = np.linalg.solve(frame, measure_pose(target))
                                                    start_palm = palm.pose.sp.to_transformation_matrix().copy()
                                                    unload_samples = [dict(tick=0, file="after_separating_step_rgbd.npz",
                                                                           jaws_m=hold.joints_now()[11:13].tolist())]

                                                    def observe_unload(tick):
                                                        name = f"guide_unload_{tick:03}.npz"
                                                        capture(hold.env.get_obs(), out / name, include_right_head=True)
                                                        unload_samples.append(dict(
                                                            tick=tick, file=name, jaws_m=hold.joints_now()[11:13].tolist()))

                                                    if hold.recorder is not None:
                                                        hold.recorder.phase = "guarded_guide_unload"
                                                        hold.recorder.frame(hold.env, hold.samples, force=True)
                                                    move = run_guarded_motion(
                                                        hold, tray, target, commands, grip=np.full(len(commands), -1.),
                                                        check_hold=True, contact_audit=impulse_audit,
                                                        pivot_guide=guide_label.rsplit("_", 1)[0],
                                                        observe_step=observe_unload if args.execute_turn_after_unload else None)
                                                    at_end = np.linalg.solve(frame, measure_pose(target))
                                                    unload["execution"] = dict(
                                                        move=move, independent_impulse_audit=impulse_audit,
                                                        delta_slot_m=(at_end[:3, 3]-at_start[:3, 3]).tolist(),
                                                        signed_tilt_change_deg=(tilt_degrees(at_end[:3, :3])
                                                                                - tilt_degrees(at_start[:3, :3])),
                                                        held_at_end=bool(as_array(hold.env.agent.is_grasping(target)).item()),
                                                        final_contacts=audit_resting_contacts(hold, tray, target))
                                                    capture(hold.env.get_obs(), out / "after_guide_unload_rgbd.npz",
                                                            include_right_head=True)
                                                    if args.execute_turn_after_unload and move["status"] == "motion_reached":
                                                        unload["turn_after_unload"] = turn_after_guide_unload(
                                                            env, hold, tray, target, frame, out, frozen_file, asset, model,
                                                            palette, post, updated, start_palm, palm, unload_samples,
                                                            commands, impulse_audit,
                                                            moving_pivot=args.unloading_turn_relief,
                                                            outboard_relief=args.outboard_guide_relief,
                                                            prelift_before_turn=args.prelift_before_turn,
                                                            free_hold_after_lift=args.free_hold_after_lift,
                                                            home_depth_m=float(tip_track["tracked"][0]["center"][1]),
                                                            lateral=lateral, hold_lift_m=(
                                                                args.free_hold_lift_mm / 1000.
                                                                if args.free_hold_lift_mm is not None else None),
                                                            free_bank_preview=args.free_bank_preview,
                                                            free_turn_clearance=args.free_turn_clearance,
                                                            free_aisle_first=args.free_aisle_first,
                                                            free_coupled_egress=args.free_coupled_egress,
                                                            free_return_over_guide=args.free_return_over_guide,
                                                            free_return_yaw=args.free_return_yaw,
                                                            free_landing_band=args.free_landing_band,
                                                            free_support_region=args.free_support_region,
                                                            free_rim_landing=args.free_rim_landing,
                                                            free_opening_height=args.free_opening_height,
                                                            grasp_feedback_probe=args.can_grasp_feedback)
                                                        if args.can_grasp_feedback:
                                                            from cherry_feedback_probe import execute_feedback_probe

                                                            execute_feedback_probe(
                                                                env,hold,tray,target,frame,out,frozen_file,asset,model,palette,
                                                                unload["turn_after_unload"],
                                                                shared_closed["independent_finger_load"]["summary"],
                                                                shared_exit,lateral)
                                        if args.execute_supported_turn:
                                            qualified = [(row, trial) for row in turn.get("trials", [])
                                                         for trial in row.get("turn_variants", [])
                                                         if trial["angle_deg"] == 3.
                                                         and trial.get("same_joint_turn", {}).get("status")
                                                         == "same_turn_checked_across_poses"]
                                            execution = dict(status="no_cross_checked_three_degree_turn")
                                            continuation["guarded_turn"] = execution
                                            turn_path = None
                                            if qualified:
                                                row, trial = qualified[0]
                                                nominal = np.asarray(trial["nominal_arm"]["arm_paths"][0])
                                                measured = post_checker.start[post_checker.indices]
                                                if args.continuous_turn_handoff:
                                                    try:
                                                        commands, handoff = continuous_turn_commands(
                                                            path[-1], measured, nominal,
                                                            float(hold.env.control_timestep))
                                                        swept = audit_supported_turn_variants(
                                                            post_checker, model, commands, hypotheses,
                                                            row["guide"], row["anchor_slot_m"])
                                                        execution.update(status="continuous_handoff_sweep_rejected",
                                                                         handoff=handoff, handoff_sweep=swept)
                                                        if swept["status"] == "same_turn_checked_across_poses":
                                                            turn_path = commands
                                                    except Rejected as error:
                                                        execution.update(status="continuous_handoff_not_admitted",
                                                                         reason=str(error))
                                                else:
                                                    turn_path = np.vstack((measured, nominal))
                                            if turn_path is not None:
                                                turn_path = np.vstack((turn_path, np.repeat(turn_path[-1:], 8, axis=0)))
                                                impulse_audit = {}
                                                pivot_start = np.linalg.solve(frame, measure_pose(target))
                                                if hold.recorder is not None:
                                                    hold.recorder.phase = "guarded_supported_turn"
                                                    hold.recorder.frame(hold.env, hold.samples, force=True)
                                                guide = row["guide"].rsplit("_", 1)[0]
                                                move = run_guarded_motion(
                                                    hold, tray, target, turn_path, grip=np.full(len(turn_path), -1.),
                                                    check_hold=True, contact_audit=impulse_audit, pivot_guide=guide)
                                                pivot_end = np.linalg.solve(frame, measure_pose(target))
                                                start_tilt, end_tilt = (tilt_degrees(p[:3, :3])
                                                                        for p in (pivot_start, pivot_end))
                                                execution.update(
                                                    status=move["status"], commanded_turn_deg=3., move=move,
                                                    independent_audit=dict(
                                                        tilt_before_deg=start_tilt, tilt_after_deg=end_tilt,
                                                        improvement_deg=start_tilt-end_tilt,
                                                        translation_slot_m=(pivot_end[:3, 3]-pivot_start[:3, 3]).tolist(),
                                                        **impulse_audit),
                                                    final_contacts=audit_resting_contacts(hold, tray, target),
                                                    grasp_confirmed_at_end=bool(as_array(
                                                        hold.env.agent.is_grasping(target)).item()))
                                                capture(hold.env.get_obs(), out / "after_supported_turn_rgbd.npz",
                                                        include_right_head=True)
                                                if hold.recorder is not None:
                                                    hold.recorder.frame(hold.env, hold.samples, force=True)
                if shared_closed["status"] == "grasp_confirmed_without_lift":
                    from post_close import refit_held_can
                    from shared_exit import verify_held_route

                    hypotheses = [r["slot_pose"] for r in shared_exit["hypotheses"]]
                    if args.can_tip_track:
                        from post_close import refit_signed_held_can

                        try:
                            signed = refit_signed_held_can(out, frame, asset, tip_track)
                        except Rejected as error:
                            signed = dict(status="signed_held_unresolved", reason=str(error))
                        if signed.get("signed_axis_slot") is not None:
                            oracle_axis = shared_closed["independent_closure_axes"]["after_axis_slot"]
                            signed["independent_axis_error_deg"] = float(np.rad2deg(np.arccos(np.clip(
                                np.asarray(signed["signed_axis_slot"]) @ oracle_axis, -1., 1.))))
                        shared_closed["signed_tip_held_refit"] = signed
                        if args.can_held_envelope:
                            from held_pose_envelope import audit_held_can_envelope

                            try:
                                shared_closed["held_pose_envelope"] = audit_held_can_envelope(
                                    env, target, frame, frozen_file, asset, out, tip_track, shared_closed,
                                    endpoint=endpoint)
                            except (Rejected, ValueError, RuntimeError, TypeError) as error:
                                shared_closed["held_pose_envelope"] = dict(
                                    status="held_envelope_not_evaluated", reason=str(error), motion_authorized=False)
                    refit = refit_held_can(out, frame, asset, hypotheses)
                    if args.shared_geometry_refit and refit["status"] != "two_pose_refit":
                        from grasp_visibility import GraspVisibility
                        from radial_pose import RadialProfile
                        from shared_exit import SharedExitCheck

                        shared_closed["baseline_held_rgbd_refit"] = refit
                        half = RadialProfile.from_glb(asset).z[-1] / 2.
                        pose = np.asarray(hypotheses[1])
                        middle = pose[:3, 3] + half * pose[:3, 2]
                        try:
                            visibility = GraspVisibility(SharedExitCheck(env, target, frame, frozen_file), asset)
                            refit = refit_held_can(out, frame, asset, hypotheses,
                                                   reject_occluders=visibility.live_occluder_filter(middle),
                                                   synchronized_depth=args.shared_temporal_refit)
                        except Rejected as err:
                            refit = dict(status="held_observation_insufficient", reason=str(err))
                    if args.shared_held_head_scan and refit["status"] != "two_pose_refit":
                        head = observe_held_head(env, hold, tray, target, frame, frozen_file,
                                                 hypotheses, out)
                        shared_closed["baseline_held_rgbd_refit"] = refit
                        shared_closed["held_head_scan"] = head
                        if head["scans"]:
                            refit = refit_held_can(out, frame, asset, hypotheses, head["scans"])
                    shared_closed["held_rgbd_refit"] = refit
                    if refit["status"] == "two_pose_refit":
                        route = shared_exit["approach"]["predicted_extraction"]
                        shared_closed["held_route_preview"] = verify_held_route(
                            env, target, frame, frozen_file, refit["slot_poses"], route)
        if args.active_view_only and after["stable"] and prediction["status"] == "rejected":
            if (out / "visual_points.npz").is_file() and prediction.get("detail", "").startswith(("before:", "after:")):
                active_view = preview_recovery_views(env, hold, tray, target, frame, out,
                                                     sources / "frame_consistent_planner.py",
                                                     asset=asset if args.active_end_view else None)
                active_view["initial_visual_rejection"] = prediction["detail"]
                if active_view["scans"]:
                    with np.load(out / "visual_points.npz", allow_pickle=False) as points:
                        try:
                            fit = profile_plan(out, frame, points["before"], points["after"], "after",
                                               asset, profile["observed_campaign_lateral_offset_m"],
                                               active_view["scans"], before_views["scans"])
                            active_view.update(refit_status=fit["status"], refit=fit["fit"])
                            if fit["status"] == "planned":
                                r, t = fit["observed_object_transform"]
                                prediction.update(status=fit["status"], fit=fit["fit"], estimated_r=r.tolist(),
                                                  estimated_t=t.tolist(), home_center_slot_m=fit["home_center"].tolist(),
                                                  waypoints=[dict(stage=s, xyz=p.tolist(), basis=q.tolist())
                                                             for s, p, q in fit["waypoints"]])
                        except Rejected as error:
                            active_view.update(refit_status="rejected", refit_error=str(error),
                                               refit_hypotheses=getattr(error, "hypotheses", []))
        if prediction["status"] == "planned" and not (args.active_view_only or args.shared_exit_preview):
            from pregrasp_check import round_approaches, validate

            try:
                candidates = [prediction["waypoints"][0]]
                fit = prediction["fit"]
                admit_carry = None
                preview_frame = out / "after.npz"
                if fit.get("method") == "partial_catalog_surface_with_free_space":
                    a = fit["after"]
                    with np.load(out / "visual_points.npz", allow_pickle=False) as points:
                        grasp_args = (a["origin_m"], a["upright"], fit["radius_m"], fit["height_m"], points["after"])
                        if args.cola_visual_centered_grasp:
                            from visual_closure import cola_visual_grasp_candidates

                            candidates = list(cola_visual_grasp_candidates(*grasp_args))
                        else:
                            candidates = list(islice(round_approaches(*grasp_args), 42)) + candidates
                        if args.require_carry_preview:
                            np.savez_compressed(out / "preview_payload_surface.npz", points_slot_m=points["after"])
                elif args.cola_visual_centered_grasp:
                    candidates = []
                if args.require_carry_preview:
                    from carry_check import build_extraction

                    if args.close_view_preview and fit.get("method") == "partial_catalog_surface_with_free_space":
                        from close_refit import refine

                        look_route = validate(env, frame, candidates, sources / "frame_consistent_planner.py")
                        preview_look = preview_close_view(hold, tray, target, look_route, frame, out)
                        if preview_look["status"] != "close_view_verified":
                            raise Rejected("near RGB-D view and verified return not available")
                        preview_frame = out / "preview_near_rgbd.npz"
                        fit = refine(out, frame, fit, asset, preview_frame.name, out / "preview_payload_surface.npz")
                        view = fit["after"]
                        with np.load(out / "visual_points.npz", allow_pickle=False) as points:
                            candidates = list(islice(round_approaches(view["origin_m"], view["upright"],
                                                                     fit["radius_m"], fit["height_m"],
                                                                     points["after"]), 42))
                    resting_contacts = audit_resting_contacts(hold, tray, target)
                    gate_names = {row["other"] for row in resting_contacts if row["closed_gate"]}

                    def admit_carry(terminal_q):
                        try:
                            return build_extraction(
                                env, target, frame, fit, asset, sources / "frame_consistent_planner.py",
                                out / "preview_payload_surface.npz", preview_frame, gate_names,
                                virtual_grasp_q=terminal_q)
                        except (ValueError, RuntimeError) as error:
                            return dict(status="extraction_preview_error", detail=str(error))

                approach = validate(env, frame, candidates, sources / "frame_consistent_planner.py", admit_carry)
            except (ImportError, RuntimeError, ValueError) as error:
                approach = {"status": "preflight_error", "detail": f"{type(error).__name__}: {error}"}
            wants_grasp = args.execute_grasp or args.execute_extraction
            if (args.cola_visual_centered_grasp
                    and (approach.get("insertion") or {}).get("status") != "insertion_validated_without_execution"):
                approach = dict(approach, status="insertion_not_admitted")
            if (args.execute_observation or wants_grasp) and approach["status"] == "pregrasp_validated_without_execution":
                # Execute only the contact-free view. The planner has not admitted a grasp.
                if hold.recorder is not None:
                    hold.recorder.phase = "contact_free_approach"
                observed_approach = execute_observation(hold, tray, target, approach["arm_path"], out,
                                                        approach["chosen"], frame)
                if wants_grasp and observed_approach["status"] == "observation_pose_reached":
                    if args.cola_visual_centered_grasp:
                        executed_grasp = execute_centered_cola_grasp(
                            hold, tray, target, approach, frame, out, fit, asset, sources / "frame_consistent_planner.py")
                    else:
                        executed_grasp = execute_grasp(hold, tray, target, approach, frame, out,
                                                       audit_insertion_frames=args.cola_closure_phase_audit)
                    if args.cola_static_hold_control and executed_grasp["status"] == "grasp_confirmed_without_lift":
                        executed_grasp["static_hold_control"] = observe_cola_static_hold(
                            hold, tray, target, approach["insertion"]["arm_path"][-1], out)
                if args.cola_closure_phase_audit and executed_grasp and (
                        executed_grasp["status"] == "grasp_confirmed_without_lift"):
                    from close_refit import refine
                    from closure_roll_audit import closed_phase_report

                    fit = refine(out, frame, prediction["fit"], asset, "after_close_rgbd.npz")
                    cola_roll_audit = closed_phase_report(out, frame, fit, asset,
                                                          mid_insertion=executed_grasp["mid_insertion_rgbd"])
                if args.cola_micro_motion_audit and executed_grasp and (
                        executed_grasp["status"] == "grasp_confirmed_without_lift"):
                    from bottle_roll import estimate_texture_roll
                    from clearance_audit import scene_geometry
                    from close_refit import refine
                    from metric_depth_refit import robust_depth_refit
                    from micro_clearance import examine_micro_motion
                    from radial_pose import RadialProfile

                    fit = refine(out, frame, prediction["fit"], asset, "after_close_rgbd.npz")
                    metric = robust_depth_refit(out, frame, fit, asset, pixel_center=.5)
                    if metric["status"] == "mesh_depth_diagnostic_supported":
                        pose = np.asarray(metric["slot_pose"])
                        rgb = estimate_texture_roll(out, frame, asset, pose)
                        scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
                        resting_contacts = audit_resting_contacts(hold, tray, target)
                        gates = {r["other"] for r in resting_contacts if r["closed_gate"] and r["max_impulse"] > .0005}
                        model = RadialProfile.from_glb(asset)
                        micro_motion_audit = examine_micro_motion(scene, model, pose, rgb, gates)
                        micro_motion_audit["texture_best"] = rgb.get("best")
                        if args.cola_relative_gap:
                            from local_righting import (check_mobile_rim_arm, closed_escape_connector, mesh_clearance,
                                                        preview_translation_escape, probe_fixed_rim_righting,
                                                        probe_mobile_rim_righting)
                            from relative_clearance import inspect_relative_clearance

                            capture(hold.env.get_obs(), out / "relative_gap_rgbd.npz", include_right_head=True)
                            micro_motion_audit["same_frame_relative_gap"] = inspect_relative_clearance(
                                scene, frame, pose, model, rgb, out, gates)
                            if rgb.get("best") is not None:
                                oriented = pose.copy()
                                oriented[:3, :3] = pose[:3, :3] @ Rotation.from_euler(
                                    "z", rgb["best"]["degrees"], degrees=True).as_matrix()
                                micro_motion_audit["fixed_rim_righting"] = probe_fixed_rim_righting(
                                    scene, oriented, model, tray.width / 2, tray.dock_end - tray.stop_y)
                                if args.cola_micro_departure or args.cola_local_unload:
                                    nearby = {row["obstacle"] for row in micro_motion_audit["nearest"]
                                              if "food." in row["obstacle"] and row["distance_m"] is not None
                                              and row["distance_m"] < .06}
                                if args.cola_micro_departure:
                                    micro_motion_audit["physical_micro_departure"] = probe_cola_micro_departure(
                                        env, hold, tray, target, frame, oriented, sources,
                                        approach["insertion"]["arm_path"][-1], out, mesh_clearance(scene, nearby))
                                if args.cola_local_unload:
                                    gates = {name for name, _ in scene.obstacles if "cola_gate_" in name}
                                    micro_motion_audit["local_unload"] = probe_local_cola_unload(
                                        env, hold, tray, target, frame, oriented, model, sources,
                                        approach["insertion"]["arm_path"][-1], out,
                                        mesh_clearance(scene, gates), mesh_clearance(scene, nearby))
                                    if args.cola_observe_after_unload:
                                        micro_motion_audit["post_unload_observation"] = observe_cola_after_unload(
                                            env, target, frame, oriented, model, asset, fit, sources, out,
                                            micro_motion_audit["local_unload"])
                                if args.cola_mobile_rim:
                                    gate_labels = {name for name, _ in scene.obstacles if "cola_gate_" in name}
                                    neighbor_labels = {row["obstacle"] for row in micro_motion_audit["nearest"]
                                                       if "food." in row["obstacle"] and row["distance_m"] is not None
                                                       and row["distance_m"] < .06}
                                    gap = mesh_clearance(scene, gate_labels)
                                    neighbor_gap = mesh_clearance(scene, neighbor_labels)
                                    prefix = []
                                    turn_start = oriented
                                    biases = (12., -12., 22., -22.)
                                    if args.cola_clearance_entry:
                                        arm_start, connector = None, None
                                        try:
                                            if args.cola_arm_aware_entry:
                                                from shared_exit import SharedExitCheck

                                                entry_check = SharedExitCheck(env, target, frame,
                                                                              sources / "frame_consistent_planner.py")
                                                arm_start, connector = closed_escape_connector(
                                                    entry_check, oriented,
                                                    neighbor_gap=neighbor_gap if args.cola_entry_margin else None,
                                                    entry_gate_gap=gap if args.cola_protect_entry_gate else None,
                                                    preserve_neighbor=args.cola_protect_entry_neighbor)
                                            escape = preview_translation_escape(
                                                scene, oriented, gap, neighbor_gap,
                                                limit=(1800 if args.cola_arm_aware_entry else
                                                       4500 if args.cola_clearance_priority else
                                                       2000 if args.cola_coupled_entry else 900),
                                                payload_height=float(model.z[-1]) if args.cola_coupled_entry else None,
                                                clearance_priority=args.cola_clearance_priority,
                                                arm_step=connector, arm_start=arm_start)
                                        except Rejected as error:
                                            escape = dict(status="entry_arm_start_unresolved", reason=str(error))
                                        micro_motion_audit["translation_escape"] = escape
                                        biases = ()
                                        if escape["status"] in ("translation_clearance_found",
                                                                "coupled_escape_clearance_found"):
                                            prefix = escape["waypoints"]
                                            turn_start = np.asarray(prefix[-1])
                                            biases = (0., 12., -12.)
                                    trials = []
                                    for bias in biases:
                                        candidate = probe_mobile_rim_righting(
                                            scene, turn_start, model, tray.width / 2, tray.dock_end - tray.stop_y,
                                            max_descent_m=.090, gate_gap=gap, neighbor_gap=neighbor_gap,
                                            fine_start=True, entry_steps=4, heading_peak_deg=bias)
                                        candidate.update(heading_peak_deg=bias,
                                                         scoped_neighbor_geometry=sorted(neighbor_labels))
                                        arm = None
                                        if candidate["status"] == "nominal_upright_support":
                                            candidate["waypoints"] = prefix + candidate["waypoints"]
                                            if args.cola_arm_aware_entry:
                                                candidate["entry_arm_q"] = escape["entry_arm_q"]
                                            from shared_exit import SharedExitCheck

                                            checker = SharedExitCheck(env, target, frame,
                                                                      sources / "frame_consistent_planner.py")
                                            arm = check_mobile_rim_arm(checker, oriented, candidate, gate_gap=gap,
                                                                       neighbor_gap=neighbor_gap,
                                                                       timing_sweep=args.cola_timing_sweep)
                                        trials.append((candidate, arm))
                                        if arm and arm["status"] == "arm_hover_preview_verified":
                                            break

                                    def rank(trial):
                                        route, arm = trial
                                        turned = route["status"] in ("nominal_upright_support",
                                                                     "turn_completed_without_dock_candidate")
                                        return (bool(arm and arm["status"] == "arm_hover_preview_verified"),
                                                route["status"] == "nominal_upright_support", turned,
                                                route.get("angle_reached_deg", 0.))

                                    best, arm = max(trials, key=rank) if trials else (
                                        dict(status="turn_not_planned_without_translation_clearance"), None)
                                    micro_motion_audit["mobile_rim_righting"] = best
                                    micro_motion_audit["mobile_rim_arm"] = arm
                                    micro_motion_audit["heading_trials"] = [
                                        dict(route={k: v for k, v in route.items() if k != "waypoints"}, arm=arm_result)
                                        for route, arm_result in trials]
                                    if args.cola_execute_held_hover:
                                        micro_motion_audit["held_hover_trial"] = execute_cola_hover_trial(
                                            hold, tray, target, frame, arm, approach["insertion"]["arm_path"][-1], out)
                                    if args.cola_launch_trial:
                                        micro_motion_audit["launch_trial"] = execute_cola_launch_trial(
                                            env, hold, tray, target, frame, arm, oriented, sources,
                                            approach["insertion"]["arm_path"][-1], out, neighbor_gap,
                                            gate_gap=gap if args.cola_protect_entry_gate else None,
                                            verify_gate_separation=args.cola_verify_gate_separation,
                                            protect_neighbor=args.cola_protect_entry_neighbor,
                                            partial_entry=(escape.get("best_verified_prefix")
                                                           if args.cola_partial_departure else None))
                    else:
                        micro_motion_audit = dict(status="metric_fit_rejected", motion_authorized=False)
                if args.cola_rgb_roll_audit and executed_grasp and (
                        executed_grasp["status"] == "grasp_confirmed_without_lift"):
                    from bottle_roll import estimate_texture_roll
                    from close_refit import refine
                    from metric_depth_refit import robust_depth_refit

                    capture(hold.env.get_obs(), out / "cola_closed_three_cameras.npz", include_right_head=True)
                    fit = refine(out, frame, prediction["fit"], asset, "after_close_rgbd.npz")
                    metric = robust_depth_refit(out, frame, fit, asset, pixel_center=.5)
                    if metric["status"] != "mesh_depth_diagnostic_supported":
                        cola_roll_audit = dict(status="metric_fit_rejected", metric=metric)
                    else:
                        pose = np.asarray(metric["slot_pose"])
                        current = "cola_closed_three_cameras.npz"
                        baseline = estimate_texture_roll(out, frame, asset, pose, filenames=(current,))
                        poses = [pose]
                        for row in (baseline.get("best"), baseline.get("competing_peak")):
                            if row:
                                alternative = pose.copy()
                                alternative[:3, :3] = pose[:3, :3] @ Rotation.from_euler(
                                    "z", row["degrees"], degrees=True).as_matrix()
                                poses.append(alternative)
                        head = observe_held_head(env, hold, tray, target, frame,
                                                 sources / "frame_consistent_planner.py", poses, out)
                        views = [current, *head["scans"]]
                        final = estimate_texture_roll(out, frame, asset, pose, filenames=views,
                                                      head_only_after_first=True)
                        physical = np.linalg.solve(frame, measure_pose(target))
                        q = Rotation.from_matrix(pose[:3, :3].T @ physical[:3, :3]).as_quat()
                        independent_roll = (2 * np.rad2deg(np.arctan2(q[2], q[3])) + 180.) % 360. - 180.
                        cola_roll_audit = dict(status=final["status"], metric=metric, baseline=baseline,
                                               head_observation=head, texture=final,
                                               independent_roll_after_selection_deg=float(independent_roll),
                                               held_translation_executed=False)
                if args.cola_frame_audit and executed_grasp and (
                        executed_grasp["status"] == "grasp_confirmed_without_lift"):
                    from close_refit import refine
                    from metric_depth_refit import robust_depth_refit
                    from payload_geometry import visual_matrix
                    from scene_alignment_audit import audit_held_frames

                    frame_audit = audit_held_frames(env, target, asset, sources / "frame_consistent_planner.py",
                                                    reference_cameras)
                    fit = refine(out, frame, prediction["fit"], asset, "after_close_rgbd.npz")
                    new = robust_depth_refit(out, frame, fit, asset)
                    exact = np.linalg.solve(frame, np.asarray(frame_audit["actual_held_world_pose"]))
                    local_mid = [0., 0., .5 * fit["height_m"], 1.]
                    models = [visual_matrix(fit["after"]), np.asarray(new["slot_pose"])]
                    frame_audit["held_audit_center_errors_m"] = [
                        float(np.linalg.norm((pose - exact) @ local_mid)) for pose in models]
                    frame_audit["held_audit_base_offsets_m"] = [(pose[:3, 3] - exact[:3, 3]).tolist() for pose in models]
                    frame_audit["mesh_depth_fit"] = new
                if (args.execute_extraction or args.cola_pivot_preview) and executed_grasp and (
                        executed_grasp["status"] == "grasp_confirmed_without_lift"):
                    from carry_check import build_extraction
                    from close_refit import refine

                    try:
                        resting_contacts = audit_resting_contacts(hold, tray, target)
                        resting_gates = {row["other"] for row in resting_contacts if row["closed_gate"]}
                        payload_surface = out / "payload_surface.npz"
                        payload_fit = refine(out, frame, prediction["fit"], asset, "after_close_rgbd.npz",
                                             payload_surface)
                        calibrated_mesh = None
                        if args.cola_calibrated_pivot:
                            from metric_depth_refit import robust_depth_refit

                            calibrated_mesh = robust_depth_refit(out, frame, payload_fit, asset, pixel_center=.5)
                            payload_fit["calibrated_mesh_for_preview"] = calibrated_mesh
                        extraction_plan = build_extraction(env, target, frame, payload_fit, asset,
                                                           sources / "frame_consistent_planner.py",
                                                           payload_surface, out / "after_close_rgbd.npz",
                                                           resting_gates, cola_pivot_preview=args.cola_pivot_preview,
                                                           calibrated_mesh=calibrated_mesh)
                        if args.cola_pivot_preview and extraction_plan.get("prefix_trials"):
                            from clearance_audit import pivot_contact_audit, scene_geometry

                            scene = scene_geometry(env, target, frame, sources / "frame_consistent_planner.py")
                            center = np.asarray(extraction_plan["visual_start_center_slot_m"])
                            trials = extraction_plan["prefix_trials"]
                            extraction_plan["payload_only_independent_comparison"] = {
                                "observed": pivot_contact_audit(scene, np.asarray(extraction_plan["visual_start_pose_slot"]),
                                                                center, trials, resting_gates),
                                "simulator_not_used_for_planning": pivot_contact_audit(
                                    scene, np.linalg.solve(frame, measure_pose(target)), center, trials, resting_gates),
                            }
                            audit_pose = np.linalg.solve(frame, measure_pose(target))
                            midpoint = [0., 0., payload_fit["height_m"] / 2., 1.]
                            extraction_plan["post_plan_independent_center_error_m"] = float(np.linalg.norm(
                                (np.asarray(extraction_plan["visual_start_pose_slot"]) - audit_pose) @ midpoint))
                        if args.execute_extraction:
                            executed_extraction = execute_extraction(hold, tray, target, frame, extraction_plan, out)
                    except (ValueError, RuntimeError) as error:
                        executed_extraction = dict(status="extraction_preflight_error", detail=str(error))
        truth_rigid = np.linalg.solve(frame, after["last_pose"] @ np.linalg.inv(before["last_pose"]) @ frame)
        oracle = dict(raw_tilt_deg=tilt_degrees(frame[:3, :3].T @ after["last_pose"][:3, :3]),
                      target_up_axis_slot=(frame[:3, :3].T @ after["last_pose"][:3, 2]).tolist(),
                      stable=after["stable"], tail_translation_m=after["tail_translation_m"],
                      tail_rotation_deg=after["tail_rotation_deg"],
                      before_origin_slot_m=np.linalg.solve(frame, before["last_pose"])[:3, 3].tolist(),
                      after_origin_slot_m=np.linalg.solve(frame, after["last_pose"])[:3, 3].tolist())
        if prediction["status"] == "planned":
            r = np.asarray(prediction["estimated_r"])
            rot_error = Rotation.from_matrix(truth_rigid[:3, :3].T @ r).magnitude()
            center = np.asarray(prediction["home_center_slot_m"])
            truth_center = truth_rigid[:3, :3] @ center + truth_rigid[:3, 3]
            visual_center = r @ center + prediction["estimated_t"]
            oracle.update(pose_up_axis_error_deg=float(np.rad2deg(np.arccos(np.clip(
                              truth_rigid[:3, 2] @ r[:, 2], -1., 1.)))),
                          pose_center_error_m=float(np.linalg.norm(truth_center - visual_center)))
            if prediction["fit"].get("method") == "partial_catalog_surface_with_free_space":
                h = prediction["fit"]["height_m"]
                target = np.linalg.solve(frame, after["last_pose"] @ [0., 0., h / 2, 1.])[:3]
                oracle["catalog_center_error_m"] = float(np.linalg.norm(visual_center - target))
            else:
                oracle["pose_rotation_error_deg"] = float(np.rad2deg(rot_error))
        if impact is not None:
            hold.recorder.phase = "diagnostic_stop"
            hold.recorder.frame(hold.env, hold.samples, force=True)
        video = hold.recorder.finish() if hold.recorder is not None else None
        receipt = dict(case=args.case, station=station, hold=hold.report(), fixtures=tray.report(),
                       phase_frames=phase_frames,
                       recovery_video=video,
                       temporal_tip_track=tip_track,
                       bottom_contact_transition=toe_transfer,
                       lane_transfer_preflight=lane_transfer,
                       signed_righting_preflight=signed_righting,
                       neighbor_impact=impact.receipt() if impact is not None else None,
                       source_hashes=source_hashes, impulse=args.impulse,
                       arm_reference_held_during_disturbance=True,
                       before_rgbd=capture_before, after_rgbd=capture_after,
                       perception=prediction, pregrasp_check=approach, executed_observation=observed_approach,
                       executed_grasp=executed_grasp,
                       preview_look=preview_look,
                       active_view=active_view,
                       pre_disturbance_views=before_views,
                       shared_exit_preview=shared_exit,
                       shared_close_trial=shared_closed,
                       payload_fit=payload_fit, resting_contacts_audit=resting_contacts,
                       frame_audit=frame_audit,
                       cola_roll_audit=cola_roll_audit,
                       micro_motion_audit=micro_motion_audit,
                       extraction_plan=extraction_plan, executed_extraction=executed_extraction,
                       independent_simulation_audit=oracle)
        (out / "disturbance_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--fixture-sources", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--impulse", choices=IMPULSES, default="tip")
    parser.add_argument("--render-backend", default="cuda:1")
    parser.add_argument("--execute-observation", action="store_true")
    parser.add_argument("--execute-grasp", action="store_true")
    parser.add_argument("--cola-visual-centered-grasp", action="store_true")
    parser.add_argument("--execute-extraction", action="store_true")
    parser.add_argument("--require-carry-preview", action="store_true")
    parser.add_argument("--close-view-preview", action="store_true")
    parser.add_argument("--active-view-only", action="store_true")
    parser.add_argument("--active-end-view", action="store_true")
    parser.add_argument("--shared-exit-preview", action="store_true")
    parser.add_argument("--shared-narrow-jaw", action="store_true")
    parser.add_argument("--shared-overhead", action="store_true")
    parser.add_argument("--shared-oblique", action="store_true")
    parser.add_argument("--shared-axis-descent", action="store_true")
    parser.add_argument("--shared-reverse-entry", action="store_true")
    parser.add_argument("--shared-gate-bypass", action="store_true")
    parser.add_argument("--shared-high-clearance", action="store_true")
    parser.add_argument("--execute-shared-close", action="store_true")
    parser.add_argument("--shared-held-head-scan", action="store_true")
    parser.add_argument("--shared-visible-grasp", action="store_true")
    parser.add_argument("--shared-pitched-exit", action="store_true")
    parser.add_argument("--shared-record-video", action="store_true")
    parser.add_argument("--shared-geometry-refit", action="store_true")
    parser.add_argument("--shared-temporal-refit", action="store_true")
    parser.add_argument("--shared-textured-visibility", action="store_true")
    parser.add_argument("--audit-clearance", action="store_true")
    parser.add_argument("--audit-near-from", type=Path)
    parser.add_argument("--local-righting-probe", action="store_true")
    parser.add_argument("--local-arm-plan", type=Path)
    parser.add_argument("--local-yaw-search", action="store_true")
    parser.add_argument("--local-moving-turn", action="store_true")
    parser.add_argument("--local-landing-search", action="store_true")
    parser.add_argument("--local-middle-yaw", action="store_true")
    parser.add_argument("--local-raised-grip-probe", action="store_true")
    parser.add_argument("--local-supported-turn", action="store_true")
    parser.add_argument("--intermediate-support-probe", action="store_true")
    parser.add_argument("--upright-grip-reference", type=json.loads)
    parser.add_argument("--natural-tip-audit", action="store_true")
    parser.add_argument("--cola-pivot-preview", action="store_true")
    parser.add_argument("--cola-frame-audit", action="store_true")
    parser.add_argument("--cola-calibrated-pivot", action="store_true")
    parser.add_argument("--cola-rgb-roll-audit", action="store_true")
    parser.add_argument("--cola-closure-phase-audit", action="store_true")
    parser.add_argument("--cola-micro-motion-audit", action="store_true")
    parser.add_argument("--cola-relative-gap", action="store_true")
    parser.add_argument("--cola-mobile-rim", action="store_true")
    parser.add_argument("--cola-clearance-entry", action="store_true")
    parser.add_argument("--cola-coupled-entry", action="store_true")
    parser.add_argument("--cola-clearance-priority", action="store_true")
    parser.add_argument("--cola-arm-aware-entry", action="store_true")
    parser.add_argument("--cola-timing-sweep", action="store_true")
    parser.add_argument("--cola-entry-margin", action="store_true")
    parser.add_argument("--cola-execute-held-hover", action="store_true")
    parser.add_argument("--cola-static-hold-control", action="store_true")
    parser.add_argument("--cola-micro-departure", action="store_true")
    parser.add_argument("--cola-launch-trial", action="store_true")
    parser.add_argument("--cola-protect-entry-gate", action="store_true")
    parser.add_argument("--cola-verify-gate-separation", action="store_true")
    parser.add_argument("--cola-protect-entry-neighbor", action="store_true")
    parser.add_argument("--cola-partial-departure", action="store_true")
    parser.add_argument("--cola-local-unload", action="store_true")
    parser.add_argument("--cola-observe-after-unload", action="store_true")
    parser.add_argument("--original-case-evidence", action="store_true")
    parser.add_argument("--can-tip-track", action="store_true")
    parser.add_argument("--can-held-envelope", action="store_true")
    parser.add_argument("--can-closure-trace", action="store_true")
    parser.add_argument("--can-held-cell-audit", action="store_true")
    parser.add_argument("--can-recenter-grasp", action="store_true")
    parser.add_argument("--can-upper-grasp", action="store_true")
    parser.add_argument("--can-upper-inboard", action="store_true")
    parser.add_argument("--can-jaw-axis-only", action="store_true")
    parser.add_argument("--can-jaw-axis-fraction", type=float, default=1.)
    parser.add_argument("--can-toe-transfer", action="store_true")
    parser.add_argument("--can-lane-transfer", action="store_true")
    parser.add_argument("--can-signed-righting", action="store_true")
    parser.add_argument("--can-held-righting", action="store_true")
    parser.add_argument("--can-separating-step", action="store_true")
    parser.add_argument("--execute-separating-step", action="store_true")
    parser.add_argument("--modeled-start-overlap-mm", type=float, choices=(.5, 1.5), default=.5)
    parser.add_argument("--can-supported-step-pivot", action="store_true")
    parser.add_argument("--execute-supported-turn", action="store_true")
    parser.add_argument("--probe-static-guide-hold", action="store_true")
    parser.add_argument("--continuous-turn-handoff", action="store_true")
    parser.add_argument("--execute-guide-unload", action="store_true")
    parser.add_argument("--execute-turn-after-unload", action="store_true")
    parser.add_argument("--unloading-turn-relief", action="store_true")
    parser.add_argument("--outboard-guide-relief", action="store_true")
    parser.add_argument("--prelift-before-turn", action="store_true")
    parser.add_argument("--free-hold-after-lift", action="store_true")
    parser.add_argument("--free-hold-lift-mm", type=float, choices=(2.5, 4.))
    parser.add_argument("--free-bank-preview", action="store_true")
    parser.add_argument("--free-turn-clearance", action="store_true")
    parser.add_argument("--can-grasp-feedback", action="store_true")
    parser.add_argument("--free-aisle-first", action="store_true")
    parser.add_argument("--free-coupled-egress", action="store_true")
    parser.add_argument("--free-return-over-guide", action="store_true")
    parser.add_argument("--free-return-yaw", action="store_true")
    parser.add_argument("--free-landing-band", action="store_true")
    parser.add_argument("--free-support-region", action="store_true")
    parser.add_argument("--free-rim-landing", action="store_true")
    parser.add_argument("--free-opening-height", action="store_true")
    args = parser.parse_args()
    if args.can_tip_track and ((args.case, args.impulse) != ("CherrySodaCan", "can_side_tip")
            or any((args.execute_observation, args.execute_grasp, args.execute_extraction,
                    args.local_righting_probe, args.active_view_only, args.audit_clearance))):
        parser.error("can tip tracking is limited to the original can case and guarded shared closure")
    if args.can_held_envelope and not (args.can_tip_track and args.execute_shared_close):
        parser.error("held-envelope audit requires the same-trial visual sequence and guarded closure")
    if args.can_closure_trace and not (args.can_tip_track and args.execute_shared_close):
        parser.error("closure tracking requires the same-trial visual sequence and guarded closure")
    if args.can_held_righting and not (args.can_tip_track and args.can_closure_trace and args.execute_shared_close):
        parser.error("held-righting preview requires the same-trial verified closure and RGB-D track")
    if args.can_separating_step and not args.can_held_righting:
        parser.error("separating step requires a verified closed-grasp RGB-D endpoint")
    if args.execute_separating_step and not args.can_separating_step:
        parser.error("separating-step execution requires the bounded prerelease checks")
    if args.modeled_start_overlap_mm != .5 and not args.can_separating_step:
        parser.error("modeled overlap bound is only for the separating-step visual hypotheses")
    if args.can_supported_step_pivot and not args.execute_separating_step:
        parser.error("supported-pivot preview requires the guarded step and a fresh held RGB-D capture")
    if args.execute_supported_turn and not args.can_supported_step_pivot:
        parser.error("supported-turn execution requires the cross-checked supported-pivot preview")
    if args.probe_static_guide_hold and (not args.execute_separating_step or args.can_supported_step_pivot):
        parser.error("static guide hold is a separate no-turn control after the guarded step")
    if args.continuous_turn_handoff and not args.execute_supported_turn:
        parser.error("continuous turn handoff applies only to guarded supported-turn execution")
    if args.execute_guide_unload and (not args.can_supported_step_pivot or args.execute_supported_turn):
        parser.error("guide unload requires supported-pivot calibration and excludes the direct turn")
    if args.execute_turn_after_unload and not args.execute_guide_unload:
        parser.error("post-unload turn requires the guarded guide unload and new RGB-D")
    if args.unloading_turn_relief and not args.execute_turn_after_unload:
        parser.error("moving-pivot relief is limited to the guarded post-unload turn")
    if args.outboard_guide_relief and not args.unloading_turn_relief:
        parser.error("outboard relief requires the guarded moving-pivot trial")
    if args.prelift_before_turn and not args.execute_turn_after_unload:
        parser.error("the separate lead lift is limited to the guarded post-unload turn")
    if args.free_hold_after_lift and not args.prelift_before_turn:
        parser.error("guide exit hold requires the separately verified lead lift and sends no turn")
    if args.free_hold_lift_mm is not None and not args.free_hold_after_lift:
        parser.error("a fixed lift height is only for comparing the lift-and-hold controls")
    if args.free_bank_preview and not args.free_hold_after_lift:
        parser.error("pose-bank sweep needs verified guide separation and new RGB-D")
    if args.can_grasp_feedback and ((args.case,args.impulse)!=("CherrySodaCan","can_side_tip")
            or not (args.execute_shared_close and args.execute_turn_after_unload and args.free_bank_preview)
            or args.execute_supported_turn):
        parser.error("grasp feedback needs the archived can's guarded lift route, without another turn")
    if args.free_turn_clearance and not args.free_bank_preview:
        parser.error("free-turn clearance search needs the stable-hold pose bank and checks only")
    if args.free_aisle_first and not args.free_turn_clearance:
        parser.error("aisle-first routes are only available in the free-turn clearance preview")
    if args.free_coupled_egress and not args.free_aisle_first:
        parser.error("coupled egress needs an aisle-first clearance preview")
    if args.free_return_over_guide and not args.free_coupled_egress:
        parser.error("over-guide return needs the coupled egress preview")
    if args.free_return_yaw and not args.free_return_over_guide:
        parser.error("return yaw screening needs the raised return preview")
    if args.free_landing_band and not args.free_return_yaw:
        parser.error("campaign landing-band search needs the terminal yaw screen")
    if args.free_support_region and (not args.free_return_yaw or args.free_landing_band):
        parser.error("physical support-region search needs the terminal yaw screen and its own mode")
    if args.free_rim_landing and not args.free_support_region:
        parser.error("rim landing needs verified dock footprints")
    if args.free_opening_height and (not args.free_support_region or args.free_rim_landing):
        parser.error("jaw opening height needs a separate upright dock footprint preview")
    if args.can_held_cell_audit and not (args.can_held_envelope and args.can_closure_trace):
        parser.error("cell sweep requires the held envelope and synchronized closure trace")
    if args.can_recenter_grasp and not (args.can_tip_track and args.execute_shared_close and args.can_closure_trace):
        parser.error("can grasp centering requires the original scene and a guarded, recorded closure")
    if args.can_upper_grasp and not (args.can_tip_track and args.shared_pitched_exit):
        parser.error("upper grip needs the original signed RGB-D track and guarded pitched route")
    if args.can_upper_inboard and not args.can_upper_grasp:
        parser.error("the inboard palm option needs a signed upper grip")
    if args.can_jaw_axis_only and not (args.can_recenter_grasp and args.shared_pitched_exit):
        parser.error("jaw-only centering requires the calibrated pitched grasp option")
    if not 0. < args.can_jaw_axis_fraction <= 1. or (args.can_jaw_axis_fraction != 1. and not args.can_jaw_axis_only):
        parser.error("partial jaw correction requires jaw-only centering and a fraction in (0, 1]")
    if (args.can_toe_transfer or args.can_lane_transfer or args.can_signed_righting) and (
            not args.can_tip_track or args.shared_exit_preview or args.execute_shared_close):
        parser.error("transfer audits are stationary geometry checks in the original can case")
    if args.original_case_evidence and ((args.case, args.impulse) not in {
            ("cola", "side_tip"), ("CherrySodaCan", "can_side_tip")} or args.execute_extraction):
        parser.error("original-case evidence is limited to the two original cases without extraction")
    if args.cola_visual_centered_grasp and (
            (args.case, args.impulse) != ("cola", "side_tip") or not args.execute_grasp
            or any((args.execute_extraction, args.require_carry_preview, args.cola_static_hold_control,
                    args.cola_closure_phase_audit, args.cola_micro_motion_audit, args.cola_pivot_preview,
                    args.cola_frame_audit, args.cola_rgb_roll_audit, args.active_view_only, args.shared_exit_preview))):
        parser.error("visual centered cola grasp requires the original side-tip case and ends after closure")
    if args.execute_shared_close and not (args.shared_exit_preview and args.shared_high_clearance):
        parser.error("shared closure requires the same-trial, high-clearance two-pose preview")
    if args.shared_held_head_scan and not args.execute_shared_close:
        parser.error("held head scan requires the guarded shared closure in this trial")
    if args.shared_geometry_refit and (not args.execute_shared_close or args.shared_held_head_scan):
        parser.error("geometry refit requires the guarded closure and co-temporal fixed cameras")
    if args.shared_temporal_refit and not args.shared_geometry_refit:
        parser.error("live temporal refit also requires the co-temporal geometry gate")
    if args.shared_textured_visibility and (
            not args.shared_exit_preview or not args.shared_pitched_exit or args.execute_shared_close):
        parser.error("textured visibility is a dry-run check of the pitched can grasp")
    if args.shared_record_video and not args.shared_exit_preview:
        parser.error("shared video recording requires the simulator's shared exit trial")
    if args.local_righting_probe and any((args.active_view_only, args.audit_clearance, args.shared_exit_preview,
                                         args.execute_observation, args.execute_grasp, args.execute_extraction,
                                         args.require_carry_preview, args.close_view_preview)):
        parser.error("local righting preview only checks catalog geometry")
    if args.local_arm_plan and not (args.local_righting_probe and args.case == "CherrySodaCan"):
        parser.error("local arm preview requires the matching archived can righting case")
    if args.local_raised_grip_probe and (
            not args.local_righting_probe or args.case != "CherrySodaCan" or args.local_arm_plan):
        parser.error("raised grip endpoints require the dry-run can righting probe without an archived grip")
    if args.intermediate_support_probe and (args.case != "CherrySodaCan" or any(
            (args.local_righting_probe, args.active_view_only, args.audit_clearance, args.shared_exit_preview,
             args.execute_observation, args.execute_grasp, args.execute_extraction,
             args.require_carry_preview, args.close_view_preview))):
        parser.error("intermediate support is a separate simulation-only can diagnostic")
    if args.upright_grip_reference is not None and (not args.local_righting_probe or args.case != "CherrySodaCan"
                                                   or args.local_arm_plan or args.local_raised_grip_probe):
        parser.error("upright reference requires a standalone static can righting probe")
    if args.natural_tip_audit and (args.case != "CherrySodaCan"
            or args.impulse not in ("can_outward_left", "can_outward_right")
            or any((args.local_righting_probe, args.intermediate_support_probe, args.active_view_only,
                    args.audit_clearance, args.shared_exit_preview, args.execute_observation, args.execute_grasp,
                    args.execute_extraction, args.require_carry_preview, args.close_view_preview))):
        parser.error("natural tip audit is a disturbance-only development trial")
    if args.cola_pivot_preview and (args.case != "cola" or args.impulse != "side_tip" or not args.execute_grasp
                                   or args.execute_extraction or args.require_carry_preview):
        parser.error("cola pivot preview uses the original guarded closure and never actuates held movement")
    if args.cola_frame_audit and (args.case != "cola" or args.impulse != "side_tip" or not args.execute_grasp
                                 or args.execute_extraction or args.cola_pivot_preview or args.require_carry_preview):
        parser.error("cola frame audit only replays the original guarded closure")
    if args.cola_calibrated_pivot and not args.cola_pivot_preview:
        parser.error("calibrated cola pose is only used by the static pivot preview")
    if args.cola_rgb_roll_audit and (args.case != "cola" or args.impulse != "side_tip" or not args.execute_grasp
                                   or args.execute_extraction or args.cola_pivot_preview or args.cola_frame_audit):
        parser.error("cola texture audit may only move the head after a guarded closure")
    if args.cola_closure_phase_audit and (args.case != "cola" or args.impulse != "side_tip"
            or not args.execute_grasp or args.execute_extraction or args.cola_pivot_preview
            or args.cola_frame_audit or args.cola_rgb_roll_audit):
        parser.error("closure phase audit is a standalone guarded grasp with synchronized images")
    if args.cola_micro_motion_audit and (args.case != "cola" or args.impulse != "side_tip"
            or not args.execute_grasp or args.execute_extraction or args.cola_pivot_preview
            or args.cola_frame_audit or args.cola_rgb_roll_audit or args.cola_closure_phase_audit):
        parser.error("micro motion audit is a static clearance check after the guarded cola closure")
    if args.cola_relative_gap and not args.cola_micro_motion_audit:
        parser.error("relative gap audit requires the simultaneous held micro-motion baseline")
    if args.cola_mobile_rim and not args.cola_relative_gap:
        parser.error("the mobile pivot is a preview requiring the calibrated relative-gap audit")
    if args.cola_clearance_entry and not args.cola_mobile_rim:
        parser.error("the translation search needs the existing mobile pivot preview")
    if args.cola_coupled_entry and not args.cola_clearance_entry:
        parser.error("the coupled entry needs the clearance-prefix preview")
    if args.cola_clearance_priority and not args.cola_coupled_entry:
        parser.error("clearance priority needs the coupled entry preview")
    if args.cola_arm_aware_entry and not args.cola_clearance_priority:
        parser.error("arm-aware entry needs the coupled clearance-priority preview")
    if args.cola_timing_sweep and not args.cola_arm_aware_entry:
        parser.error("longer timing sweep needs the arm-aware entry preview")
    if args.cola_entry_margin and not args.cola_timing_sweep:
        parser.error("entry margin search needs the complete retimed trajectory audit")
    if args.cola_execute_held_hover and (not args.cola_entry_margin or args.execute_extraction):
        parser.error("the simulation hover run requires the fresh margin audit and must not enter extraction")
    if args.cola_launch_trial and (not args.cola_entry_margin or args.cola_execute_held_hover
                                  or args.execute_extraction):
        parser.error("the bounded launch trial needs the whole-path preview and no subsequent motion")
    if args.cola_protect_entry_gate and not args.cola_entry_margin:
        parser.error("preserving the rear gate clearance needs the arm-aware neighbor margin search")
    if args.cola_verify_gate_separation and not (args.cola_protect_entry_gate and args.cola_launch_trial):
        parser.error("physical gate separation evidence is only for the verified rear-gate launch trial")
    if args.cola_protect_entry_neighbor and not args.cola_verify_gate_separation:
        parser.error("relative neighbor improvement needs the witnessed two-obstacle launch")
    if args.cola_partial_departure and not args.cola_protect_entry_neighbor:
        parser.error("partial departure requires the dual-clearance short launch")
    if args.cola_local_unload and (not args.cola_relative_gap or args.cola_mobile_rim or args.execute_extraction
                                 or args.cola_micro_departure or args.cola_static_hold_control):
        parser.error("local unload is a separate bounded launch from the fresh observed closure")
    if args.cola_observe_after_unload and not args.cola_local_unload:
        parser.error("post-unload observation requires the bounded local unload")
    if args.cola_static_hold_control and (
            args.case != "cola" or args.impulse != "side_tip" or not args.execute_grasp
            or args.execute_extraction or args.cola_mobile_rim or args.cola_execute_held_hover
            or args.cola_micro_departure):
        parser.error("static hold control needs the original Cola closure alone")
    if args.cola_micro_departure and (not args.cola_relative_gap or args.cola_mobile_rim or args.execute_extraction):
        parser.error("physical micro departure requires a fresh relative fit and no subsequent motion")
    if (args.local_yaw_search or args.local_moving_turn or args.local_landing_search
            or args.local_middle_yaw or args.local_supported_turn) and not args.local_arm_plan:
        parser.error("local yaw search requires the same archived grasp for arm preview")
    if args.active_end_view and not args.active_view_only:
        parser.error("--active-end-view requires --active-view-only")
    if (args.shared_narrow_jaw or args.shared_overhead or args.shared_oblique
            or args.shared_axis_descent or args.shared_reverse_entry
            or args.shared_gate_bypass or args.shared_high_clearance
            or args.shared_visible_grasp or args.shared_pitched_exit) and not args.shared_exit_preview:
        parser.error("shared grasp variants require --shared-exit-preview")
    if args.shared_exit_preview and (args.case != "CherrySodaCan" or any(
            (args.active_view_only, args.execute_observation, args.execute_grasp, args.execute_extraction,
             args.require_carry_preview, args.close_view_preview, args.audit_clearance))):
        parser.error("shared exit preview is a dry-run only for the archived can case")
    if args.active_view_only and any((args.execute_observation, args.execute_grasp, args.execute_extraction,
                                      args.require_carry_preview, args.close_view_preview, args.audit_clearance)):
        parser.error("active view test never executes a grasp or carry")
    if args.audit_clearance and any((args.execute_observation, args.execute_grasp, args.execute_extraction,
                                     args.require_carry_preview, args.close_view_preview)):
        parser.error("static clearance audit cannot be combined with arm execution or grasp previews")
    if args.audit_near_from and not args.audit_clearance:
        parser.error("--audit-near-from requires --audit-clearance")
    run(args)
