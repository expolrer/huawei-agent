"""Measure front-to-back picks without resetting the shelf or moving the base."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from depth_grasp_support_geometry import upright_angles
from diagnose_depth_grasp_arrival import (find_plan, planner_for, retracted_arm, select_setup,
                                          training_tuck, transformed_setup)
from diagnose_depth_grasp_corridor import rollout_repair
from diagnose_depth_grasp_drift import install_trace
from diagnose_depth_grasp_matched import GuardedTrajectory
from evaluate_depth_grasp_dit import build_manifest
from train_depth_grasp_phase_bc import digest, read_cohort
from verify_depth_grasp_lane_evidence import rotation_deg


MAX_FUTURE_SHIFT_M = .002
MAX_FUTURE_ROTATION_DEG = 2.
MAX_BASE_ROTATION_DEG = 1.
REFERENCE_IDS = (17, 37, 42)
COMMON_STATIONS = {2: (0., .12, -.008, False), 3: (0., .07, -.008, True), 4: (0., .07, -.008, True)}


def actor_pose(actor):
    pose = actor.pose.sp
    return np.asarray(pose.p, dtype=float).copy(), np.asarray(pose.q, dtype=float).copy()


def pose_delta(reference, actual):
    p, q = reference
    dp, dq = actual
    delta=dp-p
    if not np.isfinite(delta).all():
        raise ValueError("Cannot verify a nonfinite pose")
    return float(np.linalg.norm(delta)), rotation_deg(q,dq)


class FutureRows:
    def __init__(self, objects, lane):
        self.objects = objects
        self.reference = {j["actor"]: actor_pose(objects[j["actor"]]) for j in lane}
        self.pending = []
        self.peaks = {}

    def watch_after(self, lane, index):
        self.pending = [j["actor"] for j in lane[index + 1:]]
        self.peaks = {name: [0., 0.] for name in self.pending}

    def check(self, enforce=True):
        for name in self.pending:
            shift, rotation = pose_delta(self.reference[name], actor_pose(self.objects[name]))
            peak = self.peaks[name]
            peak[0] = max(shift, peak[0])
            peak[1] = max(rotation, peak[1])
            if enforce and (shift > MAX_FUTURE_SHIFT_M or rotation > MAX_FUTURE_ROTATION_DEG):
                raise sim.Rejected(
                    f"Future row disturbed before its pick: {name}, {1000*shift:.3f} mm, {rotation:.3f} deg")


def live_actors(env, job, shelf, body, arrival):
    b = env.unwrapped
    target = b.actors["products"][job["actor"]]
    frame = sim.transform(shelf.pose)
    target_local = np.linalg.solve(frame, sim.transform(target.pose))
    front = float(np.min((sim.cloud(shelf) - frame[:3, 3]) @ frame[:3, 1]))
    slot = np.eye(4)
    slot[:3, 3] = [target_local[0, 3], front, target_local[2, 3]]
    b.scene.update_render()
    obs = b.get_obs()
    return obs, target, shelf, frame @ slot, body, arrival, job


def pick_start_fingerprint(env, actors, future, pending):
    """Bind a comparison to the actual observation and state before either policy moves."""
    obs, _, _, slot, _, _, _ = actors
    b=env.unwrapped
    state=sim.collect.arm_state(b,sim.collect.arm_joint_names(b))
    sensors={}
    for camera in (sim.collect.HEAD_CAMERA,sim.collect.WRIST_CAMERA):
        for channel in ("depth","segmentation"):
            v=sim.collect.as_numpy(obs["sensor_data"][camera][channel])
            sensors[f"{camera}:{channel}"]=hashlib.sha256(v.tobytes()).hexdigest()
    return dict(sensors=sensors,arm=state.tolist(),body=sim.collect.fixed_body_state(b).tolist(),
                slot=slot.tolist(),stock={j["actor"]:[p.tolist(),q.tolist()]
                    for j in pending for p,q in [actor_pose(future.objects[j["actor"]])]})


def next_plan(env,actors,policy,origin,audit,retime_budget,close_clearance_m,roll_rescue=False,endpoint_probe=None):
    obs, target, shelf, slot, body, arrival, job = actors
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.origin = origin.copy()
        cap.strict_preparation = True
        cap.register_rear(job)
        planner = planner_for(env)
        points = sim.cloud(target)
        g = 1. if roll_rescue else sim.aperture_for(points, np.cross(cap.inward,[0.,0.,1.]))
        audit["opening_check"] = sim.check_opening_clearance(cap, planner, g)
        if audit["opening_check"] is not None:
            raise sim.Rejected("Unsafe opening before next row: " + str(audit["opening_check"]))
        q = sim.collect.arm_state(cap.unwrapped, cap.joint_names)[:7]
        for _ in range(15):
            cap.tick(q, g)
        if endpoint_probe is not None:
            audit["endpoint_probe"] = endpoint_probe(cap,planner,sim.cloud(target))
            raise sim.Rejected("Diagnostic stopped before executing any third-row approach")
        roll_options={"roll_rescue":True} if roll_rescue else {}
        learned, endpoint, entry, insertion = find_plan(
            cap, planner, policy, sim.cloud(target), audit, target_aware=True, high_entry=True,
            retime_budget=retime_budget,close_clearance_m=close_clearance_m,**roll_options)
        return ((cap.obs, target, shelf, slot, body, arrival, job),
                (g, learned, endpoint, entry, insertion), audit)


def prepare_collection_sequence(env, first, ref, scene, tucked, use_common_station, station=None):
    audit = dict(setup="collection_nominal", accepted=False)
    prep_job = first
    if use_common_station:
        audit["setup"] = COMMON_STATIONS[first["level"]] if station is None else station
        ref, prep_job = transformed_setup(env, ref, first, audit["setup"], tucked)
    obs, target, shelf, slot, body, arrival = sim.prepare_exposed_slot(env, prep_job, ref, scene, settle_steps=0)
    origin = sim.collect.fixed_body_state(env.unwrapped)
    if use_common_station:
        with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
            planner = planner_for(env)
            opening = sim.aperture_for(sim.cloud(target), np.cross(cap.inward, [0.,0.,1.]))
            audit["opening_check"] = sim.check_opening_clearance(cap,planner,opening)
            if audit["opening_check"] is not None:
                signal.alarm(18)
                try:
                    if not retracted_arm(cap,planner,opening,audit):
                        raise sim.Rejected("Common station has no verified retracted opening pose")
                finally:
                    signal.alarm(0)
    return (obs, target, shelf, slot, body, arrival, first), origin, audit


def nominal_idle_control(env, lane, ref, scene):
    first = lane[0]
    obs, target, shelf, slot, body, _ = sim.prepare_exposed_slot(env, first, ref, scene, settle_steps=0)
    future = FutureRows(env.unwrapped.actors["products"], lane)
    future.watch_after(lane, 0)

    class IdleCapture(sim.Capture):
        def monitor(self):
            super().monitor()
            future.check(enforce=False)

    with IdleCapture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.strict_preparation = True
        cap.register_rear(first)
        stationary = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
        grip = float(np.clip((stationary[7]-.02)/.03, -1., 1.))
        samples, error = [], None
        try:
            for _ in range(12):
                cap.tick(stationary[:7], grip)
                state = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
                samples.append(dict(pose_peaks_m_deg={k: v.copy() for k,v in future.peaks.items()},
                                    arm_error_rad=float(np.max(np.abs(state[:7]-stationary[:7]))),
                                    finger_error_m=float(abs(state[7]-stationary[7]))))
        except sim.Rejected as e:
            error = str(e)
    return dict(protocol="nominal_idle_without_opening_or_grasp", samples=samples, error=error,
                forbidden_contacts=sorted(cap.contacts), max_base_drift_m=cap.max_base_drift,
                max_lift_drift_m=cap.max_lift_drift)


def await_stable_stock(env, lane, actors, origin, evidence):
    obs, target, shelf, slot, body, arrival, first = actors
    future = FutureRows(env.unwrapped.actors["products"], lane)
    future.watch_after(lane, -1)
    recent = deque(maxlen=21)
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.origin = origin.copy()
        cap.strict_preparation = True
        cap.register_rear(first)
        arm = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
        grip = float(np.clip((arm[7]-.02)/.03, -1., 1.))
        for i in range(160):
            cap.tick(arm[:7], grip)
            future.check(enforce=False)
            evidence.update(steps=i+1, pose_peaks_m_deg=future.peaks)
            if any(shift > .005 or rotation > 12. for shift,rotation in future.peaks.values()):
                raise sim.Rejected("Uncommanded stock movement exceeded pre-pick scene tolerance")
            current = {name: actor_pose(future.objects[name]) for name in future.pending}
            recent.append(current)
            if len(recent) != recent.maxlen:
                continue
            deltas = [pose_delta(past[name], current[name]) for name in current for past in recent]
            worst = [max(d[k] for d in deltas) for k in (0,1)]
            evidence["last_20_step_peak_m_deg"] = worst
            if worst[0] <= .00035 and worst[1] <= .35:
                evidence["stable"] = True
                break
        else:
            raise sim.Rejected("Stock did not settle before the first pick")
    return live_actors(env, first, shelf, body, arrival)


class StockContacts:
    def __init__(self, future):
        self.future = future
        self.names = {getattr(x,"entity",x).name: name for name in future.reference
                      for x in future.objects[name]._objs}
        self.sample = 0
        self.events = deque(maxlen=96)
        self.threshold_robot_contact_impulse_ns = 0.
        self.robot_fixture_impulse_ns = 0.
        self.fixture_reference = None
        self.fixture_peaks = [0.,0.]

    def observe(self,cap):
        self.sample += 1
        pose=actor_pose(cap.shelf)
        if self.fixture_reference is None:
            self.fixture_reference=pose
        for i,v in enumerate(pose_delta(self.fixture_reference,pose)):
            self.fixture_peaks[i]=max(v,self.fixture_peaks[i])
        pairs = []
        for contact in cap.unwrapped.scene.get_contacts():
            x,y = [getattr(b,"entity",b).name for b in contact.bodies]
            stock=x in self.names or y in self.names
            robot_fixture=(x in cap.robot and y in cap.fixtures) or (y in cap.robot and x in cap.fixtures)
            if not stock and not robot_fixture:
                continue
            impulse = max((float(np.linalg.norm(p.impulse)) for p in contact.points),default=0.)
            robot_touch = x in cap.robot or y in cap.robot
            if robot_touch and stock:
                self.threshold_robot_contact_impulse_ns=max(self.threshold_robot_contact_impulse_ns,impulse)
            if robot_fixture:
                self.robot_fixture_impulse_ns=max(self.robot_fixture_impulse_ns,impulse)
            if impulse > 1.e-8:
                pairs.append(dict(pair=[self.names.get(x,x),self.names.get(y,y)],robot=robot_touch,impulse_ns=impulse))
        names=self.future.pending
        tilt,yaw=upright_angles([actor_pose(self.future.objects[n])[1] for n in names]) if names else ([],[])
        self.events.append(dict(substep=self.sample,control_step=len(cap.events)+1,phase=cap.phase,contacts=pairs,
                                future_absolute_tilt_heading_deg={n:[float(t),float(y)] for n,t,y in zip(names,tilt,yaw)}))

    def report(self):
        return dict(total_substeps=self.sample,max_robot_stock_impulse_ns=self.threshold_robot_contact_impulse_ns,
                    max_robot_fixture_impulse_ns=self.robot_fixture_impulse_ns,
                    fixture_pose_peaks_m_deg=self.fixture_peaks,
                    last_substeps=list(self.events))


def matched_settled_idle(env,lane,ref,scene,tucked,*, expected_start=None,ticks=64):
    if not 1<=ticks<=600:
        raise ValueError("Stationary control must use the original per-pick horizon")
    actors,origin,setup=prepare_collection_sequence(env,lane[0],ref,scene,tucked,True)
    setup["stock_settle"] = dict(stable=False)
    actors=await_stable_stock(env,lane,actors,origin,setup["stock_settle"])
    obs,target,shelf,slot,body,_,first=actors
    future=FutureRows(env.unwrapped.actors["products"],lane)
    future.watch_after(lane,0)
    if expected_start is not None:
        actual=pick_start_fingerprint(env,actors,future,lane)
        if actual!=expected_start:
            return dict(matched_start=False,observed_start=actual,executed_ticks=0)
    contacts=StockContacts(future)
    first_crossing=None

    class SettledIdleCapture(sim.Capture):
        def monitor(self):
            nonlocal first_crossing
            super().monitor()
            contacts.observe(self)
            future.check(enforce=False)
            if first_crossing is None:
                for name,(shift,rotation) in future.peaks.items():
                    if shift>MAX_FUTURE_SHIFT_M or rotation>MAX_FUTURE_ROTATION_DEG:
                        first_crossing=dict(actor=name,control_step=len(self.events)+1,
                            substep=contacts.sample,translation_m=shift,rotation_deg=rotation)
                        break

    series,error=[],None
    base_rotation_peak=0.
    with SettledIdleCapture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
        cap.origin=origin.copy()
        cap.strict_preparation=True
        cap.register_rear(first)
        state=sim.collect.arm_state(cap.unwrapped,cap.joint_names)
        grip=float(np.clip((state[7]-.02)/.03,-1.,1.))
        try:
            for _ in range(ticks):
                cap.tick(state[:7],grip)
                if expected_start is not None:
                    base=sim.collect.get_base_pose(cap.unwrapped)
                    _,yaw=pose_delta((origin[-7:-4],origin[-4:]),(np.asarray(base.p),np.asarray(base.q)))
                    base_rotation_peak=max(base_rotation_peak,yaw)
                    if yaw>MAX_BASE_ROTATION_DEG or cap.events[-1]["held"]:
                        raise sim.Rejected("Stationary control changed base orientation or acquired a grasp")
                series.append({k:v.copy() for k,v in future.peaks.items()})
        except sim.Rejected as e:
            error=str(e)
    result=dict(setup=setup,initial_future_poses={k:[p.tolist(),q.tolist()] for k,(p,q) in future.reference.items()},
                samples=series,error=error,contacts=contacts.report(),forbidden_contacts=sorted(cap.contacts))
    if expected_start is not None:
        result.update(matched_start=True,first_crossing=first_crossing,executed_ticks=len(series),
                      held_arm_rad=state[:7].tolist(),held_gripper_command=grip,max_base_rotation_deg=base_rotation_peak,
                      max_base_drift_m=cap.max_base_drift,max_lift_drift_m=cap.max_lift_drift)
    return result


def run_lane(env, lane, ref, scene, policy, tucked, output, trace, retime_budget, collection_controller,
             close_clearance_m, common_station, settle_stock, trace_stock_contacts=False, motion_scale=1.,
             station=None,roll_rescue=False,record_episodes=None,live_pick=None,audit_starts=False,
             return_home_before_later_rows=False,prefer_deeper_grasp=None,direct_return_first=False,
             recovery_prefix=None,third_row_endpoint_probe=None,first_retirement_context=None):
    first = lane[0]
    result = dict(level=first["level"], column=first["column"], sku=first["sku"],
                  rows=[], initial_setup_attempts=[], reset_after_start=False,
                  completed_without_prior_row_disturbance=False)
    original_capture, original_reset = sim.Capture, env.reset
    home=None
    from depth_grasp_successor_reobserve import head_pixels, successor_home
    reobserve_home = successor_home(recovery_prefix, lane)
    if third_row_endpoint_probe is not None and (not (collection_controller and common_station and settle_stock and
            trace_stock_contacts and audit_starts) or policy is not None or live_pick is not None
            or return_home_before_later_rows or record_episodes is not None or recovery_prefix is not None
            or len(lane)!=3 or motion_scale!=1. or roll_rescue or prefer_deeper_grasp is not None):
        raise ValueError("Endpoint diagnosis only accepts the unchanged three-row geometry control")
    if recovery_prefix is not None and (not (collection_controller and common_station and settle_stock and audit_starts)
            or record_episodes is None or return_home_before_later_rows or live_pick is not None
            or trace_stock_contacts or motion_scale!=1. or recovery_prefix["actor"]!=first["actor"]):
        raise ValueError("Recovery capture requires the unmodified, traced, three-row expert protocol")
    if first_retirement_context is not None and (
            not (collection_controller and common_station and settle_stock and audit_starts)
            or len(lane)!=3 or record_episodes is None or return_home_before_later_rows or live_pick is not None
            or motion_scale!=1. or recovery_prefix is not None or third_row_endpoint_probe is not None
            or first_retirement_context["actor"]!=first["actor"]):
        raise ValueError("Post-retirement capture requires the original fixed-scene collection protocol")
    if direct_return_first and not return_home_before_later_rows:
        raise ValueError("Direct return is only defined in a between-pick return protocol")
    if return_home_before_later_rows:
        if not audit_starts or record_episodes is not None:
            raise ValueError("Arrival-return trials require evidence capture with a separate protocol")
        from depth_grasp_rehome import arrival_home, return_to_arrival_home
    try:
        if collection_controller or live_pick is not None:
            # Row one must start with all three instances present. Do not reset again after this.
            actors, origin, setup = prepare_collection_sequence(env,first,ref,scene,tucked,common_station,station)
            result["initial_setup_attempts"].append(setup)
            if settle_stock:
                setup["stock_settle"] = dict(stable=False)
                actors = await_stable_stock(env, lane, actors, origin, setup["stock_settle"])
            setup["accepted"] = True
        else:
            actors, plan, origin = select_setup(
                env, ref, scene, first, policy, tucked, result["initial_setup_attempts"],
                retract=True, target_aware=True, high_entry=True, allow_raw=False, retime_budget=retime_budget)
        _, _, shelf, _, body, arrival, _ = actors
        result["arrival"] = arrival
        if return_home_before_later_rows:
            home=arrival_home(env)
            result["measured_arrival_home"]=home.tolist()
        if live_pick is not None:
            result["initial_fixed_body"] = origin.tolist()
        objects = env.unwrapped.actors["products"]
        future = FutureRows(objects, lane)
        base_rotation_peak=0.
        already_executed_recovery_ticks=0
        if trace_stock_contacts or record_episodes is not None or live_pick is not None:
            result["initial_future_poses"] = {k:[p.tolist(),q.tolist()] for k,(p,q) in future.reference.items()}

        class SequenceCapture(original_capture):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.origin = origin.copy()
                self.motion_scale = motion_scale

            def tick(self, q, g):
                nonlocal base_rotation_peak
                if len(self.events)+already_executed_recovery_ticks >= 600:
                    raise sim.Rejected("Per-pick action budget exhausted")
                super().tick(q, g)
                current=sim.collect.get_base_pose(self.unwrapped)
                _,rotation=pose_delta((origin[-7:-4],origin[-4:]),(np.asarray(current.p),np.asarray(current.q)))
                base_rotation_peak=max(base_rotation_peak,rotation)
                if rotation>MAX_BASE_ROTATION_DEG:
                    raise sim.Rejected(f"Base rotation exceeded fixed arrival tolerance: {rotation:.3f} deg")
                future.check()

            def monitor(self):
                super().monitor()
                if trace_stock_contacts:
                    contacts.observe(self)
                if collection_controller or live_pick is not None:
                    future.check()

        def reject_reset(*args, **kwargs):
            result["reset_after_start"] = True
            raise RuntimeError("Environment reset is prohibited between picks")

        sim.Capture = SequenceCapture
        env.reset = reject_reset
        for index, job in enumerate(lane):
            already_executed_recovery_ticks=0
            future.watch_after(lane, index)
            contacts=StockContacts(future) if trace_stock_contacts else None
            trace.clear()
            preparation = []
            recovery_handoff=None
            transition=[]
            transition_peaks={}
            transition_status=None
            transition_plan_audit=[]
            grasp_selection={}
            reobserved_pixels=None
            initial = None
            collect_pick = collection_controller and not (common_station and index == len(lane)-1)
            context_only = first_retirement_context is not None and index==0
            audit = None if not index or collect_pick else dict(
                learned_plans=[], geometry_plans=[], opening_check=None)
            try:
                if index:
                    actors = live_actors(env, job, shelf, body, arrival)
                    reobserving = index == 1 and reobserve_home is not None
                    if home is not None or reobserving:
                        from depth_grasp_rehome import return_to_arrival_home
                        future.watch_after(lane,index-1)
                        try:
                            actors,transition_status=return_to_arrival_home(
                                env,actors,origin,reobserve_home if reobserving else home,
                                direct_first=reobserving or direct_return_first,audit=transition_plan_audit)
                        finally:
                            transition=trace.copy()
                            trace.clear()
                            transition_peaks={k:v.copy() for k,v in future.peaks.items()}
                        future.watch_after(lane,index)
                        if reobserving:
                            already_executed_recovery_ticks=len(transition)
                            obs, target, _, slot, _, _, _ = actors
                            with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
                                reobserved_pixels=head_pixels(cap)
                            if not reobserved_pixels:
                                raise sim.Rejected("Archived second-row re-observation still has empty head mask")
                if audit_starts:
                    initial=pick_start_fingerprint(env,actors,future,lane[index:])
                if first_retirement_context is not None and index==1:
                    from depth_grasp_next_row_context import check_second_entry
                    check_second_entry(first_retirement_context,initial,job["actor"])
                if context_only:
                    from depth_grasp_next_row_context import replay_first_context
                    obs,target,_,slot,_,_,_=actors
                    with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
                        cap.register_rear(job)
                        replay_first_context(cap,first_retirement_context,initial)
                    pick=dict(held_clear=True,steps=len(trace),context_only=True)
                elif live_pick is not None:
                    pick = live_pick(env, actors, origin)
                    preparation = pick.pop("preparation_trace", [])
                    if pick["held_clear"] and len(trace) != pick["steps"]:
                        raise ValueError("Live policy trace is incomplete")
                elif collect_pick:
                    obs, target, _, slot, _, _, _ = actors
                    if recovery_prefix is not None and not index:
                        from depth_grasp_recovery_prefix import replay_prefix
                        with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
                            cap.register_rear(job)
                            try:
                                replay_prefix(cap,recovery_prefix,initial)
                                if recovery_prefix.get("brake_handoff"):
                                    from depth_grasp_recovery_handoff import settle_handoff
                                    recovery_handoff=settle_handoff(cap,recovery_prefix)
                            except ValueError as e:
                                if isinstance(e,sim.Rejected):
                                    raise
                                raise sim.Rejected(str(e)) from e
                            finally:
                                preparation=trace.copy()
                            obs=cap.obs
                        already_executed_recovery_ticks=len(preparation)
                        trace.clear()
                    signal.alarm(100)
                    try:
                        start_lift=float(sim.collect.fixed_body_state(env.unwrapped)[2])
                        select_opts=(dict(prefer_deeper_grasp=prefer_deeper_grasp,grasp_selection=grasp_selection)
                                     if prefer_deeper_grasp is not None else {})
                        captured=sim.demonstration(env,obs,target,shelf,slot,job,record_episodes,body_target=body,
                                                   guarded_sequence=True,**select_opts)
                        pick=(dict(held_clear=True,steps=len(trace),recording=captured)
                              if record_episodes is not None else captured)
                    finally:
                        signal.alarm(0)
                else:
                    if index:
                        probe=None
                        if index==2 and third_row_endpoint_probe is not None:
                            probe=lambda cap,planner,points: third_row_endpoint_probe(
                                cap,planner,points,result,initial,trace.copy(),output.parent)
                        actors,plan,_=next_plan(env,actors,policy,origin,audit,retime_budget,close_clearance_m,
                                                roll_rescue,endpoint_probe=probe)
                        preparation = trace.copy()
                    start_lift=float(sim.collect.fixed_body_state(env.unwrapped)[2])
                    pick = rollout_repair(env, actors, policy, [], preplanned=plan, guard_origin=origin,
                                          record_output=record_episodes,
                                          close_clearance_m=close_clearance_m if index else 0.)
                if record_episodes is not None and not context_only:
                    if pick["held_clear"] and (pick.get("error") or not pick.get("recording")):
                        raise sim.Rejected(pick.get("error") or "No synchronized capture from the held exit")
                    if pick["held_clear"]:
                        rec=pick["recording"]
                        rec.update(sha256=digest(record_episodes/rec["file"]),
                                   arrival_lift_error_m=abs(start_lift-arrival["commanded_arrival_lift_m"]))
            except sim.Rejected as e:
                pick = dict(held_clear=False, steps=len(trace), error=str(e))
            trace_file = output.with_name(f"{output.stem}_row_{job['row']}_trace.json")
            save_json(trace_file, dict(preparation=preparation, steps=trace.copy(),
                                       between_pick_transition=transition,
                                       stock_contacts=contacts.report() if contacts is not None else None))
            pick.update(row=job["row"], actor=job["actor"], from_live_scene=index > 0, plan_audit=audit,
                        trace=trace_file.name)
            if audit_starts:
                pick["initial_fingerprint"] = initial
                pick["grasp_selection"] = grasp_selection
            if recovery_handoff is not None:
                pick["recovery_handoff"]=recovery_handoff
            if index == 1 and reobserve_home is not None:
                pick["successor_reobservation"]=dict(arrival_return=transition_status,
                    transition_future_pose_peaks_m_deg=transition_peaks, head_target_pixels=reobserved_pixels)
            if home is not None and index:
                pick["arrival_return"]=transition_status
                pick["transition_future_pose_peaks_m_deg"]=transition_peaks
                if direct_return_first:
                    pick["arrival_return_planning_stages"]=transition_plan_audit
            pick["future_pose_peaks_m_deg"] = future.peaks
            pick["lane_base_rotation_peak_deg"]=base_rotation_peak
            result["rows"].append(pick)
            if not pick["held_clear"]:
                break
            if index < len(lane) - 1:
                # Isolate pick-and-exit from placement. Move only the verified
                # retired actor outside the workspace, never a future target.
                actor = objects[job["actor"]]
                actor.set_pose(sim.sapien.Pose(p=[18. + job["row"], 18., 1.], q=actor.pose.sp.q))
                future.check()
                pick["retired_after_verified_exit"] = True
            save_json(output, result)
        result["completed_without_prior_row_disturbance"] = (
            len(result["rows"]) == len(lane) and all(x["held_clear"] for x in result["rows"])
            and not result["reset_after_start"])
    except sim.Rejected as e:
        result["error"] = str(e)
    finally:
        env.reset = original_reset
        sim.Capture = original_capture
    save_json(output, result)
    return result


def main(run, model, output, reference_ids, retime_budget, collection_controller=False, close_clearance_m=0.,
         common_station=False, settle_stock=False, trace_stock_contacts=False, motion_scale=1., all_lanes=False):
    data = run / "verified_pilot50/verified_episodes"
    train, holdout = read_cohort(data)
    bad = {7, 11, 15, 31, 33}
    tuck_id, tucked = (None,None) if collection_controller and not common_station else training_tuck(
        data, [r for r in train if r["job"]["id"] not in bad])
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    nominal = [j for j in build_manifest(scene)["jobs"] if not any(j["errors"])]
    by_slot={}
    for j in nominal:
        by_slot.setdefault((j["level"],j["column"]),[]).append(j)
    if all_lanes:
        keys=sorted(by_slot)
        if len(keys)!=36:
            raise ValueError("Expected every column of the three-layer shelf")
    else:
        specified={r["job"]["id"]:r["job"] for r in holdout}
        keys=[(specified[i]["level"],specified[i]["column"]) for i in reference_ids]
    lanes=[]
    for key in keys:
        lane=sorted(by_slot[key],key=lambda j:j["row"])
        if [j["row"] for j in lane] != [1, 2, 3] or len({j["sku"] for j in lane}) != 1:
            raise ValueError("Expected three instances of one SKU in one lane")
        lanes.append(lane)
    output.mkdir()
    save_json(output / "protocol.json", dict(
        protocol=("sim_no_reset_common_station_collection_v1" if common_station else
                  "sim_no_reset_fixed_arrival_collection_v1") if collection_controller else
        ("sim_no_reset_fixed_arrival_lane_pick_v2" if retime_budget else
         "sim_no_reset_fixed_arrival_lane_pick_v1"), model_sha256=digest(model) if model else None, lanes=lanes,
        standard_approach_retime_budget=retime_budget,
        minimum_closing_clearance_for_later_rows_m=close_clearance_m,
        single_station_candidates_by_level=COMMON_STATIONS if common_station else None,
        geometry_connected_last_row=common_station,
        all_fixed_stock_columns=all_lanes,
        precedes_experimental_sequence_with_independent_nominal_idle=common_station and not all_lanes,
        matched_settled_idle_and_stock_contact_trace=trace_stock_contacts,
        collection_and_exit_joint_speed_scale=motion_scale,
        collection_and_exit_joint_acceleration_scale=motion_scale**2,
        pre_pick_stock_settle=dict(max_steps=160, hold_steps=20, hold_translation_m=.00035,
                                  hold_rotation_deg=.35, reject_peak_translation_m=.005,
                                  reject_peak_rotation_deg=12.) if settle_stock else None,
        maximum_future_translation_m=MAX_FUTURE_SHIFT_M, maximum_future_rotation_deg=MAX_FUTURE_ROTATION_DEG,
        maximum_base_rotation_deg=MAX_BASE_ROTATION_DEG,
        placement_simulated_by_retiring_only_verified_held_clear_actor=True,
        uses_simulator_geometry=True, reference_ids=None if all_lanes else reference_ids, tuck_training_id=tuck_id,
        uses_recorded_actions=False, hardware_deployment_ready=False))
    trace = install_trace()
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    policy = None if collection_controller else GuardedTrajectory(model)
    results = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for i, lane in enumerate(lanes):
                if common_station and not all_lanes:
                    idle = nominal_idle_control(env, lane, ref, scene)
                    save_json(output / f"lane_{i:02d}_nominal_idle.json", idle)
                if trace_stock_contacts:
                    if hasattr(sim.mplib,"set_global_seed"):
                        sim.mplib.set_global_seed(20261115)
                    try:
                        idle=matched_settled_idle(env,lane,ref,scene,tucked)
                    except sim.Rejected as e:
                        idle=dict(error=str(e))
                    save_json(output / f"lane_{i:02d}_matched_settled_idle.json",idle)
                if hasattr(sim.mplib, "set_global_seed"):
                    sim.mplib.set_global_seed(20261115)
                row = run_lane(env, lane, ref, scene, policy, tucked, output / f"lane_{i:02d}.json", trace,
                               retime_budget, collection_controller, close_clearance_m, common_station,
                               settle_stock, trace_stock_contacts, motion_scale)
                results.append(row)
                save_json(output / "summary.json", results)
                print("LANE_RESULT", json.dumps(row), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(lanes=len(results), complete=sum(
        r["completed_without_prior_row_disturbance"] for r in results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference-id", type=int, choices=REFERENCE_IDS)
    p.add_argument("--retime-entry", action="store_true")
    p.add_argument("--collection-controller", action="store_true")
    p.add_argument("--guarded-close", action="store_true")
    p.add_argument("--collection-common-station", action="store_true")
    p.add_argument("--settle-stock", action="store_true")
    p.add_argument("--trace-stock-contacts", action="store_true")
    p.add_argument("--low-speed-collection", action="store_true")
    p.add_argument("--all-lanes", action="store_true",help="Evaluate every shelf column in deterministic order")
    args = p.parse_args()
    if args.collection_controller == bool(args.model) or (
            args.collection_controller and (args.retime_entry or args.guarded_close)) or (
            (args.collection_common_station or args.settle_stock) and not args.collection_controller) or (
            args.trace_stock_contacts and not (args.collection_common_station and args.settle_stock)) or (
            args.low_speed_collection and not args.trace_stock_contacts) or (
            args.all_lanes and (args.reference_id is not None or not (args.collection_common_station and args.settle_stock))):
        p.error("Choose a learned model or the original collection controller")
    main(args.run, args.model, args.output, (args.reference_id,) if args.reference_id else REFERENCE_IDS,
         430 if args.retime_entry or args.collection_common_station else None, args.collection_controller,
         .003 if args.guarded_close or args.collection_common_station else 0., args.collection_common_station,
         args.settle_stock,args.trace_stock_contacts,.5 if args.low_speed_collection else 1.,args.all_lanes)
