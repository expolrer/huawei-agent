"""Brake a live policy replay without stepping into an uncertified recovery path."""

import numpy as np


MAX_SPEED=.9
MAX_ACCELERATION=2.5
MAX_TARGET_SHIFT_M=.001
TRACKING_TOLERANCE_RAD=.002
SETTLE_SPEED_RAD_S=.02
MAX_SETTLE_TICKS=24


def brake_path(previous, last, limits, hz=20):
    q=np.asarray(last,dtype=float).copy()
    previous=np.asarray(previous,dtype=float)
    limits=np.asarray(limits,dtype=float)
    if (q.shape!=(7,) or previous.shape!=(7,) or limits.shape!=(7,2) or not np.isfinite(hz) or hz<=0
            or not np.isfinite(np.r_[previous,q,limits.ravel()]).all() or (limits[:,0]>limits[:,1]).any()
            or np.any(q<limits[:,0]) or np.any(q>limits[:,1])):
        raise ValueError("Recovery command does not have valid physical joint limits")
    v=(q-previous)*hz
    if np.abs(v).max()>MAX_SPEED+1e-5:
        raise ValueError("Previous command already exceeded the velocity contract")
    path=[]
    for _ in range(1+int(np.ceil(MAX_SPEED*hz/MAX_ACCELERATION))):
        v=np.sign(v)*np.maximum(np.abs(v)-MAX_ACCELERATION/hz,0.)
        q=q+v/hz
        if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
            raise ValueError("Cannot brake the previously issued trajectory before a physical joint limit")
        path.append(q.copy())
        if not np.any(v):
            return np.stack(path)
    raise AssertionError("Analytic brake did not converge within its bound")


def collision_probes(measured, last, path):
    # Validate the actual tracking offset, as well as the future command path.
    points=np.vstack([measured,last,path])
    output=[points[0]]
    for a,b in zip(points,points[1:]):
        n=max(1,int(np.ceil(np.abs(a-b).max()/.005)))
        output.extend(np.linspace(a,b,n+1)[1:])
    return np.asarray(output)


def matches_feedback(state, event):
    state=np.asarray(state)
    measured=np.asarray([*event["measured_arm"],event.get("measured_gripper",np.nan)])
    return (state.shape==measured.shape==(8,) and np.isfinite(measured).all()
            and np.allclose(state,measured,atol=1e-6,rtol=0.))


def prepend_handoff(tail, samples, trace, transition, hz):
    """Join only replayed expert brake/settle actions to the original expert tail."""
    if (hz!=20 or not samples or len(samples)!=len(trace)
            or len(samples)!=transition["brake_ticks"]+transition["settle_ticks"]
            or tail["stamp_s"][0]!=0.):
        raise ValueError("Invalid expert handoff duration")
    start=trace[0]["step"]
    for i,(sample,event) in enumerate(zip(samples,trace,strict=True)):
        if (sample.keys()!=tail.keys() or sample["phase"]!=0
                or event["step"]!=start+i or event["phase"]!=0
                or not event["completed_guard_step"] or event["contacts"]
                or event["event"]["held"] or event["event"]["target_neighbor_contact"]
                or sample["stamp_s"]!=(start+i-1)/hz
                or not np.allclose(sample["action"],[*event["command_arm"],event["command_gripper"]],
                                   atol=1e-7,rtol=0.)):
            raise ValueError("Unexpected observation or command in certified expert handoff")
        if i and not matches_feedback(sample["state"],trace[i-1]):
            raise ValueError("Expert handoff arm/gripper observations are not consecutive")
    if not matches_feedback(tail["state"][0],trace[-1]):
        raise ValueError("Expert suffix starts at a different handoff arm/gripper state")
    out={}
    for key,array in tail.items():
        prefix=np.stack([sample[key] for sample in samples])
        if prefix.shape[1:]!=array.shape[1:] or prefix.dtype!=array.dtype:
            raise ValueError(f"Expert handoff disagrees with {key} layout")
        if key=="stamp_s":
            prefix=np.arange(len(samples),dtype=np.float64)/hz
            array=array+len(samples)/hz
        out[key]=np.concatenate((prefix,array))
    return out


def settle_handoff(cap, candidate, *, observe=None):
    import collect_depth_grasp_pilot as sim
    from diagnose_depth_grasp_arrival import planner_for

    b=cap.unwrapped
    hz=int(b.control_freq)
    if hz!=20 or cap.phase!=0 or not cap.strict_preparation:
        raise ValueError("Recovery handoff must preserve the strict precontact control protocol")
    a,last=candidate["expected_frames"][-2:]
    hold=float(last["command_gripper"])
    if not .5<=hold<=1.:
        raise ValueError("Recovery handoff cannot alter the validated open gripper command")
    ids={j.name:i for i,j in enumerate(b.agent.robot.get_active_joints())}
    bounds=sim.collect.as_numpy(b.agent.robot.qlimits)[0,[ids[n] for n in cap.joint_names]]
    arm=lambda: sim.collect.arm_state(b,cap.joint_names)[:7].astype(float)
    path=brake_path(a["command_arm"],last["command_arm"],bounds,hz)
    plan=planner_for(cap.env)
    plan.sync_world()
    sim.validate_contact_escape(plan.planner.planning_world,collision_probes(arm(),last["command_arm"],path),{})
    origin=np.asarray(candidate["initial_fingerprint"]["stock"][candidate["actor"]][0])

    def tick(q):
        if observe is not None:
            observe(cap.read(np.r_[q,hold,cap.body,0.,0.].astype(np.float32)))
        cap.tick(q,hold)
        pos=np.asarray(cap.actor.pose.sp.p)
        if (not np.isfinite(pos).all() or np.linalg.norm(pos-origin)>MAX_TARGET_SHIFT_M
                or cap.events[-1]["held"] or cap.events[-1]["target_neighbor_contact"] or cap.contacts):
            raise sim.Rejected("Recovery handoff moved the target or entered contact before supervision")

    for q in path:
        tick(q)
    stable=0
    for waits in range(1,MAX_SETTLE_TICKS+1):
        previous=arm()
        tick(path[-1])
        state=arm()
        speed=np.abs(state-previous).max()*hz
        error=np.abs(state-path[-1]).max()
        if not np.isfinite(speed+error):
            raise sim.Rejected("Transient recovery state is nonfinite")
        stable=stable+1 if error<=TRACKING_TOLERANCE_RAD and speed<=SETTLE_SPEED_RAD_S else 0
        if stable>=3:
            return dict(brake_ticks=len(path),settle_ticks=waits,final_tracking_error_rad=float(error),
                        final_measured_speed_rad_s=float(speed))
    raise sim.Rejected("Recovery did not settle to a bounded handoff")
