"""Physically return the arm to its photographed arrival posture between picks."""

import signal
import time

import numpy as np

from depth_grasp_retime import ease_waypoints, resample_reference


HOME_ARM_TOL_RAD=.012
HOME_FINGER_TOL_M=.002
MAX_PATH_TICKS=240


def direct_return_path(start, arm, hz):
    return ease_waypoints([arm], start, hz, .9, 2.5, MAX_PATH_TICKS)


def checked_waypoints(path, start):
    previous = np.vstack([start, path[:-1]])
    probes = np.stack([(previous + path) * .5, path], axis=1).reshape(-1, 7)
    return np.vstack([start, probes])


def timed_plan(name, seconds, audit, operation):
    import collect_depth_grasp_pilot as sim

    began = time.monotonic()
    entry = dict(stage=name, budget_s=seconds)
    audit.append(entry)
    signal.alarm(seconds)
    try:
        value = operation()
        entry["status"] = "passed"
        return value
    except sim.PlanningBudget as exc:
        entry["status"] = "timeout"
        raise sim.Rejected(f"Arrival return timed out during {name}") from exc
    except ValueError as exc:
        entry.update(status="rejected", error=str(exc))
        raise
    finally:
        signal.alarm(0)
        entry["elapsed_s"] = time.monotonic() - began


def arrival_home(env):
    import collect_depth_grasp_pilot as sim

    b=env.unwrapped
    state=np.asarray(sim.collect.arm_state(b,sim.collect.arm_joint_names(b)),dtype=float)
    if state.shape!=(8,) or not np.isfinite(state).all() or not -.011<=state[-1]<=.051:
        raise ValueError("Invalid measured arrival posture")
    return state.copy()


def return_to_arrival_home(env, actors, origin, home, *, direct_first=False, audit=None):
    import collect_depth_grasp_pilot as sim
    from diagnose_depth_grasp_arrival import planner_for

    obs,target,shelf,slot,body,arrival,job=actors
    with sim.Capture(env,obs,target,shelf,slot,retain_frames=False,body_target=body) as cap:
        cap.origin=origin.copy()
        cap.strict_preparation=True
        cap.register_rear(job)
        start=arrival_home(env)
        arm=home[:7]
        planner=planner_for(env)
        planner.sync_world()
        pp=planner.planner
        world=pp.planning_world
        b=cap.unwrapped
        names=[j.name for j in b.agent.robot.get_active_joints()]
        idx=np.asarray(pp.move_group_joint_indices)
        if [names[j+4] for j in idx]!=cap.joint_names:
            raise ValueError("Arrival return has inconsistent planner joint ordering")
        current=sim.collect.as_numpy(b.agent.robot.get_qpos()).reshape(-1)[4:].copy()
        goal=current.copy()
        goal[idx]=arm
        unchanged=np.max(np.abs(arm-start[:7]))<=HOME_ARM_TOL_RAD
        path=np.empty((0,7))
        method="already_at_home"
        if not unchanged and direct_first:
            audit = [] if audit is None else audit

            def verify(candidate):
                if float(np.max(np.abs(candidate[-1]-arm)))>HOME_ARM_TOL_RAD*.5:
                    raise ValueError("Joint path did not reach the prescribed arrival posture")
                sim.validate_contact_escape(world,checked_waypoints(candidate,start[:7]),{})
                return candidate

            def solve_rrt():
                world.set_qpos_all(start[:7])
                candidate=pp.plan_qpos([goal],current.copy(),time_step=b.control_timestep,
                                       planning_time=2.,rrt_range=.06,simplify=True)
                if (not isinstance(candidate,dict) or candidate.get("status")!="Success" or
                        not 1<=len(candidate["position"])<=MAX_PATH_TICKS):
                    raise sim.Rejected("No bounded collision-free return to the measured arrival arm pose")
                return candidate["position"]

            try:
                path=timed_plan("direct_joint_clearance",12,audit,
                                lambda:verify(direct_return_path(start[:7],arm,int(b.control_freq))))
                method="direct_joint"
            except ValueError:
                try:
                    solution=timed_plan("rrt_joint_solve",25,audit,solve_rrt)
                    path=timed_plan("rrt_retime_and_clearance",25,audit,lambda:verify(resample_reference(
                        solution,start[:7],int(b.control_freq),.9,2.5,MAX_PATH_TICKS)))
                except ValueError as exc:
                    if isinstance(exc,sim.Rejected):
                        raise
                    raise sim.Rejected(f"Arrival return dynamics or clearance rejected: {exc}") from exc
                method="rrt"
        elif not unchanged:
            method="rrt"
            signal.alarm(25)
            try:
                candidate=pp.plan_qpos([goal],current.copy(),time_step=b.control_timestep,
                                       planning_time=2.,rrt_range=.06,simplify=True)
                if (not isinstance(candidate,dict) or candidate.get("status")!="Success" or
                        not 1<=len(candidate["position"])<=MAX_PATH_TICKS):
                    raise sim.Rejected("No bounded collision-free return to the measured arrival arm pose")
                path=resample_reference(candidate["position"],start[:7],int(b.control_freq),.9,2.5,MAX_PATH_TICKS)
                if float(np.max(np.abs(path[-1]-arm)))>HOME_ARM_TOL_RAD*.5:
                    raise sim.Rejected("Joint path did not reach the prescribed arrival posture")
                sim.validate_contact_escape(world,checked_waypoints(path,start[:7]),{})
            except ValueError as exc:
                if isinstance(exc,sim.Rejected):
                    raise
                raise sim.Rejected(f"Arrival return dynamics or clearance rejected: {exc}") from exc
            finally:
                signal.alarm(0)
        grip=float(np.clip((start[-1]-.02)/.03,-1.,1.))
        for command in path:
            cap.tick(command,grip)
        end=path[-1] if len(path) else start[:7]
        for _ in range(18):
            cap.tick(end,grip)
        pose=arrival_home(env)
        if np.max(np.abs(pose[:7]-arm))>HOME_ARM_TOL_RAD:
            raise sim.Rejected("Measured arm did not return to the arrival joint posture")
        desired_grip=float(np.clip((home[-1]-.02)/.03,-1.,1.))
        blocked=sim.check_opening_clearance(cap,planner,desired_grip)
        if blocked is not None:
            raise sim.Rejected("Cannot restore arrival finger opening without collision: "+str(blocked))
        for command in np.linspace(grip,desired_grip,10):
            cap.tick(end,float(command))
        for _ in range(12):
            cap.tick(end,desired_grip)
        state=arrival_home(env)
        arm_error=float(np.max(np.abs(state[:7]-arm)))
        finger_error=float(abs(state[-1]-home[-1]))
        if arm_error>HOME_ARM_TOL_RAD or finger_error>HOME_FINGER_TOL_M:
            raise sim.Rejected("Measured arrival posture or finger opening remained out of tolerance")
        metadata=dict(executed=True,ticks=len(cap.events),max_final_arm_error_rad=arm_error,
                      final_finger_error_m=finger_error,start_arm_error_rad=float(np.max(np.abs(start[:7]-arm))))
        if direct_first:
            metadata.update(path_method=method, planning_stages=audit or [])
        return (cap.obs,target,shelf,slot,body,arrival,job),metadata
