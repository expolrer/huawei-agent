"""Numerical insertion continuity and rehearsal points; not collision certification."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_depth_grasp_first_close_timing import clean_prefix
from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_frontlock_cohort import read, write
from audit_depth_grasp_offline_ik import world_torso
from depth_grasp_offline_kinematics import ArmChain, pose, target_pose, vector
from depth_grasp_recovery_handoff import brake_path, collision_probes
from depth_grasp_retime import ease_waypoints, envelope


def connected(arm,world,pre,tip,seed,*,outward=True):
    # Continue from a certified endpoint without restarting an interior node.
    pre=np.linalg.solve(world,pre)
    tip=np.linalg.solve(world,tip)
    first,last=(tip,pre) if outward else (pre,tip)
    branch=[]
    solver_seed=np.asarray(seed)
    for index,p in enumerate(np.linspace(first[:3,3],last[:3,3],9)):
        solved=arm.solve(pose(p,tip[:3,:3]),solver_seed,allow_neutral=False)
        if not solved["solved"]:
            return dict(status="ik_residual",branch_node=index,ik=solved)
        next_q=np.asarray(solved["q"])
        if branch and np.max(np.abs(next_q-solver_seed))>.26:
            return dict(status="ik_branch_jump",branch_node=index,peak_joint_difference_rad=float(
                        np.max(np.abs(next_q-solver_seed))))
        solver_seed=next_q
        branch.append(next_q)
    q=np.array(branch[::-1] if outward else branch)
    try:
        # 430 is the source planner's total window, not a proof of fitting the entry as well.
        path=ease_waypoints(q[1:],q[0],20,.65,1.75,430)
    except ValueError as e:
        return dict(status="insertion_dynamics",reason=str(e))
    vmax,amax=envelope(path,q[0],20)
    prev=np.vstack([q[0],path[:-1]])
    probes=np.stack([(prev+path)*.5,path],axis=1).reshape(-1,7)
    if np.any(probes<arm.bounds[:,0]) or np.any(probes>arm.bounds[:,1]):
        return dict(status="joint_limit",ticks=len(path))
    endpoints=np.array([arm.fk(a) for a in np.vstack([q[0],probes])])
    direction=tip[:3,3]-pre[:3,3]
    rel=endpoints[:,:3,3]-pre[:3,3]
    t=np.clip(rel@direction/(direction@direction),0,1)
    error=np.linalg.norm(rel-t[:,None]*direction,axis=1)
    angle=np.rad2deg(Rotation.from_matrix(tip[:3,:3].T@endpoints[:,:3,:3]).magnitude())
    max_mm=float(error.max()*1000)
    max_deg=float(angle.max())
    return dict(status="kinematics_only" if max_mm<=6 and max_deg<=np.rad2deg(2*np.arccos(.999))
                else "interpolated_tcp_deviation",ticks=len(path),peak_velocity_rad_s=vmax,
                peak_acceleration_rad_s2=amax,max_tcp_translation_mm=max_mm,max_tcp_rotation_deg=max_deg,
                entry_q=q[0].tolist(),insertion_q=path.tolist())


def run(folder,old,candidates,ik,out):
    model=read(ik)
    if (model["protocol"]!="frozen_urdf_limit_bounded_endpoint_kinematics_v2"
            or model["source_proposals_sha256"]!=sha(candidates)
            or model["urdf_sha256"]!="7e0cde537d35598b9a8f582fe21d689dbaf817c47c6f1ee730e4806b30a8602b"):
        raise ValueError("Requires matching measured-body IK report and frozen proposals")
    arm=ArmChain(model["gripper_chain"])
    torso=model["torso_lift_joint"]
    axis=vector(torso["axis"],"xyz","0 0 1")
    mount=pose(vector(torso["origin"],"xyz","0 0 0"),
               Rotation.from_euler("xyz",vector(torso["origin"],"rpy","0 0 0")).as_matrix())
    summaries={(r["sku"],r["row"]):r for r in model["rows"]}
    train={r["sha256"]:r["job"] for r in read(folder/"training_manifest.json")["examples"]}
    result=[]
    for r in read(candidates)["rows"]:
        if r["group"]!="train":
            continue
        job=train[r["episode_sha256"]]
        prior=summaries[r["sku"],r["row"]]
        start=prior["initial"]
        label=dict(sku=r["sku"],row=r["row"],trace_sha256=r["trace_sha256"])
        if start["status"]!="checked_endpoints" or not start["insertion"]["solved"]:
            result.append(dict(label,status=start["status"] if start["status"]!="checked_endpoints" else "missing_endpoint"))
            continue
        trace=folder/f"level_{job['level']}_column_{job['column']:02d}_row_{job['row']}_trace.json"
        if sha(trace)!=r["trace_sha256"] or sha(trace)!=prior["trace_sha256"]:
            raise ValueError("Feedback changed after numeric comparison")
        base=world_torso(read(trace)["steps"][0],mount,axis)
        candidate=r["initial"]
        args=[candidate[k] for k in ("forward_world","closing_world")]
        pre=target_pose(candidate["pregrasp_world_m"],*args)
        tip=target_pose(candidate["insertion_world_m"],*args)
        route=connected(arm,base,pre,tip,start["insertion"]["q"])
        if route["status"]!="kinematics_only" and start["pregrasp"]["solved"]:
            inward=connected(arm,base,pre,tip,start["pregrasp"]["q"],outward=False)
            result.append(dict(label,**inward,seed_end="pregrasp",outward_diagnostic=route))
        else:
            result.append(dict(label,**route,seed_end="insertion"))
    if len(result)!=39:
        raise ValueError("Incomplete fixed visual roster")
    brake=[]
    for r in read(old/"first_close_pairs.json")["rows"]:
        trace=old/"learned"/(r["lane"]+"_row_1_trace.json")
        if sha(trace)!=r["trace_sha256"][1]:
            raise ValueError("Incorrect corrective rollout")
        steps=clean_prefix(read(trace)["steps"])
        n=r["window_step"]
        if not 2<=n<=len(steps) or n%6:
            raise ValueError("Invalid guarded C6 boundary")
        last=steps[n-1]["command_arm"]
        measured=steps[n-1]["measured_arm"]
        path=brake_path(steps[n-2]["command_arm"],last,arm.bounds)
        samples=collision_probes(measured,last,path)
        margin=float(np.minimum(samples-arm.bounds[:,0],arm.bounds[:,1]-samples).min())
        brake.append(dict(sku=r["sku"],window=n,trace_sha256=sha(trace),brake_ticks=len(path),
                      sampled_joint_limits_ok=margin>=0,minimum_margin_rad=margin,
                      max_initial_tracking_offset_rad=float(np.max(np.abs(np.subtract(measured,last)))),
                      collision_probe_q=samples.tolist()))
    if len(brake)!=11:
        raise ValueError("Incomplete fixed DiT roster")
    write(out,dict(protocol="numeric_continuous_insertion_and_braking_probe_v2",
                   commands_sent=0,collision_checked=False,source_ik_sha256=sha(ik),
                   driver_sha256=sha(Path(__file__)),rows=result,braking=brake,
                   meaning="If outward continuation fails, try the already solved pregrasp in a separate inward diagnostic. "
                           "Neither route validates collision, entry from the current state, or feasibility in physics."))
    from collections import Counter
    print(dict(Counter(r["status"] for r in result)))
    print("brake_samples",sum(len(x["collision_probe_q"]) for x in brake),
          "window_limits_ok",sum(x["sampled_joint_limits_ok"] for x in brake))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","candidates","ik","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
