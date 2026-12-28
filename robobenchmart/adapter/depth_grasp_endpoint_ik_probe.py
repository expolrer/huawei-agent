"""Separate IK solver, joint-limit, pose, and collision rejection without moving the arm."""

from collections import Counter
from pathlib import Path

import numpy as np

from depth_grasp_target_anchor import digest, load


def endpoint_cases(root, lanes, capture_sha, limits):
    from audit_depth_grasp_version_pairs import geometry_failure

    p=load(root/"protocol.json")
    f=load(root/"finished.json")
    summary=load(root/"summary.json")
    if (p["protocol"]!="full_combined_scene_rebuilt_prefix_dit_v1" or p["lanes"]!=lanes
            or not p["all_fixed_stock_columns"] or p["rebuilt_provenance_sha256"]!=capture_sha
            or len(summary)!=36 or f["columns"]!=36 or f["promoted"]
            or any(p[k]!=v for k,v in limits.items())):
        raise ValueError("Endpoint audit requires an unchanged terminal geometry reference")
    found={}
    for lane,s in zip(lanes,summary,strict=True):
        first=lane[0]
        key=first["level"],first["column"]
        if any(first[k]!=s[k] for k in ("level","column","sku")):
            raise ValueError("Endpoint reference roster changed")
        name=f"level_{key[0]}_column_{key[1]:02d}.json"
        file=root/"geometry"/name
        report=load(file)
        if not (len(report["rows"])==3 and geometry_failure(report)=="all_tested_grasp_endpoint_ik_failed"):
            continue
        a,b,c=report["rows"]
        if (report["reset_after_start"] or not all(r["held_clear"] and r["retired_after_verified_exit"] for r in (a,b))
                or any(r["actor"]!=j["actor"] for r,j in zip(report["rows"],lane,strict=True))
                or not c["initial_fingerprint"] or any(Path(row["trace"]).name!=row["trace"] for row in (a,b,c))):
            raise ValueError("Endpoint reference lacks an uninterrupted physical prefix")
        logs=[load(file.parent/row["trace"]) for row in (a,b,c)]
        third=logs[-1]
        if (third["preparation"] or len(third["steps"])!=15 or any(not x["completed_guard_step"] or x["phase"]!=0
                or not x["event"] or x["event"]["held"] for x in third["steps"])):
            raise ValueError("Endpoint reference already executed third-row approach commands")
        found[key]=dict(rows=report["rows"],logs=logs,source_sha256=digest(file),
             trace_sha256=[digest(file.parent/row["trace"]) for row in (a,b,c)])
    return found


def exact_probe_prefix(case, captured, third_start, opening, folder):
    if captured["reset_after_start"] or len(captured["rows"])!=2 or third_start!=case["rows"][2]["initial_fingerprint"]:
        return False
    keys=("initial_fingerprint","actor","row","held_clear","future_pose_peaks_m_deg","retired_after_verified_exit")
    for i,row in enumerate(captured["rows"]):
        if any(row.get(k)!=case["rows"][i].get(k) for k in keys):
            return False
        log=load(folder/row["trace"])
        if any(log.get(k)!=case["logs"][i].get(k) for k in ("steps","preparation","between_pick_transition")):
            return False
    return opening==case["logs"][2]["steps"]


def solve_buckets(planner, pose, start, mask, samples=32, threshold=.001):
    if samples<1 or threshold<=0:
        raise ValueError("Invalid endpoint probe budget")
    start=np.asarray(start,dtype=float)
    locked=np.asarray(mask,dtype=bool)
    indices=np.asarray(planner.move_group_joint_indices,dtype=int)
    pin=planner.pinocchio_model
    world=planner.planning_world
    q=start.copy()
    counts=Counter()
    collisions=Counter()
    best_pose_error=None
    nearest=None
    try:
        for i in range(samples):
            solution, ok, _ = pin.compute_IK_CLIK(planner.move_group_link_id,pose,q.copy(),locked)
            if not ok:
                counts["solver_no_convergence"]+=1
            elif not np.isfinite(solution).all() or not planner.wrap_joint_limit(solution):
                counts["joint_limit_or_nonfinite"]+=1
            elif not np.allclose(solution[locked],start[locked],rtol=0,atol=1e-6):
                counts["changed_locked_joint"]+=1
            else:
                pin.compute_forward_kinematics(solution)
                error=float(pose.distance(pin.get_link_pose(planner.move_group_link_id)))
                if np.isfinite(error):
                    best_pose_error=error if best_pose_error is None else min(best_pose_error,error)
                if not np.isfinite(error) or error>=threshold:
                    counts["pose_tolerance"]+=1
                else:
                    world.set_qpos_all(solution[indices])
                    hits=world.check_collision()
                    if hits:
                        counts["collision_filtered"]+=1
                        for name in {tuple(sorted((f"{c.object_name1}/{c.link_name1}",
                                                   f"{c.object_name2}/{c.link_name2}"))) for c in hits}:
                            collisions[name]+=1
                    else:
                        counts["clear_endpoint"]+=1
                        displacement=float(np.max(np.abs(solution[indices]-start[indices])))
                        nearest=displacement if nearest is None else min(nearest,displacement)
            if i+1<samples:
                q=pin.get_random_configuration()
                q[locked]=start[locked]
    finally:
        world.set_qpos_all(start[indices])
        pin.compute_forward_kinematics(start)
    return dict(samples=samples,counts=dict(counts),best_pose_residual=best_pose_error,
                nearest_clear_max_joint_delta_rad=nearest,
                collision_pairs=[dict(pair=k,solutions=v) for k,v in collisions.most_common()])


def endpoint_report(cap, planner, points):
    import collect_depth_grasp_pilot as sim
    from diagnose_depth_grasp_arrival import HIGH_BRANCHES, nominal_endpoints

    pp=planner.planner
    planner.sync_world()
    b=cap.unwrapped
    home=sim.collect.as_numpy(b.agent.robot.get_qpos()).reshape(-1)[4:].copy()
    mask=np.ones(len(home),dtype=bool)
    mask[pp.move_group_joint_indices]=False
    target=sim.collect.get_fcl_object_name(cap.actor)
    acm=pp.planning_world.get_allowed_collision_matrix()
    fingers=("l_gripper_finger_link","r_gripper_finger_link")
    goals=[(dict(yaw=yaw,angle=angle,ratio=ratio),end,orient)
           for yaw,angle,ratio,end,orient,_ in nominal_endpoints(cap,points,True)]
    low,high=points.min(0),points.max(0)
    side=np.cross(cap.inward,[0.,0.,1.])
    radius=.5*np.ptp(points@cap.inward)
    for pitch,height,inset in HIGH_BRANCHES:
        end=(low+high)*.5+inset*radius*cap.inward
        end[2]=low[2]+height*(high[2]-low[2])
        vector=np.cos(pitch)*cap.inward+[0.,0.,np.sin(pitch)]
        orient=b.agent.build_grasp_pose(vector,side,end).q
        goals.append((dict(pitch=pitch,height=height,inset=inset),end,orient))
    expected=sim.collect.arm_state(b,cap.joint_names).copy()
    probe=[]
    try:
        for f in fingers:
            acm.set_entry(f,target,True)
        for i,(param,end,orient) in enumerate(goals):
            # Deterministic diagnostic samples, not the original RRT's random stream.
            sim.mplib.set_global_seed(20261115+i)
            local=planner._transform_pose_for_planning(sim.sapien.Pose(p=end,q=orient))
            pose=sim.mplib.Pose(p=local.p,q=local.q)
            scores=solve_buckets(pp,pose,home,mask)
            probe.append(dict(param,world_position=end.tolist(),world_orientation=orient.tolist(),**scores))
    finally:
        for f in fingers:
            acm.set_entry(f,target,False)
    if not np.array_equal(expected,sim.collect.arm_state(b,cap.joint_names)):
        raise ValueError("Planning-world query unexpectedly changed physical robot state")
    return dict(endpoint_only=True,executed_after_opening=0,goals=probe)
