"""Validate the frozen URDF frame, then check visual endpoints and DiT brake limits."""
import argparse
from pathlib import Path
import sys
import json

import numpy as np
from scipy.spatial.transform import Rotation

from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_frontlock_cohort import read, write
from audit_depth_grasp_first_close_timing import clean_prefix
from depth_grasp_offline_kinematics import ArmChain, pose, target_pose, vector
from depth_grasp_recovery_handoff import brake_path


def measured(step):
    xyz=step["measured_tcp_xyz"]
    wxyz=np.asarray(step["measured_tcp_quat"],float)
    return pose(xyz,Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix())


def world_torso(step,mount,axis):
    xyz=step["base_xyz"]
    wxyz=np.asarray(step["base_quat"],float)
    lift=float(step["lift_m"])
    if not np.isfinite(lift) or not -1e-5<=lift<=.80001:
        raise ValueError("Measured lift is outside the frozen body range")
    base=pose(xyz,Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix())
    return base@mount@pose(axis*lift,np.eye(3))


def frame_check(arm,steps,mount,axis):
    # Independently reconstruct the torso from measured base and lift, with no TCP fit.
    pos,angle=[],[]
    worlds=[]
    for r in steps:
        p=measured(r)
        world=world_torso(r,mount,axis)
        worlds.append(world)
        t=world@arm.fk(r["measured_arm"])
        pos.append(1000*np.linalg.norm(t[:3,3]-p[:3,3]))
        angle.append(np.rad2deg(Rotation.from_matrix(t[:3,:3].T@p[:3,:3]).magnitude()))
    return worlds,float(max(pos)),float(max(angle))


def run(folder,old,candidates,out):
    model=json.load(sys.stdin)
    if model["urdf_sha256"]!="7e0cde537d35598b9a8f582fe21d689dbaf817c47c6f1ee730e4806b30a8602b":
        raise ValueError("Different URDF")
    arm=ArmChain(model["chains"]["gripper_link"])
    torso=model["torso_lift_joint"]
    if (torso["parent"],torso["child"],torso["kind"])!=("base_link","torso_lift_link","prismatic"):
        raise ValueError("Wrong frozen lift chain")
    axis=vector(torso["axis"],"xyz","1 0 0")
    if not np.allclose(axis,[0,0,1],atol=1e-8,rtol=0):
        raise ValueError("Unexpected measured lift axis")
    mount=pose(vector(torso["origin"],"xyz","0 0 0"),
               Rotation.from_euler("xyz",vector(torso["origin"],"rpy","0 0 0")).as_matrix())
    pre=read(candidates)
    manifest=folder/"training_manifest.json"
    by_hash={r["sha256"]:r["job"] for r in read(manifest)["examples"]}
    rows=[]
    for r in pre["rows"]:
        if r["group"]!="train":
            continue
        j=by_hash[r["episode_sha256"]]
        name=f"level_{j['level']}_column_{j['column']:02d}"
        trace=folder/f"{name}_row_{j['row']}_trace.json"
        recording=read(folder/(name+".json"))["rows"][j["row"]-1]["recording"]
        if (sha(trace)!=r["trace_sha256"] or recording["sha256"]!=r["episode_sha256"]
                or tuple(recording["joint_names"])!=arm.names):
            raise ValueError("Changed archived arm feedback")
        steps=read(trace)["steps"]
        worlds,mm,deg=frame_check(arm,steps,mount,axis)
        report=dict(sku=r["sku"],row=r["row"],fk_max_mm=mm,fk_max_deg=deg,trace_sha256=sha(trace))
        for stage in ("initial","preclose"):
            proposal=r[stage]
            if mm>3. or deg>.5 or proposal["status"]!="candidate_only":
                report[stage]=dict(status="unverified_fk_frame" if mm>3. or deg>.5 else proposal["status"])
                continue
            # Frame zero starts from the first available measured state (after command 1).
            index=max(0,proposal["frame"]-1)
            q=steps[index]["measured_arm"]
            T=worlds[index]
            result={}
            for k in ("pregrasp","insertion") if stage=="initial" else ("insertion",):
                goal=target_pose(proposal[k+"_world_m"],proposal["forward_world"],proposal["closing_world"])
                result[k]=arm.solve(np.linalg.solve(T,goal),q)
                if result[k]["solved"]:
                    q=result[k]["q"]
            report[stage]=dict(status="checked_endpoints",**result)
        rows.append(report)
    if len(rows)!=39:
        raise ValueError("Incomplete trace-paired set")
    prefixes=[]
    known=read(old/"first_close_pairs.json")
    for r in known["rows"]:
        path=old/"learned"/(r["lane"]+"_row_1_trace.json")
        if sha(path)!=r["trace_sha256"][1]:
            raise ValueError("Changed C6 recovery trace")
        steps=clean_prefix(read(path)["steps"])
        n=r["window_step"]
        if n>len(steps) or n<2 or n%6:
            raise ValueError("Missing original guarded boundary")
        plan=brake_path(steps[n-2]["command_arm"],steps[n-1]["command_arm"],arm.bounds)
        margin=np.minimum(plan-arm.bounds[:,0],arm.bounds[:,1]-plan)
        prefixes.append(dict(sku=r["sku"],window=n,trace_sha256=sha(path),brake_ticks=len(plan),
                             min_joint_margin_rad=float(margin.min())))
    if len(prefixes)!=11:
        raise ValueError("Incomplete set of correction windows")
    write(out,dict(protocol="frozen_urdf_limit_bounded_endpoint_kinematics_v2",urdf_sha256=model["urdf_sha256"],
                  arm_chain=arm.names,source_proposals_sha256=sha(candidates),commands_sent=0,
                  driver_sha256=sha(Path(__file__)),gripper_chain=model["chains"]["gripper_link"],
                  torso_lift_joint=torso,
                  kinematics_sha256=sha(Path(__file__).with_name("depth_grasp_offline_kinematics.py")),
                  rows=rows,braking=prefixes))
    for k in ("initial","preclose"):
        group=[x[k] for x in rows if x[k]["status"]=="checked_endpoints"]
        print(k,len(group),sum(all(v["solved"] for v in x.values() if isinstance(v,dict)) for x in group),flush=True)
    print("verified brake bounds",len(prefixes),"min margin",min(x["min_joint_margin_rad"] for x in prefixes))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","candidates","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
