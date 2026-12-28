"""Align observed post-step tool proximity with the actual C6 command schedule."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_depth_grasp_first_close_pairs import WINDOWS,gaps,relative
from audit_depth_grasp_successor_starts import grasp_transition
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest


def clean_prefix(steps):
    out=[]
    for i,f in enumerate(steps,1):
        if f["step"]!=i:
            raise ValueError("Nonconsecutive control trace")
        if not f["completed_guard_step"] or f["contacts"] or not f["event"]:
            break
        out.append(f)
    return out


def query_after(step,actual_length,chunk=EXECUTION_CHUNK):
    # Pose measured after applying command step; a new query would issue step+1.
    return step%chunk==0 and step<actual_length


def kinematics(frames,s):
    if s<7:
        return None
    window=frames[s-7:s]
    p=np.array([relative(f) for f in window])
    q=np.array([f["measured_arm"] for f in window])
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite pre-grasp kinematics")
    return dict(relative_tool_travel_over_300ms_mm=float(1000*np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
                last_joint_speed_peak_rad_s=float(20*np.abs(q[-1]-q[-2]).max()))


def neighbourhood(ref,frames,actual_length):
    rows=[]
    for f in frames:
        pos,angle=gaps(ref,f)
        s=f["step"]
        rows.append(dict(step=s,mm=pos,deg=angle,query_after=query_after(s,actual_length),
                         gripper_command=f["command_gripper"]))
    near=[r for r in rows if r["mm"]<=15 and r["deg"]<=5]
    sampled=[r for r in rows if r["query_after"]]
    return dict(near=near,near_query_steps=[r["step"] for r in near if r["query_after"]],
                closest_position_query=min(sampled,key=lambda r:r["mm"]) if sampled else None,
                query_brackets=[r for r in sampled if any(abs(r["step"]-n["step"])<EXECUTION_CHUNK for n in near)],
                near_motion=[kinematics(frames,n["step"]) for n in near])


def audit(root):
    prior=json.loads((root/"first_close_pairs.json").read_text())
    if prior["source_checkpoint"]!="5ca3e0ecf1cb30a98c48c0c914878eac994842e71735440f31e6e3af5a60130f":
        raise ValueError("Unknown policy")
    old={r["lane"]:r for r in prior["rows"]}
    result=[]
    for (level,col),window in WINDOWS.items():
        k=f"level_{level}_column_{col:02}"
        paths=[root/g/(k+"_row_1_trace.json") for g in ("geometry","learned")]
        if old[k]["trace_sha256"]!=[digest(p) for p in paths] or old[k]["window_step"]!=window:
            raise ValueError("Different trace or intervention window")
        geo,live=[json.loads(p.read_text())["steps"] for p in paths]
        stages=grasp_transition(geo)
        first=stages["first_strong_close_step"]
        hold=stages["first_confirmed_hold_step"]
        if not first or not hold or first<2 or geo[first-2]["event"]["held"] or geo[first-2]["command_gripper"]<=0:
            raise ValueError("No unheld open observation before expert closure")
        pre=geo[first-2]
        stable=geo[hold-1]
        prefix=clean_prefix(live)
        pre_n=neighbourhood(pre,prefix,len(live))
        stable_n=neighbourhood(stable,prefix,len(live))
        if len(stable_n["near"])!=old[k]["near_count"]:
            raise ValueError("Stable hold comparison did not reproduce prior counting")
        result.append(dict(sku=old[k]["sku"],lane=k,window=window,expert_close_step=first,
                           expert_preclose_motion=kinematics(geo,first-1),
                           expert_preclose_to_confirmed_mm_deg=gaps(pre,stable),
                           live_vs_expert_preclose=pre_n,live_vs_expert_hold=stable_n))
    return dict(protocol="post_command_pose_vs_next_query_v1",period_steps=EXECUTION_CHUNK,
                timing="camera sampling inferred from C6 control loop; step zero lacks measured TCP; no model counterfactual",
                prior_sha256=digest(root/"first_close_pairs.json"),rows=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("old",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=audit(a.old)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for r in result["rows"]:
        n=r["live_vs_expert_preclose"]
        print(r["sku"],[v["step"] for v in n["near"]],n["near_query_steps"])
