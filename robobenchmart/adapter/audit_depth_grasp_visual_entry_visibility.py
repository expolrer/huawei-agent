"""Measure depth visibility of the no-contact TCP centreline, not collision clearance."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_frontlock_cohort import read, write
from audit_depth_grasp_offline_ik import world_torso
from depth_grasp_offline_kinematics import ArmChain, pose, vector


def ray_status(points, depth_mm, intrinsic, camera):
    """Classify the point along the camera ray; a surface can hide free space."""
    if not np.isfinite(points).all() or not np.isfinite(camera).all() or not np.isfinite(intrinsic).all():
        raise ValueError("Invalid measured camera geometry")
    xyz=(points-camera[:3,3])@camera[:3,:3]
    z=-xyz[:,2]
    result=np.full(len(z),"out_of_view",dtype="<U24")
    front=np.flatnonzero(z>0)
    xx=np.rint(intrinsic[0,0]*xyz[front,0]/z[front]+intrinsic[0,2]).astype(int)
    yy=np.rint(-intrinsic[1,1]*xyz[front,1]/z[front]+intrinsic[1,2]).astype(int)
    inside=(xx>=0)&(yy>=0)&(xx<depth_mm.shape[1])&(yy<depth_mm.shape[0])
    indices=front[inside]
    observed=depth_mm[yy[inside],xx[inside]]
    good=(observed>0)&(observed<4000)
    result[indices[~good]]="missing_depth"
    result[indices[good]]=np.where(observed[good]-1000*z[indices[good]]>=5.,
                                   "free_ray","surface_or_occluded")
    return result


def run(folder,old,proposals,ik,connected,out):
    candidate=read(proposals)
    joints=read(ik)
    paths=read(connected)
    if (joints["source_proposals_sha256"]!=sha(proposals) or paths["source_ik_sha256"]!=sha(ik)
            or paths["collision_checked"] or paths["commands_sent"]!=0 or joints["commands_sent"]!=0):
        raise ValueError("Unmatched geometry or commanded data")
    train={r["sha256"]:r["job"] for r in read(folder/"training_manifest.json")["examples"]}
    arm=ArmChain(joints["gripper_chain"])
    torso=joints["torso_lift_joint"]
    axis=vector(torso["axis"],"xyz","0 0 1")
    mount=pose(vector(torso["origin"],"xyz","0 0 0"),
               Rotation.from_euler("xyz",vector(torso["origin"],"rpy","0 0 0")).as_matrix())
    src={(r["sku"],r["row"]):r for r in candidate["rows"] if r["group"]=="train"}
    rows=[]
    for p in paths["rows"]:
        sku,row=p["sku"],p["row"]
        if p["status"]!="kinematics_only":
            rows.append(dict(sku=sku,row=row,status=p["status"]))
            continue
        r=src[sku,row]
        j=train[r["episode_sha256"]]
        name=f"level_{j['level']}_column_{j['column']:02d}"
        record=read(folder/(name+".json"))["rows"][row-1]["recording"]
        trace=folder/f"{name}_row_{row}_trace.json"
        if r["episode_sha256"]!=record["sha256"] or sha(trace)!=p["trace_sha256"]:
            raise ValueError("Different recorded scene state")
        filename=Path(record["file"]).name
        paths_npz=[base/filename for base in (folder,old) if (base/filename).is_file()]
        if len(paths_npz)!=1 or sha(paths_npz[0])!=r["episode_sha256"]:
            raise ValueError("Different depth recording")
        T=world_torso(read(trace)["steps"][0],mount,axis)
        qs=np.asarray([p["entry_q"],*p["insertion_q"]])
        paired=np.stack([(qs[:-1]+qs[1:])*.5,qs[1:]],axis=1).reshape(-1,7)
        pos=np.stack([(T@arm.fk(q))[:3,3] for q in np.vstack((qs[0],paired))])
        entry=np.asarray(r["initial"]["pregrasp_world_m"])
        tip=np.asarray(r["initial"]["insertion_world_m"])
        direction=tip-entry
        along=((pos-entry)@direction)/(direction@direction)
        checked=pos[along<.70]
        with np.load(paths_npz[0],allow_pickle=False) as raw:
            status=[ray_status(checked,raw[s+"_depth_raw_mm"][0],raw[s+"_intrinsic_cv"][0],
                               raw[s+"_cam2world_gl"][0]) for s in ("head","wrist")]
        free=np.sum(np.stack(status)=="free_ray",axis=0)
        rows.append(dict(sku=sku,row=row,status="visibility_only",episode_sha256=r["episode_sha256"],
                         trace_sha256=p["trace_sha256"],points=len(free),both_free=int(np.sum(free==2)),
                         one_free=int(np.sum(free==1)),no_free_evidence=int(np.sum(free==0)),
                         per_view={s:Counter(v) for s,v in zip(("head","wrist"),status)}))
    if len(rows)!=39:
        raise ValueError("Incomplete fixed roster")
    evaluated=[x for x in rows if x["status"]=="visibility_only"]
    totals={k:sum(x[k] for x in evaluated) for k in ("points","both_free","one_free","no_free_evidence")}
    write(out,dict(protocol="opening_depth_observability_of_insertion_tcp_centreline_v1",commands_sent=0,
                   collision_checked=False,source_path_sha256=sha(connected),driver_sha256=sha(Path(__file__)),
                   source_model_sha256=sha(ik),rows=rows,count_by_status=Counter(r["status"] for r in rows),
                   evaluated=len(evaluated),all_points_one_or_two_views=sum(not x["no_free_evidence"] for x in evaluated),
                   totals=totals))
    print("candidates",len(evaluated),"complete centreline visibility",sum(not x["no_free_evidence"] for x in evaluated))
    print(totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("folder","old","proposals","ik","connected","out"):
        p.add_argument(a,type=Path)
    run(**vars(p.parse_args()))
