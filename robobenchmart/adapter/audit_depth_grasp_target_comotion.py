"""Measure target/tool co-motion on replayed depth, without a grasp oracle in the feature."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from depth_grasp_grip_observer import ApertureHoldCandidate
from depth_grasp_target_anchor import TargetDepthUnavailable, anchor_from_mask, digest, load


def follows_tool(points, tcp, tool_quat, *, minimum_m=.010, drift_m=.010):
    points,tcp,tool_quat=(np.asarray(a,dtype=float) for a in (points,tcp,tool_quat))
    if points.shape!=(6,3) or tcp.shape!=(6,3) or tool_quat.shape!=(6,4):
        raise ValueError("Expected six synchronous observations and measured tool poses")
    if (not (np.isfinite(points).all() and np.isfinite(tcp).all() and np.isfinite(tool_quat).all())
            or np.any(np.linalg.norm(tool_quat,axis=1)<1e-8)):
        return False
    direction=tcp[-1]-tcp[0]
    travel=float(np.linalg.norm(direction))
    if travel<minimum_m or float(np.dot(points[-1]-points[0],direction)/travel)<.6*travel:
        return False
    rel=Rotation.from_quat(tool_quat[:,[1,2,3,0]]).inv().apply(points-tcp)
    return bool(np.max(np.linalg.norm(rel-rel[0],axis=1))<=drift_m)


def read_episode(rec, collection):
    job=rec["job"]
    folder=collection/f"level_{job['level']}_column_{job['column']:02d}"
    trial=load(folder/"lane.json")
    row=trial["rows"][job["row"]-1]
    if (not trial["completed_without_prior_row_disturbance"] or trial["reset_after_start"]
            or row["actor"]!=job["actor"] or not row["held_clear"] or row["recording"]["sha256"]!=rec["sha256"]):
        raise ValueError("Not a certified capture of this target")
    if Path(row["trace"]).name!=row["trace"]:
        raise ValueError("Unexpected independent trace path")
    seq=load(folder/row["trace"])["steps"]
    path=Path(rec["file"]).resolve(strict=True)
    if not path.is_relative_to((folder/"episodes").resolve()) or digest(path)!=rec["sha256"]:
        raise ValueError("Training record escaped its verified receipt")
    with np.load(path,allow_pickle=False) as z:
        if (len(seq)!=len(z["state"]) or len(seq)!=rec["frames"]
                or not np.allclose(z["state"][1:,:7],[f["measured_arm"] for f in seq[:-1]],atol=1e-5,rtol=0)):
            raise ValueError("Depth and measured robot state are not on the same clock")
        frames=[z[k] for k in ("head_depth_raw_mm","head_mask","head_intrinsic_cv","head_cam2world_gl")]
    points=np.full((len(seq)-1,3),np.nan)
    for i in range(1,len(seq)):
        try:
            centre,_,r,p=anchor_from_mask(*(a[i] for a in frames))
        except TargetDepthUnavailable:
            continue
        points[i-1]=r@centre+p
    tcp=np.asarray([f["measured_tcp_xyz"] for f in seq[:-1]])
    quat=np.asarray([f["measured_tcp_quat"] for f in seq[:-1]])
    observer=ApertureHoldCandidate()
    truth_start=grip_start=vision_start=combined_start=None
    hits=[]
    for i,step in enumerate(seq[:-1]):
        if (step["step"]!=i+1 or not step["completed_guard_step"] or not step["event"] or step["contacts"]):
            raise ValueError("A certified trajectory has a missing or rejected step")
        grip=observer.observe(i+1,step["command_gripper"],step["measured_gripper"])
        if grip and grip_start is None:
            grip_start=i+1
        if i<5:
            continue
        sl=slice(i-5,i+1)
        held=all(f["event"]["held"] for f in seq[sl])
        if held and truth_start is None:
            truth_start=i+1
        vision=follows_tool(points[sl],tcp[sl],quat[sl])
        if vision and vision_start is None:
            vision_start=i+1
        if vision and grip and combined_start is None:
            combined_start=i+1
        if vision:
            hits.append((i+1,held,grip))
    return dict(sku=job["sku"],level=job["level"],column=job["column"],row=job["row"],
                visible_target_frames=int(np.count_nonzero(np.isfinite(points).all(axis=1))),frames=len(points),
                truth_first_hold=truth_start,aperture_first=grip_start,vision_first=vision_start,combined_first=combined_start,
                vision_before_hold=sum(not h for _,h,_ in hits),
                combined_before_hold=sum(not h and g for _,h,g in hits))


def audit(rebuilt):
    p=rebuilt/"training_manifest.json"
    manifest=load(p)
    coll=rebuilt/"collection"
    if (manifest["capture_protocol_sha256"]!=digest(coll/"protocol.json")
            or len(manifest["examples"])!=load(coll/"finished.json")["verified"]*3):
        raise ValueError("The audited data is not the original verified training cohort")
    return dict(training_observations_only=True,actions_issued=0,records=[read_episode(r,coll) for r in manifest["examples"]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt",type=Path,required=True)
    out=audit(parser.parse_args().rebuilt)
    print(json.dumps(out,indent=2))
