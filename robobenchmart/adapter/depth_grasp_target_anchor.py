"""Learn a target-relative closing point from independently replayed fixed-station demonstrations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_grasp_contract import save_json
from verify_depth_grasp_lane_evidence import corrected_scene_training_gate


CV_TO_GL=np.array([1.,-1.,-1.])


class TargetDepthUnavailable(ValueError):
    """The synchronized target observation contains too few valid pixels."""


def load(path):
    return json.loads(path.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def anchor_from_mask(depth_mm, mask, intrinsic, cam2world_gl):
    depth=np.asarray(depth_mm,dtype=float)
    mask=np.asarray(mask,dtype=bool)
    k=np.asarray(intrinsic,dtype=float)
    pose=np.asarray(cam2world_gl,dtype=float)
    if (depth.ndim!=2 or mask.shape!=depth.shape or k.shape!=(3,3) or pose.shape!=(4,4) or
            not np.isfinite(k).all() or not np.isfinite(pose).all() or k[0,0]<=0. or k[1,1]<=0. or
            not np.allclose(pose[3],[0.,0.,0.,1.],rtol=0,atol=1e-6)):
        raise ValueError("Invalid depth observation or camera calibration")
    r=pose[:3,:3]*CV_TO_GL
    if not np.allclose(r.T@r,np.eye(3),rtol=0,atol=1e-5) or np.linalg.det(r)<=0.:
        raise ValueError("Camera rotation is not an orientation-preserving rigid transform")
    y,x=np.where(mask&np.isfinite(depth)&(depth>0.)&(depth<3500.))
    if len(x)<16:
        raise TargetDepthUnavailable("Target depth is not visible enough to anchor a grasp")
    z=depth[y,x]*.001
    points=np.c_[(x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z]
    lo,centre,hi=np.percentile(points,[10,50,90],axis=0)
    return centre,hi-lo,r,pose[:3,3]


def predict_offset(model, shape):
    feature=(shape-model["center"])/model["scale"]
    distance=np.linalg.norm(feature-model["features"],axis=1)
    if float(np.min(distance))>3.:
        raise ValueError("Target shape is outside the fitted visual-anchor support")
    kernel=np.exp(-.7*(distance**2)/len(shape))
    return model["mean"]+kernel@model["weights"]


def fit_offsets(shapes, offsets):
    shapes=np.asarray(shapes,dtype=float)
    offsets=np.asarray(offsets,dtype=float)
    if (len(shapes)<3 or shapes.shape!=offsets.shape or shapes.shape[1:]!=(3,) or
            not np.isfinite(shapes).all() or not np.isfinite(offsets).all()):
        raise ValueError("Invalid visual-anchor fit examples")
    center=shapes.mean(0)
    scale=np.maximum(shapes.std(0),.012)
    features=(shapes-center)/scale
    mean=offsets.mean(0)
    kernel=np.exp(-.7*((features[:,None]-features[None,:])**2).mean(-1))
    weights=np.linalg.solve(kernel+.1*np.eye(len(shapes)),offsets-mean)
    return dict(center=center,scale=scale,features=features,mean=mean,weights=weights)


def world_goal(model, depth_mm, mask, intrinsic, cam2world_gl):
    centre,shape,r,p=anchor_from_mask(depth_mm,mask,intrinsic,cam2world_gl)
    return p+r@(centre+predict_offset(model,shape))


def read_verified_example(record, collection):
    job=record["job"]
    file=Path(record["file"]).resolve(strict=True)
    row_dir=collection/f"level_{job['level']}_column_{job['column']:02d}"
    if not file.is_relative_to((row_dir/"episodes").resolve()) or digest(file)!=record["sha256"]:
        raise ValueError("Unexpected record location or changed training file")
    lane=load(row_dir/"lane.json")
    pick=lane["rows"][job["row"]-1]
    if (not lane["completed_without_prior_row_disturbance"] or pick["actor"]!=job["actor"] or
            pick["recording"]["sha256"]!=record["sha256"] or Path(pick["trace"]).name!=pick["trace"]):
        raise ValueError("Frame source is not a complete independently accepted lane")
    trace=row_dir/pick["trace"]
    steps=load(trace)["steps"]
    with np.load(file,allow_pickle=False) as data:
        close=np.flatnonzero(data["phase"]==1)
        if len(close)==0 or int(close[0])<1 or len(steps)!=len(data["state"]):
            raise ValueError("Missing phase-aligned closing state and trace")
        t=int(close[0])
        previous=steps[t-1]
        # Observations are saved before tick t; the previous tick supplies the measured TCP.
        if (previous["phase"]!=0 or not previous["completed_guard_step"] or previous["step"]!=t or
                not np.allclose(previous["measured_arm"],data["state"][t,:7],rtol=0,atol=1e-5)):
            raise ValueError("Closing TCP is not synchronized to the supervised state")
        centre,shape,r,p=anchor_from_mask(data["head_depth_raw_mm"][0],data["head_mask"][0],
                                         data["head_intrinsic_cv"][0],data["head_cam2world_gl"][0])
    measured=np.asarray(previous["measured_tcp_xyz"],dtype=float)
    if measured.shape!=(3,) or not np.isfinite(measured).all():
        raise ValueError("Invalid measured grasp endpoint")
    offset=r.T@(measured-p)-centre
    return dict(id=job["id"],actor=job["actor"],level=job["level"],column=job["column"],row=job["row"],
                shape_m=shape.tolist(),target_relative_tcp_cv_m=offset.tolist(),phase_first_close_index=t,
                trace_sha256=digest(trace),episode_sha256=record["sha256"])


def main(rebuilt, output):
    finish=load(rebuilt/"finished.json")
    collection=rebuilt/"collection"
    protocol=load(collection/"protocol.json")
    manifest=load(rebuilt/"training_manifest.json")
    records=manifest["examples"]
    allowed,lanes,levels=corrected_scene_training_gate(records,protocol["excluded_validation_columns"])
    if (not allowed or not finish["fitted"] or lanes!=finish["accepted_lanes"] or levels!=manifest["layer_coverage"] or
            digest(collection/"protocol.json")!=manifest["capture_protocol_sha256"]):
        raise ValueError("Visual anchor requires a complete replay-accepted fixed-station cohort")
    examples=[read_verified_example(record,collection) for record in records]
    shape=np.asarray([e["shape_m"] for e in examples])
    offset=np.asarray([e["target_relative_tcp_cv_m"] for e in examples])
    groups=[(e["level"],e["column"]) for e in examples]
    audit=[]
    for group in sorted(set(groups)):
        held=np.asarray([g==group for g in groups])
        model=fit_offsets(shape[~held],offset[~held])
        for index in np.flatnonzero(held):
            score=dict(id=examples[index]["id"],fit_excluded_column=list(group),error_m=None)
            try:
                score["error_m"]=float(np.linalg.norm(predict_offset(model,shape[index])-offset[index]))
            except ValueError as exc:
                score["rejection"]=str(exc)
            audit.append(score)
    output.mkdir()
    weights=output/"visual_anchor.npz"
    np.savez_compressed(weights,protocol="fixed_scene_visual_anchor_v1",**fit_offsets(shape,offset))
    save_json(output/"examples.json",examples)
    save_json(output/"leave_one_column_out.json",audit)
    save_json(output/"finished.json",dict(protocol="fixed_scene_visual_anchor_v1",lanes=lanes,examples=len(examples),
        rebuilt_manifest_sha256=digest(rebuilt/"training_manifest.json"),weights_sha256=digest(weights),
        excluded_validation_columns=protocol["excluded_validation_columns"],
        output="target-relative approach endpoint only; requires IK and complete safety-guarded action planning",
        has_closed_loop_validation=False,promoted=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    main(**vars(p.parse_args()))
