"""Score a frozen camera-only predictor on full recordings. Truth is read after inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from depth_grasp_frontlock import FrontLock, rays, world_slot


SOURCES=[
    (90,"TonicWaterCan",1,"ed553d6011cb1891fafd3afa7b787a8969dbaa338413922ba1e51b3d71f3ecfd"),
    (95,"TonicWaterCan",2,"ccc8e2ba2b43990df91d6e3cc1841359a3f9244f1b2ebe88eaeebccf15fc8be7"),
    (100,"TonicWaterCan",3,"625b25fa1f2c30b4d3974845e96d2b9ae049e0506db6542ca31047597059eb65"),
    (510,"SportsDrinkPET",1,"c2e2f48155cdf4cdf8f608fd7a5b411663dc2b630ed0150cb249406984eb84a3"),
    (515,"SportsDrinkPET",2,"563e4c050301f4f15708c8e9977acb26583e86416eedc63138d235e44f0cef7d"),
    (520,"SportsDrinkPET",3,"19e0606dc06d328365ed45205175bc2b076e978af93dec9b55817b7063506f9c")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_xz(graph,sku):
    # Use the fixed merchandising plan's lateral/height coordinates, never row depth.
    poses=[np.asarray(edge[2]["matrix"]) for edge in graph if len(edge)>=3 and
           edge[0]=="world" and edge[1].split(":")[0].split(".")[-1]==sku]
    if len(poses)!=3:
        raise ValueError("Ambiguous planogram lane")
    xz=np.array([p[[0,2],3] for p in poses])
    if np.max(np.ptp(xz,axis=0))>.001:
        raise ValueError("No common lane centre and board height")
    return xz.mean(axis=0)


def blind(episode,slot):
    sides=("head","wrist")
    with np.load(episode,allow_pickle=False) as p:
        depths=[p[s+"_depth_raw_mm"] for s in sides]
        intr=[p[s+"_intrinsic_cv"] for s in sides]
        cams=[p[s+"_cam2world_gl"] for s in sides]
        stamps=p["stamp_s"]
    if (any(len(v)!=len(stamps) for v in depths+intr+cams) or not len(stamps)
            or not np.allclose(np.diff(stamps),1/20,atol=1e-5)
            or any(not np.allclose(k,k[:1]) for k in intr)
            or any(not np.isfinite(t).all() for t in cams)):
        raise ValueError("Incomplete or unsynchronized camera record")
    ray=[rays(d.shape[1:],k[0]) for d,k in zip(depths,intr)]
    tracker=FrontLock()
    return [tracker.update([d[i] for d in depths],ray,[c[i] for c in cams],slot) for i in range(len(stamps))]


def score(path,pred):
    with np.load(path,allow_pickle=False) as truth:
        mask=[truth[s+"_mask"] for s in ("head","wrist")]
        phases=truth["phase"]
    frames=[]
    for i,(state,hyp,pix) in enumerate(pred):
        views={}
        for s,m,idx in zip(("head","wrist"),mask,pix):
            hits=int(np.count_nonzero(m[i].ravel()[idx]))
            views[s]=dict(support=len(idx),on_target=hits,visible=int(np.count_nonzero(m[i])))
        # Never pool away disagreement between a close wrist and a distant head.
        qualified=[x["on_target"]/x["support"] for x in views.values() if x["support"]>=8]
        if state!="observed":
            label="abstained"
        elif not qualified:
            label="insufficient_support"
        elif min(qualified)>=.80:
            label="target_supported"
        elif max(qualified)<=.20:
            label="off_target"
        else:
            label="mixed"
        frames.append(dict(frame=i,phase=int(phases[i]),state=state,fit_xy_radius_m=hyp,
                           label=label,views=views))
    return dict(counts=dict(Counter(r["label"] for r in frames)),first_unsupported=next(
        (r["frame"] for r in frames if r["label"]!="target_supported"),None),
        supported_all_frames=all(r["label"]=="target_supported" for r in frames),frames=frames)


def run(folder,donor):
    plan=folder/"planogram.json"
    if sha(plan)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be":
        raise ValueError("Unexpected static plan")
    cal=json.loads(donor.read_text())
    if (cal["sku"],cal["level"],cal["column"])!=("PearCiderBottle",4,6):
        raise ValueError("Need an independent anchor lane")
    base=cal["rows"][0]["initial_fingerprint"]["slot"]
    graph=json.loads(plan.read_text())["graph"]
    args=[]
    for id_,sku,row,h in SOURCES:
        source=folder/f"ep_{id_:03}.npz"
        if sha(source)!=h:
            raise ValueError("Unverified recording: "+source.name)
        slot=world_slot(base,plan_xz(graph,cal["sku"]),plan_xz(graph,sku))
        args.append((id_,sku,row,h,source,slot))
    rows=[]
    for id_,sku,row,h,source,slot in args:
        result=score(source,blind(source,slot))
        print(sku,row,result["counts"],flush=True)
        rows.append(dict(episode=id_,sku=sku,row=row,source_sha256=h,**result))
    return dict(protocol="blind_trunk_frontlock_v1",read_only=True,commands_sent=0,
                calibrated_from="separate training column 4:6 fixture surrogate, not per-test actor poses",
                plan_sha256=sha(plan),anchor_sha256=sha(donor),
                tracker_sha256=sha(Path(__file__).with_name("depth_grasp_frontlock.py")),
                scorer_sha256=sha(Path(__file__)),scope="two training columns; per-pick lock reset, not held-out",
                limitation="binary target masks do not name off-target pixels; not object-centre or grasp-point ground truth",
                supported_all_frames=sum(r["supported_all_frames"] for r in rows),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("independent_anchor",type=Path)
    a=p.parse_args()
    data=run(a.folder,a.independent_anchor)
    with (a.folder/"frontlock_v1.json").open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False)
