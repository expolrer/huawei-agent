"""Write blind head/wrist masks first; score only after all 39 recordings are sealed."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_depth_grasp_frontlock import blind,plan_xz,sha
from audit_depth_grasp_frontlock_cohort import read,write
from depth_grasp_frontlock import rays,world_slot
from depth_grasp_frontlock_mask import visible_mask,overlap_metrics


def run(folder,old,out):
    meta=folder/"training_manifest.json"
    if sha(meta)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6":
        raise ValueError("Unverified cohort")
    graph=read(old/"planogram.json")["graph"]
    if sha(old/"planogram.json")!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be" or sha(folder/"manifest.json")!=read(folder/"capture_protocol.json")["source_scene_sha256"]:
        raise ValueError("Unexpected slot geometry")
    cats={x["sku"]:x for group in read(folder/"manifest.json")["per_level_catalog"].values() for x in group}
    todo=[]
    for rec in read(meta)["examples"]:
        j=rec["job"]
        source=[p for base in (folder,old) if (p:=base/Path(rec["file"]).name).is_file()]
        if len(source)!=1 or sha(source[0])!=rec["sha256"] or j["split"]!="train":
            raise ValueError("Unknown source or held-out data")
        todo.append((j,source[0]))
    if len(todo)!=39 or len({p.name for _,p in todo})!=39:
        raise ValueError("Incomplete fixed roster")
    out.mkdir()
    sealed=[]
    scoring=[]
    sides=("head","wrist")
    for j,src in todo:
        sku=j["sku"]
        cal=read(old/"geometry"/("level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json"))
        if sku==cal["sku"]:
            raise ValueError("Self calibration")
        slot=world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,cal["sku"]),plan_xz(graph,sku))
        pred=blind(src,slot)
        masks={}
        with np.load(src,allow_pickle=False) as sensors:
            for k,side in enumerate(sides):
                depths=sensors[side+"_depth_raw_mm"]
                poses=sensors[side+"_cam2world_gl"]
                intr=sensors[side+"_intrinsic_cv"]
                if not np.allclose(intr,intr[:1]):
                    raise ValueError("Camera calibration not fixed")
                ray=rays(depths.shape[1:],intr[0])
                masks[side]=np.stack([visible_mask(d,ray,t,slot,hyp,px[k],cats[sku]["diameter_m"],cats[sku]["height_m"])
                                      for d,t,(_,hyp,px) in zip(depths,poses,pred)])
        dest=out/(src.stem+"_blind.npz")
        with dest.open("xb") as stream:
            np.savez_compressed(stream,**masks)
        sealed.append(dict(sku=sku,row=j["row"],episode=src.name,source_sha256=sha(src),predicted=dest.name,
                           prediction_sha256=sha(dest)))
    write(out/"blind_manifest.json",dict(protocol="raw_depth_seeded_surface_envelope_v1",records=sealed,
         mask_source_sha256=sha(Path(__file__).with_name("depth_grasp_frontlock_mask.py")),
         used_truth=False,commands_sent=0))
    for rec,(_,src) in zip(sealed,todo):
        predicted=out/rec["predicted"]
        if sha(predicted)!=rec["prediction_sha256"]:
            raise ValueError("Prediction changed before scoring")
        with np.load(predicted,allow_pickle=False) as p,np.load(src,allow_pickle=False) as truth:
            assessments={s:overlap_metrics(p[s],truth[s+"_mask"]) for s in sides}
            phase=truth["phase"].tolist()
        scoring.append(dict(sku=rec["sku"],row=rec["row"],episode=rec["episode"],phase=phase,**assessments))
    stats={}
    for s in sides:
        allframes=[f for r in scoring for f in r[s]]
        visible=[f["iou"] for f in allframes if f["visible"]]
        stats[s]=dict(frames=len(allframes),visible=len(visible),mean_iou_visible=float(np.mean(visible)),
                      p10_iou_visible=float(np.quantile(visible,.1)),visible_iou_below_half=sum(x<.5 for x in visible),
                      visible_but_no_prediction=sum(not f["predicted"] and bool(f["visible"]) for f in allframes),
                      not_visible_predicted=sum(bool(f["predicted"]) and not f["visible"] for f in allframes))
    write(out/"mask_scores.json",dict(blind_manifest_sha256=sha(out/"blind_manifest.json"),stats=stats,rows=scoring))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("folder","old","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.folder,a.old,a.out)
