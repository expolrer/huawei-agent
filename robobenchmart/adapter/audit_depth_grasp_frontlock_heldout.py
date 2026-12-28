"""Apply frozen raw-depth front lock and both visibility masks to nine isolated validation columns."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from audit_depth_grasp_cross_view import read, write
from audit_depth_grasp_frontlock import blind, plan_xz, score, sha
from depth_grasp_frontlock import rays, world_slot
from depth_grasp_frontlock_mask import visible_mask, overlap_metrics
from depth_grasp_cross_view import projection


def run(folder,old,out):
    roster=read(Path(__file__).with_name("frontlock_validation_roster.json"))
    freeze=read(folder/"crossview_v2/blind_manifest.json")
    graphfile=old/"planogram.json"
    cohorts=read(folder/"capture_protocol.json")
    if (freeze["projection_sha256"]!=sha(Path(__file__).with_name("depth_grasp_cross_view.py"))
            or freeze["parent_manifest_sha256"]!=sha(folder/"mask_v1/blind_manifest.json")
            or sha(graphfile)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
            or sha(folder/"manifest.json")!=cohorts["source_scene_sha256"]
            or read(folder/"mask_v1/blind_manifest.json")["mask_source_sha256"]!=sha(Path(__file__).with_name("depth_grasp_frontlock_mask.py"))):
        raise ValueError("Unrecognized frozen method or planogram")
    keys=lambda r:(r["level"],r["column"])
    hold=set(map(tuple,cohorts["excluded_validation_columns"]))
    train={keys(r["job"]) for r in read(folder/"training_manifest.json")["examples"]}
    if len(roster)!=9 or {keys(r) for r in roster}!=hold or train&hold:
        raise ValueError("Unexpected validation population")
    for r in roster:
        if (r["split"]!="validation" or r["status"]!="accepted"
                or sha(folder/"unseen9_inputs"/r["file"])!=r["sha256"]):
            raise ValueError("Source identities changed")
    cats={i["sku"]:i for g in read(folder/"manifest.json")["per_level_catalog"].values() for i in g}
    graph=read(graphfile)["graph"]
    donor=read(old/"geometry/level_4_column_06.json")
    cal=donor["rows"][0]["initial_fingerprint"]["slot"]
    out.mkdir()
    sealed=[]
    for r in roster:
        sku=r["sku"]
        src=folder/"unseen9_inputs"/r["file"]
        if sku==donor["sku"]:
            raise ValueError("Self calibration")
        slot=world_slot(cal,plan_xz(graph,donor["sku"]),plan_xz(graph,sku))
        pred=blind(src,slot)
        track=out/(src.stem+"_supports.json")
        write(track,[[s,h,[v.tolist() for v in pix]] for s,h,pix in pred])
        with np.load(src,allow_pickle=False) as raw:
            ds,ps,ks,rr,mm=[],[],[],[],[]
            for n,s in enumerate(("head","wrist")):
                d=raw[s+"_depth_raw_mm"]
                p=raw[s+"_cam2world_gl"]
                k=raw[s+"_intrinsic_cv"]
                ray=rays(d.shape[1:],k[0])
                ds.append(d); ps.append(p); ks.append(k); rr.append(ray)
                mm.append(np.stack([visible_mask(di,ray,pi,slot,h,px[n],cats[sku]["diameter_m"],cats[sku]["height_m"])
                                    for di,pi,(_,h,px) in zip(d,p,pred)]))
            fused=mm[0].copy()
            for i in np.flatnonzero(~fused.any(axis=(1,2))&mm[1].any(axis=(1,2))):
                fused[i]=projection(ds[1][i],mm[1][i],rr[1],ds[0][i],ks[0][i],ps[1][i],ps[0][i])
        masks=out/(src.stem+"_masks.npz")
        with masks.open("xb") as stream:
            np.savez_compressed(stream,head_v1=mm[0],head_v2=fused,wrist=mm[1])
        sealed.append(dict(r,track=track.name,track_sha256=sha(track),masks=masks.name,masks_sha256=sha(masks)))
    seal=out/"blind_manifest.json"
    write(seal,dict(protocol="isolated_nine_unchanged_v1_v2",source=sha(Path(__file__)),
                    trained_predictions_manifest=sha(folder/"crossview_v2/blind_manifest.json"),
                    commands_sent=0,used_truth=False,records=sealed))
    episodes=[]
    for r in sealed:
        src=folder/"unseen9_inputs"/r["file"]
        if (sha(src)!=r["sha256"] or sha(out/r["track"])!=r["track_sha256"] or sha(out/r["masks"])!=r["masks_sha256"]):
            raise ValueError("Changed artifact before scoring")
        tr=[(s,h,[np.asarray(v,int) for v in pix]) for s,h,pix in read(out/r["track"])]
        report=score(src,tr)
        with np.load(out/r["masks"]) as masks,np.load(src) as truth:
            levels={s:overlap_metrics(masks[s],truth["wrist_mask" if s=="wrist" else "head_mask"])
                    for s in ("head_v1","head_v2","wrist")}
        episodes.append(dict(sku=r["sku"],row=r["row"],frame_support=report,overlap=levels))
    counts=Counter(f["label"] for ep in episodes for f in ep["frame_support"]["frames"])
    def metrics(name):
        frames=[f for ep in episodes for f in ep["overlap"][name]]
        vis=[f for f in frames if f["visible"]]
        return dict(visible=len(vis),empty_on_visible=sum(not f["predicted"] for f in vis),
                    predicted_when_invisible=sum(not f["visible"] and bool(f["predicted"]) for f in frames),
                    mean_iou=float(np.mean([f["iou"] for f in vis])),below_half=sum(f["iou"]<.5 for f in vis))
    added=[b for ep in episodes for a,b in zip(ep["overlap"]["head_v1"],ep["overlap"]["head_v2"])
           if not a["predicted"] and b["predicted"]]
    stats=dict(frames=sum(counts.values()),counts=dict(counts),all_supported=sum(ep["frame_support"]["supported_all_frames"] for ep in episodes),
               masks={s:metrics(s) for s in ("head_v1","head_v2","wrist")},added=len(added),
               zero_overlap_in_added=sum(not f["intersection"] for f in added),
               added_ge_half=sum(f["iou"] is not None and f["iou"]>=.5 for f in added))
    write(out/"scores.json",dict(manifest_sha256=sha(seal),stats=stats,episodes=episodes,
        meaning="Nine archived isolated original validation recordings, one per column, not successive retirement. GT only used after all outputs were sealed."))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("folder","old","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.folder,a.old,a.out)
