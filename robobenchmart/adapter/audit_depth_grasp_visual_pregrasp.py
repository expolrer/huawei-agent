"""Replay pregrasp proposals on frozen camera estimates; score against prior TCP only."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, read_prediction, write
from depth_grasp_frontlock import rays, world_slot
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_visual_pregrasp import measured_pixels_in_slot, pregrasp_candidate
from score_depth_grasp_frontlock_stock import verify_steps


def run(folder,old,frozen,out,blind_masks=None):
    seal=frozen/"blind_manifest.json"
    plan=old/"planogram.json"
    scene=folder/"manifest.json"
    training=folder/"training_manifest.json"
    held=folder/"heldout9_frozen/blind_manifest.json"
    rec=read(seal)
    train=read(training)
    cap=folder/"capture_protocol.json"
    if (rec["used_truth"] or rec["commands_sent"] or rec["source_training_sha256"]!=sha(training)
            or rec["original_validation_parent"]!=sha(held)
            or sha(cap)!=train["capture_protocol_sha256"] or sha(scene)!=read(cap)["source_scene_sha256"]
            or sha(plan)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"):
        raise ValueError("Incorrect frozen input")
    refs=dict(train={r["sha256"]:r["job"] for r in train["examples"]},
              regression9={r["sha256"]:r for r in read(held)["records"]})
    mask_records={}
    if blind_masks is not None:
        for group in refs:
            m=read(blind_masks/group/"blind_manifest.json")
            if m["used_truth"] or m["commands_sent"] or m["track_manifest_sha256"]!=sha(seal):
                raise ValueError("Masks are not bound to the same frozen tracks")
            index={r["source_sha256"]:r for r in m["records"]}
            if set(index)!=set(refs[group]) or len(m["records"])!=len(index):
                raise ValueError("Mask cohort differs from the track cohort")
            mask_records[group]=index
    graph=read(plan)["graph"]
    catalogue={r["sku"]:r for g in read(scene)["per_level_catalog"].values() for r in g}
    rows=[]
    for x in rec["records"]:
        group=x["group"]
        job=refs[group][x["sha256"]]
        path=Path(x["source"]).resolve(strict=True)
        allowed=(folder.resolve(),old.resolve()) if group=="train" else ((folder/"unseen9_inputs").resolve(),)
        if path.parent not in allowed or sha(path)!=x["sha256"]:
            raise ValueError("Input identity changed")
        track=read_prediction(frozen,x,path,job)
        sku,row=job["sku"],job["row"]
        donor=old/"geometry"/("level_2_column_03.json" if sku=="PearCiderBottle" else "level_4_column_06.json")
        cal=read(donor)
        slot=world_slot(cal["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,cal["sku"]),plan_xz(graph,sku))
        spec=catalogue[sku]
        envelope=SlotEnvelope(spec["diameter_m"],spec["first_row_setback_m"])
        evidence=dict(group=group,sku=sku,row=row,episode_sha256=x["sha256"],anchor_sha256=sha(donor))
        with np.load(path,allow_pickle=False) as raw:
            if (len(raw["stamp_s"])!=len(track) or not len(track)
                    or not np.allclose(np.diff(raw["stamp_s"]),.05,atol=1e-5)):
                raise ValueError("Unexpected camera timing")
            closing=np.flatnonzero(raw["action"][:,7]<-.5)
            if not len(closing) or closing[0]<1:
                raise ValueError("Expected a recorded pre-close observation")
            t=int(closing[0])
            extra=None
            if blind_masks is not None:
                mr=mask_records[group][x["sha256"]]
                mask_path=blind_masks/group/mr["predicted"]
                if (mask_path.parent!=blind_masks/group or mr["episode"]!=path.name
                        or (mr["sku"],mr["row"])!=(sku,row) or sha(mask_path)!=mr["prediction_sha256"]):
                    raise ValueError("Unverified mask input")
                with np.load(mask_path,allow_pickle=False) as m:
                    extra={s:m[s][[0,t]] for s in ("head","wrist")}
                evidence["mask_sha256"]=mr["prediction_sha256"]
            supports=[[],[]]
            for k,side in enumerate(("head","wrist")):
                depth=raw[side+"_depth_raw_mm"]
                intr=raw[side+"_intrinsic_cv"]
                cam=raw[side+"_cam2world_gl"]
                for j,i in enumerate((0,t)):
                    d=depth[i]
                    pixels=track[i][2][k]
                    if extra is not None:
                        mask=extra[side][j]
                        if mask.shape!=d.shape or not np.isin(mask,[0,1]).all():
                            raise ValueError("Unaligned binary mask")
                        pixels=np.flatnonzero(mask)
                    supports[j].append(measured_pixels_in_slot(d,rays(d.shape,intr[i]),pixels,cam[i],slot))
            for k,(name,i) in enumerate((("initial",0),("preclose",t))):
                status,estimate,_=track[i]
                evidence[name]=dict(frame=i,**pregrasp_candidate(envelope,spec["height_m"],
                        estimate if status=="observed" else None,supports[k],slot,row-1))
            if group=="train":
                trace=folder/f"level_{job['level']}_column_{job['column']:02d}_row_{row}_trace.json"
                steps=read(trace)["steps"]
                verify_steps(raw,steps)
                evidence["trace_sha256"]=sha(trace)
                p=evidence["preclose"]
                if p["status"]=="candidate_only":
                    gap=np.asarray(p["insertion_world_m"])-steps[t-1]["measured_tcp_xyz"]
                    p["expert_gap_mm"]=float(1000*np.linalg.norm(gap))
                    p["expert_gap_slot_mm"]=(1000*gap@slot[:3,:3]).tolist()
        rows.append(evidence)
    groups=Counter(r["group"] for r in rows)
    if groups!={"train":39,"regression9":9} or len({r["episode_sha256"] for r in rows})!=48:
        raise ValueError("Incomplete roster")
    totals={g:{stage:dict(Counter(r[stage]["status"] for r in rows if r["group"]==g))
               for stage in ("initial","preclose")} for g in groups}
    write(out,dict(protocol="camera_only_fixed_grasp_band_shadow_candidate_v1",commands_sent=0,
                   support_source="frozen_instance_mask_raw_depth" if blind_masks is not None else "surface_normal_inliers",
                   meaning="No IK, collision, contact or closure validation. Expert pre-close labels choose only evaluation frames.",
                   visual_manifest_sha256=sha(seal),driver_sha256=sha(Path(__file__)),
                   proposer_sha256=sha(Path(__file__).with_name("depth_grasp_visual_pregrasp.py")),
                   stats=totals,rows=rows))
    print(totals)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","old","frozen","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--blind-masks",type=Path)
    run(**vars(parser.parse_args()))
