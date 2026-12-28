"""Offline DiT and camera-loss ablations on the independently replayed FC138 episode."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from audit_depth_grasp_c6_first_close import classify
from audit_depth_grasp_finger_cue import swap_opening
from audit_depth_grasp_frontlock import plan_xz, score, sha
from audit_depth_grasp_frontlock_cohort import continuous_lock_violation, read, write
from audit_depth_grasp_mask_prefix_control import FEATURES, REFERENCE, SEEDS, RebuiltDiTPolicy, score_prefix
from depth_grasp_frontlock import world_slot, rays
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import observe_pick
from depth_grasp_normal_frontlock import NormalFrontLock
from score_depth_grasp_frontlock_stock import verify_steps


def recover_inputs(record, audited):
    seal=read(audited/"blind_manifest.json")
    audit=read(audited/"audit.json")
    accept=read(record/"acceptance.json")
    src=record/accept["replayed_first_handoff"]["file"]
    masks=audited/"blind_masks.npz"
    if (not accept["accepted"] or seal["used_truth"] or seal["commands_sent"]
            or sha(src)!=seal["source_sha256"] or sha(masks)!=seal["mask_sha256"]
            or audit["blind_manifest_sha256"]!=sha(audited/"blind_manifest.json")
            or sha(record/"lane_row_1_trace.json")!=audit["source_hashes"]["level_2_column_03/lane_row_1_trace.json"]["sha256"]):
        raise ValueError("Unbound or changed FC138 inputs")
    return src,masks,audit


def decode(source,masks,fit,close):
    torch.set_num_threads(1)
    p=read(fit/"new_protocol.json")
    if sha(fit/"new.pt")!=REFERENCE or read(fit/"new_finished.json")["candidate_sha256"]!=REFERENCE or len(p["training_episode_ids"])!=97:
        raise ValueError("Wrong archived 97-example checkpoint")
    model=RebuiltDiTPolicy(fit/"new.pt","cpu",p["rebuilt_manifest_sha256"],p["aligned_training_view_sha256"],
                          p["corrective_training_view_sha256"],expected_late_corrective_view=p["late_corrective_training_view_sha256"],
                          expected_next_row_view=p["next_row_training_view_sha256"])
    with np.load(source,allow_pickle=False) as s,np.load(masks,allow_pickle=False) as a:
        data={k:s[k] for k in FEATURES}
        mask=a["head"]
        labels=s["action"]
    if mask.shape!=data["head_mask"].shape or close!=np.flatnonzero(labels[:,7]<-.5)[0]:
        raise ValueError("Mask or causal close time changed")
    windows=dict(brake_start=0,recovery_start=9,c6_crossing=(close//6)*6,first_close=close,post_close=close+1)
    frame=lambda i:{k:x[i:i+1] for k,x in data.items()}
    rows=[]
    for window,i in windows.items():
        gt=frame(i)
        variants=[("gt",gt),("blind",dict(gt,head_mask=mask[i:i+1]))]
        if window=="first_close":
            variants.append(("post_finger_counterfactual",swap_opening(gt,frame(i+1))))
        if window=="post_close":
            variants.append(("pre_finger_counterfactual",swap_opening(gt,frame(i-1))))
        for name,obs in variants:
            for seed in SEEDS:
                with torch.inference_mode():
                    pred=model.predict(obs,torch.Generator("cpu").manual_seed(seed))[:6]
                s=score_prefix(pred,labels[i:i+6])
                if i<=close<i+6:
                    s["first_close_class"]=classify(s["predicted_grip"],close-i)
                rows.append(dict(window=window,frame=i,variant=name,seed=seed,**s))
    return rows


def camera_dropouts(source,cohort,old,record,audit,out):
    close=audit["dit"]["close"]["first_close_frame"]
    donor=old/"geometry/level_4_column_06.json"
    anchor=read(donor)
    graph_file=old/"planogram.json"
    scene=cohort/"manifest.json"
    if (sha(graph_file)!="e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
            or sha(scene)!=read(cohort/"capture_protocol.json")["source_scene_sha256"]):
        raise ValueError("Calibration or catalogue changed")
    graph=read(graph_file)["graph"]
    slot=world_slot(anchor["rows"][0]["initial_fingerprint"]["slot"],plan_xz(graph,anchor["sku"]),plan_xz(graph,"PepsiPETProxy"))
    spec=next(r for g in read(scene)["per_level_catalog"].values() for r in g if r["sku"]=="PepsiPETProxy")
    diam,height=spec["diameter_m"],spec["height_m"]
    env=SlotEnvelope(diam,spec["first_row_setback_m"])
    with np.load(source,allow_pickle=False) as d:
        depths=[d[s+"_depth_raw_mm"] for s in ("head","wrist")]
        poses=[d[s+"_cam2world_gl"] for s in ("head","wrist")]
        intr=[d[s+"_intrinsic_cv"] for s in ("head","wrist")]
        stamps=d["stamp_s"]
    n=len(stamps)
    if any(len(r)!=n for r in depths+poses+intr) or not np.allclose(np.diff(stamps),.05,atol=1e-5):
        raise ValueError("Camera frame alignment changed")
    ray=[rays(d.shape[1:],k[0]) for d,k in zip(depths,intr)]
    zero=[np.zeros_like(d[0]) for d in depths]
    controls={"head_at_close":((0,),close-3,close+3),"wrist_at_close":((1,),close-3,close+3),
              "both_at_close":((0,1),close-3,close+3),
              "head_at_terminal":((0,),n-6,n),"wrist_at_terminal":((1,),n-6,n)}
    tracks={}
    for label,(miss,start,end) in controls.items():
        tracker=NormalFrontLock(diam,height)
        rows=[]
        for i in range(n):
            frames=[zero[k] if k in miss and start<=i<end else depths[k][i] for k in range(2)]
            mode,center,pixels=tracker.observe(frames,ray,[p[i] for p in poses],slot)
            rows.append((mode,center,[p.tolist() for p in pixels]))
        tracks[label]=rows
    predictions=out/"dropout_tracks.json.gz"
    with predictions.open("xb") as f:
        f.write(gzip.compress(json.dumps(tracks,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    write(out/"dropout_blind_manifest.json",dict(prediction_sha256=sha(predictions),source_sha256=sha(source),
                                                  controls=controls,used_truth=False,commands_sent=0))
    trace=read(record/"lane_row_1_trace.json")
    steps=[dict(t,step=i+1) for i,t in enumerate(trace["preparation"][138:]+trace["steps"])]
    result={}
    with np.load(source,allow_pickle=False) as raw:
        verify_steps(raw,steps)
        wrist=(raw["wrist_cam2world_gl"][:,:3,3]-slot[:3,3])@slot[:3,:3]
        for label,track in tracks.items():
            trace_rows=[(m,h,[np.asarray(x,int) for x in v]) for m,h,v in track]
            visual=observe_pick([(h if m=="observed" else None,[len(x) for x in v]) for m,h,v in trace_rows],
                                wrist[:,:2],raw["state"][:,7],env,0)
            labels=score(source,trace_rows)["frames"]
            _,start,end=controls[label]
            result[label]=dict(window_counts=Counter(r["label"] for r in labels[start:end]),
                               full_counts=Counter(r["label"] for r in labels),
                               first_lock_violation=continuous_lock_violation(trace_rows,steps,env,0),
                               terminal_visual_exit=visual["terminal_witness"])
    return result


def run(record,cohort,old,fit,out):
    source,masks,audit=recover_inputs(record,record/"first_row_blind_audit")
    out.mkdir()
    close=audit["dit"]["close"]["first_close_frame"]
    motion=decode(source,masks,fit,close)
    visuals=camera_dropouts(source,cohort,old,record,audit,out)
    write(out/"results.json",dict(protocol="fc138_paired_policy_and_camera_dropout_audit_v1",
                   source_sha256=sha(source),driver_sha256=sha(Path(__file__)),
                   checkpoint=REFERENCE,frames_used_for_inference_only=True,commands_sent=0,
                   dit=motion,visual=visuals))
    for w in ("brake_start","recovery_start","c6_crossing","first_close","post_close"):
        variants={r["variant"] for r in motion if r["window"]==w}
        for m in sorted(variants):
            group=[r for r in motion if r["window"]==w and r["variant"]==m]
            print(w,m,"arm_MAE",float(np.mean([r["raw_decoded_arm_mae_rad"] for r in group])),
                  "first_strong",sum(r["predicted_grip"][0]<-.5 for r in group),
                  dict(Counter(r["first_close_class"] for r in group if "first_close_class" in r)))
    print(visuals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("record","cohort","old","fit","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
