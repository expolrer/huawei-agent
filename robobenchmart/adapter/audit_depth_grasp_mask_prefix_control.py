"""Paired CPU action decoding on recorded observations, not a closed-loop rollout."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from audit_depth_grasp_frontlock import sha
from audit_depth_grasp_successor_teacher_pair import SEEDS,score_prefix
from depth_grasp_contract import EXECUTION_CHUNK
from probe_depth_grasp_live_successor import FEATURES
from train_depth_grasp_dit import depth_input
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


REFERENCE="60bdff1ac140c5ce2402a13961dd79582cebfed2459e880518f507c7c7979fa1"


def read(p):
    return json.loads(p.read_text())


def window_indices(actions):
    close=np.flatnonzero(actions[:,7]<=-.99)
    if not len(close) or close[0]<60+EXECUTION_CHUNK:
        raise ValueError("Predeclared approach block does not precede the close")
    i=int(close[0])//EXECUTION_CHUNK*EXECUTION_CHUNK
    if i+EXECUTION_CHUNK>len(actions):
        raise ValueError("Incomplete closing block")
    return {"start":0,"approach":60,"closing_block":i}


def run(folder,old,maskdir,fitdir):
    torch.set_num_threads(1)
    p=read(fitdir/"new_protocol.json")
    ckpt=fitdir/"new.pt"
    done=read(fitdir/"new_finished.json")
    if sha(ckpt)!=REFERENCE or done["candidate_sha256"]!=REFERENCE or done["promoted"] or len(p["training_episode_ids"])!=97:
        raise ValueError("Not the locally archived, sealed 97-episode reference model")
    npz_meta=folder/"training_manifest.json"
    if sha(npz_meta)!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6":
        raise ValueError("Unrecognized diagnostic cohort")
    base={r["sha256"]:r for r in read(npz_meta)["examples"]}
    records=read(maskdir/"blind_manifest.json")
    if records["used_truth"] or records["commands_sent"] or len(records["records"])!=39:
        raise ValueError("Unverified mask inputs")
    policy=RebuiltDiTPolicy(ckpt,"cpu",p["rebuilt_manifest_sha256"],p["aligned_training_view_sha256"],
                  p["corrective_training_view_sha256"],expected_late_corrective_view=p["late_corrective_training_view_sha256"],
                  expected_next_row_view=p["next_row_training_view_sha256"])
    result=[]
    for rec in records["records"]:
        if rec["row"]!=1:
            continue
        r=base[rec["source_sha256"]]
        if r["job"]["row"]!=1 or r["job"]["split"]!="train" or r["job"]["sku"]!=rec["sku"]:
            raise ValueError("Mask/episode identity mismatch")
        paths=[x for root in (folder,old) if (x:=root/rec["episode"]).exists()]
        if len(paths)!=1 or sha(paths[0])!=rec["source_sha256"] or sha(maskdir/rec["predicted"])!=rec["prediction_sha256"]:
            raise ValueError("Curated data or prediction changed")
        with np.load(paths[0],allow_pickle=False) as raw,np.load(maskdir/rec["predicted"],allow_pickle=False) as pm:
            data={k:raw[k] for k in FEATURES}
            label=raw["action"]
            alternative=pm["head"]
        if alternative.shape!=data["head_mask"].shape:
            raise ValueError("Mask inputs not aligned")
        for window,i in window_indices(label).items():
            gt={k:v[i:i+1] for k,v in data.items()}
            auto=dict(gt,head_mask=alternative[i:i+1])
            ga,aa=(depth_input(f,0,"head")[-1].numpy().astype(bool) for f in (gt,auto))
            target=label[i:i+EXECUTION_CHUNK]
            for seed in SEEDS:
                with torch.inference_mode():
                    g,a=[policy.predict(f,torch.Generator("cpu").manual_seed(seed))[:EXECUTION_CHUNK] for f in (gt,auto)]
                result.append(dict(sku=rec["sku"],window=window,step=i+1,seed=seed,
                    resized_head_iou=float(np.logical_and(ga,aa).sum()/np.logical_or(ga,aa).sum()) if np.any(ga|aa) else None,
                    gt=score_prefix(g,target),auto=score_prefix(a,target),
                    raw_paired_arm_difference_rad=float(np.abs(g[:,:7]-a[:,:7]).mean()),
                    paired_clipped_grip_difference=float(np.abs(g[:,7].clip(-1,1)-a[:,7].clip(-1,1)).mean())))
    if len(result)!=13*3*len(SEEDS):
        raise ValueError("Incomplete paired control")
    stats={}
    for w in ("start","approach","closing_block"):
        rr=[r for r in result if r["window"]==w]
        stats[w]={mode:dict(mean_arm_mae_rad=float(np.mean([r[mode]["raw_decoded_arm_mae_rad"] for r in rr])),
                      expert_close_ticks=sum(r[mode]["expert_full_close_ticks"] for r in rr),
                      predicted_open_on_close=sum(r[mode]["predicted_open_on_full_close_ticks"] for r in rr),
                      predicted_strong_close_on_close=sum(r[mode]["predicted_strong_close_on_full_close_ticks"] for r in rr))
                  for mode in ("gt","auto")}
        stats[w]["paired_abs_arm_rad"]=float(np.mean([r["raw_paired_arm_difference_rad"] for r in rr]))
    return dict(protocol="paired_oracle_vs_surface_mask_teacher_frame_v1",checkpoint_sha256=REFERENCE,
         mask_manifest_sha256=sha(maskdir/"blind_manifest.json"),stats=stats,comparisons=result,
         meaning="Matched noise and observations on 13 training columns. Zero actions executed, no hardware or success-rate inference.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("folder","old","maskdir","fitdir","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    result=run(a.folder,a.old,a.maskdir,a.fitdir)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
    print(result["stats"])
