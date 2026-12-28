"""Paired query-phase probe at the actual recorded expert closure transition."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from audit_depth_grasp_mask_prefix_control import REFERENCE, FEATURES, SEEDS, RebuiltDiTPolicy, read, sha
from train_depth_grasp_dit import state_input, depth_input


def boundary(actions):
    grip=np.asarray(actions)[:,7]
    if not np.isfinite(grip).all():
        raise ValueError("Nonfinite control")
    candidates=np.flatnonzero(grip<-.5)
    if not len(candidates):
        raise ValueError("No first strong close")
    t=int(candidates[0])
    if t<6 or t+7>len(grip) or not np.all(grip[t-6:t]>0) or not np.all(grip[t:t+7]<-.5):
        raise ValueError("No clean open-to-close transition")
    return t


def compare_inputs(data,t):
    pair=[state_input(data,j) for j in (t-1,t)]
    delta=np.abs(pair[1]-pair[0])
    result=dict(max_arm_delta_rad=float(delta[:7].max()),finger_position_delta_mm=float(1000*delta[7]),
                max_slot_feature_delta=float(delta[8:].max()))
    same=np.array_equal(*pair)
    for side in ("head","wrist"):
        a,b=[depth_input(data,j,side).numpy() for j in (t-1,t)]
        valid=(a[2]>0)&(b[2]>0)
        if not valid.any():
            raise ValueError("No paired valid depth")
        same=same and np.array_equal(a,b)
        result[side]=dict(differing_depth_pixels=int(np.count_nonzero(a[0]!=b[0])),
                          mean_valid_difference_mm=float(1000*np.abs(a[0]-b[0])[valid].mean()),
                          changed_validity_pixels=int(np.any(a[1:3]!=b[1:3],axis=0).sum()))
        if side=="head":
            result["changed_head_mask_pixels"]=int((a[3]!=b[3]).sum())
    return dict(result,identical_policy_inputs=bool(same))


def run(folder,old,fit,out):
    torch.set_num_threads(1)
    prot=read(fit/"new_protocol.json")
    if (sha(fit/"new.pt")!=REFERENCE or read(fit/"new_finished.json")["candidate_sha256"]!=REFERENCE
            or len(prot["training_episode_ids"])!=97
            or sha(folder/"training_manifest.json")!="6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6"):
        raise ValueError("Unexpected checkpoint or cohort")
    model=RebuiltDiTPolicy(fit/"new.pt","cpu",prot["rebuilt_manifest_sha256"],prot["aligned_training_view_sha256"],
                  prot["corrective_training_view_sha256"],expected_late_corrective_view=prot["late_corrective_training_view_sha256"],
                  expected_next_row_view=prot["next_row_training_view_sha256"])
    records=[]
    for rec in read(folder/"training_manifest.json")["examples"]:
        job=rec["job"]
        if job["row"]!=1:
            continue
        candidates=[r/Path(rec["file"]).name for r in (folder,old) if (r/Path(rec["file"]).name).exists()]
        if len(candidates)!=1 or job["split"]!="train" or sha(candidates[0])!=rec["sha256"]:
            raise ValueError("Not an authenticated training recording")
        with np.load(candidates[0],allow_pickle=False) as source:
            data={k:source[k] for k in FEATURES}
            actions=source["action"]
        t=boundary(actions)
        lane=dict(sku=job["sku"], source_sha256=rec["sha256"], first_strong_index=t,
                  boundary_inputs=compare_inputs(data,t), outputs=[])
        for offset in (-6,-1,0,1):
            j=t+offset
            obs={k:v[j:j+1] for k,v in data.items()}
            for seed in SEEDS:
                with torch.inference_mode():
                    pred=model.predict(obs,torch.Generator("cpu").manual_seed(seed))[:6]
                lane["outputs"].append(dict(offset=offset,seed=seed,grip=pred[:,7].tolist(),
                    expert=actions[j:j+6,7].tolist(),
                    schedule_aligned=bool(j%6==0)))
        records.append(lane)
    if len({r["sku"] for r in records})!=13 or len(records)!=13:
        raise ValueError("Incomplete first-row cohort")
    counts={}
    for offset in (-6,-1,0,1):
        rr=[v for r in records for v in r["outputs"] if v["offset"]==offset]
        counts[offset]=dict(total=len(rr),first_open=sum(v["grip"][0]>0 for v in rr),
            first_strong_close=sum(v["grip"][0]<-.5 for v in rr),
            any_strong_prefix=sum(min(v["grip"])<-.5 for v in rr))
    paired=[]
    for r in records:
        for seed in SEEDS:
            a,b=[next(v["grip"][0] for v in r["outputs"] if v["offset"]==j and v["seed"]==seed) for j in (-1,0)]
            paired.append((a,b))
    stats=dict(by_offset=counts,
        first_open_then_strong=sum(a>0 and b<-.5 for a,b in paired),both_open=sum(a>0 and b>0 for a,b in paired),
        both_strong=sum(a<-.5 and b<-.5 for a,b in paired),identical_inputs=sum(r["boundary_inputs"]["identical_policy_inputs"] for r in records))
    result=dict(protocol="adjacent_teacher_closure_phase_v1", weights_sha256=REFERENCE, steps_sent=0,
                meaning="Raw archived expert observations; fixed noise per pair. Forced query at each chosen index, not a C6 rollout or a deployed controller.",
                stats=stats,rows=records)
    with out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,allow_nan=False)
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("folder","old","fit","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.folder,a.old,a.fit,a.out)
