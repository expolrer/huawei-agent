"""Compare a plan's unused suffix and the next replan on matched expert observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


SEEDS = (42,314159)


def aligned_noise(previous, fresh, chunk=EXECUTION_CHUNK):
    expected=(1,ACTION_HORIZON,8)
    if (previous.shape!=expected or fresh.shape!=expected or not 0<chunk<ACTION_HORIZON
            or previous.device!=fresh.device or previous.dtype!=fresh.dtype):
        raise ValueError("Cannot align unmatched diffusion noise horizons")
    return torch.cat((previous[:,chunk:],fresh[:,-chunk:]),dim=1)


def overlap_metrics(before, after, expert, preceding, *, chunk=EXECUTION_CHUNK):
    before,after,expert,preceding=(np.asarray(a,dtype=float) for a in (before,after,expert,preceding))
    if (chunk<1 or before.shape!=(ACTION_HORIZON,8) or after.shape!=before.shape
            or 2*chunk>len(before) or expert.shape!=(chunk,8) or preceding.shape!=(8,)
            or not all(np.isfinite(a).all() for a in (before,after,expert,preceding))):
        raise ValueError("Incomplete matched decoded horizon and expert action window")
    tail,fresh=before[chunk:2*chunk],after[:chunk]
    delta=expert[-1,:7]-preceding[:7]
    denom=np.dot(delta,delta)
    result={}
    for name,actions in (("tail",tail),("fresh",fresh)):
        result[name+"_arm_mae_rad"]=float(np.abs(actions[:,:7]-expert[:,:7]).mean())
        result[name+"_grip_mae"]=float(np.abs(actions[:,7]-expert[:,7]).mean())
        result[name+"_closed_fraction"]=float((actions[:,7]<=-.99).mean())
        if denom>=.02**2:
            result[name+"_signed_progress_ratio"]=float(np.dot(actions[-1,:7]-preceding[:7],delta)/denom)
    result["fresh_replaces_tail_arm_mae_rad"]=float(np.abs(fresh[:,:7]-tail[:,:7]).mean())
    return result


def windows(phase):
    k=EXECUTION_CHUNK
    groups={"approach":[t for t in (18,36,54) if t+k<=len(phase) and np.all(phase[t-k:t+k]==0)]}
    for name,p in (("close",1),("withdraw",2)):
        indexes=np.flatnonzero(phase==p)
        if len(indexes):
            t=((int(indexes[0])+k-1)//k)*k
            if k<=t and t+k<=len(phase) and np.all(phase[t:t+k]==p):
                groups[name]=[t]
    return [(group,t) for group,indices in groups.items() for t in indices]


def audit(rebuilt, view, fits, *, test_aligned_noise=False):
    manifest=rebuilt/"training_manifest.json"
    p=load(view/"verified_corrective_examples.json")
    receipt=load(view/"finished.json")
    if (p["protocol"]!="verified_corrective_sequences_v2" or not p["independently_replayed"]
            or not p["not_merged_into_baseline"] or p["promoted"] or receipt["promoted"]
            or receipt["training_view_sha256"]!=digest(view/"verified_corrective_examples.json")
            or p["summary_sha256"]!=digest(view/"summary.json")
            or p["source_protocol_sha256"]!=digest(view/"protocol.json")
            or load(view/"protocol.json")["manifest_sha256"]!=digest(manifest)):
        raise ValueError("Not a sealed, replay-verified corrective source")
    records=[r for r in p["examples"] if r["job"]["row"]==1]
    if len(records)!=receipt["verified"]:
        raise ValueError("First-row overlap needs the full approved cohort")
    summaries={}
    for name,fit in fits:
        fit=Path(fit)
        q=load(fit/"protocol.json")
        check=load(fit/"finished.json")
        weights=fit/"latest.pt"
        if check["promoted"] or q["rebuilt_manifest_sha256"]!=digest(manifest) or check["candidate_sha256"]!=digest(weights):
            raise ValueError("Weight does not match the terminal fit receipt")
        policy=RebuiltDiTPolicy(weights,"cpu",q["rebuilt_manifest_sha256"],q["aligned_training_view_sha256"],
                               q["corrective_training_view_sha256"],
                               expected_late_corrective_view=q.get("late_corrective_training_view_sha256"))
        metrics=defaultdict(list)
        for r in records:
            src=Path(r["file"]).resolve(strict=True)
            if not src.is_relative_to(view.resolve()) or digest(src)!=r["sha256"]:
                raise ValueError("Corrective recording changed or escaped its sealed output")
            with np.load(src,allow_pickle=False) as f:
                actions,phase=f["action"],f["phase"]
                picks=windows(phase)
                ticks={t-i for _,t in picks for i in (0,EXECUTION_CHUNK)}
                fields=("state","slot_in_arm","head_mask",*(f"{side}_{x}" for side in ("head","wrist")
                        for x in ("depth_fused_mm","valid_raw","valid_fused")))
                indices=sorted(ticks)
                observed={key:f[key][indices] for key in fields}
                frames={t:{key:observed[key][i:i+1] for key in fields} for i,t in enumerate(indices)}
            for group,t in picks:
                k=EXECUTION_CHUNK
                for seed in SEEDS:
                    rng=torch.Generator(device="cpu").manual_seed(seed)
                    if test_aligned_noise:
                        z0,z1=(torch.randn((1,ACTION_HORIZON,8),generator=rng) for _ in range(2))
                        previous=policy.predict(frames[t-k],None,initial_noise=z0)
                        replanned=policy.predict(frames[t],None,initial_noise=z1)
                        common=policy.predict(frames[t],None,initial_noise=aligned_noise(z0,z1))
                    else:
                        previous=policy.predict(frames[t-k],rng)
                        replanned=policy.predict(frames[t],rng)
                    m=overlap_metrics(previous,replanned,actions[t:t+k],actions[t-1])
                    if test_aligned_noise:
                        paired=overlap_metrics(previous,common,actions[t:t+k],actions[t-1])
                        m.update({"aligned_noise_"+key:value for key,value in paired.items() if not key.startswith("tail_")})
                        m["fresh_step1_shift_rad"]=float(np.abs(replanned[0,:7]-previous[k,:7]).mean())
                        m["aligned_noise_step1_shift_rad"]=float(np.abs(common[0,:7]-previous[k,:7]).mean())
                    metrics[group].append(m)
        summaries[name]=dict(weight_sha256=check["candidate_sha256"],windows={m:dict(windows=len(rows),
            means={k:mean(r[k] for r in rows if k in r) for k in sorted(set().union(*(r.keys() for r in rows)))})
            for m,rows in metrics.items()})
    return dict(protocol="expert_observation_decoded_plan_overlap_v1",not_closed_loop=True,
                commands_executed=0,first_row_recordings=len(records),seeds=SEEDS,models=summaries,
                tested_aligned_noise=test_aligned_noise)


if __name__=="__main__":
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt",required=True,type=Path)
    parser.add_argument("--view",required=True,type=Path)
    parser.add_argument("--fit",action="append",nargs=2,required=True,metavar=("NAME","DIR"))
    parser.add_argument("--test-aligned-noise",action="store_true")
    args=parser.parse_args()
    print(json.dumps(audit(args.rebuilt,args.view,args.fit,test_aligned_noise=args.test_aligned_noise),indent=2))
