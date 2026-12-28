"""Verify a persisted pose-recovery fit against its independently replayed data."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from audit_depth_grasp_pose_progress import audit as capture_progress
from depth_grasp_action_encoding import OBSERVED_RELATIVE, relative_action_scale
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_corrective_view import read_pose_view, read_recovery_views
from depth_grasp_sampler import BOUNDED_DDIM
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_dit import train_only_stats
from train_depth_grasp_rebuilt_dit import PROTOCOL, split


def optimizer_steps(state, expected):
    params=[p for group in state["param_groups"] for p in group["params"]]
    records=state["state"]
    if not params or len(params)!=len(set(params)) or set(params)!=records.keys():
        raise ValueError("The saved optimizer does not cover all trained parameters")
    for item in records.values():
        if (float(item["step"])!=expected or any(k not in item or not torch.isfinite(item[k]).all()
                                                for k in ("exp_avg","exp_avg_sq"))):
            raise ValueError("AdamW state does not match the real completed batch count")
    return expected


def check_stats(root, records, stats):
    def labels():
        for r in records:
            with np.load(root/r["file"],allow_pickle=False) as data:
                yield data["state"],data["action"]
    actual=train_only_stats(root,records)
    actual["action_std"]=relative_action_scale(labels(),BOUNDED_DDIM["normalized_clean_clip"])
    actual["action_mean"]=np.zeros(8,dtype=np.float32)
    if any(not np.array_equal(value,stats[k].numpy()) for k,value in actual.items()):
        raise ValueError("Checkpoint normalization differs from verified training-only records")


def audit(run,rebuilt,aligned,early,late,capture,fit,verify_normalizer=False):
    captured=capture_progress(capture,rebuilt)
    report=dict(collection={k:v for k,v in captured.items() if k!="cases"},checkpoint_verified=False)
    if not captured["sealed"] or not captured["verified"] or not (fit/"latest.pt").is_file():
        return report
    root,records,val=split(run,rebuilt)
    original,aligned_sha=read_aligned(rebuilt,records,aligned)
    corrective,early_sha,late_sha=read_recovery_views(rebuilt,original,val,early,late)
    base=original+corrective
    added,pose_sha=read_pose_view(rebuilt,original,val,capture,base+val)
    train=base+added
    train_ids=[r["job"]["id"] for r in train]
    val_ids=[r["job"]["id"] for r in val]
    if len(train_ids)!=len(set(train_ids)) or set(train_ids)&set(val_ids) or len(added)!=captured["examples"]:
        raise ValueError("Training episodes are not distinct from the fixed validation cohort")
    identity=dict(protocol=PROTOCOL,rebuilt_manifest_sha256=digest(rebuilt/"training_manifest.json"),
                  aligned_training_view_sha256=aligned_sha,corrective_training_view_sha256=early_sha,
                  late_corrective_training_view_sha256=late_sha,pose_corrective_view_sha256=pose_sha,
                  action_encoding=OBSERVED_RELATIVE,executed_supervision_steps=EXECUTION_CHUNK,
                  training_episode_ids=train_ids,validation_episode_ids=val_ids,normalization_train_only=True)
    trained=load(fit/"finished.json") if (fit/"finished.json").is_file() else None
    payload=(fit/"latest.pt").read_bytes()
    sha=hashlib.sha256(payload).hexdigest()
    torch.set_num_threads(1)
    model=torch.load(io.BytesIO(payload),map_location="cpu",weights_only=True)
    if any(record.get(k)!=v for record in (model,load(fit/"protocol.json")) for k,v in identity.items()):
        raise ValueError("Persisted fit changed the verified training or validation cohort")
    epoch=model["epoch"]
    total=sum(rec["frames"] for rec in train)
    batches=(total+15)//16
    if (type(epoch) is not int or not 1<=epoch<=16 or model["fully_trained"]!=(epoch==16)
            or not all(torch.isfinite(v).all() for v in model["model"].values())):
        raise ValueError("Invalid or nonfinite persisted model state")
    stats=model["normalizer"]
    expected_sizes={"action_mean":8,"action_std":8,"state_mean":17,"state_std":17}
    if (any(stats[k].shape!=(n,) or not torch.isfinite(stats[k]).all() or
            (k.endswith("_std") and not torch.all(stats[k]>0)) for k,n in expected_sizes.items())
            or torch.any(stats["action_mean"]!=0.)):
        raise ValueError("Invalid train-only normalization on this relative-action fit")
    if verify_normalizer:
        check_stats(root,train,stats)
    steps=optimizer_steps(model["optimizer"],epoch*batches)
    if trained is not None and (trained["epochs"]!=epoch or epoch!=16 or trained["promoted"]
                                or trained["optimizer_updates"]!=steps or trained["candidate_sha256"]!=sha):
        raise ValueError("Finished receipt does not match the persisted pose checkpoint")
    history=load(fit/"metrics.json") if (fit/"metrics.json").is_file() else []
    metrics=next((r for r in history if r["epoch"]==epoch),None)
    return dict(report,checkpoint_verified=True,fit_sealed=trained is not None,checkpoint_sha256=sha,
                checkpoint_bytes=len(payload),epoch=epoch,optimizer_updates=steps,batches_per_epoch=batches,
                old_episodes=len(base),pose_episodes=len(added),train_frames=total,
                pose_frames=sum(r["frames"] for r in added),held_out_episodes=len(val),metrics=metrics,
                normalization_recomputed=verify_normalizer)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","rebuilt","aligned","early","late","capture","fit"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--verify-normalizer",action="store_true")
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
