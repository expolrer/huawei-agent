"""Compare closure supervision to its unchanged fit on identical expert observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from audit_depth_grasp_late_recovery import read_limits
from audit_depth_grasp_teacher_feedback import LATE_APPROACH_SEEDS, scored_window
from depth_grasp_action_encoding import OBSERVED_RELATIVE
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_corrective_view import read_recovery_views
from depth_grasp_target_anchor import digest, load
from depth_grasp_transition_supervision import COEFFICIENT, TRANSITION_SUPERVISION, transition_mask
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy, split


INPUTS = ("state", "slot_in_arm", "head_depth_fused_mm", "head_valid_raw", "head_valid_fused",
          "head_mask", "wrist_depth_fused_mm", "wrist_valid_raw", "wrist_valid_fused")


def closure_windows(phase, actions):
    _, onset=transition_mask(phase,actions)
    n=EXECUTION_CHUNK
    strong=np.flatnonzero((phase==1)&(actions[:,7]<-.5))
    if not len(strong) or strong[0]<onset or not (strong[0]+n<=len(phase)
            and np.all(phase[strong[0]:strong[0]+n]==1) and np.all(actions[strong[0]:strong[0]+n,7]<-.5)):
        raise ValueError("Expected a complete sustained strong-close window")
    return {"opening":0,"still_open":onset-n,"recorded_onset":onset,"strong_close":int(strong[0])}


def audit(run, rebuilt, aligned, early, late, baseline, weighted, urdf):
    torch.set_num_threads(1)
    _,source,validation=split(run,rebuilt)
    originals,v0=read_aligned(rebuilt,source,aligned)
    extra,v1,v2=read_recovery_views(rebuilt,originals,validation,early,late)
    manifest=digest(rebuilt/"training_manifest.json")
    ids=[r["job"]["id"] for r in originals+extra]
    val=[r["job"]["id"] for r in validation]
    lock=dict(training_episode_ids=ids,validation_episode_ids=val,rebuilt_manifest_sha256=manifest,
              aligned_training_view_sha256=v0,corrective_training_view_sha256=v1,late_corrective_training_view_sha256=v2,
              action_encoding=OBSERVED_RELATIVE,executed_supervision_steps=EXECUTION_CHUNK)
    if set(ids)&set(val):
        raise ValueError("Validation data must remain isolated")

    models=[]
    for name,root in (("baseline",baseline),("weighted",weighted)):
        expected=name=="weighted"
        p,receipt=load(root/"protocol.json"),load(root/"finished.json")
        weights=root/"latest.pt"
        sha=digest(weights)
        if (any(p.get(k)!=value for k,value in lock.items()) or receipt["epochs"]!=16 or receipt["promoted"]
                or receipt["optimizer_updates"]<=0 or receipt["candidate_sha256"]!=sha
                or p.get("gripper_transition_supervision")!=(TRANSITION_SUPERVISION if expected else None)):
            raise ValueError("Expected sealed fits sharing the original cohort and differing in closure supervision")
        if expected:
            sources=root/"gripper_transition_sources.json"
            items=load(sources)
            cohort=originals+extra
            if (p["gripper_transition_loss_coefficient"]!=COEFFICIENT or p["gripper_transition_sources_sha256"]!=digest(sources)
                    or [(it["episode"],it["source_sha256"]) for it in items]!=[(r["job"]["id"],r["sha256"]) for r in cohort]):
                raise ValueError("Auxiliary supervision does not match the sealed collection")
            onsets={it["episode"]:it["onset_frame"] for it in items}
        policy=RebuiltDiTPolicy(weights,"cpu",manifest,v0,v1,expected_late_corrective_view=v2,
                                expected_transition_supervision=expected)
        models.append((name,sha,policy))
    ref_stats, weighted_stats = (policy.stats for _,_,policy in models)
    if (ref_stats.keys()!=weighted_stats.keys()
            or any(not torch.equal(v,weighted_stats[k]) for k,v in ref_stats.items())):
        raise ValueError("The closure comparison must not change input or action normalization")

    windows=defaultdict(list)
    for rec in originals:
        job=rec["job"]
        if job["row"]!=1:
            continue
        path=Path(rec["file"])
        if digest(path)!=rec["sha256"]:
            raise ValueError("Expert observation or targets changed")
        with np.load(path,allow_pickle=False) as data:
            features={k:data[k] for k in INPUTS}
            actions=data["action"]
            steps=closure_windows(data["phase"],actions)
        if onsets[job["id"]]!=steps["recorded_onset"]:
            raise ValueError("Measured closing onset disagrees with the supervision receipt")
        limits=read_limits(urdf,rec["joint_names"])
        for label,t in steps.items():
            frame={k:v[t:t+1] for k,v in features.items()}
            before=actions[t-1,:7] if t else features["state"][0,:7]
            target=actions[t:t+EXECUTION_CHUNK]
            for name,_,policy in models:
                for seed in LATE_APPROACH_SEEDS:
                    predicted=policy.predict(frame,torch.Generator("cpu").manual_seed(seed))
                    windows[label].append(dict(sku=job["sku"],fit=name,seed=seed,frame=t,
                                                **scored_window(predicted,target,before,limits)))
    if not windows:
        raise ValueError("No original first-row evidence")
    return dict(weights={name:sha for name,sha,_ in models},seeds=LATE_APPROACH_SEEDS,
                train_observations_only=True,simulator_actions_executed=0,windows=dict(windows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","rebuilt","aligned","early","late","baseline","weighted","urdf"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
