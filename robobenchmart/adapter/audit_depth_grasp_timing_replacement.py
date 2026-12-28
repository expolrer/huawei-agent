"""Audit which commands changed and which observations were physically recaptured."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from capture_depth_grasp_timing_view import read_view, sealed_candidates
from depth_grasp_early_close import intervention_window
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from train_depth_grasp_dit import depth_input, state_input
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy, split


INPUTS=("state","slot_in_arm","head_depth_fused_mm","head_valid_raw","head_valid_fused","head_mask",
        "wrist_depth_fused_mm","wrist_valid_raw","wrist_valid_fused")
SEEDS=(3101,3102)


def compare_inputs(a,b):
    """Compare effective input values before checkpoint-specific normalization."""
    old=(state_input(a,0),*(depth_input(a,0,k).numpy() for k in ("head","wrist")))
    new=(state_input(b,0),*(depth_input(b,0,k).numpy() for k in ("head","wrist")))
    return {k:int(np.count_nonzero(x!=y)) for k,x,y in zip(("state","head","wrist"),old,new,strict=True)}


def timing_observations(before,after,labels,candidate, *, policies=(), arm_limits=None):
    start,_=labels["allowed_mutation_zero_based_half_open"]
    old_onset=start+candidate["recorded_close_frame"]-candidate["hypothetical_close_frame"]
    rows=[]
    features=[{k:t[k] for k in INPUTS} for t in (before,after)]
    actions=[t["action"] for t in (before,after)]
    for label,t in (("before_early",start-EXECUTION_CHUNK),("early_onset",start),("original_onset",old_onset)):
        windows=[a[t:t+EXECUTION_CHUNK] for a in actions]
        if t<1 or any(a.shape!=(EXECUTION_CHUNK,8) for a in windows):
            raise ValueError("Missing a full unpadded timing window")
        frames=[{k:a[t:t+1] for k,a in group.items()} for group in features]
        diffs=compare_inputs(*frames)
        row=dict(window=label,frame=t,changed_encoded_elements=diffs,same_raw_observation=all(
            np.array_equal(x,frames[1][k]) for k,x in frames[0].items()),
            gripper_reference=[a[:,7].tolist() for a in windows],scores=[])
        if policies:
            from audit_depth_grasp_teacher_feedback import scored_window
            for side,frame,commands,prev in zip(("old","retimed"),frames,windows,actions,strict=True):
                for name,policy in policies:
                    values=[scored_window(policy.predict(frame,torch.Generator("cpu").manual_seed(seed)),
                              commands,prev[t-1,:7],arm_limits) for seed in SEEDS]
                    row["scores"].append(dict(observation=side,fit=name,n_seeds=len(SEEDS),
                        strong_close_ticks=sum(x["strong_close_predicted_ticks"] for x in values),
                        expected_strong_close_ticks=sum(x["strong_close_reference_ticks"] for x in values),
                        arm_mae_rad=float(np.mean([x["arm_command_mae_rad"] for x in values])),
                        gripper_mae=float(np.mean([x["gripper_command_mae"] for x in values]))))
        rows.append(row)
    return rows


def compare_labels(raw, aligned, changed, candidate=None):
    phase, action = aligned["phase"].copy(), aligned["action"].copy()
    mutation = None
    if candidate is not None:
        offset = len(action)-len(raw["action"])
        if offset<0 or not (np.array_equal(action[offset:],raw["action"])
                            and np.array_equal(phase[offset:],raw["phase"])):
            raise ValueError("Verified opening may prepend but must not rewrite reference commands")
        a,b,curve = intervention_window(candidate,raw["phase"],raw["action"])
        a+=offset
        b+=offset
        phase[a:b]=1
        action[a:b,7]=curve
        mutation=[a,b]
    if (not np.array_equal(changed["phase"],phase) or not np.array_equal(changed["action"],action)
            or not np.array_equal(changed["stamp_s"],aligned["stamp_s"])):
        raise ValueError("Replacement changed a command, phase or timestamp outside the sealed retiming")
    return dict(allowed_mutation_zero_based_half_open=mutation,
                changed_gripper_ticks=int(np.count_nonzero(aligned["action"][:,7]!=action[:,7])),
                changed_phase_ticks=int(np.count_nonzero(aligned["phase"]!=phase)),arm_command_ticks_changed=0)


def unchanged_first_rows(base,replaced):
    rows=[]
    for a,b in zip(base,replaced,strict=True):
        if a["job"]["row"]==1:
            if a!=b:
                raise ValueError("A first-row reference changed between the two fits")
            rows.append(a)
    if not rows or len({r["job"]["sku"] for r in rows})!=len(rows):
        raise ValueError("Expected exactly one certified first row per training column")
    return rows


def audit(run, rebuilt, aligned, source, capture=None, fit=None, baseline=None, urdf=None, first_rows=False):
    _,original,validation=split(run,rebuilt)
    base,view_sha=read_aligned(rebuilt,original,aligned)
    proof=load(rebuilt/"collection/protocol.json")
    selection=sealed_candidates(source,rebuilt,proof["lanes"])
    by_actor={r["job"]["actor"]:r for r in original}
    affected={}
    targets={}
    for candidate in selection["candidates"]:
        item=by_actor[candidate["actor"]]
        j=item["job"]
        targets[j["actor"]]=candidate
        for r in base:
            k=r["job"]
            if (k["level"],k["column"])==(j["level"],j["column"]) and k["row"]>=j["row"]:
                if k["actor"] in affected or k["split"]!="train":
                    raise ValueError("Retiming selection reuses a later row or touches the holdout")
                affected[k["actor"]]=k["id"]
        path=Path(item["file"])
        if digest(path)!=item["sha256"]:
            raise ValueError("Unaltered training source changed")
        with np.load(path,allow_pickle=False) as r:
            intervention_window(candidate,r["phase"],r["action"])
    result=dict(planned_cases=len(targets),planned_replacement_ids=sorted(affected.values()),
                source_hashes=selection["source_hashes"],original_train=len(base),isolated_validation=len(validation),
                capture_verified=False,training_verified=False,actions_executed=0,rows=[])
    if (baseline is None)!=(urdf is None) or baseline is not None and fit is None:
        raise ValueError("A frozen teacher comparison requires baseline, fit and URDF together")
    if first_rows and (capture is None or baseline is None):
        raise ValueError("First-row teacher comparison needs both sealed fits and the replacement view")
    if capture is None:
        if fit is not None:
            raise ValueError("Training identity cannot be checked before the physical replacement view")
        return result
    replaced,view=read_view(rebuilt,base,validation,capture)
    actual={new["job"]["actor"] for old,new in zip(base,replaced,strict=True) if old!=new}
    if actual!=set(affected):
        raise ValueError("A retiming capture did not replace all and only the affected original records")
    policies=[]
    if fit is not None:
        p,f=load(fit/"protocol.json"),load(fit/"finished.json")
        ids=[r["job"]["id"] for r in replaced]
        val=[r["job"]["id"] for r in validation]
        if (p["training_episode_ids"]!=ids or p["validation_episode_ids"]!=val or set(ids)&set(val)
                or p["timing_replacement_view_sha256"]!=view or p["aligned_training_view_sha256"]!=view_sha
                or p["rebuilt_manifest_sha256"]!=digest(rebuilt/"training_manifest.json") or f["epochs"]!=16
                or f["optimizer_updates"]<=0 or f["promoted"] or f["candidate_sha256"]!=digest(fit/"latest.pt")):
            raise ValueError("Checkpoint did not use the exact physics-verified replacement view")
        result.update(training_verified=True,weight_sha256=f["candidate_sha256"])
        if baseline is not None:
            r,end=load(baseline/"protocol.json"),load(baseline/"finished.json")
            locked=("training_episode_ids","validation_episode_ids","aligned_training_view_sha256",
                    "rebuilt_manifest_sha256","action_encoding","executed_supervision_steps")
            if (any(r[k]!=p[k] for k in locked) or end["epochs"]!=f["epochs"] or end["optimizer_updates"]!=f["optimizer_updates"]
                    or end["promoted"] or end["candidate_sha256"]!=digest(baseline/"latest.pt")):
                raise ValueError("Need the unchanged non-retimed baseline and its frozen checkpoint")
            torch.set_num_threads(1)
            policies=[("aligned",RebuiltDiTPolicy(baseline/"latest.pt","cpu",p["rebuilt_manifest_sha256"],view_sha)),
                      ("retimed",RebuiltDiTPolicy(fit/"latest.pt","cpu",p["rebuilt_manifest_sha256"],view_sha,expected_timing_view=view))]
            result["baseline_weight_sha256"]=end["candidate_sha256"]
    for old,new in zip(base,replaced,strict=True):
        if old==new:
            continue
        j=new["job"]
        raw=by_actor[j["actor"]]
        pa,pb,pc=(Path(x["file"]) for x in (raw,old,new))
        if any(digest(pth)!=r["sha256"] for pth,r in zip((pa,pb,pc),(raw,old,new),strict=True)):
            raise ValueError("Reference or replacement bytes changed")
        with np.load(pa,allow_pickle=False) as a, np.load(pb,allow_pickle=False) as b, np.load(pc,allow_pickle=False) as c:
            target=targets.get(j["actor"])
            labels=compare_labels(a,b,c,target)
            fields={}
            for name in ("state","head_mask","head_depth_fused_mm","wrist_depth_fused_mm"):
                before,after=b[name],c[name]
                if before.shape!=after.shape or before.dtype!=after.dtype:
                    raise ValueError("Replacement changed synchronized observation schema")
                fields[name]=int(np.count_nonzero(np.any((before!=after).reshape(len(before),-1),axis=1)))
            limits=None
            if target is not None and policies and not first_rows:
                from audit_depth_grasp_late_recovery import read_limits
                limits=read_limits(urdf,old["joint_names"])
            observations=timing_observations(b,c,labels,target,policies=policies if not first_rows else (),
                                             arm_limits=limits) if target is not None else []
        result["rows"].append(dict(sku=j["sku"],row=j["row"],episode=j["id"],frames=new["frames"],
                                   changed_observation_frames=fields,timing_observations=observations,**labels))
    result.update(capture_verified=True,timing_view_sha256=view)
    if first_rows:
        from audit_depth_grasp_teacher_feedback import query_teacher_windows
        rows=unchanged_first_rows(base,replaced)
        hashes={"aligned":result["baseline_weight_sha256"],"retimed":result["weight_sha256"]}
        result["unchanged_first_row_comparison"]=query_teacher_windows(rebuilt,rows,
            [(name,hashes[name],policy) for name,policy in policies],None,urdf,
            include_approach=True,seeds=SEEDS,window_names=("first_6","after_first_12","approach_42"))
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","rebuilt","aligned","source"):
        p.add_argument(f"--{name}",required=True,type=Path)
    for name in ("capture","fit","baseline","urdf"):
        p.add_argument(f"--{name}",type=Path)
    p.add_argument("--first-rows",action="store_true",help="Compare unchanged first-row approach observations")
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
