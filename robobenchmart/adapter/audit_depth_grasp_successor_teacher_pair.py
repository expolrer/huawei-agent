"""Compare a suffix-only refit and its predecessor on identical archived successor frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_depth_grasp_teacher_feedback import phase_windows
from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest, load
from depth_grasp_target_observation import KEYS as TARGET_KEYS, frame_features
from probe_depth_grasp_live_successor import FEATURES
from train_depth_grasp_dit import depth_input, state_input
from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy


SEEDS=(1729,1730,1731,1732)
ARCHIVES={"SportsDrinkPET":("labels.json","capture_finished.json","ep_515.npz"),
          "TonicWaterCan":("tonic_labels.json","tonic_capture_finished.json","ep_095.npz")}
SHARED=("protocol","rebuilt_manifest_sha256","aligned_training_view_sha256",
        "corrective_training_view_sha256","late_corrective_training_view_sha256",
        "validation_episode_ids","action_encoding","executed_supervision_steps","normalization_train_only")


def score_prefix(predicted, reference):
    n=EXECUTION_CHUNK
    a,b=np.asarray(predicted,dtype=float)[:n],np.asarray(reference,dtype=float)
    if a.shape!=(n,8) or b.shape!=a.shape or not np.isfinite(np.r_[a,b]).all():
        raise ValueError("Expected one finite execution block and its complete expert label")
    # Grip is clipped by the issued-command path; the seven joint predictions are not passed through physics.
    grip=np.clip(a[:,7],-1.,1.)
    expected=b[:,7]
    requires_close=expected<=-.99
    return dict(raw_decoded_arm_mae_rad=float(np.abs(a[:,:7]-b[:,:7]).mean()),
                grip_mae=float(np.abs(grip-expected).mean()),
                predicted_grip=grip.tolist(),expected_grip=expected.tolist(),
                expert_full_close_ticks=int(np.count_nonzero(requires_close)),
                predicted_open_on_full_close_ticks=int(np.count_nonzero(requires_close&(grip>0))),
                predicted_strong_close_on_full_close_ticks=int(np.count_nonzero(requires_close&(grip<-.5))),
                predicted_close_on_expected_open_ticks=int(np.count_nonzero((expected>.5)&(grip<-.5))))


def verify_cohorts(old,new,records):
    added=[r["job"]["id"] for r in records]
    o,n=(p["training_episode_ids"] for p in (old,new))
    identities=[(r["job"]["sku"],r["job"]["row"],r["job"]["split"]) for r in records]
    if (any(old[k]!=new[k] for k in SHARED) or len(added)!=2 or n!=o+added or len(set(n))!=len(n)
            or set(n)&set(new["validation_episode_ids"]) or identities!=[("SportsDrinkPET",2,"train"),("SportsDrinkPET",3,"train")]
            or old["next_row_training_view_sha256"]==new["next_row_training_view_sha256"]
            or new["next_row_training_episodes"]!=old["next_row_training_episodes"]+len(added)):
        raise ValueError("Fits are not the locked predecessor and its exact two-row successor refit")


def input_contrast(features,actions,before,after):
    if not 0<=before<after<len(actions):
        raise ValueError("Expected two distinct synchronized control times")
    state_before,state_after=(state_input(features,i) for i in (before,after))
    delta=np.abs(state_after-state_before)
    cameras={}
    for side in ("head","wrist"):
        a,b=(depth_input(features,i,side).numpy() for i in (before,after))
        both_valid=(a[2]>0)&(b[2]>0)
        if side=="head":
            both_valid&=(a[3]>0)&(b[3]>0)
        mm=1000*np.abs(a[0]-b[0])
        cameras[side]=dict(identical=bool(np.array_equal(a,b)),
                           changed_fraction=float(np.count_nonzero(a!=b)/a.size),
                           max_depth_change_mm=float(mm.max()),
                           common_valid_pixels=int(both_valid.sum()),
                           common_valid_p95_depth_change_mm=float(np.quantile(mm[both_valid],.95)) if both_valid.any() else None)
    return dict(before_step=before+1,after_step=after+1,expected_gripper=actions[[before,after],7].tolist(),
                max_arm_joint_change_rad=float(delta[:7].max()),measured_gripper_change_m=float(delta[7]),
                remaining_state_max_change=float(delta[8:].max()),cameras=cameras,
                exact_same_encoded_observation=not delta.any() and all(v["identical"] for v in cameras.values()))


def target_pose_plateau(points,close,lookback=2*EXECUTION_CHUNK):
    points=np.asarray(points,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=4 or not 1<=close<len(points)
            or lookback<=0 or not np.isfinite(points).all() or not np.isin(points[:,3],(0,1)).all()):
        raise ValueError("Expected synchronized wrist-frame target estimates and their validity")
    if points[close,3]==0:
        return dict(closure_target_visible=False,previous_steps=[])
    rows=[]
    for i in range(max(0,close-lookback),close):
        error=float(1000*np.linalg.norm(points[i,:3]-points[close,:3])) if points[i,3] else None
        rows.append(dict(step=i+1,distance_to_observed_closure_target_mm=error))
    run=0
    for entry in reversed(rows):
        d=entry["distance_to_observed_closure_target_mm"]
        if d is None or d>1.:
            break
        run+=1
    return dict(closure_target_visible=True,consecutive_open_approach_steps_within_one_mm=run,previous_steps=rows)


def read_capture(root,sku):
    label_file,receipt_file,data_file=ARCHIVES[sku]
    label_path=root/label_file
    labels=load(label_path)
    cap=load(root/receipt_file)
    if (labels["protocol"]!="verified_post_retirement_expert_rows_v1" or cap["promoted"] or cap["verified"]!=1
            or cap["training_view_sha256"]!=digest(label_path)):
        raise ValueError("The archived expert capture seal did not match")
    records=labels["examples"]
    if [(r["job"]["sku"],r["job"]["row"],r["job"]["split"]) for r in records]!=[(sku,2,"train"),(sku,3,"train")]:
        raise ValueError("Unexpected rows in the exact successor capture")
    return records,root/data_file


def audit(root,sku="SportsDrinkPET"):
    sports,_=read_capture(root,"SportsDrinkPET")
    protocols={key:load(root/f"{key}_protocol.json") for key in ("old","new")}
    verify_cohorts(protocols["old"],protocols["new"],sports)
    records,data_path=read_capture(root,sku)
    seen={key:all(r["job"]["id"] in p["training_episode_ids"] for r in records) for key,p in protocols.items()}
    if not seen["new"] or seen["old"]!=(sku=="TonicWaterCan"):
        raise ValueError("The selected row does not have the declared training membership")
    example=records[0]
    label_sha=digest(data_path)
    if label_sha!=example["sha256"]:
        raise ValueError("Downloaded expert recording changed")
    with np.load(data_path,allow_pickle=False) as f:
        actions=f["action"]
        phases=f["phase"]
        features={k:f[k] for k in set(FEATURES)|set(TARGET_KEYS)}
    if len(actions)!=example["frames"] or any(len(v)!=len(actions) for v in [phases,*features.values()]):
        raise ValueError("Incomplete synchronized expert frame archive")
    windows={"successor_entry":0,**phase_windows(phases)}
    close=windows["first_close"]
    block=close-close%EXECUTION_CHUNK
    if block!=close:
        windows["c6_covering_first_close"]=block
    torch.set_num_threads(1)
    results=[]
    hashes={}
    for key,p in protocols.items():
        path=root/f"{key}.pt"
        f=load(root/f"{key}_finished.json")
        sha=hashes[key]=digest(path)
        if f["epochs"]!=16 or f["promoted"] or f["candidate_sha256"]!=sha or f["optimizer_updates"]<=0:
            raise ValueError("The downloaded checkpoint is not the sealed candidate")
        policy=RebuiltDiTPolicy(path,"cpu",p["rebuilt_manifest_sha256"],p["aligned_training_view_sha256"],
                               p["corrective_training_view_sha256"],
                               expected_late_corrective_view=p["late_corrective_training_view_sha256"],
                               expected_next_row_view=p["next_row_training_view_sha256"])
        for window,i in windows.items():
            observation={k:x[i:i+1] for k,x in features.items()}
            expected=actions[i:i+EXECUTION_CHUNK]
            for seed in SEEDS:
                decoded=policy.predict(observation,torch.Generator("cpu").manual_seed(seed))
                results.append(dict(fit=key,window=window,first_control_step=i+1,seed=seed,
                                    **score_prefix(decoded,expected)))
    contrast=[input_contrast(features,actions,i,close) for i in (windows["before_close"],close-1)]
    # This point comes from measured depth and camera calibration, not the simulator actor position.
    points=[frame_features(features,i)[[3,4,5,9]] for i in range(close+1)]
    return dict(sku=sku,row=2,labels_sha256=label_sha,model_sha256=hashes,input_contrast=contrast,
                wrist_relative_target_plateau=target_pose_plateau(points,close),
                seen_by_fit=seen,simulated_actions_executed=0,results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--sku",choices=tuple(ARCHIVES),default="SportsDrinkPET")
    args=parser.parse_args()
    print(json.dumps(audit(args.archive,args.sku),indent=2))
