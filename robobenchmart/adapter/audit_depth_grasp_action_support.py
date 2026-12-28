"""Check actual checkpoint bounds against every valid action in replayed training windows."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from depth_grasp_action_encoding import ABSOLUTE, OBSERVED_RELATIVE, relative_targets
from depth_grasp_command_dynamics import ARM_DYNAMICS
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK
from depth_grasp_sampler import BOUNDED_DDIM
from depth_grasp_target_anchor import digest, load


def support(state, actions, mean, scale, relative, clip=3.):
    if (state.ndim!=2 or state.shape!=actions.shape or state.shape[1]!=8 or not len(state)
            or mean.shape!=(8,) or scale.shape!=(8,) or not np.isfinite(np.r_[state.ravel(),actions.ravel(),mean,scale]).all()
            or (scale<=0.).any() or not np.isfinite(clip) or clip<=0.):
        raise ValueError("Invalid action range or synchronized labels")
    index=np.arange(len(actions))[:,None]+np.arange(ACTION_HORIZON)
    valid=index<len(actions)
    commands=actions[np.minimum(index,len(actions)-1)]
    if relative:
        commands=relative_targets(commands,state[:,None])
    gap=np.maximum(np.abs(commands-mean)-clip*scale,0)
    arm=np.max(gap[...,:7],axis=2)
    broken=arm>1e-7
    hold=(np.zeros_like(state[...,:7]) if relative else state[...,:7])
    zero_gap=np.max(np.maximum(np.abs(hold-mean[:7])-clip*scale[:7],0),axis=1)
    return dict(valid_targets=int(valid.sum()),arm_targets_outside=int((broken&valid).sum()),
                executed_prefix_targets_outside=int((broken[:,:EXECUTION_CHUNK]&valid[:,:EXECUTION_CHUNK]).sum()),
                first_command_outside=bool(broken[0,0]),first_command_bound_gap_rad=float(arm[0,0]),
                initial_hold_outside=bool(zero_gap[0]>1e-7),hold_anchor_frames_outside=int((zero_gap>1e-7).sum()),
                gripper_targets_outside=int(((gap[...,7]>1e-7)&valid).sum()),
                max_arm_bound_gap_rad=float(arm[valid].max()))


def command_budget(state, actions, phase, hz):
    if (state.ndim!=2 or state.shape!=actions.shape or state.shape[1]!=8 or not len(state)
            or phase.shape!=(len(state),) or not np.isfinite(state).all() or not np.isfinite(actions).all()
            or not np.isin(phase,(0,1,2,3)).all() or hz!=20):
        raise ValueError("Command audit needs finite synchronized 20 Hz demonstration labels")
    q=np.vstack([state[0,:7],actions[:,:7]]).astype(float)
    speed=np.diff(q,axis=0)*hz
    acceleration=np.diff(np.vstack([np.zeros((1,7)),speed]),axis=0)*hz
    exceeded_speed=np.max(np.abs(speed),axis=1)>ARM_DYNAMICS["max_vel_rad_s"]+2.e-5
    exceeded_accel=np.max(np.abs(acceleration),axis=1)>ARM_DYNAMICS["max_acc_rad_s2"]+5.e-4
    return dict(frames=len(phase),maximum_speed_rad_s=float(np.abs(speed).max()),
                maximum_acceleration_rad_s2=float(np.abs(acceleration).max()),
                speed_exceeded=int(exceeded_speed.sum()),accel_exceeded=int(exceeded_accel.sum()),
                accel_exceeded_by_phase=[int(np.count_nonzero(exceeded_accel&(phase==k))) for k in range(4)],
                first_tick_exceeded=bool(exceeded_speed[0] or exceeded_accel[0]))


def audit_corrective_command_budget(run,rebuilt,aligned,early,late,fit):
    from depth_grasp_corrective_view import read_recovery_views
    from train_depth_grasp_rebuilt_dit import split

    _,records,val=split(run,rebuilt)
    original,a=read_aligned(rebuilt,records,aligned)
    extra,b,c=read_recovery_views(rebuilt,original,val,early,late)
    p,f=(load(fit/k) for k in ("protocol.json","finished.json"))
    keys=("aligned_training_view_sha256","corrective_training_view_sha256","late_corrective_training_view_sha256")
    if (tuple(p[k] for k in keys)!=(a,b,c) or p["training_episode_ids"]!=[r["job"]["id"] for r in original+extra]
            or p["validation_episode_ids"]!=[r["job"]["id"] for r in val] or digest(fit/"latest.pt")!=f["candidate_sha256"]):
        raise ValueError("Command audit does not match the frozen fit cohort")
    rows=[]
    for r in original+extra:
        path=Path(r["file"])
        if digest(path)!=r["sha256"]:
            raise ValueError("Demonstration changed during command audit")
        with np.load(path,allow_pickle=False) as x:
            result=command_budget(x["state"],x["action"],x["phase"],r["control_hz"])
        rows.append(dict(id=r["job"]["id"],row=r["job"]["row"],**result))
    return dict(weight_sha256=f["candidate_sha256"],limits=ARM_DYNAMICS,
                checked_episodes=len(rows),checked_frames=sum(r["frames"] for r in rows),
                speed_exceeded=sum(r["speed_exceeded"] for r in rows),accel_exceeded=sum(r["accel_exceeded"] for r in rows),
                maximum_speed_rad_s=max(r["maximum_speed_rad_s"] for r in rows),
                maximum_acceleration_rad_s2=max(r["maximum_acceleration_rad_s2"] for r in rows),rows=rows)


def audit(rebuilt, aligned, fit):
    source=rebuilt/"training_manifest.json"
    train,view=read_aligned(rebuilt,load(source)["examples"],aligned)
    # A single byte-read uses one generation even while latest is atomically replaced.
    checkpoint=fit/"latest.pt"
    payload=checkpoint.read_bytes()
    model=torch.load(io.BytesIO(payload),map_location="cpu",weights_only=True)
    mode=model.get("action_encoding",ABSOLUTE)
    if (model["rebuilt_manifest_sha256"]!=digest(source) or model["aligned_training_view_sha256"]!=view
            or mode not in (ABSOLUTE,OBSERVED_RELATIVE)
            or model["training_episode_ids"]!=[r["job"]["id"] for r in train]):
        raise ValueError("Checkpoint is not bound to these verified action labels")
    checkpoint_sha=hashlib.sha256(payload).hexdigest()
    sealed=model["fully_trained"] and (fit/"finished.json").is_file()
    if sealed:
        if checkpoint_sha!=load(fit/"finished.json")["candidate_sha256"]:
            raise ValueError("Terminal checkpoint digest mismatch")
    values=model["normalizer"]
    mean=values["action_mean"].numpy(); scale=values["action_std"].numpy()
    if mode==OBSERVED_RELATIVE and np.count_nonzero(mean):
        raise ValueError("Relative action encoding lost its zero anchor")
    outcomes=defaultdict(list)
    for r in train:
        path=Path(r["file"])
        if digest(path)!=r["sha256"]:
            raise ValueError("Training array changed")
        with np.load(path,allow_pickle=False) as a:
            outcomes[r["job"]["row"]].append(support(a["state"],a["action"],mean,scale,
                mode==OBSERVED_RELATIVE,BOUNDED_DDIM["normalized_clean_clip"]))
    report={}
    for row, entries in sorted(outcomes.items()):
        report[row]=dict(episodes=len(entries))
        for name in entries[0]:
            v=[e[name] for e in entries]
            report[row][name]=max(v) if name.endswith("_rad") else sum(v)
    return dict(epoch=model["epoch"],fully_trained=model["fully_trained"],sealed=sealed,
                checkpoint_sha256=checkpoint_sha,encoding=mode,rows=report,
                training_view_sha256=view,physical_commands_executed=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("rebuilt","aligned","fit"):
        p.add_argument(f"--{n}",type=Path,required=True)
    for n in ("run","early","late"):
        p.add_argument(f"--{n}",type=Path)
    args=p.parse_args()
    if any((args.run,args.early,args.late)):
        if not all((args.run,args.early,args.late)):
            p.error("Corrective command audit requires --run, --early and --late together")
        report=audit_corrective_command_budget(**vars(args))
    else:
        report=audit(args.rebuilt,args.aligned,args.fit)
    print(json.dumps(report,indent=2))
