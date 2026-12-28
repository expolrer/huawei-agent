"""Preserve the observed arm hold at the start of verified original demonstrations."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest


OPENING_ARM_SUPERVISION = "verified_opening_arm_hold_prefix_v1"
HOLD_STEPS = 12
COEFFICIENT = .25


def opening_weights(phase, state, action):
    phase,state,action=map(np.asarray,(phase,state,action))
    n=HOLD_STEPS
    if (phase.ndim!=1 or state.shape!=(len(phase),8) or action.shape!=state.shape
            or len(phase)<=n or not np.isfinite(state[:n]).all() or not np.isfinite(action[:n]).all()
            or not np.all(phase[:n]==0) or not np.all((action[:n,7]>0.)&(action[:n,7]<=1.))
            or np.max(np.abs(action[:n,:7]-action[0,:7]))>1.e-5
            or np.max(np.abs(action[:n,:7]-state[:n,:7]))>.001):
        raise ValueError("Original opening labels must hold the measured arm while the gripper opens")
    target=np.arange(len(phase))[:,None]+np.arange(EXECUTION_CHUNK)[None,:]
    # Each real command gets unit total weight, regardless of how many windows contain it.
    weights=(target<n)/np.minimum(target+1,EXECUTION_CHUNK)
    return weights.astype(np.float32)


def verify_receipt(rows, original):
    positions=HOLD_STEPS*EXECUTION_CHUNK-EXECUTION_CHUNK*(EXECUTION_CHUNK-1)//2
    expected=[dict(episode=r["job"]["id"],source_sha256=r["sha256"],
                   unique_hold_ticks=HOLD_STEPS,executed_prefix_positions=positions) for r in original]
    if not expected or rows!=expected:
        raise ValueError("Opening supervision receipt changed the original episodes or selected prefix size")


class OpeningArmView(torch.utils.data.Dataset):
    def __init__(self,dataset,root,records,original):
        if not original or records[:len(original)]!=original or len(records)!=len(dataset.episodes):
            raise ValueError("Opening supervision must use the original aligned training prefix")
        self.dataset=dataset
        self.weights=[]
        self.receipt=[]
        for i,r in enumerate(original):
            file=(root/Path(r["file"])).resolve(strict=True)
            if digest(file)!=r["sha256"]:
                raise ValueError("Opening supervision source changed after verification")
            with np.load(file,allow_pickle=False) as data:
                if any(not np.array_equal(data[k],dataset.episodes[i][k]) for k in ("state","action")):
                    raise ValueError("Opening supervision does not match the ordinary training view")
                weights=opening_weights(data["phase"],data["state"],data["action"])
            self.weights.append(weights)
            self.receipt.append(dict(episode=r["job"]["id"],source_sha256=r["sha256"],
                unique_hold_ticks=HOLD_STEPS,executed_prefix_positions=int(np.count_nonzero(weights))))
        verify_receipt(self.receipt,original)
        self.zero=np.zeros(EXECUTION_CHUNK,dtype=np.float32)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        ep,t=self.dataset.items[index]
        w=self.weights[ep][t] if ep<len(self.weights) else self.zero
        return (*self.dataset[index],torch.from_numpy(w))


def arm_hold_loss(restored,clean,valid,selected):
    n=EXECUTION_CHUNK
    if selected.shape!=valid[:,:n].shape:
        raise ValueError("Opening supervision must be inside the executed prefix")
    weight=selected*valid[:,:n]
    delta=restored[:,:n,:7]-clean[:,:n,:7]
    per_tick=F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction="none",beta=.1).mean(dim=-1)
    count=weight.sum()
    return (per_tick*weight).sum()/count.clamp_min(torch.finfo(weight.dtype).tiny),count
