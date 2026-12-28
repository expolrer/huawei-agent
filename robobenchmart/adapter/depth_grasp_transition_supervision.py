"""Train-only weighting around a verified change in gripper command."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest


TRANSITION_SUPERVISION="balanced_recorded_gripper_onset_prefix_v1"
COEFFICIENT=.25


def transition_mask(phase, action, chunk=EXECUTION_CHUNK):
    phase,action=np.asarray(phase),np.asarray(action)
    if (phase.ndim!=1 or set(phase)!={0,1,2,3} or np.any(np.diff(phase.astype(int))<0)
            or action.shape!=(len(phase),8) or not np.isfinite(action).all()):
        raise ValueError("Expected ordered, synchronized phase and action labels")
    grip=action[:,7]
    if np.any(np.abs(grip)>1.):
        raise ValueError("Gripper target outside the recorded control range")
    drops=np.flatnonzero((phase[1:]==1)&(np.diff(grip)<-.05))+1
    if not len(drops):
        raise ValueError("Missing a recorded active closing command")
    onset=int(drops[0])
    if (chunk!=EXECUTION_CHUNK or onset<2*chunk-1 or onset+chunk>len(phase)
            or np.any(grip[onset-chunk:onset]<=0)
            or np.any(phase[onset:onset+chunk]!=1)
            or np.any(np.diff(grip[onset-1:onset+chunk])>1.e-5)):
        raise ValueError("Incomplete or nonmonotone executed gripper transition")
    target=np.arange(len(phase))[:,None]+np.arange(chunk)[None,:]
    before=(onset-chunk<=target)&(target<onset)
    after=(onset<=target)&(target<onset+chunk)
    if before.sum()!=chunk**2 or after.sum()!=chunk**2:
        raise ValueError("Unbalanced or truncated gripper supervision")
    return (before|after).astype(np.float32),onset


class TransitionView(torch.utils.data.Dataset):
    def __init__(self,dataset,root,records):
        self.dataset=dataset
        self.masks=[]
        self.receipt=[]
        if not len(dataset) or len(dataset.episodes)!=len(records):
            raise ValueError("Transition examples do not match the training dataset")
        for i,row in enumerate(records):
            file=(root/Path(row["file"])).resolve(strict=True)
            if digest(file)!=row["sha256"]:
                raise ValueError("Transition source changed after independent replay")
            with np.load(file,allow_pickle=False) as data:
                mask,onset=transition_mask(data["phase"],data["action"])
                if not np.array_equal(data["action"],dataset.episodes[i]["action"]):
                    raise ValueError("Transition labels differ from the ordinary training view")
            self.masks.append(mask)
            self.receipt.append(dict(episode=row["job"]["id"],source_sha256=row["sha256"],onset_frame=onset))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        ep,t=self.dataset.items[index]
        return (*self.dataset[index],torch.from_numpy(self.masks[ep][t]))


def transition_loss(restored, clean, valid, selected, grip_scale):
    n=EXECUTION_CHUNK
    if selected.shape!=valid[:,:n].shape:
        raise ValueError("Gripper supervision must be inside the executed prefix")
    weights=selected*valid[:,:n]
    delta=(restored[:,:n,7]-clean[:,:n,7])*grip_scale
    costs=F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction="none")
    return (costs*weights).sum()/weights.sum().clamp_min(1.),weights.sum()
