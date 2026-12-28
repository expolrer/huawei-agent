"""Select physically recorded approach onset commands without changing the demonstrations."""

from pathlib import Path

import numpy as np
import torch

from depth_grasp_contract import EXECUTION_CHUNK
from depth_grasp_target_anchor import digest


APPROACH_LAUNCH_SUPERVISION = "verified_open_approach_launch_prefix_v1"
MIN_EXPERT_STEP_RAD = .04
COEFFICIENT = .25


def motion_window(actions, phase):
    """Select the first open, nontrivial C6 movement with a recorded previous command."""
    actions,phase=np.asarray(actions,dtype=float),np.asarray(phase)
    if (phase.ndim!=1 or set(phase)!={0,1,2,3} or np.any(np.diff(phase.astype(int))<0)
            or actions.shape!=(len(phase),8) or not np.isfinite(actions).all()):
        raise ValueError("Expected the full finite ordered eight-axis episode")
    close=int(np.flatnonzero(phase==1)[0])
    n=EXECUTION_CHUNK
    for start in range(n,close-n+1,n):
        prefix=actions[start:start+n]
        previous=actions[start-1,:7]
        if np.all((prefix[:,7]>0)&(prefix[:,7]<=1)) and np.linalg.norm(prefix[-1,:7]-previous)>=MIN_EXPERT_STEP_RAD:
            return start,previous,prefix
    return None


def launch_weights(length, start):
    n=EXECUTION_CHUNK
    if not n<=start<=length-n or start%n:
        raise ValueError("Need a complete recorded approach launch window on a replan boundary")
    first=np.arange(length)[:,None]
    target=first+np.arange(n)[None,:]
    used=(first>=start)&(target<start+n)
    # A real control tick is weighted once, not six times through overlapping prefixes.
    return (used/np.maximum(1,target-start+1)).astype(np.float32)


def sources(records, dataset=None):
    weights,rows,seen=[],[],set()
    if dataset is not None and len(records)!=len(dataset.episodes):
        raise ValueError("Approach launch dataset order or coverage changed")
    for i,rec in enumerate(records):
        path=Path(rec["file"]).resolve(strict=True)
        ident=rec["job"]["id"]
        if ident in seen or digest(path)!=rec["sha256"]:
            raise ValueError("Approach launch source changed or has a duplicate episode")
        seen.add(ident)
        with np.load(path,allow_pickle=False) as f:
            action,phase=f["action"],f["phase"]
            if len(action)!=rec["frames"] or dataset is not None and not np.array_equal(action,dataset.episodes[i]["action"]):
                raise ValueError("Launch source does not match the dataset action labels")
            selected=motion_window(action,phase)
        start=None if selected is None else selected[0]
        weight=(np.zeros((len(action),EXECUTION_CHUNK),np.float32) if start is None else
                launch_weights(len(action),start))
        weights.append(weight)
        rows.append(dict(episode=ident,source_sha256=rec["sha256"],row=rec["job"]["row"],
                         start_frame=start,selected_control_ticks=0 if start is None else EXECUTION_CHUNK,
                         executed_prefix_positions=int(np.count_nonzero(weight))))
    if {r["row"] for r in rows if r["start_frame"] is not None}!={1,2,3}:
        raise ValueError("Approach launch supervision requires certified examples for all three rows")
    return rows,weights


class ApproachLaunchView(torch.utils.data.Dataset):
    def __init__(self,dataset,records):
        self.dataset=dataset
        self.receipt,self.weights=sources(records,dataset)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        ep,t=self.dataset.items[index]
        return (*self.dataset[index],torch.from_numpy(self.weights[ep][t]))
