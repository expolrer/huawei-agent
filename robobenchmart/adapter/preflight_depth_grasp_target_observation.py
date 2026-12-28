"""Verify the target-observation fit path on recorded data without touching the GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from align_depth_grasp_opening import read_aligned
from depth_grasp_action_encoding import OBSERVED_RELATIVE, relative_action_scale
from depth_grasp_sampler import BOUNDED_DDIM
from depth_grasp_target_observation import FEATURES, load_episode_features
from train_depth_grasp_dit import DepthDiT, Episodes, cosine_schedule, train_only_stats
from train_depth_grasp_rebuilt_dit import run_epoch, split


def preflight(run,rebuilt,aligned):
    torch.set_num_threads(1)
    root,train,held=split(run,rebuilt)
    train,source=read_aligned(rebuilt,train,aligned)
    extra=load_episode_features(root,train+held)
    stats=train_only_stats(root,train,target_features=extra)

    def label_arrays():
        for r in train:
            with np.load(root/r["file"],allow_pickle=False) as f:
                yield f["state"],f["action"]

    stats["action_std"]=relative_action_scale(label_arrays(),BOUNDED_DDIM["normalized_clean_clip"])
    stats["action_mean"]=np.zeros(8,dtype=np.float32)
    config=dict(action_encoding=OBSERVED_RELATIVE,target_features=extra)
    fit=Episodes(root,train[:1],stats,**config)
    other=Episodes(root,held[:1],stats,**config)
    device=torch.device("cpu")
    torch.manual_seed(42)
    model=DepthDiT(state_size=17+FEATURES).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    alpha=cosine_schedule(device)
    fit_loader=torch.utils.data.DataLoader(torch.utils.data.Subset(fit,[0,min(30,len(fit)-1)]),batch_size=2)
    held_loader=torch.utils.data.DataLoader(torch.utils.data.Subset(other,[0]),batch_size=1)
    for seed in (43,44):
        update=run_epoch(model,fit_loader,alpha,stats,device,seed,optimizer)
    diagnostic=run_epoch(model,held_loader,alpha,stats,device,1337)
    grad=float(model.state[0].weight.grad[:,17:].abs().sum())
    if not np.isfinite(grad) or grad<=0. or not np.isfinite([*update.values(),*diagnostic.values()]).all():
        raise ValueError("Target observation did not receive a finite active gradient")
    return dict(device="cpu",fit_episodes=len(train),archive_diagnostic_episodes=len(held),experiment_updates=0,
        temporary_fit_steps=2,held_optimizer_updates=0,weights_written=False,feature_gradient=grad,
        input_width=len(stats["state_mean"]),aligned_view_sha256=source,
        valid_target_frames=sum(int(extra[r["file"]][:,-1].sum()) for r in train),
        archive_target_frames=sum(int(extra[r["file"]][:,-1].sum()) for r in held))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("run","rebuilt","aligned"):
        p.add_argument(f"--{n}",type=Path,required=True)
    print(json.dumps(preflight(**vars(p.parse_args())),indent=2))
