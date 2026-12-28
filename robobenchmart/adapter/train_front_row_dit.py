"""Fit the existing depth DiT on a verified 5-by-50 first-row demonstration roster."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from depth_grasp_action_encoding import OBSERVED_RELATIVE, relative_action_scale
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK, save_json
from depth_grasp_sampler import BOUNDED_DDIM
from train_depth_grasp_dit import DepthDiT, Episodes, cosine_schedule, save_checkpoint, state_input, train_only_stats
from train_depth_grasp_rebuilt_dit import PROTOCOL, RebuiltDiTPolicy, run_epoch

MASKS = ("head_valid_raw", "head_valid_fused", "head_mask", "wrist_valid_raw", "wrist_valid_fused")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_records(root):
    audit=json.loads((root/"audit.json").read_bytes())
    train, val = [], []
    seen_actions=set()
    for case in audit["selected"]:
        offsets=set()
        for i in range(1,56):
            p=root/"episodes"/case/f"{i:02}.npz"
            r=json.loads(p.with_suffix(".json").read_bytes())
            split="train" if i<=50 else "validation"
            if (r["row"]!=1 or r["case"]!=case or r["trial"]!=i or r["split"]!=split or
                    r["sha256"]!=digest(p) or r["offset_m"] in offsets):
                raise ValueError(f"Ambiguous episode {case}/{i}")
            offsets.add(r["offset_m"])
            with np.load(p,allow_pickle=False) as f:
                h=hashlib.sha256(f["action"].tobytes()).hexdigest()
                if h in seen_actions:
                    raise ValueError(f"Duplicate action sequence {case}/{i}")
                seen_actions.add(h)
            (train if split=="train" else val).append(dict(r,file=str(p.relative_to(root))))
    if (len(train),len(val))!=(250,25):
        raise ValueError("Expected 250 training episodes and 25 extra holdouts")
    return train,val


class Batches:
    """Keep millimetres and binary masks losslessly until the training minibatch is decoded."""
    def __init__(self,root,records,stats,device,batch_size):
        count=sum(r["frames"] for r in records)
        self.batch_size=batch_size
        self.device=device
        self.count=count
        self.z=torch.empty((count,2,96,96),device=device,dtype=torch.int16)
        self.bits=torch.empty((count,96,96),device=device,dtype=torch.uint8)
        self.robot=torch.empty((count,17),device=device)
        self.action=torch.empty((count,8),device=device)
        self.end=torch.empty(count,device=device,dtype=torch.long)
        self.stats={k:torch.as_tensor(v,device=device) for k,v in stats.items()}
        start=0
        for r in records:
            with np.load(root/r["file"],allow_pickle=False) as f:
                stop=start+r["frames"]
                depths=np.stack([np.minimum(f[side+"_depth_fused_mm"],limit) for side,limit in (("head",3500),("wrist",1800))],axis=1)
                bits=np.zeros_like(depths[:,0],dtype=np.uint8)
                for i,key in enumerate(MASKS):
                    m=f[key]
                    assert np.all((m==0)|(m==1))
                    bits |= m.astype(np.uint8)<<i
                values={key:f[key] for key in ("state","slot_in_arm")}
                state=np.stack([state_input(values,i) for i in range(r["frames"])])
                self.z[start:stop]=torch.from_numpy(depths.astype(np.int16))
                self.bits[start:stop]=torch.from_numpy(bits)
                self.robot[start:stop]=torch.from_numpy(state)
                self.action[start:stop]=torch.from_numpy(f["action"])
                self.end[start:stop]=stop-1
                start=stop
        assert start==count
        reference=Episodes(root,[records[0]],stats,action_encoding=OBSERVED_RELATIVE)
        for i in (0,records[0]["frames"]//2,records[0]["frames"]-1):
            sample=self.batch(torch.tensor([i],device=device))
            for actual,expected in zip(sample,reference[i],strict=True):
                torch.testing.assert_close(actual[0].cpu(),expected,rtol=1e-6,atol=1e-7)
        self.order=None

    def batch(self,indices):
        z=self.z[indices].float()*.001
        bits=self.bits[indices]
        mask=[((bits>>i)&1).float() for i in range(5)]
        head=torch.stack([z[:,0].clamp_max(3.5),*mask[:3]],1)
        wrist=torch.stack([z[:,1].clamp_max(1.8),*mask[3:]],1)
        observed=self.robot[indices]
        x=(observed-self.stats["state_mean"])/self.stats["state_std"]
        window=indices[:,None]+torch.arange(ACTION_HORIZON,device=self.device)
        limit=self.end[indices,None]
        clean=self.action[torch.minimum(window,limit)]
        clean[:,:,:7]-=observed[:,None,:7]
        return head,wrist,x,clean/self.stats["action_std"],window<=limit

    def __len__(self):
        return (self.count+self.batch_size-1)//self.batch_size

    def __iter__(self):
        for batch in self.order.split(self.batch_size):
            yield self.batch(batch)


def train(root,epochs,batch_size):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(1)
    device=torch.device("cuda")
    train,val=collect_records(root)
    save_json(root/"dataset.json",dict(training=train,validation=val,source_audit_sha256=digest(root/"audit.json")))
    stats=train_only_stats(root,train)
    def actions():
        for row in train:
            with np.load(root/row["file"],allow_pickle=False) as f:
                yield f["state"],f["action"]
    stats["action_mean"]=np.zeros(8,dtype=np.float32)
    stats["action_std"]=relative_action_scale(actions(),BOUNDED_DDIM["normalized_clean_clip"])
    tr=Batches(root,train,stats,device,batch_size)
    va=Batches(root,val,stats,device,batch_size)
    va.order=torch.arange(va.count,device=device)
    alpha=cosine_schedule(device)
    model=DepthDiT(state_size=17).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    manifest=digest(root/"dataset.json")
    contract=dict(protocol=PROTOCOL,rebuilt_manifest_sha256=manifest,action_encoding=OBSERVED_RELATIVE,
        horizon=ACTION_HORIZON,chunk=EXECUTION_CHUNK,control_hz=20,state_width=17,training_episodes=250,
        validation_episodes=25,training_frames=tr.count,validation_frames=va.count,
        training_episode_ids=[r["file"] for r in train],validation_episode_ids=[r["file"] for r in val],
        normalization_train_only=True,initialization="random_seed_42",
        inputs=dict(head=[4,96,96],wrist=[3,96,96],state=[17],noisy_action=[16,8],diffusion_step="integer 0..99"),
        epochs=epochs,batch_size=batch_size,source_audit_sha256=digest(root/"audit.json"))
    fit=root/"fit";fit.mkdir(exist_ok=True)
    if (fit/"contract.json").exists() and json.loads((fit/"contract.json").read_bytes())!=contract:
        raise ValueError("Training contract changed")
    save_json(fit/"contract.json",contract)
    last=fit/"latest.pt"
    history=[]
    if last.exists():
        ckpt=torch.load(last,map_location="cpu",weights_only=True)
        assert ckpt["rebuilt_manifest_sha256"]==manifest and ckpt["epochs"]==epochs
        model.load_state_dict(ckpt["model"]);opt.load_state_dict(ckpt["optimizer"])
        history=ckpt["history"]
    for epoch in range(len(history)+1,epochs+1):
        rng=torch.Generator(device=device).manual_seed(4200+epoch)
        tr.order=torch.randperm(tr.count,device=device,generator=rng)
        metrics=run_epoch(model,tr,alpha,stats,device,42+epoch,opt)
        held=run_epoch(model,va,alpha,stats,device,1337)
        history.append(dict(epoch=epoch,train=metrics,validation=held))
        save_checkpoint(dict(**contract,epoch=epoch,fully_trained=epoch==epochs,model=model.state_dict(),
            optimizer=opt.state_dict(),history=history,normalizer={k:torch.from_numpy(v) for k,v in stats.items()}),last)
        save_json(fit/"metrics.json",history)
        print(json.dumps(history[-1]),flush=True)
    policy=RebuiltDiTPolicy(last,device,manifest)
    with np.load(root/val[0]["file"],allow_pickle=False) as f:
        frame={k:f[k][:1] for k in f.files}
    prediction=policy.predict(frame,torch.Generator(device=device).manual_seed(180000))
    assert prediction.shape==(16,8) and np.isfinite(prediction).all()
    save_json(fit/"finished.json",dict(epochs=epochs,updates=len(tr)*epochs,train_frames=tr.count,
        validation_frames=va.count,checkpoint_sha256=digest(last),verified_inference_shape=list(prediction.shape),
        final_validation=history[-1]["validation"]))
    print("FINISHED",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--epochs",type=int,default=16)
    parser.add_argument("--batch-size",type=int,default=64)
    args=parser.parse_args()
    train(args.root,args.epochs,args.batch_size)
