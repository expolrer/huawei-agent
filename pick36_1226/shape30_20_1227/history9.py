"""Causal two-view, three-frame DepthDiT. No step, SKU, pose, or environment index."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'watch12'))
import dex_net as dn
import numpy as np,torch
from torch import nn
LAGS=(0,2,4)
H=16
def force_signal(raw):
    # [..,12,2] from the last completed physics interval, in newtons.
    return np.concatenate([raw.mean(-2),((raw>.01).all(-1)).mean(-1,keepdims=True)],axis=-1).astype('f')
def features(joints,forces):
    return np.concatenate([joints[...,0,:],joints[...,0,:]-joints[...,1,:],
                           joints[...,0,:]-joints[...,2,:],forces.reshape(*forces.shape[:-2],9)],axis=-1).astype('f')
def planes(v):
    b=len(v)
    x,y=dn.encode(v.flatten(0,1))
    return x.reshape(b,12,72,96),y.reshape(b,9,72,96)
class HistDiT(dn.DepthDiT):
    def __init__(self):
        super().__init__()
        self.head=dn.camera(12,128)
        self.wrist=dn.camera(9,128)
        self.state=nn.Sequential(nn.Linear(33,128),nn.SiLU(),nn.Linear(128,128))
def infer_fn(ck,device):
    net=HistDiT()
    net.load_state_dict(ck['model'])
    net.to(device).eval()
    sm,ss,am,sd=[x.to(device) for x in ck['stats']]
    alpha=dn.cosine_schedule(device)
    z0=torch.randn((1,H,8),generator=torch.Generator().manual_seed(88)).to(device)
    ticks=list(range(99,-1,-5))+[0]
    steps=[(torch.tensor([i],device=device),alpha[i].sqrt(),(1-alpha[i]).sqrt(),alpha[j].sqrt() if j>=0 else alpha.new_tensor(1.),(1-alpha[j]).sqrt() if j>=0 else alpha.new_tensor(0.)) for i,j in zip(ticks,ticks[1:]+[-1])]
    @torch.inference_mode()
    def act(images,states,forces):
        t=len(states)-1
        assert len(forces)==t and len(images)==t+1
        ix=[max(0,t-lag) for lag in LAGS]
        eye=np.stack([dn.pack(images[j]) for j in ix],axis=1)
        qs=np.stack([states[j][:,:8] for j in ix],axis=1).astype('f')
        fs=np.stack([force_signal(forces[j-1]) if j else np.zeros((len(qs),3),'f') for j in ix],axis=1)
        q=torch.as_tensor(features(qs,fs),device=device)
        h,w=planes(torch.from_numpy(eye).to(device))
        obs=net.observe(h,w,((q-sm)/ss).clamp(-8,8))
        z=z0.expand(len(q),-1,-1)
        for tick,ca,sa,cb,sb in steps:
            eps=net.denoise(z,tick.expand(len(q)),obs)
            x=((z-sa*eps)/ca).clamp(-6,6)
            z=cb*x+sb*eps
        commands=z*sd+am
        commands[:,:,:7]+=q[:,None,:7]
        commands[:,:,7].clamp_(0,.100)
        out=commands.cpu().numpy()
        assert np.isfinite(out).all()
        return out
    return act
