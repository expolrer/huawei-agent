"""DexGraspVLA depth DiT adapter for OpenNero. Millimetres, binary mask and measured joints."""
import math
import numpy as np
import torch
from torch import nn
from protocol import BASE,P,sha
ACTION_HORIZON=16
origin=BASE/'source_dit.py'
assert sha(origin)=='824e01c2ddc05b484741ad125f8032de57e8fb93788074d5bc610253e72ad4ae'
code=origin.read_text(encoding='utf-8-sig')
exec(compile(code[code.index('class Block'):code.index('def cache_episode')],str(origin),'exec'))
def encode(eye):
 h,hm,w,wm=eye.float().unbind(1)
 h=h*.001;w=w*.001
 return torch.stack([h,(h>0).float(),hm,h*hm],1),torch.stack([w,wm,w*wm],1)
def pack(eye):
 assert eye.shape[-3:]==(4,144,192) and eye.dtype==np.uint16
 return np.ascontiguousarray(eye[...,1::2,1::2],dtype=np.int16)
def make_policy(ck,device):
 net=DepthDiT()
 net.load_state_dict(ck['model']);net.to(device).eval()
 sm,ss,am,sd=[x.to(device) for x in ck['stats']]
 alpha=cosine_schedule(device)
 z0=torch.randn((1,ACTION_HORIZON,8),generator=torch.Generator().manual_seed(88)).to(device)
 ticks=list(range(99,-1,-5))+[0]
 steps=[(torch.tensor([i],device=device),alpha[i],alpha[j] if j>=0 else alpha.new_tensor(1.)) for i,j in zip(ticks,ticks[1:]+[-1])]
 @torch.inference_mode()
 def act(eye,state):
  q=torch.as_tensor(state,device=device,dtype=torch.float32)
  h,w=encode(torch.from_numpy(pack(eye)).to(device))
  obs=net.observe(h,w,(q-sm)/ss);z=z0.expand(len(q),-1,-1)
  for t,a,b in steps:
   eps=net.denoise(z,t.expand(len(q)),obs)
   x=((z-(1-a).sqrt()*eps)/a.sqrt()).clamp(-6,6)
   z=b.sqrt()*x+(1-b).sqrt()*eps
  commands=z*sd+am
  commands[:,:,:7]+=q[:,None,:7]
  commands[:,:,7].clamp_(0,.100)
  v=commands.cpu().numpy();assert np.isfinite(v).all()
  return v
 return act
