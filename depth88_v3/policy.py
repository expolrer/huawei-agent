"""Depth in mm, binary instance masks, initial frame and internal clock."""
from pathlib import Path
import json,torch,numpy as np
from torch import nn
import torch.nn.functional as F
original=json.loads(Path(__file__).with_name('timing.json').read_text())
M=len(original['lengths'])
spec=dict(original,phases=[],lengths=[])
keys=[];blend=[]
for i,(phase,length) in enumerate(zip(original['phases'],original['lengths'])):
 # preserve the motion duration but re-observe every <= 200 ms, <= 134 ms near contact
 length=max(length,{0:46,1:28,2:22,16:11,17:12,18:14,19:14,20:12,21:10,22:11}.get(i,0))
 n=int(np.ceil(length/(6 if i<5 else 4)))
 starts=np.rint(np.linspace(0,length,n+1)).astype(int)
 for a,b in zip(starts[:-1],starts[1:]):
  spec['lengths'].append(int(b-a));spec['phases'].append(phase)
  keys.append(i);u=b/length;blend.append(u*u*(3-2*u))
K=len(keys)
def tinput(x,device):
 return torch.as_tensor(np.asarray(x,dtype=np.float32),device=device)
class Eye(nn.Module):
 def __init__(self):
  super().__init__()
  self.layers=nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(6,16,5,2,2),nn.SiLU(),nn.Conv2d(16,24,3,2,1),nn.SiLU(),nn.Conv2d(24,24,3,1,1),nn.SiLU(),nn.Flatten(),nn.Linear(24*9*12,128),nn.LayerNorm(128),nn.Tanh())
 def forward(self,x):
  d=x[:,::2].float();m=x[:,1::2].float()
  z=torch.cat([(d[:,0:1]-600)/170,(d[:,1:2]-126)/90],1).clamp(-2.5,2.5)*(d>0)
  return self.layers(torch.cat([z,3*m,3*z*m],1))
class Actor(nn.Module):
 def __init__(self):
  super().__init__()
  self.eye=Eye()
  self.plan=nn.Linear(128,M*8)
  self.live=Eye()
  self.feedback=nn.Sequential(nn.Linear(256+M+2*4*6,128),nn.SiLU(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,8))
  nn.init.normal_(self.feedback[-1].weight,0,.002)
  nn.init.zeros_(self.feedback[-1].bias)
  self.register_buffer('sigma',torch.tensor([.0018,.0016,.0018,.0017,.0020,.0021,.0024,.00078]))
  self.register_buffer('gain',torch.tensor([.035,.027,.032,.033,.037,.034,.04,.0065]))
  self.register_buffer('bounds',torch.tensor(spec['limits'],dtype=torch.float32))
  self.register_buffer('key',torch.tensor(keys,dtype=torch.long))
  self.register_buffer('frac',torch.tensor(blend,dtype=torch.float32))
  self.register_buffer('ready',torch.tensor(spec['ready'],dtype=torch.float32))
 def forward(self,initial,now,tick):
  f=self.eye(initial);g=self.live(now)
  i=self.key[tick];one=F.one_hot(i,M).float()
  path=torch.cat([self.ready.expand(len(f),1,-1),self.plan(f).view(-1,M,8)],1)
  rows=torch.arange(len(f),device=f.device)
  ref=torch.lerp(path[rows,i],path[rows,i+1],self.frac[tick,None])
  grid=F.adaptive_avg_pool2d(now[:,1::2].float(),(4,6)).flatten(1)
  correction=self.feedback(torch.cat([f,g,one,grid*4],1))
  return ref+self.gain*torch.tanh(correction)
 def limit(self,q):
  return torch.maximum(self.bounds[:,0],torch.minimum(q,self.bounds[:,1]))
class Value(nn.Module):
 def __init__(self):
  super().__init__()
  self.eye=Eye()
  self.out=nn.Sequential(nn.Linear(256+K,96),nn.SiLU(),nn.Linear(96,1))
 def forward(self,start,current,t):
  return self.out(torch.cat([self.eye(start),self.eye(current),F.one_hot(t,K).float()],1)).flatten()
