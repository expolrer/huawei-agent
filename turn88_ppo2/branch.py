import torch
from torch import nn
import numpy as np
def describe(x):
 # Direction of taper in the masked object, canonicalised by its principal axis.
 d=x[:,0].float()
 m=x[:,1].float()
 y,j=torch.meshgrid(torch.arange(72,device=x.device),torch.arange(96,device=x.device),indexing='ij')
 def avg(a):return (a*m).sum((1,2),keepdim=True)/m.sum((1,2),keepdim=True).clamp_min(1)
 xx=j-avg(j);yy=y-avg(y)
 ang=.5*torch.atan2(2*avg(xx*yy),avg(xx*xx-yy*yy))
 z=(xx*ang.cos()+yy*ang.sin())
 h=(yy*ang.cos()-xx*ang.sin())
 u=z/avg(z*z).clamp_min(1).sqrt()
 v=h/avg(h*h).clamp_min(1).sqrt()
 depth=(d-avg(d))/avg((d-avg(d))**2).clamp_min(9).sqrt()
 dep=depth-avg(u*depth)*u-avg(v*depth)*v
 feats=[avg(u**3),avg(u*v*v),avg(u*dep*dep),avg(u*v*dep)]
 for center in [.35,.85,1.25,1.55,1.8,2.05]:
  wt=torch.exp(-9*(u.abs()-center)**2)*u.sign()
  feats.extend([avg(wt),avg(wt*v*v),avg(wt*dep),avg(wt*dep*dep)])
 return torch.cat(feats,1).flatten(1).nan_to_num()
def revpath(ref,bank):
 # Rotate the grasp by pi, then learn the 14 mirrored transfer knots in joint space.
 path=ref.clone()
 path[:,:14,4]-=torch.pi
 path[:,:14,5:7]*=-1
 u=ref[:,14:,:7].flatten(1)
 path[:,14:,:7]=((u-bank['mx'])@bank['w']+bank['my']).view(-1,14,7)
 return path
def score(first,b):
 desc=describe(first)
 X=(desc-b['mean'])/b['std']
 if 'gate_basis' not in b:return (X.clamp(-4,4)@b['theta']+b['bias']).sigmoid().flatten()
 z=((desc-b['gate_m'])/b['gate_s']).clamp(-4.,4.)
 c=b['gate_basis']
 sq=(z.square().sum(1,keepdim=True)+c.square().sum(1)[None]-2*z@c.T).clamp_min(0.)
 raw=.25+(sq*b['gate_exp']).exp()@b['gate_beta']
 return torch.sigmoid(9.*(raw-b['gate_cut'])+1.99243016469)
class DualTurn(nn.Module):
 def __init__(self,actor,weights):
  super().__init__()
  self.actor=actor
  self.b=weights
  self.sigma=actor.sigma
  self.limit=actor.limit
  self.calls=0
 def forward(self,first,now,tick):
  net=self.actor
  if self.calls==0:
   self.prob=score(first,self.b)
   print('DIRECTION_SCORE',self.prob.detach().cpu().numpy().round(3),flush=True)
   plan=net.plan(net.eye(first)).view(-1,28,8)
   delta=revpath(plan,self.b)-plan
   self.delta=torch.cat([torch.zeros_like(delta[:,:1]),delta],dim=1)
  self.calls=(self.calls+1)%len(net.key)
  mu=net(first,now,tick)
  idx=net.key[tick];rows=torch.arange(len(now),device=tick.device)
  delta=torch.lerp(self.delta[rows,idx],self.delta[rows,idx+1],net.frac[tick,None])
  return mu+delta*(self.prob[:,None]>=self.b['threshold'])
