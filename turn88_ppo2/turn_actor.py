from policy import Actor
from branch import score,revpath
import torch
from pathlib import Path
class TurnActor(Actor):
 def __init__(self):
  super().__init__()
  self.bank=torch.load(Path(__file__).with_name('turn50.pt'),map_location='cpu',weights_only=True)
  self.bank['threshold']=torch.tensor(.88)
 def probability(self,x):
  if x.device!=self.bank['theta'].device:
   self.bank={k:v.to(x.device) for k,v in self.bank.items()}
  return score(x,self.bank)
 def forward(self,initial,now,tick):
  # Only the FOUR original channels enter either branch. Same gate in PPO minibatches.
  p=self.probability(initial)
  ref=self.plan(self.eye(initial)).view(-1,28,8)
  rev=revpath(ref,self.bank)
  # Let the live feedback and policy adapt the mirrored plan. No re-routing mid grasp.
  delta=torch.cat([torch.zeros_like(ref[:,:1]),rev-ref],1)
  i=self.key[tick];rows=torch.arange(len(tick),device=tick.device)
  diff=torch.lerp(delta[rows,i],delta[rows,i+1],self.frac[tick,None])
  return super().forward(initial,now,tick)+diff*(p[:,None]>=self.bank['threshold'])
