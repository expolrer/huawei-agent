"""One rollout is a grasp-turn-place option. PPO optimizes its Gaussian parameters."""
import torch, numpy as np
from torch import nn
from torch.distributions import Normal
from pathlib import Path
import os
class Policy(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder=nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.SiLU(),nn.Conv2d(12,20,3,2,1),nn.SiLU(),nn.Conv2d(20,24,3,2,1),nn.SiLU(),nn.Flatten())
  self.body=nn.Sequential(nn.Linear(24*6*8+2,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh())
  self.actor=nn.Linear(64,10)
  self.critic=nn.Linear(64,1)
  self.logstd=nn.Parameter(torch.full((10,),-.72))
  nn.init.orthogonal_(self.actor.weight,gain=.025)
  nn.init.zeros_(self.actor.bias)
 def forward(self,x,d):
  f=self.body(torch.cat([self.encoder(x.permute(0,3,1,2).float()/127.5-1),d.float()],-1))
  return Normal(self.actor(f),self.logstd.clamp(-2.2,-.25).exp()),self.critic(f)[:,0]
class PPO:
 def __init__(self,device,out,version):
  self.device=device;self.out=out;self.version=version
  self.net=Policy().to(device)
  self.opt=torch.optim.Adam(self.net.parameters(),lr=.00035)
  self.n=0;self.data=[]
  path=out/'latest.pt'
  if path.is_file():
   state=torch.load(path,map_location='cpu',weights_only=True)
   assert state['stage']==version
   self.net.load_state_dict(state['net']);self.opt.load_state_dict(state['opt'])
   self.n=state['updates']
   torch.set_rng_state(state['random'])
   if device=='cuda':torch.cuda.set_rng_state(state['gpu_random'])
 def act(self,image,dim,test=False):
  x=torch.as_tensor(np.copy(image),device=self.device)
  d=torch.tensor(dim,device=self.device,dtype=torch.float32)
  with torch.no_grad():
   dist,value=self.net(x[None],d[None])
   u=dist.mean if test else dist.sample()
   logp=dist.log_prob(u).sum(-1)
  if not test:self.data.append([x,d,u[0],logp[0],value[0]])
  return torch.tanh(u[0]).cpu().numpy().astype(float)
 def feedback(self,r):
  self.data[-1].append(torch.tensor(float(r),device=self.device))
 def update(self,global_step):
  x,d,u,old,v,ret=[torch.stack(b) for b in zip(*self.data)]
  a=ret-v
  a=(a-a.mean())/a.std().clamp_min(1e-4)
  initial=self.net.actor.weight.detach().clone()
  for epoch in range(4):
   dist,value=self.net(x,d)
   dif=dist.log_prob(u).sum(-1)-old
   ratio=dif.exp()
   pi=-torch.min(ratio*a,ratio.clamp(.8,1.2)*a).mean()
   val=(value-ret).square().mean()
   loss=pi+.35*val-.002*dist.entropy().sum(-1).mean()
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   self.opt.zero_grad();loss.backward()
   nn.utils.clip_grad_norm_(self.net.parameters(),.6)
   self.opt.step()
   if ((ratio-1)-dif).mean().item()>.055:break
  self.n+=1;self.data.clear()
  metrics=dict(step=global_step,updates=self.n,avg_reward=ret.mean().item(),actor_delta=(initial-self.net.actor.weight).abs().max().item(),loss=loss.item())
  state=dict(net=self.net.state_dict(),opt=self.opt.state_dict(),stage=self.version,step=global_step,updates=self.n,random=torch.get_rng_state(),gpu_random=torch.cuda.get_rng_state() if self.device=='cuda' else None)
  tmp=self.out/'latest.tmp';torch.save(state,tmp);tmp.replace(self.out/'latest.pt')
  snap=self.out/f'policy_{self.n:06}.pt'
  if self.n==1 or self.n%24==0:os.link(self.out/'latest.pt',snap)
  return metrics
