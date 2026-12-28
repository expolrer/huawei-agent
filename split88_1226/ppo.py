from policy import *
from torch.distributions import Normal
import torch.distributed as dist
def reduced(vals):
 x=torch.as_tensor(vals,dtype=torch.float64,device='cpu')
 dist.all_reduce(x)
 return x.tolist()
def merge(opt,scale):
 # Weighted mean across two independent local rollouts, synchronized before each Adam step.
 params=[p for group in opt.param_groups for p in group['params'] if p.grad is not None]
 flat=torch.cat([p.grad.flatten() for p in params]).detach().cpu()
 flat.mul_(scale)
 dist.all_reduce(flat)
 flat=flat.to(params[0].device)
 n=0
 for p in params:
  p.grad.copy_(flat[n:n+p.numel()].view_as(p))
  n+=p.numel()
def optimizer(actor,critic):
 return torch.optim.Adam([{'params':actor.plan.parameters(),'lr':6e-7},{'params':actor.eye.parameters(),'lr':3.e-7},{'params':actor.live.parameters(),'lr':.000078},
                          {'params':actor.feedback.parameters(),'lr':.000046},{'params':critic.parameters(),'lr':.0007}],eps=1e-7)
def improve(actor,critic,opt,buf):
 # One time step is a joint setpoint and its smooth servo segment.
 device=actor.sigma.device
 used=buf['used']
 valid=np.where(used)
 advantages=np.zeros_like(buf['value'])
 returns=np.zeros_like(advantages)
 for t in range(len(used)-1,-1,-1):
  r=buf['reward'][t]
  delta=r-buf['value'][t]
  if t+1<len(used):
   delta=delta+.998*used[t+1]*buf['value'][t+1]
   delta=delta+.998*.974*advantages[t+1]
  advantages[t]=delta*used[t]
  returns[t]=advantages[t]+buf['value'][t]
 idx=torch.as_tensor(valid[0],device=device,dtype=torch.long)
 init=tinput(buf['obs'][0,valid[1]],device);curr=tinput(buf['obs'][valid],device)
 raw,lp,adv,ret,ref=[tinput(a[valid],device) for a in (buf['raw'],buf['logp'],advantages,returns,buf['mean'])]
 assert len(adv)>1 and torch.isfinite(adv).all()
 count,s1,s2=reduced([len(adv),float(adv.sum()),float(adv.square().sum())])
 adv=(adv-s1/count)/max(1e-5,max(0.,s2/count-(s1/count)**2)**.5)
 before=actor.plan.weight.detach().clone()
 fb=actor.feedback[-1].weight.detach().clone()
 for epoch in range(4):
  mean=actor(init,curr,idx)
  pred=critic(init,curr,idx)
  kl=.5*(((mean-ref)/actor.sigma)**2).sum(1).mean()
  ratio=(Normal(mean,actor.sigma).log_prob(raw).sum(-1)-lp).exp()
  if epoch==0:
   mismatch=float((mean-ref).abs().max().item())
   assert mismatch<1e-5,mismatch
  if epoch and reduced([kl.item()*len(idx)])[0]/count>.018:break
  pi=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
  loss=pi+.35*(pred-ret).square().mean()
  opt.zero_grad(set_to_none=True)
  loss.backward()
  merge(opt,len(adv)/count)
  for group in opt.param_groups:torch.nn.utils.clip_grad_norm_(group['params'],2.,error_if_nonfinite=True)
  opt.step()
 with torch.no_grad():
  post=actor(init,curr,idx)
  kl=.5*(((post-ref)/actor.sigma)**2).sum(1).mean()
  delta=(actor.plan.weight-before).abs().max().item()
  fd=(actor.feedback[-1].weight-fb).abs().max().item()
  assert delta>0 and fd>0 and torch.isfinite(kl)
  def isolate(start):
   ablated=curr.clone()
   ablated[:,start:start+2]=init[:,start:start+2]
   impact=(actor(init,ablated,idx)-post).abs()
   return [float(impact[:,:7].max()),float(impact[:,7].max())]
  h,w=isolate(0),isolate(2)
  swap=actor(init,init,idx)
  effect=(post-swap).abs().max().item()
  return dict(head_effect=h,wrist_effect=w,decisions=len(idx),ratio_check=mismatch,kl=float(kl),loss=loss.item(),motion_delta=delta,feedback_delta=fd,live_effect_max=effect)
