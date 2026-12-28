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
 # Retain the original uint16 frames once on GPU; expand only one gradient slice.
 source=torch.as_tensor(buf['obs'].view(np.int16),device=device)
 col=torch.as_tensor(valid[1],device=device,dtype=torch.long)
 raw,lp,adv,ret,ref=[tinput(a[valid],device) for a in (buf['raw'],buf['logp'],advantages,returns,buf['mean'])]
 assert len(adv)>1 and torch.isfinite(adv).all()
 count,s1,s2=reduced([len(adv),float(adv.sum()),float(adv.square().sum())])
 adv=(adv-s1/count)/max(1e-5,max(0.,s2/count-(s1/count)**2)**.5)
 before=actor.plan.weight.detach().clone()
 fb=actor.feedback[-1].weight.detach().clone()
 # Adam sees the same globally weighted batch; clip only after all slices are accumulated.
 chunk=320
 slices=[slice(i,i+chunk) for i in range(0,len(idx),chunk)]
 def fetch(q):
  return source[0,col[q]].float(),source[idx[q],col[q]].float(),idx[q]
 for epoch in range(4):
  opt.zero_grad(set_to_none=True)
  loss=kl=mismatch=0.
  for q in slices:
   init,curr,t=fetch(q)
   mean=actor(init,curr,t)
   pred=critic(init,curr,t)
   kl+=float(.5*(((mean.detach()-ref[q])/actor.sigma)**2).sum())
   ratio=(Normal(mean,actor.sigma).log_prob(raw[q]).sum(-1)-lp[q]).exp()
   if epoch==0:mismatch=max(mismatch,float((mean.detach()-ref[q]).abs().max()))
   pi=-torch.minimum(ratio*adv[q],ratio.clamp(.8,1.2)*adv[q]).sum()
   l=(pi+.35*(pred-ret[q]).square().sum())/len(idx)
   l.backward()
   loss+=l.detach().item()
  if epoch==0:assert mismatch<1e-5,mismatch
  if epoch and reduced([kl])[0]/count>.018:
   opt.zero_grad(set_to_none=True)
   break
  merge(opt,len(adv)/count)
  for group in opt.param_groups:torch.nn.utils.clip_grad_norm_(group['params'],2.,error_if_nonfinite=True)
  opt.step()
 with torch.no_grad():
  delta=(actor.plan.weight-before).abs().max().item()
  fd=(actor.feedback[-1].weight-fb).abs().max().item()
  kl=effect=0.
  h=[0.,0.];w=[0.,0.]
  for q in slices:
   init,curr,t=fetch(q)
   post=actor(init,curr,t)
   kl+=float(.5*(((post-ref[q])/actor.sigma)**2).sum())/len(idx)
   for j,out in [(0,h),(2,w)]:
    ab=curr.clone();ab[:,j:j+2]=init[:,j:j+2]
    imp=(actor(init,ab,t)-post).abs()
    out[0]=max(out[0],float(imp[:,:7].max()));out[1]=max(out[1],float(imp[:,7].max()))
   effect=max(effect,float((post-actor(init,init,t)).abs().max()))
  assert delta>0 and fd>0 and np.isfinite(kl)
  return dict(head_effect=h,wrist_effect=w,decisions=len(idx),ratio_check=mismatch,kl=kl,loss=loss,motion_delta=delta,feedback_delta=fd,live_effect_max=effect)
