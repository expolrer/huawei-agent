from pathlib import Path
import hashlib,json,shutil,subprocess,sys,os
D=Path(__file__).resolve().parent;root=D.parent
old=root/'turn88_ppo1';new=root/'turn88_ppo2'
assert not (new/'dual').exists()
new.mkdir(exist_ok=True)
def sub(s,origin,target):
 assert s.count(origin)==1,(origin,s.count(origin))
 return s.replace(origin,target)
def write(name,data):
 if name.endswith('.py'):compile(data,name,'exec')
 p=new/name
 p.write_text(data)
 if name.endswith('.sh'):subprocess.run(['bash','-n',str(p)],check=True)
for p in list(old.glob('*.py'))+list(old.glob('*.sh'))+[old/'timing.json']:
 name=p.name;s=p.read_text()
 if name=='branch.py':
  s=sub(s,"return (X.clamp(-4,4)@b['theta']+b['bias']).sigmoid().flatten()",'''if 'gate_basis' not in b:return (X.clamp(-4,4)@b['theta']+b['bias']).sigmoid().flatten()
 z=((desc-b['gate_m'])/b['gate_s']).clamp(-4.,4.)
 c=b['gate_basis']
 sq=(z.square().sum(1,keepdim=True)+c.square().sum(1)[None]-2*z@c.T).clamp_min(0.)
 raw=.25+(sq*b['gate_exp']).exp()@b['gate_beta']
 return torch.sigmoid(9.*(raw-b['gate_cut'])+1.99243016469)''')
  s=sub(s,'X=(describe(first)-','desc=describe(first)\n X=(desc-')
 if name=='dispatch.sh':
  s=sub(s,'../turn88_ppo1/logs/','../turn88_ppo2/logs/')
  s=sub(s,'test ! -e "$run/pause_after_batch"','test ! -e ../upright_monitor_1227/STOP && test ! -e ../turn88_1227/STOP && test ! -e ../turn88_ppo1/dual/stop || exit 8\ntest ! -e "$run/pause_after_batch"')
 if name=='setup.py':
  s=sub(s,"for k in ['turn_actor.py'","for k in ['reward_live.py','turn_actor.py'")
 if name=='train.py':
  s=sub(s,'from ppo import optimizer,improve','from ppo import optimizer,improve\nfrom reward_live import PhaseReward,DEFAULT,adapt')
  s=sub(s,"keys=['turn_actor.py'","keys=['reward_live.py','turn_actor.py'")
  s=sub(s,"if abort.exists() or", "if any(x.exists() for x in (home/'upright_monitor_1227/STOP',home/'turn88_1227/STOP',home/'turn88_ppo1/dual/stop')) or abort.exists() or")
  s=sub(s,"algorithm='turn88_ppo1'","algorithm='turn88_ppo2',reward_version=config_sha['reward_live.py']")
  s=sub(s,"   p=run/f'u{step+1:06}.pt'","""   score['reward_weights']=stat.get('next_reward',DEFAULT).copy()
   score['adaptation']=adapt(stat,allrows)
   score['next_reward']=stat['next_reward'].copy()
   score['reward_mean']=float(np.mean([r['reward'] for r in allrows]))
   score['reverse_misses']=sum(r['init']=='reverse' and not r['mirrored'] and r['decisions']>0 for r in allrows)
   p=run/f'u{step+1:06}.pt'""")
 if name=='physics.py':
  s=sub(s,' trace=[];jtrace=[];ctrace=[]',""" trace=[];jtrace=[];ctrace=[]
 shape88=PhaseReward(N,spec['lengths'],labels,stat.get('next_reward',DEFAULT))
 contact_ticks88=np.zeros(N,int)
 transport_ticks88=np.zeros(N,int)""")
  s=sub(s,'  grasp=np.zeros(N,np.int8)','  grasp=np.zeros(N,np.int8)\n  both88=np.zeros((8,N),np.int8);before88=active.copy()')
  s=sub(s,"     elif who==target_id[e]:","""     elif who==target_id[e]:
      if force>.01:
       if link=='left_gripper_link1':both88[z,e]|=1
       if link=='left_gripper_link2':both88[z,e]|=2""")
  a=s.index('  # Dense rewards');b=s.index('  if b%50==0',a)
  s=s[:a]+"""  supported88=np.where((both88==3).sum(0)>=4,3,np.where(grasp!=0,1,0))
  if b<len(labels) and labels[b] in ('lift','clear','rise_clear','turn','insert','place'):
   contact_ticks88+=before88 & (supported88==3)
   transport_ticks88+=before88
  shape88.update(b,before88,supported88,grip,me[:,:3],goals,tilt(me),h_angle,peak,drift,disturb,cap_align,near,touch,lifted)
  if b+1 in starts or b+1==nsteps or not active.any():
   samples[-1]['progress']=shape88.phi.astype(np.float32).copy()
"""+s[b:]
  a=s.index('  reward=.22*');b=s.index('  visibility_path=',a)
  s=s[:a]+s[b:]
  a=s.index('  track=float(');b=s.index('  rewards.append',a)
  s=s[:a]+"""  track=float((visibility_path[:,:,0]*.65+visibility_path[:,:,2]*.20).sum()/K) if len(visibility_path) else 0.
  reward=shape88.terminal(e,failed[e],ok,grip[e],err[e],angle[e],motion[e],up_hold[e]/max(1,up_count[e]),track)
"""+s[b:]
  s=sub(s,"  rows.append(dict(p_reverse=","  rows.append(dict(held_ticks=int(contact_ticks88[e]),carry_ticks=int(transport_ticks88[e]),dense=float(shape88.phi[e]),soft_force=float(shape88.pressure[e]),soft_neighbour=float(shape88.other[e]),track88=track,p_reverse=")
  s=sub(s,"buf['views'][1:,:,:,0].sum(-1)*(.85/K)","(.65*buf['views'][1:,:,:,0]+.20*buf['views'][1:,:,:,2]).sum(-1)*(shape88.w['visibility']/K)")
  s=sub(s," buf['reward']=inc"," assert np.isfinite(inc).all() and (inc[~buf['used']]==0).all()\n buf['reward']=inc")
 write(name,s)
write('reward_live.py',(D/'reward_live.py').read_text())
shutil.copy2(D/'turn50.pt',new/'turn50.pt')
print('BUILT',new)
