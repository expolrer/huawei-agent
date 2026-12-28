"""Independent PPO held-out falls. Only the initial target transform changes."""
wb=home/'watch88_1227'
sys.path.insert(0,str(wb))
from angles import bearing,dist
"""Independent, read-only paired validation of frozen PPO checkpoints on the 4090."""
from policy import Actor,Value,tinput,spec,K
assert card==2 and N==9 and mode=='support'
job=json.loads((run/'job.json').read_text())
step=job['step']
parent=home/'split88_1226'
p=home/'turn88_ppo1'/'dual'/f'u{step:06}.pt'
st=json.loads((home/'turn88_ppo1/dual/state.json').read_text())
assert sha(p)==job['sha'] and step<=st['updates']
for fn,d in st['sources'].items():
 if fn=='scene':assert sha(source)==d
 elif fn not in ('train.py','sim88.py','ppo.py'):assert sha(here/fn)==d
assert sha(here/'sim88.py')==json.loads((parent/'inherited.json').read_text())['sources']['sim88.py']
abort=run/'abort'
def check_log():
 txt=(run/'kit.log').read_text(errors='ignore')
 if (parent/'pause4090').exists() or (run/'stop').exists():raise RuntimeError('stopped')
 for k in ['[Error]','will miss interactions','buffer overflow','out of memory','CUDA error']:
  if k in txt:raise RuntimeError(k)
for fn in ('geometry.py','physics.py'):
 exec(compile((here/fn).read_text(),str(here/fn),'exec'),globals())
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
ck=torch.load(p,map_location='cpu',weights_only=True)
assert ck['stage']==sha(source) and ck['updates']==step
from turn_actor import TurnActor
assert ck['algorithm']=='turn88_ppo1'
assert all(sha(here/k)==dig for k,dig in ck['auxiliary'].items())
actor=TurnActor().cuda().eval()
class Probe88:
 def __call__(self,net,inputs,outputs):
  if int(inputs[2][0].item())==0:net.prob88=net.probability(inputs[0]).detach().cpu().tolist()
actor.register_forward_hook(Probe88())
critic=Value().cuda().eval()
actor.load_state_dict(ck['actor']);critic.load_state_dict(ck['critic'])

raw_check=check_log
def check_log():
 raw_check()
 if any(x.exists() for x in (wb/'PAUSE',wb/'PAUSE_FALL',parent/'dual/stop')):raise InterruptedError('paused')
pitch=job['trials']
def initial(ks,seeds):
 ys,lvs=config(ks)
 poses=arr(start);dims=[];types=[]
 for e,k in enumerate(ks):
  assert pitch[k]['seed']==seeds[e] and pitch[k]['sku']==k
  poses[e,k*3]=pitch[k]['pose'];types.append('preplaced_'+str(pitch[k]['kind']))
  x,y,h=np.ptp(np.array(items[k*3]['bounds']),axis=0);dims.append((h,min(x,y),max(x,y)))
 rt,targets=setarm(ys,lvs);setstock(cuda(poses))
 sim.step(steps=175)
 state=arr(stock());pos=posecheck(ks,rt,targets)
 for e,k in enumerate(ks):
  sel=np.arange(108)!=k*3
  pos[e]['other_mm']=float(1000*np.linalg.norm(state[e,sel,:3]-poses[e,sel,:3],axis=1).max())
  pos[e]['other_deg']=float(tilt(state[e,sel]).max())
  pos[e]['angle_after']=bearing(state[e,k*3,3:]);pos[e]['angle_before']=pitch[k]['heading']
  pos[e]['shift_deg']=dist(pos[e]['angle_after'],pitch[k]['heading'])
  pos[e]['rest_xyz']=state[e,k*3,:3].tolist()
 return ys,lvs,rt,targets,state,np.array(dims),types,pos
rows88=[]
for part88 in range(4):
 ks88=list(range(N*part88,N*(part88+1)))
 seeds88=[pitch[k]['seed'] for k in ks88]
 d88=run/('part'+str(part88));check_log()
 trial88,_=rollout(ks88,seeds88,actor,critic,d88,test=True,keep=True)
 assert len(trial88)==N and [x['seed'] for x in trial88]==seeds88
 for r88,ini88 in zip(trial88,json.loads((d88/'initial.json').read_bytes())):
  r88.update({k:ini88[k] for k in ['angle_before','angle_after','shift_deg','rest_xyz','other_deg','other_mm']})
  r88['p_rev']=actor.prob88[r88['env']]
  r88['kind']=pitch[r88['sku']]['kind'];r88['original_failure']=r88['failure']
  if ini88['other_mm']>3 or ini88['other_deg']>1:r88.update(success=False,failure='unstable_neighbour_start')
  elif ini88['shift_deg']>5:r88.update(success=False,failure='heading_changed')
  if r88['success']:assert r88['stand_s']==1 and r88['tilt']<=5 and r88['wrist_end_deg']<=5 and r88['motion_m']<=.002
 rows88.extend(trial88);dump(run/'trials.json',rows88)
 check_log()
print('MULTI_FALL_DONE',step,len(rows88),sum(r['success'] for r in rows88),flush=True)
