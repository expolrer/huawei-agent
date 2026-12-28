"""Recompute recorded 240 Hz simulation results from the saved 30 Hz state traces on physical card 2."""
import os,sys,json,hashlib,collections,time
from pathlib import Path as P
from lease import env,base,query
os.chdir(base);os.environ.update(env())
if int(query('memory.free'))<4000: raise SystemExit("GPU2 busy")
import torch,numpy as np
from policy import spec
assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gpu(data):return torch.as_tensor(data,device='cuda',dtype=torch.float64)
def norm(data):return torch.linalg.vector_norm(data,dim=-1)
def tilt(x):return torch.rad2deg(torch.acos((1-2*(x[...,3:5]**2).sum(-1)).clamp(-1,1)))
def check(n):
 holdout=n==32
 root=(base.parent/'depth88_v3' if holdout else base)/'dual'
 doc=read(root/(('eval' if holdout else 'report')+f'{n:06}.json'))
 assert sha(root/f'u{n if holdout else n-1:06}.pt')==doc['from_sha']
 end=sum(spec['lengths'])
 rel=sum(spec['lengths'][:1+max(i for i,p in enumerate(spec['phases']) if p=='release')])
 rows=[];files=[]
 for name in doc['folders']:
  folder=root/name; trials=read(folder/'trials.json')
  files.append(dict(folder=name,motion_sha=sha(folder/'motion.npz'),trials_sha=sha(folder/'trials.json')))
  with np.load(folder/'motion.npz',allow_pickle=False) as z:
   assert str(z['quat'])=='xyzw' and z['sku'].tolist()==[r['sku'] for r in trials] and z['seed'].tolist()==[r['seed'] for r in trials]
   steps=z['steps'].tolist();assert steps==[r['steps'] for r in trials] and min(steps)>0
   x,cart,goals=gpu(z['target']),gpu(z['cart']),gpu(z['goal'])
   assert torch.isfinite(x).all() and torch.isfinite(cart).all()
   ix=torch.arange(len(trials),device='cuda');f=x[torch.tensor(steps,device='cuda')-1,ix]
   angle=tilt(f).tolist();err=norm(f[:,:3]-goals).tolist();motion=norm(f[:,:3]-x[end-1,:,:3]).tolist()
   release=tilt(x[rel-1]).tolist();drift=norm(cart).cummax(0).values[torch.tensor(steps,device='cuda')-1,ix].tolist()
  for j,t in enumerate(trials):
   a=angle[j];d=drift[j];e=err[j]
   assert abs(a-t['tilt'])<.005 and abs(e-t['err_m'])<1e-5 and abs(d-t['base_m'])<1e-5,(j,t['tilt'],a,t['err_m'],e,t['base_m'],d)
   out=dict(sku=t['sku'],seed=t['seed'],steps=steps[j],tilt_deg=a,cart_max_mm=1000*d,err_mm=1000*e,success=t['success'],reason=t['failure'])
   if steps[j]>=rel:
    assert abs(release[j]-t['mouth_release_deg'])<.005
    out['mouth_release_deg']=release[j]
   if steps[j]==end+30:
    assert abs(motion[j]-t['motion_m'])<1e-5
    out['settle_mm']=1000*motion[j]
   if t['success']:
    assert steps[j]==end+30 and a<=5 and d<=.005 and e<=.015 and motion[j]<=.002 and release[j]<=8
    assert t['grip'] and t['wrist_end_deg']<=5 and t['wrist_max_deg']<=8 and t['peak_force_N']<=50 and t['drift_m']<=.003 and t['neighbour_deg']<=1
   rows.append(out)
 assert sorted(x['sku'] for x in rows)==list(range(36)) and sum(x['success'] for x in rows)==doc['success']
 report=dict(gpu=2,device=torch.cuda.get_device_name(),source="recorded_physics",mode="holdout" if holdout else "train",report=n,actor_sha=doc['from_sha'],checked=len(rows),passed=doc['success'],reasons=dict(collections.Counter(x['reason'] for x in rows if not x['success'])),files=files,rows=rows)
 p=base.parent/'eval4090_1226'/'evidence'/f'motion{n:06}.json'
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,allow_nan=False,indent=1));tmp.replace(p)
 print(report['mode'],n,report['device'],len(rows),report['passed'],report['reasons'])
for n in sys.argv[1:]: check(int(n))
