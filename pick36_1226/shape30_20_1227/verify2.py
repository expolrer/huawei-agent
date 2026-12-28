"""Validate all accepted trajectories including all frames from each new height."""
from common import *
from reserve9 import reserve
from safe9 import safe_launch as launch
import numpy as np
from collections import Counter,defaultdict
def audit_episode(m,e,pose):
 n=len(m['action'])
 L=m['labels']
 if not (max(pose[k] for k in ('mount_mm','base_mm','lift_mm','link_mm'))<1 and pose['angle_deg']<.5 and pose['q_rad']<np.radians(.5)):return 'station'
 if m['count'][e]!=n or L[-1]!='hold' or not np.array_equal(m['frame_index'],np.arange(n)):return 'short'
 v=m['obs'][:,e]
 if v.shape!=(n,4,144,192) or v.dtype!=np.uint16:return 'shape'
 valid=((v[:,1::2]>0)&(v[:,::2]>0)).sum((2,3))
 if valid[0,0]<32 or valid[-6:].min()<1:return 'depth'
 for key in ('state','action','post','force','delta','clearance','tilt_deg','wrist_deg','hand_deg','other_disp','other_deg','cart','lift'):
  if not np.isfinite(m[key][:,e]).all():return 'nan'
 if m['other_disp'][:,e].max()>.003 or m['other_deg'][:,e].max()>1:return 'neighbours'
 if np.linalg.norm(m['cart'][:,e],axis=1).max()>.005 or np.ptp(m['lift'][:,e])>=.002:return 'platform'
 if m['force'][:,e].max()>50 or m['tilt_deg'][:,e].max()>12 or m['delta'][:,e].min()<-.005:return 'contact'
 if m['both'][list(L).index('lift'):,e].min()<6:return 'hold'
 if m['delta'][list(L).index('extract'):,e].min()<.009:return 'low'
 if m['clearance'][-6:,e].min()<.017 or m['wrist_deg'][-6:,e].max()>5 or m['tilt_deg'][-6:,e].max()>8:return 'up'
 if abs(m['post'][-6:,e,:7]-m['goal']).max()>np.deg2rad(.5):return 'goal'
 a=m['action'][:,e,:7]
 if abs(np.diff(a,axis=0)).max()*20>.901 or abs(np.diff(a,n=2,axis=0)).max()*400>2.51:return 'trajectory'
 return ''
def check_folder(p,rows,digest):
 receipt=read(p/'results.json')
 assert receipt['stage']==scene and receipt['physics_hz']==240 and receipt['control_hz']==20 and receipt['stream']
 assert receipt['sha']==digest==sha(p/'motion.npz')
 poses=read(p/'initial.json')
 with np.load(p/'motion.npz',allow_pickle=False) as inp:
  m={key:inp[key] for key in inp.files if key not in ('camera_world','start_stock','issued_dofs','raw_policy')}
 for row in rows:
  e=row['env']
  assert all(receipt['rows'][e][k]==row[k] for k in ('sku','seed','id','scale','ok'))
  assert all(m[key][e]==row[key] for key in ('sku','seed','scale'))
  y,x=np.random.default_rng(row['seed']).uniform(-1,1,2)*[.006,.002]*row['scale']
  np.testing.assert_allclose(m['offsets'][e],[x,y],rtol=0,atol=1e-7)
  why=row['reason'] or ('collision' if row['events'] else '') or audit_episode(m,e,poses[e])
  assert why or row['ok']
  yield dict(row,origin=str(p),digest=digest,audit=why)
def inspect_run(d,job):
 assert read(d/('done_'+job['tag']+'.json'))==job
 log=(d/'kit.log').read_text(errors='replace')
 assert not any(s in log for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'))
 assert 'POSE_PASS' in log and read(d/'pose2.json')['stage']==scene
 accepted=[];failed=[]
 for i,group in enumerate(job['groups']):
  pause()
  p=d/(job['tag']+'_%03d'%i)
  data=read(p/'results.json')
  assert data['collector']==job['sha']==sha(D/'expert.py') and data['tag']==job['tag']
  assert len(data['rows'])==len(group)
  for r,j in zip(data['rows'],group):
   assert all(r[k]==v for k,v in j.items())
  for r in check_folder(p,data['rows'],data['sha']):
   (failed if r['audit'] else accepted).append(r)
 print('AUDIT',d,len(accepted),'rejects',Counter((r['sku'],r['audit']) for r in failed),flush=True)
 return accepted,failed
def add_missing(locks,groups):
 needs=Counter((k,i) for k in SEEN for i in (1,2) for _ in range(20))
 old=archive()
 adj={r['sku']:r['adj'] for r in old}
 good=[];rejected=[];extra=[]
 job=read(D/'plan.json')['job']
 for roundno in range(9):
  if not roundno:
   d=D/groups
  elif roundno==1 and (D/'neck_samples/done_neck.json').exists():
   d=D/'neck_samples'
   job=reserve()
  else:
   d=D/f'top{roundno:02d}'
   rows=[]
   for i,key in enumerate(needs.elements()):
    k,scale=key
    uid=950000+roundno*1000+i
    rows.append(dict(id=uid,sku=k,scale=scale,seed=2026900000+uid,adj=(dict(adj[k],z=.2475) if k==33 else adj[k]),split='base9',variant=20+roundno))
   while len(rows)%18:
    i=len(rows);k,scale=list(needs.elements())[i%sum(needs.values())]
    uid=950000+roundno*1000+i
    rows.append(dict(id=uid,sku=k,scale=scale,seed=2026900000+uid,adj=(dict(adj[k],z=.2475) if k==33 else adj[k]),split='spare',variant=20+roundno))
   job=dict(job,tag=f'fill{roundno:02d}',groups=[rows[i:i+18] for i in range(0,len(rows),18)])
   if not d.exists():launch(d,job,locks)
  ok,bad=inspect_run(d,job)
  rejected+=bad
  for r in ok:
   key=r['sku'],r['scale']
   if needs[key]:
    good.append(r);needs[key]-=1
   else:extra.append(r)
  put(D/'quality.json',dict(selected=len(good),deficits=list(needs.elements()),rejected=rejected,spares=[r['id'] for r in extra]))
  if not sum(needs.values()):break
 assert len(good)==360
 base=[r for r in old if r['sku'] in SEEN]+good
 assert Counter(r['sku'] for r in base)=={k:50 for k in SEEN}
 assert len(set(r['seed'] for r in base))==450
 publish(D/'base_data.json',base)
 return base
if __name__=='__main__':
 for k in ['c05_0/corpus05_000','c05_0/corpus05_002']:
  p=P/'pack12'/k
  print([(r['sku'],r['audit']) for r in check_folder(p,[r for r in archive() if r['origin']==str(p) and r['sku'] in SEEN],read(p/'results.json')['sha'])])
