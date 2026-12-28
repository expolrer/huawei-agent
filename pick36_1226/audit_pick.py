"""Validate each new batch independently. Only verified passing episodes enter accepted/."""
from pathlib import Path
import os,sys,json,hashlib,numpy as np,time,collections,fcntl,traceback,shutil
root=Path(__file__).resolve().parent
os.chdir(root)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def commit(p,v):
 tmp=p.with_suffix('.partial')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False))
 tmp.replace(p)
tag='paired01'
lock=open('audit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
gate=read(root.parent/'checks/r88a/passed.json')
stage=gate['version']
assert __debug__ and stage==sha(root.parent/'work/portable/hybrid/yam108.usda')
names=read(root.parent/'checks/r88a/model.json')['products'][::3]
assert len(names)==36
assert all((root/('w%d'%i)/'pose1.json').exists() for i in [0,1])
for d in ['accepted','qa']:
 Path(d).mkdir(exist_ok=True)
def verify(path,job,group):
 assert shutil.disk_usage(root).free>30*2**30
 folder=path.parent
 doc=read(path)
 assert doc['stage']==stage==job['scene'] and doc['stream'] and doc['collector']==job['sha']==sha(root/'pick.py')
 assert doc['physics_hz']==240 and doc['control_hz']==20 and doc['sha']==sha(folder/'motion.npz')
 assert len(group)==len(doc['rows'])==8
 init=read(folder/'initial.json')
 with np.load(folder/'motion.npz',allow_pickle=False) as data:
  s={k:data[k] for k in data.files}
 t=len(s['labels'])
 assert s['obs'].shape==(t,8,4,144,192) and s['obs'].dtype==np.uint16
 assert np.array_equal(s['frame_index'],np.arange(t))
 assert s['obs'][:,:,1::2].max()==1
 ok=[]
 for e,j in enumerate(group):
  trial=doc['rows'][e]
  assert all(j[k]==trial[k] for k in j)
  k=j['sku'];n=trial['frames'];assert n==s['count'][e] and j['seed']==s['seed'][e] and k==s['sku'][e] and j['scale']==s['scale'][e]
  assert j['id']%36==k and j['seed']==2026150000+j['id']
  nm='s%d_%03d'%(j['scale'],j['id'])
  result=dict(key=nm,name=names[k]['name'],sku=k,seed=j['seed'],scale=j['scale'],id=j['id'],count=n,source=str(folder),ok=False,
     phase=trial['phase'],reason=trial['reason'])
  ok.append(result)
  if not trial['ok']:continue
  p=init[e];assert n==t and p['sku']==k and not trial['events']
  x={key:v[:,e] for key,v in s.items() if key not in ('labels','count','goal','start_stock','offsets','frame_index','seed','scale','sku')}
  obs=x['obs'];mask=obs[:,1::2];depth=obs[:,::2]
  assert all(np.isfinite(a).all() for a in x.values())
  assert np.array_equal(x['state'][1:],x['post'][:-1])
  assert max(p['mount_mm'],p['link_mm'],p['base_mm'],p['lift_mm'])<1 and p['angle_deg']<.5 and p['q_rad']<np.deg2rad(.5)
  assert x['force'].max()<=50 and x['other_disp'].max()<=.003 and x['other_deg'].max()<=1
  assert np.linalg.norm(x['cart'],axis=1).max()<=.005
  assert abs(x['lift']-x['lift'][0]).max()<.002
  assert np.abs(np.diff(x['action'][:,:7],axis=0)).max()*20<=.901
  assert np.abs(np.diff(x['action'][:,:7],n=2,axis=0)).max()*400<=2.51
  carry=np.flatnonzero(s['labels']=='lift')[0]
  assert ((x['contact'][carry:]==3).sum(1)>=6).all()
  assert x['clearance'][-6:].min()>=.017 and np.all(s['labels'][-6:]=='hold')
  assert x['tilt_deg'][-6:].max()<=8 and x['wrist_deg'][-6:].max()<=5
  assert abs(x['post'][-6:,:7]-s['goal']).max()<=np.deg2rad(.5)
  pixels=((mask>0)&(depth>0)).sum(axis=(2,3))
  state=x['state']
  if not (pixels[0,0]>=32 and pixels[:,1].max()>0 and pixels[-6:].min()>0):
   result.update(reason='invalid_depth_or_mask',phase='qa')
   continue
  dst=Path('accepted')/(nm+'.npz');tmp=dst.with_suffix('.writing')
  with tmp.open('wb') as f:
   np.savez_compressed(f,**x,labels=s['labels'],goal=s['goal'],seed=j['seed'],sku=k,scale=j['scale'],id=j['id'],offset_xy=s['offsets'][e],
     control_hz=20,physics_hz=240,scene=stage,obs_channels='head_mm head_instance_mask wrist_mm wrist_instance_mask',
     camera_convention='OpenGL camera_to_world in unshifted environment',intrinsics=np.array([[[25.68*192/36,0,96],[0,25.68*192/36,72],[0,0,1]],[[96/np.tan(np.deg2rad(75)),0,96],[0,96/np.tan(np.deg2rad(75)),72],[0,0,1]]]))
  tmp.replace(dst)
  result.update(ok=True,path=str(dst),sha256=sha(dst),clear_mm=float(x['clearance'][-6:].min()*1000),peak_N=float(x['force'].max()),max_error_deg=float(x['hand_deg'][-6:].max()),
   visible_fractions=(pixels>0).mean(axis=0).tolist())
 return ok
def audit():
 rows=[];pending=[];starts=[]
 for i in (0,1):
  d=Path('w%d'%i)
  q=d/'job.json'
  if not q.exists():q=d/('done_'+tag+'.json')
  j=read(q);assert j['tag']==tag
  starts.append(j['start'])
  for n,g in enumerate(j['groups']):
   folder=d/('%s_%03d'%(tag,n))
   marker=Path('qa')/(d.name+'_'+folder.name+'.json')
   if not marker.exists():
    p=folder/'results.json'
    if not p.exists():
     pending.append(str(folder));continue
    commit(marker,verify(p,j,g))
   rows.extend(read(marker))
 assert len(rows)==len({r['key'] for r in rows})
 good=[r for r in rows if r['ok']]
 status=dict(asof=time.time(),elapsed_s=time.time()-min(starts),planned=360,completed=len(rows),accepted=len(good),sku_count=len(set(r['sku'] for r in good)),
  by_scale={k:dict(completed=sum(r['scale']==k for r in rows),accepted=sum(r['scale']==k for r in good)) for k in (1,2)},
  failures=collections.Counter(r['reason'] for r in rows if not r['ok']),pending=len(pending))
 commit(Path('accepted_index.json'),good)
 commit(Path('attempts.json'),rows)
 commit(Path('progress.json'),status)
 print(json.dumps(status),flush=True)
 return len(rows)
last=-1
while True:
 n=audit()
 if n==360:
  for i in (0,1):
   w=Path('w%d'%i)
   if (w/('done_'+tag+'.json')).exists() and not (w/'job.json').exists():(w/'stop').touch()
  break
 if '--watch' not in sys.argv or Path('PAUSE').exists():break
 if any(not Path('/proc',Path('w%d/pid'%i).read_text().strip()).exists() and not Path('w%d/done_paired01.json'%i).exists() for i in (0,1)):
  raise RuntimeError('Collector stopped before completing the queue')
 time.sleep(12)
