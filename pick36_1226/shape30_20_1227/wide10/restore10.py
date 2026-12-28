from test import *
from collections import Counter
import numpy as np
# The paired evaluator shares the established GPU2 queue. Reserve it exclusively for one simulation.
# Per-process scheduling only. This keeps jobs launched by the validation worker outside this run.
import contextlib
from launch import dev13
orb=dev13.lease
assert (X.parents[2]/'split88_1226').resolve()==orb.base.resolve()
@contextlib.contextmanager
def reserved(role, minimum):
 orb.guard()
 print("REQUEST",role,time.ctime(),flush=True)
 while os.environ.get('EVAL_WAIT_PID','').isdigit() and Path('/proc',os.environ['EVAL_WAIT_PID']).exists():
  proceed();orb.guard();time.sleep(3)
 while True:
  proceed();orb.guard()
  with (orb.base/'gpu2.lock').open('a') as gpu:
   fcntl.flock(gpu,fcntl.LOCK_EX)
   with (orb.base/'gpu2_start.lock').open('a') as startup:
    fcntl.flock(startup,fcntl.LOCK_EX)
    proceed();orb.guard()
    ram=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
    if ram>=37 and int(orb.query('memory.free'))>=minimum:
     print("START",role,time.ctime(),orb.query('name,memory.free'),round(ram,1),'GiB available',flush=True)
     yield gpu,startup
     print("RELEASE",role,time.ctime(),flush=True)
     return
  time.sleep(12)
orb.lease=reserved
def scenes(idx):
 jobs=build(948001000+1000*idx)
 with np.load(X/'probe01/cat4.npz') as f:pose=f['initial'][0]
 group=[]
 for k in range(36):
  r=jobs[3*k+(k+k//12+idx)%3]
  px=float(pose[r['id'],0])
  r.update(station_x=0.,lateral_station=0.,height_search=False)
  if px>.665:r.update(lateral_station=.105,height_search=True)
  if r['depth']==1 and px<.58:r.update(station_x=-.055)
  group.append(r)
 return group
def run(tag,idx,letters,stage):
 if tag.startswith('zero'):
  old='original'+(str(idx) if idx else '')
  groups=read(X.parent/'exec30'/(old+'.json'))['groups']
 else:groups=[scenes(idx)]
 pairs={'R':(stage,True),'F':(stage,False),'Z':('base',True)}
 config=dict(groups=groups,scene=scene,arms={v:list(pairs[v]) for v in letters},hashes={k:sha(X/k) for k in ['live.py','eyes2.py','motion.py','tray_worker.py','vision.py','delivery.py','plan.py','test.py','tray_safe.py','launch.py']},models={w:sha(D/w/'final.pt') for w in [stage,'base']})
 p=X/(tag+'.json')
 if p.exists():assert config==read(p)
 else:put(p,config)
 print('DESIGN',tag,sha(p),Counter(j['fault'] for j in groups[0]),flush=True)
 for letter in letters:
  label=tag+'_'+letter;model,recover=pairs[letter]
  while True:
   proceed()
   avail=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/(1024*1024)
   panel=X.parents[2]/'upright_monitor_1227'/'validation_status.json'
   nextpanel=read(panel)
   val=nextpanel.get('state')=='validating' and time.time()-panel.stat().st_mtime<2400
   gap=nextpanel.get('target',0)-nextpanel.get('updated',0)
   near=0<=gap<=6 and time.time()-panel.stat().st_mtime<2400
   freegpu=int(subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().strip())
   if avail>=37 and freegpu>=19000 and not val:break
   put(X/'waiting.json',dict(host_available=round(avail,2),device_free=freegpu,panel=nextpanel,ts=time.time(),tag=tag))
   time.sleep(12)
  for k,digest in config['hashes'].items():assert sha(X/k)==digest
  d=rollout(label,model,recover,groups)
  vals=read(d/'trial_000/results.json')
  assert vals['sha']==sha(d/'trial_000/motion.npz') and vals['policy_sha']==config['models'][model]
  for row,job in zip(vals['rows'],groups[0]):
   assert all(row[k]==v for k,v in job.items())
   assert row['ok']==row['delivered']
   if row['ok']:
    assert row['steady']>=10 and row['presented'] and row['peak_force_N']<=50 and row['extracted'] and not row['events']
  print(label,'RELEASED',sum(v['delivered'] for v in vals['rows']),Counter(v['reason'] for v in vals['rows']),flush=True)
  put(X/(label+'.verified'),dict(config=sha(p),metrics=sha(d/'trial_000/results.json')))
 print('DELIVERY_OK',tag,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])
