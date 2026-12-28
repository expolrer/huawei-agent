from test import *
from collections import Counter
import numpy as np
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
   if avail>=37:break
   time.sleep(9)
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
