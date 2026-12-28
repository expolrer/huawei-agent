"""Training-only diagnostic using the recorded bottle bases and commanded stages."""
from pathlib import Path
import json,numpy as np,sys,collections
D=Path(__file__).resolve().parent
def r(p):return json.loads(p.read_bytes())
def diag(model,first,last):
 p=D.parent/model
 timing=r(p/'timing.json')
 mins={0:46,1:28,2:22,16:11,17:12,18:14,19:14,20:12,21:10,22:11}
 steps=np.cumsum([max(n,mins.get(i,0)) for i,n in enumerate(timing['lengths'])])
 idx={k:int(n-1) for k,n in zip(timing['phases'],steps)};idx['stand']=int(steps[-1]+29)
 data=[]
 for it in range(first,last+1):
  for sub in r(p/'dual'/f'report{it:06}.json')['folders']:
   f=p/'dual'/sub
   trials=r(f/'trials.json')
   with np.load(f/'motion.npz') as a:
    xyz=a['target'][:,:,:3];goal=a['goal'];origin=a['origin'];seed=a['seed']
   for e,v in enumerate(trials):
    assert seed[e]==v['seed'] and v['mode']=='train'
    row={k:v[k] for k in ('init','seed','sku','failure','stand_s','mirrored','grip','phase','steps','peak_force_N','err_m','tilt','motion_m','cap_align','success')}
    if v['stand_s']:
     for s in ('insert','place','release','withdraw','stand'):
      row[s]=np.round((xyz[idx[s],e]-goal[e])*1000,3).tolist()
     assert abs(np.linalg.norm(row['stand'])-v['err_m']*1000)<.01
    data.append(row)
 def stage(group):
  out={'n':len(group)}
  if group:
   for s in ('insert','place','release','withdraw','stand'):
    vals=np.array([a[s] for a in group])
    out[s]=dict(xyz=np.round(np.median(vals,axis=0),2).tolist(),radial=round(float(np.median(np.linalg.norm(vals,axis=1))),3))
   out['release_to_end_mm']=round(float(np.median([np.linalg.norm(np.subtract(x['release'],x['stand'])) for x in group])),2)
   out['offset_over15']=sum(v['err_m']>.015 for v in group)
   out['x_low']=sum(v['stand'][0]<-15 for v in group)
   out['x_high']=sum(v['stand'][0]>15 for v in group)
   out['y_low']=sum(v['stand'][1]<-15 for v in group)
   out['y_high']=sum(v['stand'][1]>15 for v in group)
  return out
 def bucket(a):
  return dict(n=len(a),success=sum(r['success'] for r in a),mirrored=sum(r['mirrored'] for r in a),not_mirrored=sum(not r['mirrored'] for r in a if r['steps']>0),force=dict(collections.Counter(r['phase'] for r in a if r['failure']=='force').most_common()),contacts=dict(collections.Counter(r['phase'] for r in a if r['failure'] in ('nonfinger','neighbour','other_contact','post_contact')).most_common()),pose=stage([r for r in a if r['failure']=='pose' and r['stand_s']]),ok=stage([r for r in a if r['success']]))
 groups={k:bucket([r for r in data if r['init']==k]) for k in ('control','diagonal','reverse')}
 o=dict(model=model,start=first,end=last,groups=groups,reverse_pose=[a for a in data if a['init']=='reverse' and a['failure']=='pose' and a['stand_s']])
 (D/f'offset{first:06}_{last:06}.json').write_text(json.dumps(o,indent=1,allow_nan=False))
 return o
if __name__=='__main__':
 for a in (diag('turn88_ppo1',259,278),diag('turn88_ppo2',279,r(D.parent/'turn88_ppo2'/'dual'/'state.json')['updates'])):
  v=a['groups']['reverse'];print(a['start'],a['end'],v['pose'],v['force'],v['contacts'])
  print('ok',v['ok'].get('stand'))
