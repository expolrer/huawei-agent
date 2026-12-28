"""Paired differences on the shared approach interval. No policy or simulator mutation."""
from pathlib import Path
import json, numpy as np
x=Path(__file__).resolve().parent/'exec30'
out=[]
for suffix in ('','1','2'):
 a,b=('original'+suffix,'adapted'+suffix)
 if not (x/(b+'_R.verified')).exists() or not (x/(a+'_R.verified')).exists():continue
 rows=[json.load(open(x/(tag+'_delivery.json')))['rows']['R'] for tag in (a,b)]
 def pick(k):
  with np.load(x/(k+'_R')/'trial_000'/'motion.npz') as f:
   return {j:f[j] for j in ['raw_policy','actuator','mode','post','seed','frame_index','start_stock','count','both']}
 u,v=map(pick,(a,b))
 assert np.array_equal(u['seed'],v['seed'])
 for i,(m,n) in enumerate(zip(*rows)):
  assert m['seed']==n['seed'] and m['sku']==n['sku']==i
  length=int(min(u['count'][i],v['count'][i]))
  mask=(u['mode'][:length,i]==0)&(v['mode'][:length,i]==0)
  if not mask.any():continue
  def diff(k):
   delta=np.abs(u[k][:length,i,:7]-v[k][:length,i,:7])
   return float(np.mean(np.rad2deg(delta[mask])))
  out.append(dict(sku=i,depth=m['depth'],seed=m['seed'],cohort=m['cohort'],shared=int(mask.sum()),proposal=diff('raw_policy'),sent=diff('actuator'),real=diff('post'),delta_frames=int(n['frames']-m['frames']),okboth=m['ok'] and n['ok']))
for subset in ('all','base9','novel27'):
 q=[r for r in out if subset=='all' or r['cohort']==subset]
 print(subset,len(q),[round(float(np.median([r[k] for r in q])),5) for k in ('proposal','sent','real')],sum(r['okboth'] for r in q))
if len(out)==108:(x.parent/'action_diff.json').write_text(json.dumps(out,allow_nan=False))
