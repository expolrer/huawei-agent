"""Offline demonstration conversion. No calls from rollout or online policy."""
import numpy as np,json,sys,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
home=d.parent
sys.path.insert(0,str(home))
from path96 import skill,READY_Q16,LIMITS_16D
prior=home/'batch88/g01'
rows=[[] for _ in range(36)]
for b in [json.loads(L) for L in (prior/'updates.jsonl').read_text().splitlines() if json.loads(L)['updates']<=125]:
 assert b['folder'].startswith('train_')
 for card in (0,2):
  for a in json.loads((prior/b['folder']/f'card{card}/trials.json').read_text()):
   assert a['mode']=='train'
   if a['success']:rows[a['sku']].append(a)
items=json.loads((home/'work/portable/yam108/manifest.json').read_text())['items'][::3]
Y=np.zeros((36,28,8),np.float32);valid=np.zeros(36,bool);seeds=np.arange(36)+450200
dur=[]
for i,rs in enumerate(rows):
 if not rs:continue
 pick=np.array([r['action'] for r in rs])
 j=np.argmin(np.linalg.norm(pick-np.median(pick,axis=0),axis=1))
 x,y,h=np.diff(items[i]['bounds'],axis=0)[0]
 w,t=sorted((x,y),reverse=i in (28,30,31,32))
 plan=skill(h,w,pick[j],t)
 Y[i]=np.stack([np.r_[r[1],r[2]] for r in plan])
 valid[i]=True
 dur.append([int(np.ceil(r[3]*31.5)) for r in plan]);seeds[i]=rs[j]['seed']
assert np.isfinite(Y).all()
np.savez('demonstrations.npz',Y=Y,valid=valid,seeds=seeds)
meta={'phases':[r[0] for r in plan],'lengths':np.round(np.median(dur,axis=0)).astype(int).tolist(),'limits':LIMITS_16D[:8].tolist(),'ready':READY_Q16[:8].tolist()}
Path('timing.json').write_text(json.dumps(meta,indent=2))
print(valid.sum(),np.where(~valid),meta['lengths'])
