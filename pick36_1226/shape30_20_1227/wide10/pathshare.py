"""Measure the actual authority of the residual policy on the recorded trajectories."""
import json,collections,numpy as np
from pathlib import Path
x=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
d=read(x/'stats.json');out={}
def motion(path):
 import hashlib
 if (path/'motion.npz').exists():return path/'motion.npz'
 p=path/'motion_summary.npz'
 archive=json.loads((path/'archive96.json').read_bytes())
 assert archive['summary']==hashlib.sha256(p.read_bytes()).hexdigest() and archive['source']==json.loads((path/'results.json').read_bytes())['sha']
 return p
for mode,rr in d["rows"].items():
 sets={group:collections.Counter()for group in ("base9","novel27","all")}
 for tag in dict.fromkeys(r['tag']for r in rr):
  base=x.parent/'exec30' if mode=='previous' else x
  path=base/(tag+'_R/trial_000')
  rows=[r for r in rr if r["tag"]==tag]
  log=read(path/'results.json')['rows']
  with np.load(motion(path))as z:
   stages=z['mode'];N=z['count'];act=z['action'];raw=z['raw_policy']
  # issue() records the mode after the transition. Reconstruct the mode entering the step.
  actual=np.vstack([np.zeros_like(stages[:1]),stages[:-1]])
  for i,r in enumerate(rows):
   l=log[i];assert r['env']==i and l["seed"]==r["seed"] and r['frames']==int(N[i])
   n=int(N[i]);v=actual[:n,i];track={a[1] for a in l["trace"]}
   joints=np.degrees(abs(raw[:n,i,:7]-act[:n,i,:7]))
   c=collections.Counter(orders=1,frames=n,approach=int((v==0).sum()),withdraw=int((v==4).sum()),close=int((v==1).sum()),replan=int(bool(track&{'ood_replan','vision_replan'})),cancel=int('cancel_chunk'in track),bias=int('load_comp'in track),shortened=int(l['short_mm']>0),event0=int(r['reason']=='nonfinger'and bool(l["events"])and l["events"][0][-1]==0),large=int((joints.max(axis=1)>.5).sum()),mae=float(joints.mean(1).sum()))
   for label in ['all',r['cohort']]:sets[label].update(c)
 out[mode]=sets
 for a in sets.values():
  a["arm_possible"]=a["approach"]+a["withdraw"]
  a["no_arm_pct"]=round(100*(1-a["arm_possible"]/a["frames"]),3)
  a["mae"]=round(a["mae"]/a["frames"],5)
 print(mode,sets['all'])
assert out['previous']['all']['frames']==d['influence']['original']['-1']['n']
(x/'control_share.json').write_text(json.dumps(dict(n=d['paired']['n'],table=out),ensure_ascii=False,indent=2))