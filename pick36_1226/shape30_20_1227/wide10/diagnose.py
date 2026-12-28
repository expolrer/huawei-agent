from pathlib import Path
import json,sys,numpy as np
from collections import Counter
def table(directory):
 d=Path(directory)
 rows=json.loads((d/'results.json').read_bytes())['rows']
 print(d,'OK',sum(r['ok'] for r in rows),'/',len(rows),Counter(r['reason'] for r in rows if not r['ok']))
 with np.load(d/'motion.npz') as m:
  fields='mode delta first finger_feedback post tilt_deg hand_deg clearance pixel_counts'.split()
  M,D,F,Q,A,H,C,I=[m[x] for x in fields if x!='first']
  for r in rows:
   e,n=r['env'],r['frames']
   if not n:print(r['id'],r['reason']);continue
   trace=[str(v[0])+v[1] for v in r['trace'] if v[0]<n]
   print('%3d'%r['id'],r['fault'],r['reason'] or '+',str(r['phase']),n,
     'z,clr,tilt,err,jaw,F',np.round([1000*D[n-1,e],1000*C[n-1,e],A[n-1,e],H[n-1,e],Q[n-1,e,7]*1000,F[:n,e].max()],1),
     trace if r['fault']!='normal' or r['reason'] else '',r['events'][:1],I[n-1,e])
if __name__=='__main__':table(sys.argv[1]+'/trial_'+(sys.argv[2] if len(sys.argv)>2 else '000'))