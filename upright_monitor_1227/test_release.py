import numpy as np,json,hashlib
from pathlib import Path
from reward_release import PhaseReward,DEFAULT
D=Path(__file__).resolve().parent
def replay(release,positions,contact):
 n=len(release);labels=['release']+['withdraw']*len(positions)
 p=PhaseReward(n,[],labels,DEFAULT)
 a=np.ones(n,bool);z=np.zeros(n);g=np.zeros((n,3))
 for t,coords in enumerate([release]+positions):
  xyz=np.column_stack([coords,z])/1000
  p.update(t,a,np.array(contact,int),a,xyz,g,z,z,z,z,z,z,z,a,z)
 return p
p=replay([[0,0],[0,0],[0,0],[0,0],[18,0],[0,0]],[[[0,0],[1,0],[8,0],[18,0],[1,0],[0,0]]]*29,[0,0,0,0,0,1])
assert p.escape[0]==p.escape[1]==p.escape[4]==0 and p.escape[3]>p.escape[2]>0
assert p.phi[0]>p.phi[5] and abs(p.brush[5]-1)<1.e-6
doc=[]
for f in ['offset000259_000278.json','offset000279_000279.json']:
 rows=json.loads((D/f).read_text())['reverse_pose']
 x=replay([a['release'][:2] for a in rows],[[a['stand'][:2] for a in rows]],[0]*len(rows))
 doc.append(dict(n=len(rows),nonzero=int((x.escape>0).sum()),median=float(np.median(x.escape)),pmax=float(x.escape.max())))
print(doc)
assert doc[-1]['nonzero']==4 and doc[-1]['median']>1
(D/'release_check.json').write_text(json.dumps(dict(sha=hashlib.sha256((D/'reward_release.py').read_bytes()).hexdigest(),tests=doc),indent=2))
