from pathlib import Path
from collections import Counter
import json,hashlib,tarfile,numpy as np
D=Path(__file__).resolve().parent
X=D/'exec30'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dataset(stage):
 p=D/stage/'finished.json'
 cert=read(p);file=D/(stage+'_data.json')
 assert cert['weights']==digest(D/stage/'final.pt')
 assert cert['contract']['plan']==digest(file)
 if stage=='tune':assert cert['contract']['parent']==digest(D/'base/final.pt')
 a=read(file)
 assert len(set((r['origin'],r['env']) for r in a))==len(a)
 assert all(r['ok'] and not r['events'] for r in a)
 target=30 if stage=='base' else 20
 assert len(a)==(270 if stage=='base' else 540)
 assert set(Counter((r['sku'],r['scale']) for r in a).values())=={target//2}
 return a
split={}
for name in ['base','tune']:
 if (D/name/'finished.json').is_file():split[name]=dataset(name)
train=[r for a in split.values() for r in a]
assert len(set(r['seed'] for r in train))==len(train)
if len(split)==2:assert len(set(r['sku'] for r in train))==36 and not set(r['sku'] for r in split['tune'])&set(r['sku'] for r in split['base'])
packages={};layout=read(X/'paired108.json')
assert not {r['seed'] for r in train}&{j['seed'] for g in layout['groups'] for j in g}
init={};diffs={}
for t in ('original','fixed','adapted'):
 for n in range(1 if t=='fixed' else 3):
  tag=t+('' if n==0 else str(n));a='F' if t=='fixed' else 'R'
  p=X/(tag+'_delivery.json')
  if not p.exists():continue
  spec=read(X/(tag+'.json'))
  z=read(p)
  assert digest(X/(tag+'.json'))==z['hash'] and spec['groups']==[layout['groups'][n]] and spec['hashes']==layout['hashes']
  dst=X/(tag+'_'+a)/'trial_000'
  assert digest(dst/'results.json')==read(X/(tag+'_'+a+'.verified'))['metrics']
  with np.load(dst/'motion.npz') as f:
   b=f['start_stock']
   if n not in init:init[n]=b
   diffs[tag]=float(1000*np.max(np.linalg.norm(init[n][:,:,:3]-b[:,:,:3],axis=-1)))
   assert diffs[tag]<1
  rows=z['rows'][a]
  assert len(rows)==36
  packages[tag]=rows
  print(tag,Counter(r['outcome'] for r in rows),round(diffs[tag],4))
result=dict(packages=packages,diffs=diffs,products=read(D/'plan.json')['products'],seen=sorted({r['sku'] for r in split['base']}),training={s:read(D/s/'finished.json') for s in split},scene=read(D/'protocol_v3.json').get('scene'),diagnostics={},groups=layout['groups'])
for p in D.glob('damping*/*_checked.json'):
 result['diagnostics'][p.name]=read(p)
(D/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
with tarfile.open(D/'reproduce.tar.gz','w:gz') as tar:
 for mask in ('*.py','*.json','*.log','base/finished.json','base/final.pt','base/epoch*.json','tune/finished.json','tune/final.pt','tune/epoch*.json','exec30/*.json','exec30/*.py','exec30/*.log','exec30/*.verified','exec30/*/request.json','exec30/*/trial_000/results.json','damping*/*.py','damping*/*.json','damping*/*/request.json','damping*/*/trial_000/results.json'):
  for p in D.glob(mask):tar.add(p,arcname=str(p.relative_to(D)))
