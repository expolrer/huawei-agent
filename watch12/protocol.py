"""Precommit the SKU split and verify the exact original 400+40 gate. No changes to collector records."""
import os,json,sys,hashlib,time
from pathlib import Path as P
from collections import Counter
BASE=P(__file__).resolve().parent
ROOT=BASE.parent
PICK=ROOT/'pick36_1226'
SPLIT=ROOT/'split88_1226'
OLD=PICK/'corpus05'
QA=PICK/'pack12'
WATCH=ROOT/'watch88_1227'
STAGE=ROOT/'work/portable/hybrid/yam108.usda'
PLAN='e8f0bebc89216c549897cc9924d416e1830060142c7868d306685865aff321c4'
HOLD=[3,10,15,21,26,34]
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(p):return json.loads(P(p).read_bytes())
def save(p,data):
 p=P(p);tmp=p.with_name('.'+p.name+'.'+str(os.getpid()))
 tmp.write_text(json.dumps(data,indent=1,allow_nan=False,ensure_ascii=False));tmp.replace(p)
def now():return time.strftime('%Y-%m-%d %H:%M:%S')
def check():
 if any(p.exists() for p in [BASE/'PAUSE',PICK/'PAUSE',QA/'PAUSE',SPLIT/'pause4090']):raise InterruptedError('Paused by operator')
 assert __debug__ and sha(OLD/'plan.json')==PLAN
 assert sha(PICK/'pack12.py')=='069bdde6ba620486104a18c57ad6859c5d8632edf76979fbf7fe466eef2d28d5'
 assert sha(WATCH/'design.json')=='c0cadefc7a00ea2aefbf738b531df49d32efaa5681805d561e36a941e228a9ee'
 assert not (OLD/'review.json').exists() and not (WATCH/'qualified.json').exists()
 assert not any((d/k).exists() for d in (PICK,BASE,ROOT,QA,WATCH) for k in ('PAUSE','BUILDING','MIGRATING'))
 if (QA/'plan.json').exists():
  assert read(QA/'plan.json')['original']==PLAN and read(QA/'plan.json')['driver']==sha(PICK/'pack12.py')
def plan():
 check()
 src=read(OLD/'plan.json');items=read(ROOT/'work/portable/yam108/manifest.json')['items'][::3]
 assert len(items)==36 and len(set(o['asset'] for o in items))==36
 rows=[]
 for wi,j in enumerate(src['jobs']):
  for n,g in enumerate(j['groups']):
   for ix,t in enumerate(g):
    rows.append(dict(id=t['id'],seed=t['seed'],sku=t['sku'],scale=t['scale'],split=t['split'],folder=f"c05_{wi}/corpus05_{n:03}",env=ix))
 rows.sort(key=lambda q:q['id'])
 assert len(rows)==len(set(r['seed'] for r in rows))==400
 assert Counter(t['split'] for t in rows)==dict(train=320,val=40,test=40)
 fit=[r for r in rows if r['split']=='train' and r['sku'] not in HOLD]
 val=[r for r in rows if r['split']=='val' and r['sku'] not in HOLD]
 test=[r for r in rows if r['split']=='test']
 assert set(t['sku'] for t in fit)==set(t['sku'] for t in val)==set(range(36))-set(HOLD)
 fresh=[dict(sku=k,seed=823900001+36*j+k,scale=1+j%2,id=10000+36*j+k) for j in range(6) for k in range(36)]
 assert not set(t['seed'] for t in fresh)&set(t['seed'] for t in rows)
 def sel(x):return [{k:t[k] for k in ('id','seed','scale','sku')} for t in x]
 cases={'fit_start':sel(fit),'new_seen':[r for r in fresh if r['sku'] not in HOLD],'new_unseen':[r for r in fresh if r['sku'] in HOLD],'test40':sel(test)}
 # Each report uses the same policy. Padding always excluded; prioritize a first batch of each.
 batches=[]
 for i in range(0,max(map(len,cases.values())),8):
  for label in ['fit_start','new_seen','new_unseen','test40']:
   g=cases[label][i:i+8]
   if g:batches.append(dict(name=label,rows=g))
 policy=dict(plan=PLAN,scene=sha(STAGE),holdout=HOLD,assets={str(k):t['asset'] for k,t in enumerate(items)},fit=fit,val=val,
    eval=batches,counts={k:len(v) for k,v in cases.items()},epochs=125,horizon=16,execute=6)
 assert policy==read(WATCH/'design.json')
 path=BASE/'design.json'
 if path.exists():assert read(path)==policy
 else:save(path,policy)
 return policy
def qualify():
 import numpy as np
 check()
 des=plan()
 rev=read(QA/'review.json')
 assert rev['exact'] is True and set(rev['hashes'])=={'plan.json','replay.json','c05_attempts.json','r05_attempts.json','exact.json','migration4090.json'}
 for k,v in rev['hashes'].items():assert sha(QA/k)==v
 assert len(read(QA/'exact.json'))==5 and not any(x['different'] for x in read(QA/'exact.json'))
 sys.path.insert(0,str(PICK))
 import pack12
 c=pack12.c
 pack12.qualify()
 os.chdir(PICK);c.guard()
 assert sha('corpus05.py')==read(QA/'plan.json')['sha']
 assert c.stage==des['scene']
 h={}
 for prefix,jobs,n in [('c05',read(QA/'plan.json')['jobs'],400),('r05',read(QA/'replay.json'),40)]:
  assert len(jobs)==2
  att=read(QA/(prefix+'_attempts.json'));assert len(att)==n
  assert len({r['seed'] for r in att})==n and all(r['ok'] for r in att)
  seen=[]
  for wi,job in enumerate(jobs):
   d=P('pack12')/f'{prefix}_{wi}'
   assert read(d/f"done_{job['tag']}.json")==job
   pose=read(d/'pose2.json')
   assert pose['card']==2 and '4090' in pose['gpu'] and pose['stage']==c.stage and pose['N']==8
   for i,group in enumerate(job['groups']):
    check()
    path=d/f"{job['tag']}_{i:03}"
    rows=pack12.verify(path/'results.json',job,group)
    assert all(r['ok'] for r in rows)
    for r,g in zip(rows,group):r['split']=g['split']
    seen.extend(rows)
    if prefix=='c05':h[str(path.relative_to('pack12'))]=sha(path/'motion.npz')
    else:
     orig=P('pack12')/f'c05_{wi}/corpus05_{i:03}'
     src=job['sources'][i]
     assert str(orig)==src['folder'] and h[str(orig.relative_to('pack12'))]==src['sha']
     with np.load(orig/'motion.npz',allow_pickle=False) as a,np.load(path/'motion.npz',allow_pickle=False) as b:
      assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
  assert seen==att
 assert len(h)==50
 auth=dict(design=sha(BASE/'design.json'),review=sha(QA/'review.json'),verified=400,replayed=40,motion=h,
           source='用户于 2026-12-27 明确要求成功采集后训练，保留原始复核记录',stage=des['scene'])
 gate=BASE/'qualified.json'
 if gate.exists():assert read(gate)==auth
 else:save(gate,auth)
 return auth
if __name__=='__main__':
 d=plan()
 print(len(d['fit']),len(d['val']),d['counts'],d['holdout'])
 if '--qualify' in sys.argv:qualify()
