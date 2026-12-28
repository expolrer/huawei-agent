from pathlib import Path
from collections import Counter
import json,hashlib,sys,time
import numpy as np
X=Path(__file__).resolve().parent
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def motion(path):
 import hashlib
 if (path/'motion.npz').exists():return path/'motion.npz'
 p=path/'motion_summary.npz'
 archive=json.loads((path/'archive96.json').read_bytes())
 assert archive['summary']==hashlib.sha256(p.read_bytes()).hexdigest() and archive['source']==json.loads((path/'results.json').read_bytes())['sha']
 return p
def stats(rows):
 ans=dict(n=len(rows),first=sum(r['outcome']=='first' for r in rows),second=sum(r['outcome']=='second' for r in rows),third=sum(r['outcome']=='third' for r in rows),ok=sum(r['ok']for r in rows),tried=sum(r['retry']>0 for r in rows),third_tried=sum(r['retry']==2 for r in rows),actual=sum(r['actual'] for r in rows),abnormal=sum(r['fault']!='normal' for r in rows))
 ans['rescued']=ans['ok']-ans['first'];ans['stopped']=ans['n']-ans['first']-ans['tried']
 assert ans['rescued']==ans['third']+ans['second'] and ans['stopped']>=0
 ans['fails']=Counter((r['reason'] or 'unclassified') for r in rows if not r['ok'])
 return ans
def load(tag,old=False):
 d=X if not old else X.parent/'exec30'
 table=d/(tag+'_delivery.json')
 if not table.exists():return []
 doc=get(table);rr=doc['rows']['R'];assert doc['hash']==sha(d/(tag+'.json'))
 spec=get(d/(tag+'.json'));proof=get(d/(tag+'_R.verified'))
 assert proof['config']==doc['hash'] and sha(d/(tag+'_R/trial_000/results.json'))==proof['metrics']
 assert len(rr)==36 and len({r['sku'] for r in rr})==36
 return [dict(tag=tag,**{k:r.get(k) for k in 'env id sku name depth cohort seed replicate dx dy swaps fault actual detected retry attempts outcome ok reason phase frames peak_force_N end_tilt_deg grasped extracted presented delivered'.split()}) for r in rr]
def compare(a,b):
 assert len(a)==len(b)
 changes=[]
 for u,v in zip(a,b):
  assert all(u[k]==v[k] for k in ['env','id','seed','dx','dy','swaps','fault','cohort','depth'])
  if (u['ok'],u['outcome'])!=(v['ok'],v['outcome']):changes.append([u['sku'],u['depth']+1,u['seed'],u['outcome'],v['outcome'],u['reason'],v['reason']])
 peak=0.
 for u,v in zip(a[::36],b[::36]):
  def poses(t):
   with np.load(motion((X.parent/'exec30' if t.startswith('orig') else X)/(t+'_R/trial_000'))) as f:return f['start_stock'][:,:,:3]
  peak=max(peak,np.linalg.norm(poses(u['tag'])-poses(v['tag']),axis=-1).max()*1000)
 return dict(n=len(a),first_changes=sum((u['outcome']=='first')!=(v['outcome']=='first') for u,v in zip(a,b)),better=sum(not u['ok'] and v['ok'] for u,v in zip(a,b)),worse=sum(u['ok'] and not v['ok'] for u,v in zip(a,b)),max_mm=round(float(peak),5),changed=changes)
def breakdown(rr):
 return {k:stats([r for r in rr if k in ['all',r['cohort'],str(r['depth']+1),r['fault']]]) for k in ['all','base9','novel27','1','2','3','normal','empty','slip','ood']}
b=[];t=[];old=[];zero=[];waiting={}
for i in range(30):
 u=load('b%02d'%i);v=load('t%02d'%i)
 if u and v:b+=u;t+=v
 elif u or v:waiting[(u or v)[0]['tag']]=stats(u or v)
 if i<3:
  z=load('zero%d'%i)
  if z:zero+=z;old+=load('original'+(str(i) if i else ''),True)
design=get(X/'cases.json')
lookup={j['seed']:j for j in design}
assert len(lookup)==1080
for rows in (b,t):
 assert len(set(r['seed'] for r in rows))==len(rows)
 assert all(all(lookup[r['seed']][k]==r[k] for k in ('id','depth','sku','dx','dy','swaps','fault','replicate')) for r in rows)
 if len(rows)==1080:assert set(Counter(r['id'] for r in rows).values())=={10}
table={'base':b,'tune':t,'previous':old,'neutral':zero}
rpt=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),models={k:sha(X.parent/k/'final.pt') for k in ('base','tune')},scene=get(X.parent/'exec30/original.json')['scene'],influence=get(X/'influence.json'),paired=compare(b,t),ablation=compare(old,zero),waiting=waiting,groups={k:breakdown(v) for k,v in table.items()},rows=table)
temp=X/'stats.partial';temp.write_text(json.dumps(rpt,ensure_ascii=False,allow_nan=False));temp.replace(X/'stats.json')
for k,v in table.items():
 s=stats(v);print(k,*[s[h] for h in ('n','first','second','third','tried','ok','stopped')])
for q in ['paired','ablation']:print(q,{k:v for k,v in rpt[q].items() if k!='changed'})
print('waiting',waiting)