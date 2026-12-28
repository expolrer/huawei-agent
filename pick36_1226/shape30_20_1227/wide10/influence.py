from pathlib import Path
import json, numpy as np,collections
D=Path(__file__).resolve().parent.parent;X=D/'exec30'
load=lambda p:json.loads(p.read_text())
catalog=load(D/'plan.json');seen=catalog['train']
items=load(D.parent.parent/'work/portable/yam108/manifest.json')['items'][::3]
data=np.array([[*np.ptp(o['bounds'],axis=0)*1000,o['mass']] for o in items])
report={}
for group in ('train','novel'):
 a=data[catalog[group]]
 report[group]=dict(dims_mm_mass_kg=a.mean(0).round(3).tolist(),above_260=int((a[:,2]>=260).sum()),heavier=int((a[:,3]>=.9).sum()))
 print(group,report[group])
for tag in ('original','adapted'):
 A=[];R=[]
 for suf in ('','1','2'):
  v=tag+suf
  rows=load(X/(v+'_delivery.json'))['rows']['R']
  R.extend(rows)
  with np.load(X/(v+'_R/trial_000/motion.npz')) as z:
   act,raw=z['action'],z['raw_policy']
   n=z['count'];phase=z['mode']
   keep=np.arange(len(act))[:,None]<n
   dif=abs(act-raw)
   A.append(np.c_[phase[keep],np.degrees(dif[:,:,:7].mean(2))[keep],np.degrees(dif[:,:,:7].max(2))[keep],1000*dif[:,:,7][keep]])
 a=np.vstack(A)
 out={}
 for idx in [-1,0,1,2,3,4,5,6,7,8,10]:
  x=a[a[:,0]==idx] if idx>=0 else a
  if not len(x):continue
  out[str(idx)]=dict(n=len(x),mean_MAE=round(x[:,1].mean(),3),median_MAE=round(np.median(x[:,1]),3),MAE_gt_half_pct=round(100*(x[:,1]>.5).mean(),2),any_gt_half_pct=round(100*(x[:,2]>.5).mean(),2),gripper_mm=round(x[:,3].mean(),2))
 print(tag,len(R),out['-1'],'approach',out['0'],'pull',out['4'])
 keys=['grasped','extracted','presented','ok']
 for group in ['base9','novel27']:
  rr=[r for r in R if r['cohort']==group]
  print(group,[sum(x[k] for x in rr) for k in keys],collections.Counter(x['outcome'] for x in rr),sum(x['retry']>0 for x in rr),[(x['sku'],x['depth']+1,x['reason'],x['events'][:1]) for x in rr if not x['ok']])
 report[tag]=out
report['assets']=[dict(id=i,name=catalog['products'][i],dims_mm_mass_kg=a.round(3).tolist()) for i,a in enumerate(data)]
print(*(report['assets'][i] for i in (14,15,33,34,35)))
(Path(__file__).parent/'influence.json').write_text(json.dumps(report,indent=1,ensure_ascii=False))