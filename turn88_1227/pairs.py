from pathlib import Path
import numpy as np,sys,json,collections
base=Path(__file__).resolve().parent
root=base.parent
sys.path[:0]=[str(root/'mix88_1227b'),str(root)]
d=root/'split88_1226/dual'
def entries(n):
 for f in json.load(open(d/f'report{n:06}.json'))['folders']:
  p=d/f
  yield p,json.load(open(p/'trials.json'))
def read(n):
 return [(p,i,t) for p,ts in entries(n) for i,t in enumerate(ts)]
def top():return json.load(open(d/'state.json'))['updates']
if __name__=='__main__':
 from policy import spec,keys
 from path96 import fk,Rot,orientation
 ends=np.cumsum(spec['lengths'])
 last=np.array([ends[np.where(np.array(keys)==j)[0][-1]]-1 for j in range(28)])
 print(last)
 allrows=[];pstats=[];dif=[];kdiff=[];rotw=[];flip=[]
 for n in range(47,top()+1):
  group={}
  for p,ts in entries(n):
   m=np.load(p/'motion.npz');io=np.load(p/'policy_io.npz')
   allrows+=ts
   act=m['actual'][:,:,10:24:2];target=m['target'];mean=io['mean']
   for i,t in enumerate(ts):
    group[t['sku'],t['init']]=t,act[:,i],target[:,i],mean[:,i]
    if n==48 and t['sku']==3:
     print(t['init'],t['failure'],t['steps'],t['tilt'],t['mouth_release_deg'],t['wrist_end_deg'])
     np.savez(base/(t['init']+'.npz'),a=m['actual'][:,i],b=target[:,i],cart=m['cart'][:,i],goal=m['goal'][i],dofs=m['dofs'],obs=io['obs'][:,i],mean=mean[:,i],ends=ends,keys=keys,last=last)
     for j in [8,13,17,21,24,25,27]:
      b=last[j];T=fk(act[b,i]);axis=Rot.from_quat(target[b,i,3:]).as_matrix()[:,2]
      print(j,b,round(np.degrees(np.arccos(axis[2])),2),'X',T[:3,0].round(2),'q',act[b,i].round(2),'jaws',m['actual'][b,i,24:26].round(3))
  for (k,v),(t,q1,b1,mu1) in group.items():
   if v!='reverse':continue
   c,q0,b0,mu0=group[k,'control']
   end=min(t['decisions'],c['decisions'])
   dif.append(np.degrees(abs(mu1[:end,:7]-mu0[:end,:7])).max())
   if min(c['steps'],t['steps'])>last[21]:
    b=last[21]
    rotw.append(np.degrees(Rot.from_matrix(fk(q1[b])[:3,:3]@fk(q0[b])[:3,:3].T).magnitude()))
    flip.append(Rot.from_quat(b1[b,3:]).as_matrix()[2,2]<0)
    if n==48 and k==3:print('paired',rotw[-1],dif[-1])
  if n==48 or n==top():
   r=[t for t in allrows if t['init']=='reverse'];print(n,len(r),sum(x['grip'] for x in r),sum(x['success'] for x in r),collections.Counter(x['failure'] for x in r),'max mean diff(deg) median/max',np.median(dif),max(dif),'at turn end',len(rotw),sum(flip),np.median(rotw),max(rotw))
   print('phase',collections.Counter(x['phase'] for x in r),'results',[(v,sum(x['success'] for x in allrows if x['init']==v),sum(x['init']==v for x in allrows)) for v in set(x['init'] for x in allrows)])
