"""Group withdrawal behaviour by initial pose. Only simulation training rollouts."""
from pathlib import Path
import numpy as np,json,collections
D=Path(__file__).resolve().parent;d=D.parent/'turn88_ppo2'/'dual'
def read(p):return json.loads(p.read_bytes())
u=read(d/'state.json')['updates']
start=max(read(D/'release_parent.json')['step']+1,u-19)
assert u>=start
tim=read(d.parent/'timing.json')
n=sum(v for k,v in zip(tim['phases'],tim['lengths']) if k=='withdraw')
out=[];counts=collections.Counter()
for step in range(start,u+1):
 for f in read(d/f'report{step:06}.json')['folders']:
  rows=read(d/f/'trials.json')
  with np.load(d/f/'motion.npz') as m:
   joint=m['actual'];xyz=m['target'];goal=m['goal']
   ix=[m['dofs'].tolist().index(f'left_gripper_joint{i}') for i in (1,2)]
  b=len(xyz)-30-n-1
  for i,r in enumerate(rows):
   counts[r['init']]+=1
   if r['stand_s']!=1:continue
   dist=np.linalg.norm(xyz[b:,i,:2]-xyz[b,i,:2],axis=1)*1000
   assert abs(float(dist.max())-r['slide_mm'])<.05
   radius=np.linalg.norm(xyz[b:,i,:3]-goal[i],axis=1)*1000
   out.append(dict(step=step,sku=r['sku'],seed=r['seed'],direction=r['init'],ok=r['success'],failure=r['failure'],contact_frames=round(r['brush']*n),
    release_finger_travel=float(abs(joint[b,i,ix]).sum()*1000),slide=r['slide_mm'],initial_mm=float(radius[0]),final_mm=float(radius[-1]),increase=float(radius[-1]-radius[0]),
    lost=bool(radius[0]<=15<radius[-1]),peak_penalty=r['escape']))
def info(g):
 def med(k):return round(float(np.median([r[k] for r in g])),3) if g else None
 return dict(n=len(g),ok=sum(r['ok'] for r in g),initial_ok_lost=sum(r['lost'] for r in g),touch=sum(r['contact_frames']>0 for r in g),touch_frames=med('contact_frames'),
  joint_travel_mm=med('release_finger_travel'),slip_mm=med('slide'),before_mm=med('initial_mm'),after_mm=med('final_mm'))
rev=[x for x in out if x['direction']=='reverse']
result={'first':start,'last':u,'training':dict(counts),'observed':{k:info([x for x in out if x['direction']==k]) for k in counts},'reverse':{k:info([x for x in rev if bool(x['ok'])==test]) for k,test in [('success',True),('failed',False)]}}
print(json.dumps(result))
result['trials']=out
(D/'withdrawal.json').write_text(json.dumps(result,indent=1))
