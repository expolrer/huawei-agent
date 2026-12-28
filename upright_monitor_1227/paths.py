"""Forward kinematics in the gripper frame frozen at end of release; all data are training-only."""
from pathlib import Path
import json,numpy as np,sys
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from path96 import fk,BASE_X,DY
d=D.parent/'turn88_ppo2'/'dual'
def read(p):return json.loads(p.read_bytes())
u=read(d/'state.json')['updates'];begin=max(read(D/'release_parent.json')['step']+1,u-19)
tim=read(d.parent/'timing.json');n=sum(v for k,v in zip(tim['phases'],tim['lengths']) if k=='withdraw')
logs=[]
for step in range(begin,u+1):
 for f in read(d/f'report{step:06}.json')['folders']:
  rows=read(d/f/'trials.json')
  with np.load(d/f/'motion.npz') as m:
   q=m['actual'];xyz=m['target'];goal=m['goal']
   j=[m['dofs'].tolist().index('left_joint'+str(i)) for i in range(1,8)]
   lift=m['dofs'].tolist().index('lift')
   cart=m['cart']
  b=len(xyz)-30-n-1
  for e,r in enumerate(rows):
   if not r['stand_s']:continue
   ts=np.arange(b,b+1+n)
   mats=np.array([fk(q[t,e,j]) for t in ts]);basis=mats[0,:3,:3]
   p=mats[:,:3,3]+cart[ts,e];p[:,2]+=q[ts,e,lift]
   diff=(p-p[0])@basis*1000
   rot=Rotation.from_matrix(basis.T@mats[:,:3,:3]).magnitude()*180/np.pi
   obj=(xyz[ts,e,:3]-xyz[b,e,:3])@basis*1000
   logs.append(dict(seed=r['seed'],sku=r['sku'],direction=r['init'],success=r['success'],phase=r['phase'],failure=r['failure'],slide=r['slide_mm'],brush=round(r['brush']*n),
    side_9=abs(diff[9,1]),retreat_9=-diff[9,2],rise_9=-diff[9,0],angle_9=rot[9],side_peak=max(abs(diff[:16,1])),angle_peak=max(rot[:16]),
    obj_side_9=abs(obj[9,1]),post_lost=bool(np.linalg.norm(xyz[b,e,:3]-goal[e])<=.015<r['err_m'])))
groups={}
for k,rr in [('control',[r for r in logs if r['direction']=='control']),('diagonal',[r for r in logs if r['direction']=='diagonal']),('reverse_ok',[r for r in logs if r['direction']=='reverse' and r['success']]),('reverse_fail',[r for r in logs if r['direction']=='reverse' and not r['success']])]:
 if rr:
  groups[k]=dict(n=len(rr),**{a:round(float(np.median([r[a] for r in rr])),2) for a in ('side_9','retreat_9','rise_9','angle_9','side_peak','angle_peak','obj_side_9','slide','brush')})
print(groups)
(D/'paths.json').write_text(json.dumps(dict(first=begin,last=u,summary=groups,rows=logs),indent=1))