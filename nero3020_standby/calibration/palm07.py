"""No scene state, object transforms or disturbance seeds are provided to the policy."""
from pathlib import Path
import json,sys,hashlib,inspect
import numpy as np
from scipy.spatial import cKDTree
from skill_path96 import *
from recovery import Rejected,rigid,cluster_indices,plan_from_fit
from radial_pose import estimate,RadialProfile
from wrist32 import upright
import reverse_wrist30
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
# The original wrist solver used a single bottle's pinch range.
exec(inspect.getsource(reverse_wrist30.reverse_upright).replace('.02 < grip_y < .04','-.05 < grip_y < .05'))
exec(inspect.getsource(skill).replace('orientation(f),q)','orientation(f),q,.003,70)'))
scene=json.load(open('scene.json'))['version']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cloud2(m,h,diam):
 pts=[]
 for z,T in zip(m['z'],m['T']):
  v,u=np.where(z>0);d=z[v,u]/1e4
  a=np.c_[(u-127.5)*d/192,(95.5-v)*d/192,-d]@T[:3,:3].T+T[:3,3]
  a=a[(a[:,0]>.375)&(a[:,0]<.508)&(abs(a[:,1])<h/2+.014)&(a[:,2]>.005)&(a[:,2]<diam+.023)]
  pts.extend(a)
 p=np.array(pts)
 if len(p)<90:raise Rejected('no_points_'+str(len(p)))
 groups=cluster_indices(p)
 if not groups:raise Rejected('isolated')
 g=max(groups,key=lambda j:len(j)/(1+np.linalg.norm(p[j,:2].mean(0)-[.46,0.])*32))
 p=p[g]
 if len(p)<75:raise Rejected('partial')
 return p
def register(m,model):
 sx,sy,h=np.ptp(model['bounds'],axis=0)
 xyz=model['xyz'].astype(float);tree=cKDTree(xyz)
 p=cloud2(m,h,max(sx,sy))
 pri=None
 if abs(sx-sy)<.009:
  try:
   x,ax,meta=estimate(p,RadialProfile(model['z'],model['r']),m['T'][:,:3,3])
   if abs(ax[1])>.93:pri=int(np.sign(ax[1]))
  except (ValueError,IndexError,FloatingPointError):pass
 runs=[]
 for sign in [-1,1]:
  opts=[]
  for roll in [0,1,2,3]:
   R=rx(-sign*np.pi/2)@rz(roll*np.pi/2)
   z=(sy if roll%2==0 else sx)*.5
   c=np.array([np.clip(np.quantile(p[:,0],.03)+(.5*sx if roll%2==0 else .5*sy),.419,.497),0.,z])
   for it in range(26):
    dist,j=tree.query((p-c)@R)
    ok=dist<=max(.0023,np.quantile(dist,.91))
    R,c=rigid(xyz[j[ok]],p[ok])
   err=tree.query((p-c)@R)[0]
   d=np.mean(np.minimum(err,.010))+.2*max(0.,abs(c[2]-z)-.005)
   opts.append((d,c,R,roll))
  runs.append(min(opts,key=lambda row:row[0]))
 runs.sort(key=lambda r:r[0]);score,c,R,roll=runs[0]
 gap=runs[1][0]-score
 side=int(np.sign(R[1,2]))
 meta=dict(points=len(p),mm=float(score*1000),gap_mm=float(gap*1000),side=side,center=c.tolist(),axis=R[:,2].tolist(),radial=pri,roll=roll)
 return meta,c,R
palm=np.load('palm.npy')
manifest=json.load(open('work/portable/yam108/manifest.json'))['items']
def paths(fit,c,R,model,k):
 side=fit['side']
 if abs(R[1,2])<.93 or fit['mm']>4.3:raise Rejected('fit')
 if fit['gap_mm']<.055 and fit['radial']!=side:raise Rejected('ambiguous')
 xyz=model['xyz'];dim=np.ptp(model['bounds'],axis=0);sx,sy,h=dim
 off=-np.clip(.10*h,.008,.026);A=rz(np.pi/2)
 front=np.array([.3941723,0.,0.]);home=A@(np.array([.491,0,h/2])-front)
 Q=A@R@A.T
 # Measure the pinch band independently of projecting spouts and handles.
 belt=xyz[np.abs(xyz[:,2]-off)<.014]
 w=float(np.ptp((belt@R.T)[:,0])) if len(belt)>50 else min(sx,sy)
 half=abs(A)@(dim*.5)
 half[0 if fit['roll']%2 else 1]=w*.5
 w0=w
 if w>.092 or w<.019:raise Rejected('aperture')
 info=plan_from_fit(xyz@A.T+home,home,half,[home-.015,home+.015],.100,.31,Q,A@(c-front)-Q@home,fit)
 at=A.T@info['waypoints'][1][1]+front
 grip=at+R[:,2]*off
 thick=2*c[2]
 u=np.zeros(10)
 u[0]=(grip[0]-.452)/.01;u[1]=grip[1]/.032
 u[2]=(grip[2]-c[2])/.009
 u[3]=(np.clip(w+.022,.068,.100)-.096)/.004
 u[5]=-.55
 u[7]=(off-grip[1]*side-.001)/.015
 # Account for rear-row stock and oblique approach. Evaluate the collision hull of the actual palm.
 back=manifest[3*k+1]
 edge=back['xyz'][0]-min(np.ptp(back['bounds'],axis=0)[:2])*.5
 yaw=np.arctan2(-R[0,2]*side,R[1,2]*side)
 def margin(a):
  Q=rz(yaw)@Rot.from_euler('y',-a).as_matrix()@np.array([[0,side,0],[side,0,0],[0,0,-1.]])
  return edge-grip[0]-(palm@Q.T)[:,0].max()
 choices=np.arange(.17,.412,.02);angle=choices[-1]
 for theta in choices:
  if margin(theta)>.006:
   angle=theta;break
 backoff=np.clip(.006-margin(angle),0,.004)
 u[0]-=backoff/.01
 fit.update(approach_deg=np.degrees(angle),margin_mm=1000*(margin(angle)+backoff))
 if fit['margin_mm']<3:raise Rejected('rear_clearance')
 # Correct longitudinal slip with a shorter insertion, leaving the rear row untouched.
 u[8]=-np.interp(w,[.04,.068,.078,.092],[.55,.60,.77,.82])
 u[9]=-side*(-.001/.015)
 u[2]+=min(.0055,(angle-.17)*.024)/.009
 # Keep the palm beyond the estimated top surface at closure.
 measures=xyz@R.T+c
 aperture_rim=np.quantile(measures[np.abs(measures[:,1]-grip[1])<.044,2],.999)
 required=max(grip[2]+.006,aperture_rim-.037)
 delta_height=required-np.clip(thick*.5+.006+.009*u[2],.036,.080)
 u[4]=-.22
 u[8]-=.20
 fit['height_mm']=round(required*1000,1)
 steps=skill(h,w,u,thick)
 for j,gain in ((6,.9),(7,1.),(8,1.),(9,1.),(10,.84),(11,.7),(12,.6)):
  n,q,g,d,er=steps[j];t=fk(q)
  q,ep,ea=solve(t[:3,3]+[0,0,gain*delta_height],t[:3,:3],q,.001,78)
  if ea>.006:raise Rejected('elevation')
  steps[j]=(n,q,g,d*1.13,ep)
 for j in range(13,25):
  n,q,g,d,er=steps[j];steps[j]=(n,q,g,d*1.27,er)
 yaw=np.arctan2(-R[0,2]*side,R[1,2]*side)
 for j in range(4,14):
  n,q,g,d,e=steps[j]
  t=fk(q);a=np.interp(j,[3,5,10,13],[0.,1.,1.,0.])
  p=t[:3,3].copy()
  a=np.interp(j,[3,4,5,11,13],[0.,.65,1.,1.,0.])
  Q=rz(a*yaw)@Rot.from_euler('y',-a*(angle-.17)).as_matrix()@t[:3,:3]
  y,de,an=solve(p,Q,q,.002,68)
  steps[j]=(n,y,g,d,de)
 if side<0:steps,err=reverse_upright(steps,grip[1])
 else:steps,err=upright(steps)
 if w>.069:
  for j in range(18,28):
   n,q,g,d,e=steps[j]
   att=-np.interp(w,[.069,.078,.09],[0.,.048,.066])*np.interp(j,[17,21,25,27],[0.,1.,1.,0.])
   tgt=fk(q)
   Q=Rot.from_euler('y',att).as_matrix()@tgt[:3,:3]
   a,b,z=solve(tgt[:3,3],Q,q,.002,60)
   if z>.008:raise Rejected('pitch')
   steps[j]=(n,a,g,d*1.10,b)
 fit.update(band_mm=w*1000,ik_mm=float(max(s[4] for s in steps)*1000),proposal=info['status'],wrist_deg=float(np.degrees(np.arccos(np.clip(-fk(steps[25][1])[2,0],-1,1)))))
 if fit['wrist_deg']>5 or fit['ik_mm']>3.:raise Rejected('ik')
 return [[n,q.tolist(),float(g),float(d),float(e)] for n,q,g,d,e in steps]
def one(i):
 p=Path(f'edgeviews/v{i:03}.npz')
 with np.load(p) as m:
  assert str(m['scene'])==scene
  k=int(m['sku']);row=dict(idx=i,sku=k,view=sha(p),status='ok')
  model=dict(np.load(f'profiles/m{k:02}.npz'))
  try:
   fit,c,R=register(m,model)
   row['fit']=fit
   row['steps']=paths(fit,c,R,model,k)
  except (Rejected,ValueError,AssertionError) as e:row['status']=str(e) or 'constraint'
  print(i,row['status'],row.get('fit',{}).get('side'),flush=True)
  return row
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=6) as pool:
  rows=list(pool.map(one,[33,34,35,69,70,71]))
 dst=Path(sys.argv[2]+'.json')
 dst.write_text(json.dumps(dict(scene=scene,code={f.name:sha(f) for f in Path('.').glob('*.py')},rows=rows),allow_nan=False))
 print('DONE',Counter(r['status'] for r in rows),flush=True)
