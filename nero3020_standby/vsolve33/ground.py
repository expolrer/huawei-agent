"""No scene state, object transforms or disturbance seeds are provided to the policy."""
from pathlib import Path
import json,sys,hashlib,inspect
import numpy as np
from scipy.spatial import cKDTree
from skill_path96 import *
from recovery import Rejected,rigid,cluster_indices,plan_from_fit
from radial_pose import estimate,RadialProfile
from wrist32 import upright
exec(inspect.getsource(upright).replace('-.060 if i==26 else -.112','-.049 if i==26 else -.084').replace('guess,.005,70','guess,.001,108').replace('raise ValueError("wrist-up IK residual")','raise ValueError("IK %d %.2f" % (14+np.argmax(np.asarray(errors)[:,0]), np.max(errors)))'))
import reverse_wrist30
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
# The original wrist solver used a single bottle's pinch range.
exec(inspect.getsource(reverse_wrist30.reverse_upright).replace('.02 < grip_y < .04','-.058 < grip_y < .058'))
scene=json.load(open('scene.json'))['version']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cloud2(m,h,diam):
 pts=[]
 for z,T in zip(m['z'],m['T']):
  v,u=np.where(z>0);d=z[v,u]/1e4
  a=np.c_[(u-127.5)*d/192,(95.5-v)*d/192,-d]@T[:3,:3].T+T[:3,3]
  a=a[(a[:,0]>.389)&(a[:,0]<.527)&(abs(a[:,1])<h/2+.014)&(a[:,2]>.005)&(a[:,2]<diam+.023)]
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
pads=tuple(np.load('finger29.npz').values())
def clearance(T,g):
 return min(float(((p+[0,sd*g*.5,0])@T[2,:3]).min()) for p,sd in zip(pads,[1,-1]))+T[2,3]-.18
palm=np.load('palm.npy')
manifest=json.load(open('work/portable/yam108/manifest.json'))['items']
def paths(fit,c,R,model,k,recipe):
 side=fit['side']
 # For a cylinder which rolled back, use measured shelf clearance instead of rejecting on centre alone.
 rear=manifest[3*k+1]
 rear_edge=rear['xyz'][0]-.5*min(np.ptp(rear['bounds'],axis=0)[:2])
 if c[2]>.098 or (c[0]>.507 and (k!=1 or c[0]+.027>rear_edge)):raise Rejected('off_shelf')
 if abs(R[1,2])<.93 or fit['mm']>4.3:raise Rejected('fit')
 if fit['gap_mm']<.055 and fit['radial']!=side:raise Rejected('ambiguous')
 xyz=model['xyz'];dim=np.ptp(model['bounds'],axis=0);sx,sy,h=dim
 asset=manifest[3*k]
 off=np.clip(asset['com'][2]-.5*h,-.039,.005)+(recipe[8]*.001 if len(recipe)>8 else 0.)
 fit.update(balance_mm=float(off*1000))
 A=rz(np.pi/2)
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
 choices=np.arange(.17,.299,.02);angle=choices[-1]
 for theta in choices:
  if margin(theta)>.006:
   angle=theta;break
 backoff=np.clip(.005-margin(angle),0,.011)
 u[0]-=backoff/.01
 fit.update(approach_deg=np.degrees(angle),margin_mm=1000*(margin(angle)+backoff))
 if fit['margin_mm']<3 and k==1:
  u[0]-=(5-fit['margin_mm'])/10;fit['margin_mm']=5
 if fit['margin_mm']<3:raise Rejected('rear_clearance')
 # Correct longitudinal slip with a shorter insertion, leaving the rear row untouched.
 u[8]=-np.interp(w,[.04,.068,.078,.092],[.28,.32,.71,.82])
 u[9]=-side*(-.001/.015)
 u[4]=-.12*min(1,asset["mass"]/.7)
 u[2]+=min(.0055,(angle-.17)*.024)/.009
 # Reserve X clearance for the tilted product before descending into the front cell.
 # Use the catalogued packing envelope; no feedback from a replayed object's true pose.
 gap_static=edge-.491-.5*max(sx,sy)
 heavy=asset['mass']>.98
 flat=max(sx,sy)>min(sx,sy)*1.2
 close=gap_static<.012
 guard=0.
 if heavy and close:
  guard=np.clip(.014-gap_static,.004,.007)
 elif heavy and w>.08:
  guard=.006
 elif flat and gap_static<.004:
  guard=.0035
 if guard:
  u[8]-=guard/.014
  u[7]-=.0025/.015
 fit.update(guard_mm=round(guard*1e3,3),nominal_gap_mm=round(gap_static*1e3,3))
 # Calibration using product geometry, estimated direction and development rollouts.
 dx,dy,dz,scale,att,tight,gripx,gripz=recipe[:8]
 u[8]+=dx/14.;u[9]+=dy/15.;u[7]+=dz/15.
 if c[0]>.507 and k==1:
  gripx=min(0.,gripx)
  fit['rear_offset_mm']=round((rear_edge-c[0])*1e3,2)
 u[4]+=tight/15.;u[0]+=gripx/10;u[2]+=gripz/9
 fit['calibration']=recipe
 steps=skill(h,w,u,thick)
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
 if att==0:w_pitch=.065
 else:w_pitch=w
 if w_pitch>.069:
  for j in range(18,28):
   n,q,g,d,e=steps[j]
   att=-np.interp(w,[.069,.078,.09],[0.,.048,.066])*np.interp(j,[17,21,25,27],[0.,1.,1.,0.])
   tgt=fk(q)
   Q=Rot.from_euler('y',att).as_matrix()@tgt[:3,:3]
   a,b,z=solve(tgt[:3,3],Q,q,.002,60)
   if z>.008:raise Rejected('pitch')
   steps[j]=(n,a,g,d*1.10,b)
 if asset['mass']>.65 or margin(.17)<.005:
  steps=[(n,q,g,t*(1.32 if n in ('lift','clear','rise_clear','turn','insert') else 1.),err) for n,q,g,t,err in steps]
 # At open aperture and oblique pitch a lower finger can hit the shelf before closure.
 # Check the transformed collision hulls after both forward and reverse wrist IK.
 floors=[clearance(fk(steps[j][1]),steps[j][2]) for j in (7,8)]
 dz=max(0.,.0042-min(floors))
 if dz>.013:raise Rejected('clearance')
 if dz>0:
  for j,gain in ((6,.65),(7,1.),(8,1.),(9,.87),(10,.36)):
   n,q,g,d,e=steps[j];t=fk(q)
   a,b,z=solve(t[:3,3]+[0.,0.,dz*gain],t[:3,:3],q,.001,54)
   if z>.007:raise Rejected('pitch')
   steps[j]=(n,a,g,d*1.1,b)
 if k==1 and c[0]>.498:
  # Ease the far finger onto the rear quadrant first, then draw the bottle towards the open space.
  bias=np.clip(c[0]-.497,0.,.0106)
  for j,w0 in [(4,.31),(5,1.),(6,1.),(7,1.),(8,.18),(9,.1)]:
   n,q,g,d,e=steps[j];tip=fk(q)
   Q1=Rot.from_euler('y',-bias*13.2*w0).as_matrix()@tip[:3,:3]
   pos1=tip[:3,3]+[bias*w0,0.,bias*.58*w0]
   a,de,an=solve(pos1,Q1,q,.001,74)
   if de>.0008 or an>.006: raise Rejected('rear_ik')
   steps[j]=(n,a,g,d*(2.8 if j in (6,7,8) else 1.2),de)
  fit['approach_bias_mm']=1000*bias
 after=min(clearance(fk(steps[j][1]),steps[j][2]) for j in (7,8))
 if after<.0038:raise Rejected('finger_height')
 fit.update(floor_old_mm=round(min(floors)*1e3,3),floor_mm=round(after*1e3,3),dz_mm=round(dz*1e3,3))
 if heavy and (close or h>.276 or w>.08):
  # Keep the widest shoulder outside of rear stock while removing most of the tilt.
  for j in range(18,26):
   n,q,g,d,e=steps[j]
   steps[j]=(n,q,g,d*(1.40 if n in ('insert','place','turn') else 1.15),e)
 fit.update(band_mm=w*1000,ik_mm=float(max(s[4] for s in steps)*1000),proposal=info['status'],wrist_deg=float(np.degrees(np.arccos(np.clip(-fk(steps[25][1])[2,0],-1,1)))))
 if fit['wrist_deg']>5 or fit['ik_mm']>3.:raise Rejected('ik')
 return [[n,q.tolist(),float(g),float(d*scale if n in ("turn","insert","place","release","lift") else d),float(e)] for n,q,g,d,e in steps]
