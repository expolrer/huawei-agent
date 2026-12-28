"""Differential IK for tabletop recovery, SI units, relative to the selected station."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from pathlib import Path
from xml.etree import ElementTree as ET
import os,sys
root=Path(__file__).resolve().parent/'work'
sys.path.insert(0,str(root))
from sim.asset_spec import READY_Q16, LIMITS_16D
joints={j.get('name'):j for j in ET.parse(root/'open_nero/open_nero_description/urdf/dual_nero_isaac.urdf').findall('joint')}
def trans(j):
 o=joints['left_'+j].find('origin')
 T=np.eye(4)
 T[:3,3]=np.fromstring(o.get('xyz'),sep=' ')
 T[:3,:3]=Rot.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).as_matrix()
 return T
def rz(a):return Rot.from_euler('z',a).as_matrix()
def rx(a):return Rot.from_euler('x',a).as_matrix()
T0=trans('arm_joint')
Ts=np.array([trans('joint'+str(i)) for i in range(1,8)])
end=trans('gripper_flange_joint')@trans('gripper_base_joint')
end[:3,3]+=end[:3,2]*.112
lo,hi=LIMITS_16D[:7].T
def fk(q,jac=False):
 T=T0
 stack=[]
 c,s=np.cos(q),np.sin(q)
 for i in range(7):
  T=T@Ts[i]
  if jac:stack.append(T[:,2:].copy())
  T[:3,:2]=T[:3,:2]@np.array([[c[i],-s[i]],[s[i],c[i]]])
 T=T@end
 if not jac:return T
 S=np.array(stack)
 axes=S[:,:3,0]
 return T,np.hstack((np.cross(axes,T[:3,3]-S[:,:3,1]),axes)).T
def delta(T,p,R):
 return np.r_[p-T[:3,3],Rot.from_matrix(R@T[:3,:3].T).as_rotvec()]
def solve(p,R,q,reg=.012,n=28):
 Q=np.clip(q,lo+.0001,hi-.0001)
 weights=np.array([1.,1.,1.,.22,.22,.22])
 def f(z):return np.r_[delta(fk(z),p,R)*weights,(z-q)*reg]
 def J(z):return np.vstack((-fk(z,True)[1]*weights[:,None],np.eye(7)*reg))
 r=least_squares(f,Q,jac=J,bounds=(lo,hi),max_nfev=n,gtol=1.e-5)
 return r.x, np.linalg.norm(r.fun[:3]), np.linalg.norm(r.fun[3:6])/.22
def orientation(f=0,sign=1,side=1):
 # Bottle's top is directed towards +Y when side is positive.
 init=np.array([[0,sign,0],[sign,0,0],[0,0,-1.]])
 return rz(-side*f*np.pi*.5)@rx(side*f*np.pi*.5)@Rot.from_euler('y',-.17*(1-f)).as_matrix()@init

# A fixed base station, measured from the slot centre, and an indexed lift.
BASE_X=-.017
DY=.355
def skill(h,w,u,thickness=.066,variant=0):
 # Cartesian residuals are drawn from the vision policy. No object poses here.
 # All geometry offsets are determined by product dimensions and the selected motion.
 grasp_x=.452+u[0]*.010
 above=.18+thickness+.041
 low_clear=.18+thickness*.5+.046
 grip_y=.032*u[1]
 depth=.18+np.clip(thickness*.5+.006+.009*u[2],.036,.080)
 reach=.096+.004*u[3]
 clamp=np.clip(w-.021+.015*u[4],.005,.086)
 pull=.31+.024*u[5]
 mid=.18+np.clip(.51*h+.055+.03*u[6],.121,.204)
 seat=.18+.50*h+grip_y+.007+u[7]*.015
 putx=.491+u[8]*.014
 puty=u[9]*.015
 if variant:
  # Leave a larger approach margin behind the wrist. Keep the grip lower on long bottles.
  side = w > thickness+.012 and w <= .094
  grasp_x=(.465 if side else .452)+.002*u[0]
  grip_y=-max(0.,h-.18)*(.19 if variant==1 else .27)+.002*u[1]
  reach=np.clip(w+.018,.065,.100)
  depth=.18+np.clip(thickness*.5+(.008 if variant==1 else .013)+u[2]*.002,.032,.082)
  clamp=np.clip(w-(.023 if variant==1 else .026)+.002*u[4],.006,.086)
  pull=(.304 if variant==1 else .292)+u[5]*.003
  mid=.18+np.clip(.51*h+.054+.004*u[6],.121,.204)
  putx=(.486 if variant==1 else .482)+.002*u[8]
  puty=.002*u[9]
  seat=.18+.50*h+grip_y+(.005 if variant==1 else .008)+.002*u[7]
  low_clear=.18+thickness*.5+(.046 if variant==1 else .039)
 q=READY_Q16[:7].copy()
 steps=[]
 def arm(name,x,y,z,f,g,dur):
  nonlocal q
  q2,e,a=solve([x-BASE_X,DY+y,z],orientation(f),q)
  dur=max(dur,float(np.max(abs(q2-q)))*.95)
  q=q2
  if variant and name in ('clear','turn','rise_clear','place','release','withdraw','insert','lift'):
   dur*=1.16 if variant==1 else 1.36
  steps.append((name,q,g,dur,float(e)))
 arm('fold',.117,.042,.04,0,.004,1.)
 arm('raise',.17,.045,.167,0,.01,.60)
 arm('raise',.22,.033,.279,0,.02,.65)
 arm('approach',.305,0,above,0,reach,1.2)
 arm('approach',.395,grip_y,above+.004,0,reach,.50)
 arm('above',grasp_x,grip_y,above,0,reach,.40)
 arm('descend',grasp_x,grip_y,depth+.034,0,reach,.33)
 arm('align',grasp_x,grip_y,depth,0,reach,.29)
 arm('close',grasp_x,grip_y,depth,0,clamp,.35)
 arm('lift',grasp_x,grip_y,depth+.023,0,clamp,.36)
 arm('lift',grasp_x,grip_y,low_clear,0,clamp,.32)
 arm('clear',.383,grip_y,low_clear,0,clamp,.45)
 arm('clear',pull,grip_y,low_clear,0,clamp,.42)
 arm('rise_clear',pull,grip_y,mid,0,clamp,.44)
 for frac in [.125,.25,.375,.5,.625,.75,.875,1.]:
  arm('turn',pull+(.391-pull)*max(0,4*frac-3),grip_y*(1-frac),mid,frac,clamp,.23)
 arm('insert',.434,puty,max(seat+.027,mid),1,clamp,.39)
 arm('insert',putx,puty,seat+.026,1,clamp,.31)
 arm('place',putx,puty,seat,1,clamp,.28)
 arm('release',putx,puty,seat,1,.099,.37)
 arm('withdraw',.412,puty,seat,1,.099,.46)
 arm('withdraw',.325,puty,seat,1,.099,.44)
 return steps
