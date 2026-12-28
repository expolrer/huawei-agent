"""Re-solve the existing visual skill with the wrist bracket facing up at release."""
import numpy as np
from skill_path96 import fk, lo, hi, orientation, rx, rz, solve, READY_Q16


def upright(steps):
 assert len(steps)==28 and [row[0] for row in steps[24:]]==['place','release','withdraw','withdraw']
 y=np.array([row[1] for row in steps],dtype=float)
 old=y.copy()
 # Use the alternate wrist branch through lift. Solve turn and exit for -X up.
 y[0,4:7]=[1.50,.07,.20]
 y[1,4:7]=[2.36,.53,.50]
 y[2:14,4]+=np.pi
 y[2:14,5:7]*=-1
 q=y[13,:7]
 errors=[]
 for i in range(14,28):
  T=fk(old[i,:7])
  a=np.interp(i,[13,15,17,19,21,23,25,26,27],[0,-.115,-.29,-.455,-.57,-.34,-.28,-.41,-.54])
  p=T[:3,3].copy()
  if i>=26:
   v=fk(old[25,:7])[:3,3]
   p=v+np.array([-.060 if i==26 else -.112,-.010,0])
  D=T[:3,:3]@rz(np.pi)@rx(a)
  if i>=21:
   D=orientation(1)@rz(np.pi)@rx(a)
  guess=q.copy()
  guess[2]=np.interp(i,[13,15,17,18,19,20,21,23,27],[y[13,2],.69,1.08,1.23,1.42,1.58,1.71,1.8,1.86])
  q,dist,ang=solve(p,D,guess,.005,70)
  errors.append((1000*dist,ang*57.296))
  y[i,:7]=q
 if not (np.max(errors,axis=0)<[.5,.5]).all():
  raise ValueError("wrist-up IK residual")
 if not (np.isfinite(y).all() and (y>=lo).all() and (y<=hi).all()):
  raise ValueError('joint range')
 out=[]
 prev=READY_Q16[:7]
 for i,(name,q0,g,d,e) in enumerate(steps):
  q=y[i]
  out.append((name,q,g,max(d,.95*float(np.max(abs(q-prev)))),e if i<14 else errors[i-14][0]/1000))
  prev=q
 return out,np.array(errors)
