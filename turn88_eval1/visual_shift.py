"""Pre-contact visual displacement from depth plus instance mask; no physics handles."""
import numpy as np
from path96 import fk
from sim.asset_spec import CAMERAS
class VisualShift:
 def __init__(self):
  h=np.array(CAMERAS['top'].xyz_m)
  forward=np.array([.453,.355,.256])-h
  forward/=np.linalg.norm(forward)
  right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
  down=np.cross(forward,right)
  y,x=np.indices((72,96))
  self.rays=(x[:,:,None]+.75-48)*right/(25.68*96/36)+(y[:,:,None]+.75-36)*down/(25.68*96/36)+forward
  self.hist=[];self.delta=None
 def encode(self,obs):
  ok=(obs[:,1]>0)&(obs[:,0]>0)
  n=ok.sum((1,2))
  xyz=(obs[:,0,:,:,None]*ok[:,:,:,None]*self.rays).sum((1,2))/np.maximum(n,1)[:,None]
  return n,xyz
 def update(self,obs,t,key):
  if t==0:
   self.n0,self.center=self.encode(obs)
   self.orig=obs[:,1].astype(bool)
   self.delta=np.zeros(len(obs))
   self.hist=[]
  elif key<=1:
   n,center=self.encode(obs)
   xy=center-self.center
   ratio=n/np.maximum(self.n0,1)
   mask=obs[:,1].astype(bool)
   lost=(self.orig&~mask).sum((1,2))
   gained=(mask&~self.orig).sum((1,2))
   change=np.minimum(lost,gained)/np.maximum(self.n0,1)
   use=(change>.035)&(n>=32)&(ratio>.82)&(ratio<1.18)&(np.abs(xy[:,2])<5.)
   self.hist.append(np.where(use,xy[:,1],0.))
   x=np.median(self.hist[-4:],axis=0)
   self.delta=np.where(abs(x)>2.5,np.clip(x,-11,11),0.)
  return self.delta.copy()
 @staticmethod
 def adjust(q,mm,idx,u):
  # Apply perceived lateral shift as we approach. Return to the original placement frame after lift.
  gain=np.interp(idx+u,[0,3,5,10,14,28],[0,0,1,1,0,0])
  a=q.copy()
  if gain==0:return a
  for e in np.nonzero(mm)[0]:
   T,J=fk(q[e,:7].astype(float),True)
   delta=np.linalg.lstsq(J,np.array([0.,gain*mm[e]*.001,0.,0.,0.,0.]),rcond=.02)[0]
   a[e,:7]+=delta*min(1.,.035/max(float(np.max(abs(delta))),1.e-6))
  return a
