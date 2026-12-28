"""Dense simulator feedback only. The sensor, action and success contracts are immutable."""
import numpy as np
DEFAULT={'direction':1.,'contact':1.,'place':1.,'visibility':1.}
# An update covers 36 control, 18 diagonal and 18 reverse episodes.
# Only non-overlapping training windows determine the next coefficients.
def adapt(state,rows):
 weights=state.get('next_reward',DEFAULT).copy()
 window=state.get('reward_window',[])
 live=[r for r in rows if r['decisions']>0]
 rev=[r for r in live if r['init']=='reverse']
 def count(rr,*reasons):return sum(r['failure'] in reasons for r in rr)
 entry=dict(n=len(live),rev=len(rev),flip=sum(r['grip'] and r['cap_align']<-.4 for r in rev),
            contacts=count(live,'nonfinger','force','neighbour','other_contact','self_contact','post_contact'),
            seated=sum(r['stand_s']==1 for r in live),pose=count(live,'pose','release_angle','wrist_up'),
            seen=sum(min(float(r['view_mean'][j][2]) for j in range(2)) for r in live if r['stand_s']==1),
            s=sum(r['success'] for r in live))
 window=window+[entry];change=None
 if len(window)>=8:
  total={k:sum(r[k] for r in window) for k in entry}
  if total['n']>=480 and total['rev']>=112 and total['seated']>=60:
   rates=dict(direction=total['flip']/total['rev'],contact=total['contacts']/total['n'],
              place=total['pose']/total['seated'],visibility=1.-total['seen']/total['seated'])
   targets=dict(direction=.04,contact=.23,place=.07,visibility=.18)
   change=dict(prior=weights.copy(),rates=rates,totals=total,step=state['updates'])
   for k in weights:
    # Relax only the supplement, never below the initial reward. Never relax physics or acceptance.
    delta=.035 if rates[k]>targets[k]+.025 else (-.02 if rates[k]<targets[k]-.025 else 0.)
    weights[k]=round(max(1.,min(1.20,weights[k]+delta)),4)
   change['next']=weights.copy()
  window=[]
 state.update(next_reward=weights,reward_window=window)
 return change

class PhaseReward:
 def __init__(self,n,lengths,labels,weights):
  self.w=weights.copy();assert all(1.<=x<=1.20 for x in self.w.values())
  self.labels=labels
  self.transfer=sum(k in ('lift','clear','rise_clear','turn','insert','place') for k in labels)
  self.orient=sum(k in ('turn','insert','place','release') for k in labels)
  self.carry,self.turn,self.pressure,self.other,self.seat,self.exit=np.zeros((6,n),float)
  self.phi=np.zeros(n)
  self.end=len(labels)
  self.anchor=np.zeros((n,2),float)
  self.anchored=np.zeros(n,bool)
  self.escape=np.zeros(n,float)
  self.brush=np.zeros(n,float)
  self.slide_mm=np.zeros(n,float)
  self.retreat=max(1,labels.count('withdraw'))
 def update(self,t,active,grasp,grip,xyz,goal,angle,wrist,peak,drift,neigh,cap,near,touch,lifted):
  s=self.labels[t] if t<self.end else 'stand'
  w=self.w
  # Only simultaneous, force-supported bilateral contact earns transport reward.
  held=active & grip & (grasp==3)
  vertical=np.cos(np.deg2rad(angle))
  if s in ('lift','clear','rise_clear','turn','insert','place'):
   self.carry[active]+=np.where(held[active],.52,-.36)/self.transfer
  if s in ('turn','insert','place','release'):
   self.turn[active]+=vertical[active]*(.55+.45*np.exp(-(wrist[active]/28.)**2))/self.orient
  # Persistent maxima prevent the same load from earning or losing points repeatedly.
  self.pressure[active]=np.maximum(self.pressure[active],np.clip((peak[active]-44.)/6.,0,1)**2)
  self.other[active]=np.maximum(self.other[active],np.clip(np.maximum(drift[active]/.003,neigh[active])-.43,0,.57)/.57)
  if s in ('insert','place','release','withdraw','stand'):
   err=np.linalg.norm(xyz-goal,axis=1)
   target=np.exp(-(.5*(err/.024)**2+.5*(angle/10.)**2+.5*(wrist/11.)**2))
   self.seat[active]=target[active]*grip[active]
   if s in ('withdraw','stand'):
    self.exit[active]+=((grasp[active]==0)*target[active])/(self.labels.count('withdraw')+30)
  # Base position at the last opening tick. Limit the penalty to horizontal
  # motion away from goal. A correction back toward the shelf mark is free.
  if s=='release':
   self.anchor[active]=xyz[active,:2].copy()
   self.anchored[active]=True
  if s in ('withdraw','stand'):
   assess=active & self.anchored & grip
   dr=np.linalg.norm(xyz[:,:2]-self.anchor,axis=1)
   start_err=np.linalg.norm(self.anchor-goal[:,:2],axis=1)
   cur_err=np.linalg.norm(xyz[:,:2]-goal[:,:2],axis=1)
   self.slide_mm[assess]=np.maximum(self.slide_mm[assess],1000*dr[assess])
   # No cost inside the 2 mm dead band. Charge a new peak once only.
   worse=np.clip((cur_err-start_err)/.003,0.,1.)
   slip=np.clip((dr-.002)/.013,0.,1.)*worse
   offmark=np.clip((cur_err-.008)/.012,0.,1.)
   self.escape[assess]=np.maximum(self.escape[assess],(.98*slip+.72*offmark)[assess])
   if s=='withdraw':
    self.brush[assess]+=(grasp[assess]!=0)/self.retreat
  shaping=(.42*np.exp(-near/.03)+.10*touch+.40*grip+.94*np.minimum(lifted/.11,1)
        +w['direction']*(.95*cap+1.15*vertical*grip+1.10*self.turn)
        +w['place']*(1.35*self.seat+.55*self.exit-self.escape-.68*self.brush)+self.carry
        -w['contact']*(.58*self.pressure+.68*self.other))
  self.phi[active]=shaping[active]
 def terminal(self,i,failed,ok,grip,err,tilt,motion,up,track):
  w=self.w
  if ok:
   bonus=7.0
  elif failed in ('nonfinger','force','neighbour','other_contact','self_contact','post_contact','cart_drift','fall'):
   bonus=-3.75*w['contact']-max(0.,self.phi[i]-1.6)
  elif failed in ('wrist_up','release_angle','pose','no_grasp'):
   bonus=-2.1*w['place']
  else:bonus=-1.5
  accuracy=0.
  if grip and (ok or failed in ('pose','wrist_up','release_angle')):
   accuracy=1.05*np.exp(-.5*((err/.015)**2+(tilt/5.)**2+(motion/.002)**2))+.55*up
  return float(self.phi[i]+w['visibility']*track+accuracy+bonus)
