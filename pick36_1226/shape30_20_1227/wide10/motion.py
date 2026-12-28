"""Causal Action DiT controller. No test offsets, product classes or fault flags enter this controller."""
import numpy as np
from path96 import rz,fk,solve,BASE_X,DY,lo,hi,orientation
from servo3 import Feedback,REST,STEP,ACC,H,STRIDE
from scipy.interpolate import PchipInterpolator
A,C,S,L,P,HAND,DONE,RESET,BRAKE,FAIL,UNLOAD=range(11)
def ik(pos,prev):
 q,err,ang=solve(pos,orientation(1,-1),prev,reg=.003,n=36)
 return q,err,ang
def smooth(r):
 r=np.clip(r,0.,1.);return r*r*(3-2*r)
def grid(a,b,cnt):
 return a+(b-a)*smooth(np.arange(1,cnt+1)[:,None]/cnt)
def met(q):
 return fk(q)[:3,3]
def arcline(q0,q1,num):
 # Straight-in Cartesian interpolation in the slot between the neighbours.
 if num<=25:return grid(q0,q1,num)
 x0,x1=met(q0),met(q1);kn=[q0]
 for u in [.20,.4,.60,.80]:
  q,err,ang=ik(x0+u*(x1-x0),kn[-1])
  if err>.002 or ang>.02:return grid(q0,q1,num)
  kn.append(q)
 kn.append(q1)
 return PchipInterpolator(np.linspace(0,1,len(kn)),kn)(smooth(np.arange(1,num+1)/num))
def vertical_lift(q0,q1):
 # Bound Cartesian sag and synchronise the critical joint, before QP tracking.
 num=11
 delta=abs(q1-q0).max()
 if delta<.155:return grid(q0,q1,num)
 a=met(q0)
 u=np.linspace(0,1,11)
 knots=[q0]
 for v in u[1:-1]:
  seed=q0+(q1-q0)*v
  p,er,an=ik(a+[0.,0.,.037*v],seed)
  if er>.0014 or an>.015:raise ValueError('vertical_path_infeasible')
  knots.append(p)
 knots.append(q1)
 curve=PchipInterpolator(u,np.stack(knots))
 for n in range(13,60):
  pts=curve(smooth(np.arange(n+1)/n))
  padded=np.vstack((q0,pts,q1))
  if np.abs(np.diff(padded,axis=0)).max()>.88*STEP or np.abs(np.diff(padded,axis=0,n=2)).max()>.92*ACC:continue
  line=np.stack([met(t) for t in pts])-a
  if abs(line[:,:2]).max()>.0019 or np.diff(line[:,2]).min()<-.00022:raise ValueError('vertical_sag')
  return pts[1:]
 raise ValueError('vertical_rate')
class Drive(Feedback):
 def __init__(self,initial,points,base,depth_offset,delta,confidence,recover,heights,search):
  self.heights,self.search=heights,search
  super().__init__(initial,points)
  n=self.n
  self.ascents=[None]*n
  self.withdrawal=[None]*n
  self.weak=np.zeros(n,bool)
  self.opening_width=np.zeros(n)
  self.retreat_at=np.zeros(n,int)-1
  self.target_height=np.zeros(n)
  self.gravity=np.zeros((n,7));self.load_log=np.zeros(n,bool)
  self.enabled=recover;self.fault=['']*n;self.events=[[] for i in range(n)]
  self.pending=[None]*n;self.retries=np.zeros(n,int);self.age=np.zeros(n,int)
  self.conf=confidence.copy();self.ref=depth_offset;self.shift=base
  self.delta=delta.copy();self.clear=np.zeros_like(self.last);self.finish=np.zeros_like(self.last)
  self.path=[None]*n;self.pull=[None]*n;self.rpath=[None]*n
  self.visual_bad=np.zeros(n,int);self.still=np.zeros(n,int);self.vision=np.zeros(n,int)
  self.commanded=np.zeros(n);self.geometric=np.zeros(n);self.peak=np.zeros(n)
  self.confirm=np.zeros(n,int);self.short=np.zeros(n);self.side=np.zeros(n)
  self.refresh_next=False;self.cross=np.zeros(n);self.dropped=np.zeros(n,bool)
  self.ood=np.zeros(n,bool);self.closed=np.zeros(n,bool)
  for e in range(n):
   self.plan(e)
   if self.conf[e]<.29:self.abort(e,'identity')
 def log(self,e,event,*data):
  self.events[e].append([int(self.elapsed),event,*[float(t) for t in data]])
 def abort(self,e,why):
  self.fault[e]=why;self.stage[e]=FAIL
 def plan(self,e):
  sx,sy=self.shift[e];row=self.ref[e];dx,dy=self.delta[e]
  pts=self.points[e]
  a1=pts[0,:7];a2=pts[1,:7]
  self.jaw[e]=np.clip(pts[4,7],.001,.090)
  g=met(pts[3,:7]);goal=g+[row-sx+dx,dy-sy,0]
  # Stay inside the observed graspable sidewall and solve for extra fingertip overlap.
  if self.search[e] and goal[0]>.602 and goal[2]<.29:
   extra=min(.021,max(0.,self.heights[e]+.18-goal[2]-.035))
   goal[2]+=extra
   self.log(e,'higher_grip',extra)
  self.ood[e]=abs(dx)>.012 or abs(dy)>.028
  if sx>0:
   a2,_,_=ik(met(a2)-[sx,sy*.45,0],a2)
  qalign,er,an=ik([.372-BASE_X-sx,goal[1],goal[2]],pts[2,:7])
  if er>.002 or an>.02:
   for ax in [.37,.385,.402,.415,.425]:
    qalign,er,an=ik([ax,goal[1],goal[2]],pts[2,:7])
    if er<.002 and an<.02:break
   if er>.002 or an>.02:self.abort(e,'pregrasp_ik')
  # Leave enough reach for a vertical lift. Reject targets beyond the usable finger length.
  good=False
  for back in [0.,.005,.010,.016,.022,.029,.036,.042,.046]:
   q,er,an=ik(goal-[back,0,0],pts[3,:7])
   if er>.0017 or an>.016:continue
   high,er,an=ik(met(q)+[0,0,.037],q)
   if er<.0018 and an<.016:good=True;break
  if not good:self.abort(e,'reach_ik')
  self.short[e]=back
  self.close_ref[e]=q
  self.q1[e]=high if good else q
  self.geometric[e]=np.linalg.norm(met(q)-goal)
  self.side[e]=goal[1]-DY
  # Preserve the handoff point relative to the order. A yaw turn provides room for the elbow.
  if not sx:self.finish[e]=REST
  else:
   final=met(REST)-[sx+back,sy,0]
   if sy:final[1]+=sy
   end,er,an=solve(final,rz(-.51)@orientation(1,-1),REST,reg=.003,n=50)
   if er>.0017 or an>.015:self.abort(e,'handoff_ik')
   self.finish[e]=end
  duration=lambda x,y,lo:max(lo,int(np.ceil(1.56*abs(y-x).max()/STEP)),int(np.ceil(np.sqrt(6.1*abs(y-x).max()/ACC))))
  d1=duration(self.home[e,:7],a1,41);d2=duration(a1,a2,25);d3=duration(a2,qalign,23);d4=duration(qalign,q,22)
  if row>.04:d4=max(d4,36 if row<.12 else 47)
  self.path[e]=np.vstack((grid(self.home[e,:7],a1,d1),grid(a1,a2,d2),grid(a2,qalign,d3),arcline(qalign,q,d4)))
 def check_target(self,e,delta,score,drgb):
  if self.stage[e]!=A or score<.34 or drgb<.29:return
  self.confirm[e]+=1
  diff=np.linalg.norm(delta-self.delta[e])
  self.cross[e]=max(self.cross[e],diff)
  if diff>.024:self.abort(e,'target_mismatch');return
  if self.enabled and (diff>.0014 or self.ood[e]):
   before=met(self.close_ref[e])
   self.delta[e]=.35*self.delta[e]+.65*delta
   self.plan(e)
   self.log(e,'ood_replan' if self.ood[e] else 'vision_replan',diff,np.linalg.norm(met(self.close_ref[e])-before))
   self.refresh_next=True
 def recover(self,e,why,measured,mask_seen):
  self.log(e,why)
  if not self.enabled or self.retries[e]>=2 or not mask_seen:
   self.abort(e,why);return
  xy=met(measured[:7])-met(self.close_ref[e])
  if np.linalg.norm(xy[:2])>.019 or abs(xy[2])>.035:self.abort(e,'unsafe_recovery');return
  self.retries[e]+=1;self.refresh_next=True
  self.stage[e]=BRAKE;self.age[e]=0;self.streak[e]=0
  self.pending[e]=self.last[e].copy()
  self.log(e,'cancel_chunk',np.linalg.norm(xy))
 def reobserve(self,e,delta,score,photo):
  # Reacquire with the jaw open. A heavily occluded patch cannot justify an IK jump.
  residual=delta-self.delta[e]
  m=np.linalg.norm(residual)
  self.log(e,'reacquire',m,score,photo)
  if score<.36 or photo<.32:
   if self.retries[e]>=2:self.abort(e,'retry_identity')
   return
  if m<.002:return
  if m>.011:self.abort(e,'reacquire_outside');return
  q,err,ang=ik(met(self.close_ref[e])+np.r_[residual,0.],self.close_ref[e])
  if err>.0015 or ang>.017:self.abort(e,'retry_ik');return
  self.delta[e]=delta
  self.close_ref[e]=q
  self.log(e,'retry_recenter',m)
 def start_pull(self,e):
  sx,sy=self.shift[e];p=met(self.q1[e])
  dest=np.array([.383-BASE_X-sx,p[1],p[2]])
  end,er,an=ik(dest,self.points[e,5,:7])
  if er>.002 or an>.02:
   for ax in [.366,.381,.395,.41,.425]:
    end,er,an=ik([ax,p[1],p[2]],self.q1[e])
    if er<.002 and an<.02:break
   if er>.002 or an>.02:self.abort(e,'exit_ik');return
  clear,er,an=solve([.301-BASE_X-sx,DY-sy*.25,p[2]+.012],rz(-.42 if sx else 0)@orientation(1,-1),self.points[e,6,:7],reg=.003,n=50)
  if er>.002 or an>.02:
   for yaw in [-.55,-.72,-.84,-.95]:
    clear,er,an=solve([.301-BASE_X-sx,DY,p[2]],rz(yaw)@orientation(1,-1),self.points[e,6,:7],reg=.003,n=50)
    if er<.002 and an<.02:break
  if er>.002 or an>.02:self.abort(e,'clear_ik');return
  # Reduce extraction acceleration on weak bilateral grasps or after observed slip.
  risk=self.weak[e] or self.retries[e]>0
  n1=max(28 if risk else 21,int(np.ceil(np.max(abs(end-self.q1[e]))*1.63/STEP)),int(np.ceil((p[0]-dest[0])/(.0044 if risk else .0057))))
  n2=max(17,int(np.ceil(np.max(abs(clear-end))*1.63/STEP)))
  self.pull[e]=np.vstack([arcline(self.q1[e],end,n1),grid(end,clear,n2)])
  self.clear[e]=clear
 def issue(self,measured,prev_force,masks):
  q=measured[:,:7];w=measured[:,7]
  speed=q-self.previous
  raw=self.chunk[:,np.minimum(self.offset+np.arange(H),H-1)].copy()
  self.offset+=1;self.refresh_next=False
  cmd=raw[:,0,7].copy()
  path=raw[:,:,:7].copy()
  f=prev_force.mean(1);both=((prev_force>.01).all(2)).sum(1)
  today=np.arange(H)
  def lookup(a,i):return a[np.clip(i+today,0,len(a)-1)]
  for e in range(self.n):
   pts=self.points[e];s=self.stage[e];t=self.elapsed;age=self.age[e]
   opening=np.clip(pts[3,7],.041,.1)
   if self.retries[e]:opening=min(.10,opening+.003)
   if s==A:
    plan=self.path[e];base=lookup(plan,t)
    left=len(plan)-t
    # The raw DiT chunk is constrained by the learned geometric landmarks.
    bound=np.interp(left,[0,8,22,38,65],[.00055,.001,.004,.013,.026])
    path[e]=base+(0. if self.neutral else np.clip(.50*(path[e]-base),-bound,bound))
    g=np.interp(t,[0,41,66],[self.home[e,7],pts[0,7],opening])
    cmd[e]=np.clip(g+(0. if self.neutral else .45*np.clip(cmd[e]-g,-.003,.003)),0,.100)
    if t>=64:cmd[e]=max(cmd[e],opening)
    if left<=0 and abs(q[e]-self.close_ref[e]).max()<.007 and abs(speed[e]).max()<.0035:
     if self.confirm[e]<1:self.abort(e,'identity_recheck')
     else:self.stage[e]=C;self.log(e,'aligned')
    if left< -20:self.abort(e,'approach_timeout')
   elif s in (C,S):
    path[e]=self.close_ref[e]
    tight=np.clip(pts[4,7]-.0015*self.retries[e],.001,.090)
    g=opening+smooth((age-1)/8)*(tight-opening)
    cmd[e]=g+(0. if self.neutral else np.clip(.4*(cmd[e]-g),-.0016,.0016))
    if age>=8:cmd[e]=min(cmd[e],tight+.0003)
    stable=both[e]>=8 and f[e].min()>1.3 and abs(w[e]-self.w[e])<.002
    self.streak[e]=self.streak[e]+1 if stable else 0
    if s==C and self.streak[e]>=3 and age>=9:
     self.stage[e]=S;self.jaw[e]=min(cmd[e],tight);self.log(e,'grip',w[e],f[e].min())
    elif s==C and age>=14 and both[e]<6:
     self.recover(e,'empty',measured[e],masks[e,0]>6 or masks[e,1]>6)
    elif s==C and age>22:self.recover(e,'unstable_grip',measured[e],masks[e].max()>6)
    elif s==S:
     cmd[e]=self.jaw[e]
     if self.streak[e]>=8:
      self.q0[e]=self.last[e];T=fk(self.q0[e]);self.z0[e]=met(q[e])[2]
      q1,er,an=ik(T[:3,3]+[0,0,.037],self.q0[e])
      if er>.002 or an>.02:self.abort(e,'lift_ik')
      else:
       try:self.ascents[e]=vertical_lift(self.q0[e],q1)
       except ValueError as ve:self.abort(e,str(ve))
       else:self.q1[e]=q1;self.stage[e]=L;self.log(e,'lift',len(self.ascents[e]))
     elif age>13:self.recover(e,'slip',measured[e],masks[e].max()>4)
   elif s in (BRAKE,RESET):
    cmd[e]=min(.1,opening+.003);path[e]=self.pending[e]
    if s==BRAKE:
     if age>=5 and both[e]==0 and w[e]>=opening-.005:
      self.log(e,'released',w[e])
      self.rpath[e]=grid(self.last[e],self.close_ref[e],10)
      self.stage[e]=RESET
     elif age>12:self.abort(e,'release_blocked')
    else:
     path[e]=lookup(self.rpath[e],age)
     if age>=12 and abs(q[e]-self.close_ref[e]).max()<.008:
      self.log(e,'retry',self.retries[e]+1);self.stage[e]=C;self.streak[e]=0;self.refresh_next=True
     if age>22:self.abort(e,'retry_ik')
   elif s==UNLOAD:
    # Keep the same joint bias while unloading. Model sees only encoders, masks and force history.
    path[e]=self.finish[e]+self.gravity[e]
    if age<42:
     if both[e]<6 or f[e].min()<.1:self.abort(e,'lost_before_open')
     if f[e].max()>43 and f[e].min()>1.5:self.jaw[e]=min(w[e]-.003,self.jaw[e]+.0005)
     cmd[e]=self.jaw[e]
    else:
     if age==42:
      self.opening_width[e]=w[e];self.log(e,'open_for_delivery',w[e],f[e].min())
     if age>=45 and self.retreat_at[e]<0 and w[e]>self.opening_width[e]+.0015 and f[e].max()<4 and masks[e].max()>=5:
      # Clear the gripper base as soon as the object unloads onto the stationary receiver.
      q_start=self.last[e].copy();T=fk(q_start)
      for dist in (.024,.018,.014,.010,.006):
       out,er,an=solve(T[:3,3]-dist*T[:3,2],T[:3,:3],q_start,reg=.003,n=45)
       if er<.0014 and an<.009:
        nstep=max(7,int(np.ceil(np.sqrt(6.4*np.max(abs(out-q_start))/ACC))))
        self.withdrawal[e]=grid(q_start,out,nstep)
        self.retreat_at[e]=age;self.log(e,'withdraw',dist,nstep);break
     if self.retreat_at[e]>=0:path[e]=lookup(self.withdrawal[e],age-self.retreat_at[e])
     cmd[e]=self.jaw[e]+(.100-self.jaw[e])*smooth((age-41)/7)
     if age>=51 and w[e]>.092 and f[e].max()<.05 and not self.dropped[e]:
      self.log(e,'unloaded',w[e],f[e].max());self.dropped[e]=True
   elif s in (L,P,HAND,DONE):
    if both[e]<6 or f[e].min()<.1:
     self.recover(e,'slip',measured[e],masks[e].max()>4)
     path[e]=self.last[e];cmd[e]=opening
    else:
     # Reserve headroom for the start of the handoff turn after extraction.
     cap=39. if s in (HAND,DONE) or (s==P and met(q[e])[0]+BASE_X+self.shift[e,0]<.375) else 43.
     if f[e].max()>cap and f[e].min()>1.5:self.jaw[e]=min(w[e]-.003,self.jaw[e]+min(.0008,(f[e].max()-cap)*.00022))
     if both[e]>=10 and f[e].max()<16:self.jaw[e]=max(min(self.jaw[e],pts[4,7]-.002),self.jaw[e]-.0002)
     cmd[e]=self.jaw[e]
     if s==L:
      num=len(self.ascents[e]);path[e]=lookup(self.ascents[e],age)
      if age>=num+3 and met(q[e])[2]-self.z0[e]>.033:
       self.weak[e]=f[e].min()<18 or np.ptp(f[e])>8
       self.stage[e]=P;self.start_pull(e);self.log(e,'extract',f[e].min(),f[e].max(),len(self.pull[e]) if self.pull[e] is not None else 0)
      if age>num+9:self.abort(e,'lift_timeout')
     elif s==P:
      plan=self.pull[e];base=lookup(plan,age)
      path[e]=base+(0. if self.neutral else np.clip(.45*(path[e]-base),-.0016,.0016))
      T,J=fk(q[e],True);gap=self.z0[e]+.035-T[2,3]-(path[e]-q[e])@J[2]
      if gap.max()>0:
       direction=np.linalg.lstsq(J,np.array([0.,0.,1.,0.,0.,0.]),rcond=1e-4)[0]
       path[e]+=np.clip(gap,0,.035)[:,None]*direction[None,:]
      if T[0,3]+BASE_X+self.shift[e,0]<.327 and age>=len(plan)-6:
       self.stage[e]=HAND;self.log(e,'clear')
      if age>len(plan)+20:self.abort(e,'pull_timeout')
     elif s in (HAND,DONE):
      end=self.finish[e];dist=end-q[e];rate=.5*speed[e]+.5*self.vel[e]
      # Estimate compliance using settled states only. Limit the bias to 10 mrad.
      if age>=8 and abs(dist).max()<np.deg2rad(1.6) and abs(rate).max()<.0035:
       self.gravity[e]=np.clip(.65*self.gravity[e]+.35*(self.last[e]-q[e]),-.010,.010)
       if not self.load_log[e] and abs(self.gravity[e]).max()>.002:
        self.log(e,'load_comp',np.max(abs(self.gravity[e])));self.load_log[e]=True
      setpoint=end+self.gravity[e]
      if abs(dist).max()<=np.deg2rad(.27) and abs(rate).max()<.0018:self.stage[e]=DONE
      if self.stage[e]==DONE:path[e]=setpoint
      else:
       dur=max(3.,1.24*abs(dist).max()/STEP,np.sqrt(4.3*abs(dist).max()/ACC),abs(rate).max()/ACC*1.4)
       r=np.minimum(1.,(today[:,None]+1)/dur)
       path[e]=self.last[e]+smooth(r)*(setpoint-self.last[e])+dur*r*(1-r)**2*rate
   if s==DONE and age>=5 and self.stage[e]==DONE:
    self.stage[e]=UNLOAD
    self.target_height[e]=.18+met(q[e])[2]-met(self.close_ref[e])[2]-.0075
    self.log(e,'present',self.target_height[e])
   if self.stage[e]==FAIL:path[e]=self.last[e];cmd[e]=self.w[e]
   self.age[e]=age+1 if s==self.stage[e] else 0
  self.elapsed+=1;self.w=w.copy();self.previous=q.copy()
  target=(np.clip(path,lo,hi)-self.last[:,None,:]).transpose(0,2,1).reshape(-1)
  bias=np.zeros_like(self.b);bias[H::2*H]=self.vel.ravel()
  self.qp.update(q=-self.weight*target,l=bias-self.b,u=bias+self.b)
  sol=self.qp.solve(raise_error=True)
  if sol.info.status!='solved' or not np.isfinite(sol.x).all():raise ValueError(sol.info.status)
  first=sol.x.reshape(self.n,7,H)[:,:,0]
  self.vel=np.clip(np.clip(first,self.vel-ACC,self.vel+ACC),-STEP,STEP)
  self.last=self.last+self.vel
  return np.c_[self.last,cmd.clip(0,.1)],raw[:,0],self.stage.copy()