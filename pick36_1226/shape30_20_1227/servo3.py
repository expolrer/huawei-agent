"""20 Hz causal contact guard. States only advance. No reopening/regrasp or privileged object feedback."""
import numpy as np
from scipy import sparse
import osqp
from path96 import fk,solve,BASE_X,lo,hi
STEP=.9/20
ACC=2.5/400
REST=np.array([.270273361991502,1.0098495802398857,-2.0999497002129437,2.1064503186672825,-.7463546357988251,-.09690203914335255,-.4578571529934601])
APPROACH,CLOSING,SECURE,LIFT,PULL,HANDOFF,HOLD=range(7)
H=16
STRIDE=3

class Feedback:
    def __init__(self,start,points):
        n=len(start)
        assert start.shape==(n,8)
        self.n=n
        self.points=points.copy()
        self.elapsed=0
        self.close_age=np.zeros(n,int)
        self.pull_age=np.zeros(n,int)
        self.home=start.copy()
        assert points.shape==(n,7,8) and np.isfinite(points).all()
        self.last=start[:,:7].astype(float).copy()
        self.vel=np.zeros_like(self.last)
        self.previous=self.last.copy()
        self.w=start[:,7].copy()
        self.jaw=self.w.copy()
        self.streak=np.zeros(n,int);self.stage=np.zeros(n,int)
        self.lift_step=np.zeros(n,int)
        self.q0=self.last.copy();self.q1=self.last.copy()
        self.z0=np.zeros(n);self.close_ref=self.last.copy()
        self.chunk=None
        unit=sparse.eye(H)
        d=unit-sparse.diags(np.ones(H-1),-1)
        mat=sparse.kron(sparse.eye(n*7),sparse.vstack([d,d@d]),format='csc')
        self.weight=np.tile(np.r_[np.ones(6),np.full(10,.25)],n*7)
        self.b=np.tile(np.repeat([STEP,ACC],H),n*7)
        self.qp=osqp.OSQP()
        self.qp.setup(P=sparse.diags(self.weight,format='csc'),q=np.zeros_like(self.weight),A=mat,
                      l=-self.b,u=self.b,eps_abs=1e-7,eps_rel=1e-7,max_iter=20000,check_termination=10,verbose=False)
    def refresh(self,pred):
        pred=pred.astype(float)
        assert np.isfinite(pred).all() and pred.shape==(self.n,16,8)
        if self.chunk is not None:
            pred[:,:-STRIDE]=.72*pred[:,:-STRIDE]+.28*self.chunk[:,STRIDE:]
        self.chunk=pred
        self.offset=0
    def issue(self,measured,prev_force):
        q=measured[:,:7]
        w=measured[:,7]
        assert q.shape==self.last.shape and np.isfinite(measured).all() and self.offset<STRIDE
        raw=self.chunk[:,np.minimum(self.offset+np.arange(H),H-1)].copy()
        self.offset+=1
        path=raw[:,:,:7].copy()
        cmd=raw[:,0,7].copy()
        f=prev_force.mean(1)
        both=((prev_force>.01).all(2)).sum(1)
        speed=q-self.previous
        sample=np.arange(1,H+1)[:,None]
        def spline(knots,times,clock):
            t=np.minimum(times[-1],clock+np.arange(1,H+1))
            j=np.searchsorted(times,t).clip(1,len(times)-1)
            r=((t-times[j-1])/(times[j]-times[j-1]))[:,None]
            return knots[j-1]+(knots[j]-knots[j-1])*r*r*(3-2*r)
        for e in range(self.n):
            level=self.stage[e]
            pts=self.points[e]
            if level==APPROACH:
                base=spline(np.vstack([self.home[e],pts[:4]]),np.array([0,41,66,89,111]),self.elapsed)
                # Project the denoised proposal into a corridor around the learned landmarks.
                bound=np.interp(self.elapsed,[0,45,72,89,105],[.029,.027,.014,.005,.0007])
                path[e]=base[:,:7]+np.clip(.50*(path[e]-base[:,:7]),-bound,bound)
                cmd[e]=base[0,7]+np.clip(.45*(cmd[e]-base[0,7]),-.0015,.0015)
                if self.elapsed>=109 and abs(q[e]-pts[3,:7]).max()<=.007 and abs(speed[e]).max()<=.003:
                    self.stage[e]=CLOSING
                    self.close_ref[e]=self.last[e]
            if self.stage[e]==CLOSING:
                # A predicted lift cannot override a missing bilateral contact.
                path[e]=self.close_ref[e]
                self.close_age[e]+=1
                u=np.clip((self.close_age[e]-2)/8,0,1)
                g=pts[3,7]+u*u*(3-2*u)*(pts[4,7]-pts[3,7])
                cmd[e]=g+np.clip(.45*(cmd[e]-g),-.002,.002)
                stable=both[e]>=8 and f[e].min()>1.5 and abs(w[e]-self.w[e])<.0015
                self.streak[e]=self.streak[e]+1 if stable else 0
                if self.streak[e]>=3 and self.close_age[e]>=10:
                    self.stage[e]=SECURE
                    self.close_ref[e]=self.last[e]
                    self.jaw[e]=min(cmd[e],self.jaw[e])
            if self.stage[e]==SECURE:
                # Let the fingers settle before latching. Losing the grip never initiates a retry.
                path[e]=self.close_ref[e]
                if both[e]>=8 and f[e].min()>1.5:
                    self.streak[e]+=1
                    self.jaw[e]=min(self.jaw[e],max(pts[4,7]-.001,cmd[e]))
                    if self.streak[e]>=8:
                        self.q0[e]=self.last[e]
                        T=fk(self.q0[e])
                        self.z0[e]=fk(q[e])[2,3]
                        target,err,ang=solve(T[:3,3]+[0,0,.031],T[:3,:3],self.q0[e],reg=.003,n=36)
                        if err<.002 and ang<.02:
                            self.q1[e]=target
                            self.stage[e]=LIFT
                else:self.streak[e]=0
            level=self.stage[e]
            if level>=SECURE:
                # Keep pressure within limits while bilateral contact persists.
                if f[e].max()>44 and f[e].min()>1.5:
                    self.jaw[e]=min(w[e]-.003,self.jaw[e]+min(.001,(f[e].max()-44)*.00035))
                if self.stage[e]>=LIFT and both[e]>=10 and f[e].min()>2.5 and f[e].max()<14:
                    # Limit slow pressure trim to 1.8mm while both contacts are present.
                    self.jaw[e]=max(min(self.jaw[e],pts[4,7]-.0018),self.jaw[e]-.00020)
                cmd[e]=self.jaw[e]
            if level>=LIFT:
                T=fk(q[e])
                x=T[0,3]+BASE_X
                if level==LIFT:
                    # The trajectory index is monotonic across all incoming predictions.
                    r=np.minimum(1.,(self.lift_step[e]+sample)/11.)
                    path[e]=self.q0[e]+r*r*(3-2*r)*(self.q1[e]-self.q0[e])
                    self.lift_step[e]+=1
                    if self.lift_step[e]>=11 and T[2,3]-self.z0[e]>.026 and both[e]>=6:
                        self.stage[e]=PULL
                if self.stage[e]==PULL and x>.335:
                    # A superseded pre-lift chunk may pull down again. Project only the
                    # downward component onto the safe side of the local z plane.
                    base=spline(np.vstack([self.q1[e],pts[5:7,:7]]),np.array([0,20,37]),self.pull_age[e])
                    self.pull_age[e]+=1
                    path[e]=base+np.clip(.45*(path[e]-base),-.003,.003)
                    ref,J=fk(q[e],True)
                    slope=J[2]
                    deficit=self.z0[e]+.029-ref[2,3]-(path[e]-q[e])@slope
                    if deficit.max()>0:
                        dz=np.linalg.lstsq(J,np.array([0.,0.,1.,0.,0.,0.]),rcond=1e-4)[0]
                        path[e]+=np.clip(deficit,0,.045)[:,None]*dz[None,:]
                if self.stage[e]==PULL and x<=.335 and both[e]>=6:
                    self.stage[e]=HANDOFF
                if self.stage[e]>=HANDOFF:
                    # Use measured distance and speed each tick. Allow enough braking distance
                    # while the constrained solver enforces the joint command limits.
                    dist=REST-q[e]
                    residual=np.abs(dist)
                    rate=.5*speed[e]+.5*self.vel[e]
                    if residual.max()<=np.deg2rad(.28) and np.abs(rate).max()<.0018:
                        self.stage[e]=HOLD
                    if self.stage[e]==HOLD:
                        path[e]=REST
                    else:
                        duration=max(3.,1.24*residual.max()/STEP,np.sqrt(4.3*residual.max()/ACC),
                                     abs(rate).max()/ACC*1.4)
                        u=np.minimum(1.,sample/duration)
                        # Shift the polynomial origin to the setpoint to avoid integration of plant lag.
                        path[e]=self.last[e]+u*u*(3-2*u)*(REST-self.last[e])+duration*u*(1-u)**2*rate
        self.elapsed+=1
        self.w=w.copy();self.previous=q.copy()
        self.jaw[self.stage<SECURE]=cmd[self.stage<SECURE]
        target=(np.clip(path,lo,hi)-self.last[:,None,:]).transpose(0,2,1).reshape(-1)
        bias=np.zeros_like(self.b)
        bias[H::2*H]=self.vel.ravel()
        self.qp.update(q=-self.weight*target,l=bias-self.b,u=bias+self.b)
        sol=self.qp.solve(raise_error=True)
        if sol.info.status!='solved' or not np.isfinite(sol.x).all():raise ValueError(sol.info.status)
        first=sol.x.reshape(self.n,7,H)[:,:,0]
        self.vel=np.clip(np.clip(first,self.vel-ACC,self.vel+ACC),-STEP,STEP)
        if abs(first-self.vel).max()>1e-5:raise ValueError('preview tolerance')
        self.last=self.last+self.vel
        return np.c_[self.last,cmd.clip(0,.1)],raw[:,0],self.stage.copy()
