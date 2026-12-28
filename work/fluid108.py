"""One-way liquid display, SI. Axisymmetric, sealed cavity. State in world coordinates."""
import numpy as np
from pxr import UsdGeom as G,Gf,Vt,Sdf
def unit(v):
 return v/max(1.e-10,float(np.linalg.norm(v)))
def meshset(m,v,f,normal=None):
 xyz=np.ascontiguousarray(v,dtype=np.float32)
 m.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
 m.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32)))
 m.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f,dtype=np.int32).ravel()))
 m.CreateExtentAttr().Set([Gf.Vec3f(*map(float,xyz.min(0))),Gf.Vec3f(*map(float,xyz.max(0)))])
 if normal is not None:
  m.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normal,dtype=np.float32)))
  m.SetNormalsInterpolation('vertex')
def surface(a,b,c,d):
 return np.concatenate([np.stack([a,b,c],axis=-1).reshape(-1,3),np.stack([a,c,d],axis=-1).reshape(-1,3)])
def fluidshape(par,n,count=80):
 # Work in the plane of the local cylinder axis and effective gravity.
 n=unit(n);nx=np.hypot(n[0],n[1])
 ex=np.array([n[0]/nx,n[1]/nx,0.]) if nx>1.e-6 else np.array([1.,0,0])
 ey=np.array([-ex[1],ex[0],0.]);ez=np.array([0.,0,1.])
 nx=max(nx,.0002);nz=n[2]
 z,r=np.asarray(par['inner_z']),np.asarray(par['inner_r'])
 target=par['nominal_ml']*1.e-6
 lo,hi=(z*nz-r*nx).min(),(z*nz+r*nx).max()
 def section(d,full=False):
  zz=[z]
  for k in (-1,1):
   y=z*nz+k*nx*r-d
   j=np.flatnonzero((y[:-1]*y[1:])<0)
   if len(j):zz.append(z[j]-np.diff(z)[j]*y[j]/np.diff(y)[j])
  zz=np.sort(np.concatenate(zz));rr=np.interp(zz,z,r)
  # Converge the short curved transition near either end of the chord.
  ang=np.arccos(np.clip((d-nz*zz)/(nx*rr),-1.,1.))
  j=np.flatnonzero(abs(np.diff(ang))>.075)
  if len(j):
   zz=np.sort(np.r_[zz,(zz[j,None]+np.diff(zz)[j,None]*(np.arange(1,17)/17.)).ravel()])
   rr=np.interp(zz,z,r);ang=np.arccos(np.clip((d-nz*zz)/(nx*rr),-1.,1.))
  span=2*(np.pi-ang)
  # Polygon area including the chord for each horizontal section.
  area=.5*rr**2*(count*np.sin(span/count)-np.sin(span))
  value=np.dot((area[1:]+area[:-1])*.5,np.diff(zz))
  if full:return zz,rr,ang,value
  return value
 for _ in range(25):
  d=.5*(lo+hi)
  if section(d)<target:lo=d
  else:hi=d
 z,r,ang,vol=section(.5*(lo+hi),True)
 # Keep boundary rings shared by the wetted surface and the free surface.
 keep=(ang<np.pi-1.e-5)
 good=keep.copy();good[1:]|=keep[:-1];good[:-1]|=keep[1:]
 z=z[good];r=r[good];ang=ang[good]
 ang[ang<.0001]=0.;ang[ang>np.pi-.0001]=np.pi
 a=ang[:,None]+(2*np.pi-2*ang[:,None])*np.linspace(0,1,count+1)
 radial=np.cos(a)[...,None]*ex+np.sin(a)[...,None]*ey
 vs=r[:,None,None]*radial+z[:,None,None]*ez
 dr=np.interp(z,par['inner_z'],np.gradient(par['inner_r'],par['inner_z']))
 ns=radial-dr[:,None,None]*ez;ns/=np.linalg.norm(ns,axis=2,keepdims=True)
 idx=np.arange(len(z)*(count+1)).reshape(len(z),-1)
 f=surface(idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])
 v=vs.reshape(-1,3);norm=ns.reshape(-1,3)
 for j in (0,-1):
  ring=vs[j]
  if ang[j]>np.pi-1.e-5:continue
  b=len(v);v=np.vstack([v,ring,ring.mean(0)]);norm=np.vstack([norm,np.tile((-1 if j==0 else 1)*ez,(count+2,1))])
  ii=b+np.arange(count+1);ends=np.stack([ii,np.roll(ii,-1),np.full(len(ii),b+count+1)],axis=1)
  f=np.vstack([f,ends[:,::-1] if j==0 else ends])
 # Clockwise from +Y to -Y along each ring's chord, outward cap normal +n.
 pos=vs[:,0];neg=vs[:,-1]
 q=np.arange(len(z)-1)*2
 q=q[(np.sin(ang[:-1])+np.sin(ang[1:]))>1.e-6]
 face=surface(q+1,q,q+2,q+3)
 vv=np.stack([pos,neg],axis=1).reshape(-1,3)
 # A narrow raised meniscus on either side of the surface.
 v2=np.vstack([vv,vv+.00070*n]);m=len(vv)
 fs=np.vstack([surface(q,q+2,q+2+m,q+m),surface(q+3,q+1,q+1+m,q+3+m)])
 return (v,f,norm),(vv,face),(v2,fs),vol
def update(stage,path,par,n):
 data=fluidshape(par,n)
 for tag,block in zip(['Drink','Interface','Meniscus'],data[:3]):
  m=G.Mesh.Define(stage,path+'/'+tag)
  meshset(m,*block)
 return data[-1]
class Slosh:
 def __init__(self,par):
  self.par=par
  self.up=np.array([0.,0,1.]);self.w=np.zeros(3);self.p=None;self.v=None
  self.last=None;self.filtered=np.zeros(3)
  self.omega=np.sqrt(1.841*9.81/max(par['inner_r']))
 def step(self,p,rot,dt):
  # A reference just below the neck captures translational and angular acceleration.
  point=p+rot[:,2]*self.par['level']
  v=(point-self.p)/dt if self.p is not None else None
  a=(v-self.v)/dt if v is not None and self.v is not None else np.zeros(3)
  self.p=point.copy();self.v=v
  self.filtered+=min(1,dt/.045)*(a-self.filtered)
  g=np.array([0.,0,9.81])+self.filtered
  if np.linalg.norm(g)>.35:
   target=unit(g)
   k=max(1,int(np.ceil(dt*240)))
   for _ in range(k):
    self.w+=(self.omega**2*(target-self.up)-.34*self.omega*self.w)*(dt/k)
    self.up=unit(self.up+self.w*(dt/k));self.w-=self.up*np.dot(self.w,self.up)
  return rot.T@self.up
class LiquidController:
 def __init__(self,s,manifest,params):
  self.s=s
  self.states={i:Slosh(params[o['sku']]) for i,o in enumerate(manifest['items']) if params[o['sku']].get('dynamic',o['sku']!='coke')}
 def advance(self,xyz,rot,dt,render=True):
  changed=0
  for i,a in self.states.items():
   n=a.step(xyz[i],rot[i],dt)
   if render and (a.last is None or np.linalg.norm(n-a.last)>.0008):
    if a.last is not None or np.linalg.norm(n-[0,0,1])>.0008:
     update(self.s,'/World/Stock/sku_%03d'%i,a.par,n);changed+=1
    a.last=n.copy()
  return changed

