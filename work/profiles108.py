import json, numpy as np
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdPhysics as U
from scipy.optimize import brentq
import trimesh as tm
# mass kg, fill mL, headspace mL, liquid mass kg, wall bottom mm, top mm, label height band mm, glass tint, yaw degrees
cfg={
 'pellegrino':(1.210,750,14,.750,6,3,[24,117],[.41,.82,.52],-54),
 'heineken':(.526,330,11,.333,4,2.2,[19,103],[.47,.84,.27],-68),
 'sapporo':(.550,330,11,.333,5,2.2,[15,103],[.69,.38,.155],-63),
 'coke':(.355,330,10,.340,1.0,.35,[],[],-31)}
Y=Path('portable/brand7/yam')
def calc(z,r):
 dz=np.diff(z)
 return np.sum(dz*np.pi/3*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2))
def cut(z,r,h):return np.r_[z[z<h],h],np.r_[r[z<h],np.interp(h,z,r)]
def moments(z,r):
 u=np.linspace(z[0],z[-1],5001);t=(u[1:]+u[:-1])*.5
 x=np.interp(t,z,r)**2;dv=x*np.pi*np.diff(u)
 return np.array([dv.sum(),(dv*t).sum(),(dv*(x/4+t**2)).sum(),(dv*x/2).sum()])
def compute(tag):
 mass,ml,gas,drink,bottom,top,band,tint,yaw=cfg[tag]
 src=next(f for f in Y.rglob('*.usd') if tag in f.stem)
 s=Usd.Stage.Open(str(src));p=s.GetDefaultPrim()
 c=next(c for c in Usd.PrimRange(p) if c.IsA(G.Mesh) and not c.HasAPI(U.CollisionAPI))
 mesh=G.Mesh(c);M=G.XformCache().ComputeRelativeTransform(c,p)[0]
 v=np.array(mesh.GetPointsAttr().Get());v=(np.c_[v,np.ones(len(v))]@M)[:,:3]*1000
 f=np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
 m=tm.Trimesh(v,f);h=v[:,2].max();w=m.bounds[1]-m.bounds[0]
 ze=np.linspace(.5,h-.5,81)
 rr=[]
 for t in ze:
  # Area-equivalent radius at a mesh-plane section.
  seg,ii=tm.intersections.mesh_plane(m,[0,0,1],[0,0,t],return_faces=True)
  direction=np.cross([0,0,1],m.face_normals[ii])
  flip=((seg[:,1]-seg[:,0])*direction).sum(1)<0
  seg[flip]=seg[flip,::-1]
  rr.append(np.sqrt(abs(np.sum(seg[:,0,0]*seg[:,1,1]-seg[:,0,1]*seg[:,1,0]))/(2*np.pi)))
 ze=np.r_[0,ze,h];ro=np.r_[rr[0],rr,rr[-1]]
 zi=np.linspace(bottom,h-top,65)
 r0=np.interp(zi,ze,ro)
 cap=1000*(ml+gas)
 thick=brentq(lambda wt:calc(zi,r0-wt)-cap,-1.,5.)
 ri=r0-thick
 level=brentq(lambda z:calc(*cut(zi,ri,z))-ml*1000,zi[0]+.01,zi[-1])
 shell=moments(ze,ro)-moments(zi,ri);liq=moments(*cut(zi,ri,level))
 cap_mass=.0022 if tag!='coke' else 0.
 comp=(mass-drink-cap_mass)*shell/shell[0]+drink*liq/liq[0]+cap_mass*np.array([1,h,h*h+49,98])
 zcm=comp[1]/mass
 I=[(comp[2]-mass*zcm**2)*1e-6]*2+[comp[3]*1e-6]
 pred=json.load(open(src.with_suffix('.json')))['physics']
 print(tag,'V',round(calc(ze,ro)/1000,2),'h',round(h,2),'wall mm',round(thick,3),'fill',round(level,2),'com',round(zcm,2),'inertia',np.round(I,7))
 print('radii',np.round(ri[::4],2))
 return dict(tag=tag,source=str(src.relative_to('portable')),h=h*.001,width=float(w[:2].max()*.001),mass=mass,nominal_ml=ml,air_ml=gas,liquid_kg=drink,container_kg=round(mass-drink,6),band=band,tint=tint,yaw=yaw,wall_mm=thick,inner_z=(zi*.001).tolist(),inner_r=(ri*.001).tolist(),level=level*.001,com=[0.,0.,zcm*.001],inertia=I,friction_static=pred['static_friction'],friction_dynamic=pred['dynamic_friction'],restitution=pred['restitution'],original_kg=pred['authored_mass_kg'])
if __name__=='__main__':
 out=Path('portable/yam108');out.mkdir(exist_ok=True)
 d={tag:compute(tag) for tag in cfg}
 (out/'profiles4.json').write_text(json.dumps(d,indent=1))

