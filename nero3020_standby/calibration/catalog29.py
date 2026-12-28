import hashlib,json,os
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
import trimesh
from radial_pose import RadialProfile
from scipy.ndimage import median_filter
from skill_path96 import fk,READY_Q16
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
index=json.load(open('yam_index.json'))
checked=[k for k in index if k.startswith(('portable/','open_nero/','teleop/','sim/')) or k.endswith('.py') or k=='stock36.csv']
assert len(checked)==146 and all(sha(Path('work')/k)==index[k] for k in checked)
stage='work/portable/hybrid/yam108.usda'
version=sha(stage)
assert version==json.load(open('checks/r01/passed.json'))['version']
s=Usd.Stage.Open(stage);w=UsdGeom.XformCache()
items=json.load(open('work/portable/yam108/manifest.json'))['items']
assert len(s.GetPrimAtPath('/World/Stock').GetChildren())==len(items)==108
q=json.load(open('work/out/station_r01/stations.json'))['positions']
assert len(q)==36 and max(z['link_m'] for z in q)<.003
out=Path('profiles');out.mkdir(exist_ok=True)
np.random.seed(3020)
for k in range(36):
 base=s.GetPrimAtPath('/World/Stock/sku_%03d'%(3*k))
 parts=[]
 for p in Usd.PrimRange(base):
  if not p.IsA(UsdGeom.Mesh) or p.HasAPI(UsdPhysics.CollisionAPI) or p.GetName().startswith(('Hull','Foot','Drink','Interface')) or 'collision' in p.GetName().lower():continue
  m=UsdGeom.Mesh(p);v=np.asarray(m.GetPointsAttr().Get())
  x=np.array(w.ComputeRelativeTransform(p,base)[0])
  v=v@x[:3,:3]+x[3,:3]
  f=np.array(m.GetFaceVertexIndicesAttr().Get());cnt=np.array(m.GetFaceVertexCountsAttr().Get())
  start=np.cumsum(cnt)-cnt
  if len(cnt)==0:continue
  faces=np.vstack([np.column_stack([f[j],f[j+a],f[j+a+1]]) for a in range(1,int(cnt.max())-1) if len(j:=start[cnt>a+1])])
  parts.append(trimesh.Trimesh(v,faces,process=False))
 assert parts,k
 obj=trimesh.util.concatenate(parts)
 lo,hi=np.array(items[3*k]['bounds']);sx,sy,h=hi-lo
 assert abs(obj.extents[2]-h)<.013,(k,obj.extents,h)
 p=np.vstack([obj.sample(52000),obj.vertices])
 p=p-(lo+hi)/2
 z=np.linspace(0,h,65);rr=[]
 for u in z:
  xy=p[np.abs(p[:,2]+h*.5-u)<h/70,:2]
  rr.append(np.quantile(np.linalg.norm(xy,axis=1),.97) if len(xy)>3 else np.nan)
 rr=np.array(rr);i=np.isfinite(rr)
 r=median_filter(np.interp(z,z[i],rr[i]),3)
 model=RadialProfile(z,r)
 np.savez_compressed(out/f'm{k:02}.npz',xyz=p[:52000].astype('f'),bounds=[lo,hi],z=z,r=r)
 print('PROFILE',k,len(parts),np.round(obj.extents*1000,2),flush=True)
Path('scene.json').write_text(json.dumps(dict(version=version,dependencies=len(checked),items=len(items),sku=36,station_count=len(q),max_error_mm=max(z['link_m'] for z in q)*1000,code={p:sha(p) for p in ('recovery.py','radial_pose.py','bidirectional_righting.py','skill_path96.py')}),indent=1))
print('DONE',version)