import ast,collections
from scipy.spatial.transform import Rotation as R
from xml.etree import ElementTree as ET
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(x,allow_nan=False,indent=1));tmp.replace(p)
def log(name,x):
 with (run/name).open('a') as f:f.write(json.dumps(x,allow_nan=False)+'\n')
def init_check():
 assert sha(work/'sim/asset_spec.py')=='e70193b90eab8d313027d91c40bfd4f19e3e4cc7869d299daa5bb86451400906'
 assert sha(here/'skill96_ref.py')=='eec1841cc37f063866850aa52d741ca187b5e44944eddc48329dc48169f216df'
 assert sha(here/'skill_path96_ref.py')=='c9dec4102698534d14a04fe418153e09a3c44e618b1448ebf8cb916312e4bd87'
 def function(which,name):
  return ast.dump(next(x for x in ast.walk(ast.parse((which).read_text())) if isinstance(x,ast.FunctionDef) and x.name==name),include_attributes=False)
 assert function(home/'learn96.py','reset_robot')==function(here/'skill96_ref.py','reset_robot')
 assert function(home/'learn96.py','target')==function(here/'skill96_ref.py','target')
 armxyz=[]
 urdf=ET.parse(work/'open_nero/open_nero_description/urdf/dual_nero_isaac.urdf')
 for side in ['left','right']:
  a=urdf.find('joint[@name="'+side+'_arm_joint"]/origin')
  armxyz.append(np.fromstring(a.get('xyz'),sep=' ')+[BASE_X-.491,-DY,-.18])
 assert BASE_X==-.017 and DY==.355
 return np.asarray(armxyz)
mount_ref=init_check()
lsense=[links.index(j) for j in ref['links']]
lmount=[links.index(j+'_arm_base') for j in ['left','right']]
def config(ks):
 sel=[items[k*3] for k in ks]
 return np.array([o['xyz'][1] for o in sel]),np.array([o['level']*.4 for o in sel])
def posecheck(ks,rt,targets):
 t=arr(arm.get_link_transforms());t[:,:,:3]-=offsets[:,None,:]
 a=arr(arm.get_root_transforms());act=arr(arm.get_dof_positions())
 origins=arr(start)[np.arange(N),np.array(ks)*3,:3]
 positions=t[:,lsense];positions[:,:,:3]-=origins[:,None]
 mounts=t[:,lmount,:3]-origins[:,None]
 refpose=np.stack([ref['positions'][int(k)]['links'] for k in ks])
 errors=np.linalg.norm(positions[:,:,:3]-refpose[:,:,:3],axis=2)
 ang=(R.from_quat(positions[:,:,[3,4,5,6]].reshape(-1,4))*R.from_quat(refpose[:,:,[4,5,6,3]].reshape(-1,4)).inv()).magnitude().reshape(N,-1)
 droot=np.linalg.norm(a[:,:3]-arr(rt)[:,:3],axis=1)
 dt=np.abs(act-arr(targets))
 rows=[]
 for e,k in enumerate(ks):
  rows.append(dict(sku=int(k),env=e,mount_mm=float(np.linalg.norm(mounts[e]-mount_ref,axis=1).max()*1000),
   link_mm=float(errors[e].max()*1000),angle_deg=float(np.rad2deg(ang[e].max())),
   base_mm=float(droot[e]*1000),lift_mm=float(dt[e,lift]*1000),q_rad=float(dt[e,ix].max()),
   origin=origins[e].tolist(),mounts=mounts[e].tolist(),relative=positions[e].tolist(),q16=mapper.from_dofs(act[e,ix]).tolist()))
 return rows
def validate():
 assert str(sim.get_device()).startswith('cuda') and s.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:enableGPUDynamics').Get()
 assert s.GetPrimAtPath('/World/Physics').GetAttribute('physxScene:broadphaseType').Get()=='GPU'
 assert np.isclose(sim.get_physics_dt(),1/240)
 rows=[]
 # Always compare against the fixed upright home, independently of the later knock direction.
 for j in range(0,36,N):
  ks=[k%36 for k in range(j,j+N)]
  rt,targets=setarm(*config(ks))
  sim.step(steps=144)
  rows.extend(posecheck(ks,rt,targets))
  print('POSE',j,{k:max(r[k] for r in rows) for k in ('mount_mm','link_mm','angle_deg','base_mm','lift_mm','q_rad')},flush=True)
 a=arr(start);base=np.array([o['xyz'] for o in items])
 assert np.max(abs(a[:,:,:2]-base[None,:,:2]))<.003
 b=arr(stock())
 stat=dict(host=os.uname().nodename,N=N,card=card,gpu=torch.cuda.get_device_name(),stage=sha(source),mount_xyz=mount_ref.tolist(),positions=rows,quat='xyzw',links=ref['links'],drift_mm=float(np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1).max()*1000))
 dump(run/('pose%s.json'%os.environ['WORKER']),stat)
 assert stat['drift_mm']<3 and len(set(o['sku'] for o in rows))==36
 assert all(max(r['link_mm'],r['mount_mm'],r['base_mm'],r['lift_mm'])<1 and r['angle_deg']<.5 and r['q_rad']<np.radians(.5) for r in rows)
 print('POSE_PASS',card,N,'time',time.time()-t0,flush=True)
validate()
exec(compile((here/'camera.py').read_text(),str(here/'camera.py'),'exec'),globals())
