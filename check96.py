"""Revalidate the deployed OpenNero YAM108 stage on the training host."""
import csv, hashlib, json, os, sys, time, socket
from pathlib import Path
import numpy as np
from pxr import Usd, UsdPhysics as U, UsdGeom as G
home=Path(__file__).resolve().parent
work=home/'work'
os.chdir(work)
assert __debug__ and len(sys.argv)==2
out=home/'checks'/sys.argv[1]
out.mkdir(exist_ok=True,parents=True)
index=json.loads((home/'yam_index.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(index)==199
for path,digest in index.items():
 if path.startswith(('portable/','open_nero/','teleop/','sim/')) or path.endswith('.py') or path=='stock36.csv':
  assert sha(path)==digest,path
stage='portable/hybrid/yam108.usda'
assert sha(stage)=='6b12e864d1b76528bfc19370d42c578031865af4e1f50ea9af1906ef8682dfc9'
assert sha('portable/yam108/manifest.json')=='de563745d58836320428db6dbd058f90ab02ab6dc16f4863ce5712d663919b6e'
audit=json.load(open('audit36.json'))
assert audit['collision_shapes']==1050 and audit['dynamic_liquids']==57 and audit['orientation_samples']==209 and audit['max_volume_relative_error']<.002
s=Usd.Stage.Open(stage)
assert not s.GetCompositionErrors() and G.GetStageMetersPerUnit(s)==1 and G.GetStageUpAxis(s)=='Z'
P=s.GetPrimAtPath
stock=json.load(open('portable/yam108/manifest.json'))['items']
rows=list(csv.reader(open('stock36.csv',encoding='utf-8-sig')))[1:]
assert len(rows)==36 and len(stock)==108 and len({x['sku'] for x in stock})==36
assert {(x['level'],x['col'],x['depth']) for x in stock}=={(i,j,k) for i in range(3) for j in range(12) for k in range(3)}
def mu(p):
 mat=p.GetRelationship('material:binding:physics').GetTargets()
 assert len(mat)==1,p.GetPath()
 m=U.MaterialAPI(P(mat[0]))
 a,b=m.GetStaticFrictionAttr().Get(),m.GetDynamicFrictionAttr().Get()
 assert 0<b<=a
 return np.array([a,b])
assert U.CollisionAPI(P('/World/Rack')).GetCollisionEnabledAttr().Get()
deck=mu(P('/World/Rack'))
mb=[]
for i,o in enumerate(stock):
 p=P('/World/Stock/sku_%03d'%i)
 assert o['id']==i and o['group']==i//3 and o['sku']==stock[i-i%3]['sku']
 assert U.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() and not U.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
 mass=U.MassAPI(p)
 row=rows[i//3]
 assert abs(mass.GetMassAttr().Get()-float(row[9])*.001)<1e-5
 assert np.allclose(mass.GetDiagonalInertiaAttr().Get(),o['inertia'],rtol=1.e-5,atol=1e-8) and np.min(o['inertia'])>0
 assert np.allclose(mass.GetCenterOfMassAttr().Get(),o['com'],atol=1e-6)
 hits=[t for t in Usd.PrimRange(p) if t.HasAPI(U.CollisionAPI)]
 assert len(hits)==int(row[15]) and all(U.CollisionAPI(t).GetCollisionEnabledAttr().Get() for t in hits)
 for t in hits:
  pair=(mu(t)+deck)/2
  assert np.allclose(pair,np.array(row[13:15],float),atol=1.e-5),(str(t.GetPath()),pair,row[13:15])
 mb.append(dict(id=i,name=row[2],mass=o['mass'],friction=pair.tolist(),colliders=len(hits)))
rb='/World/dual_nero/'
assert P(rb+'cart').HasAPI(U.ArticulationRootAPI)
assert np.allclose([P(rb+'lift').GetAttribute('physics:'+k+'Limit').Get() for k in ('lower','upper')],[0,.8])
bodies=[str(p.GetPath()).split('/')[3] for p in Usd.PrimRange(P(rb[:-1]),Usd.TraverseInstanceProxies()) if p.HasAPI(U.CollisionAPI) and U.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
assert all(k in bodies for k in ['cart','mast','slide']+['wheel'+str(i) for i in range(4)])
forces=[]
for side in ('left','right'):
 for i in range(1,8):
  assert side+'_link'+str(i) in bodies and P(rb+'joints/'+side+'_joint'+str(i)).IsA(U.RevoluteJoint)
 for i in (1,2):
  assert side+'_gripper_link'+str(i) in bodies
  forces.append(P(rb+'joints/'+side+'_gripper_joint'+str(i)).GetAttribute('drive:linear:physics:maxForce').Get())
assert all(0<f<=50 for f in forces)
result=dict(host=socket.gethostname(),time=time.time(),stage=sha(stage),index=sha(home/'yam_index.json'),sku=36,count=108,robot_colliders=len(bodies),arm_dofs=14,lift_m=.8,finger_N=forces,kg=sum(t['mass'] for t in mb),products=mb)
(out/'model.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print({k:v for k,v in result.items() if k!='products'},flush=True)
