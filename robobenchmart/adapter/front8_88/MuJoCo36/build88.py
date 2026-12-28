from pathlib import Path
import numpy as np, sys, json, hashlib, io, contextlib, csv
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
root=Path.cwd()
sys.path.insert(0,str(next((root/'reference96/runs_96').glob('visibleBandsCherrySodaCan96.*'))))
import profile_collision as pc, trimesh
from bottle_base_probe import geometry,points
from sapien import physx as px
def read(f):return json.loads(Path(f).read_bytes())
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def hulls(sku,receipt):
    source=root/'scene/bottles'/(sku+'.glb')
    cuts=None
    mat=px.PhysxMaterial(.5,.5,.0)
    if sku in pc.SECTIONS:
        fname,cuts=pc.SECTIONS[sku]
        if sku!='GenericRedWineBottle':
            source=root/'reference96/shelf_recovery_assets_v01/RoboBenchMart/assets/preprocessed'/fname
        v=points(px.PhysxCollisionShapeConvexMesh(str(source),np.ones(3),mat))
        assert len(v)==receipt['before']['count'],(sku,len(v),receipt['before']['count'])
        if geometry(v)['bottom_tilt_deg']>.01:
            v[v[:,2]<=v[:,2].min()+.0017,2]=v[:,2].min()
            v=points(px.PhysxCollisionShapeConvexMesh(v,np.ones(3),mat))
    mesh=trimesh.load(source,force='scene').to_mesh()
    parts=pc.section_mesh(mesh,cuts,v) if cuts else pc.split_rings(mesh.vertices)
    cloud=[points(px.PhysxCollisionShapeConvexMesh(p,np.ones(3),mat)) for p in parts]
    g=geometry(np.vstack(cloud))
    assert len(cloud)==receipt['compound_parts'] and g==receipt['after'],(sku,g,receipt['after'])
    return cloud
def basis(yaw):
    return R.from_euler('z',yaw).as_matrix()
def frame(slot,cloud,err):
    # slot = actor in torso, orientation of torso in shelf follows dataset station.
    rotation=basis(np.pi/2+err[2])
    world=rotation@slot[:3,:3]
    shelf=basis(yaw_shelf)
    v=cloud@world.T@shelf.T
    z=v[:,2].min()
    xy=v[v[:,2]<=z+.003,:2]
    assert len(xy)>=3
    # Reproduce the original world-axis bottom bounding box in the shelf frame.
    off=shelf.T@np.r_[(xy.min(0)+xy.max(0))/2,z]
    t=np.eye(4)
    t[:3,:3]=rotation
    t[:3,3]=-rotation@slot[:3,3]-off
    return t
import mujoco as mj
stations=read('aligned_stations.json')['poses']
qbase=stations[0]['profile']['base_world_quaternion_wxyz']
yaw_shelf=R.from_quat(np.roll(qbase,-1)).as_euler('xyz')[2]-np.pi/2
ref=Path('episode-000-agl3qvy9')
assert digest(ref/'ep_000.npz')=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
old=np.load(ref/'ep_000.npz')
job0=read(ref/'station.json')
rec=read(ref/'vision/base_readback.json')['models']
actor0=job0['job']['actor']
cloud0=np.vstack(hulls('CocaColaPETProxy',rec[actor0]))
tref=frame(old['slot_in_arm'][0],cloud0,job0['errors'])
urdf=ET.parse(ref/'vision/fetch_basket_lift800.urdf')
names=job0['lock']['arm_joints']+['gripper_axis']
def parse_arm(urdf):
    joints=[urdf.find("joint[@name='%s']"%n) for n in names]
    return [(j.find('child').get('link'),j.find('origin').get('xyz'),j.find('origin').get('rpy'),j.find('axis').get('xyz')) for j in joints]
arm=parse_arm(urdf)
def vec(x):return np.fromstring(x,sep=' ')
def line(x):return ' '.join(map(str,x))
def quat(rpy):return line(np.roll(R.from_euler('xyz',vec(rpy)).as_quat(),1))
def make_arm():
    xml=ET.Element('mujoco',model='bottle_centred_Fetch')
    ET.SubElement(xml,'compiler',angle='radian')
    base=ET.SubElement(ET.SubElement(xml,'worldbody'),'body',name='torso_lift_link')
    for i,(name,xyz,rpy,axis) in enumerate(arm):
        base=ET.SubElement(base,'body',name=name,pos=xyz,quat=quat(rpy))
        if i<7:
            ET.SubElement(base,'joint',name=names[i],type='hinge',axis=axis)
            inertia=urdf.find("link[@name='%s']/inertial"%name)
            mat=inertia.find('inertia')
            ET.SubElement(base,'inertial',pos=inertia.find('origin').get('xyz'),mass=inertia.find('mass').get('value'),fullinertia=line([mat.get(k) for k in ['ixx','iyy','izz','ixy','ixz','iyz']]))
    return xml
model=mj.MjModel.from_xml_string(ET.tostring(make_arm(),encoding='unicode'))
data=mj.MjData(model)
def fk(state,t):
    pos=[]
    for row in state:
        data.qpos[:]=row[:7]
        mj.mj_kinematics(model,data)
        pos.append(data.xpos[2:].copy())
    return np.array(pos)@t[:3,:3].T+t[:3,3]
refpos=fk(old['state'],tref)
orig=old['action'][:266].copy()
sys.path.insert(0,str(root/'code.gFIAMjOb'))
from lift_path import generate
with contextlib.redirect_stdout(io.StringIO()):lift=generate(root,orig)
assert hashlib.sha256(lift[86:265].tobytes()).hexdigest()=='9083357a5140bcd23d335b06dcd7994d9eb9d341e035856d5accce80da289aa3'
def dist(a,b):return np.linalg.norm(a-b,axis=-1)*1000
def first(a):return int(np.flatnonzero(a)[0]) if np.any(a) else ''
def audit(ver,i,cloud,actor):
    f=root/ver/('%02d'%i)
    j=read(f/'station.json')
    assert j['errors']==job0['errors'] and j['job']['actor']==actor and j['job']['row']==1
    assert parse_arm(ET.parse(f/'vision/fetch_basket_lift800.urdf'))==arm
    assert read(f/'vision/base_readback.json')['models'][actor]==rec[actor]
    assert read(f/'vision/row_gap3.json')['counts']==[36]*3
    assert digest(f/'vision/scene/shelf_metal_lateral_gap2.glb')==shelfhash
    with np.load(f/'initial.npz') as d:
        t=frame(d['slot_in_arm'],cloud,j['errors'])
        init=d['state']
    with np.load(f/'movie.npz') as m:
        state,act,ph,h,c=[m[k] for k in ['state','action','phase','held','clearance']]
    n=len(state)
    assert np.isfinite(state).all() and np.array_equal(init,state[0])
    assert np.array_equal(act,(orig if ver=='bottomC' else lift)[:n])
    assert np.array_equal(ph,old['phase'][:n])
    pos=fk(state,t)
    errs=dist(pos,refpos[:n])
    deg=np.rad2deg(abs(state[:,:7]-old['state'][:n,:7])).max(axis=1)
    jaw=1000*abs(state[:,7]-old['state'][:n,7])
    assert n<=266 and len(c)==len(h)
    out=dict(sku=actor.split(':')[0].split('.')[-1],version=ver,level=stations[i]['level'],column=stations[i]['column'],frames=n,events=len(h),q0_deg=deg[0],jaw0_mm=jaw[0],initial_mm=max(errs[0]),start86_mm='',q86_deg='',fk_check_mm='',hold209='',end265_mm='',q265_deg='',clearance_mm='',offset='',base_drift_mm='',lift_drift_mm='',max_arm_mm=errs[:,:7].max(),max_grip_mm=errs[:,7].max(),max_deg=deg.max(),max_jaw_mm=jaw.max(),first_gt1mm=first(errs.max(axis=1)>1),first_gt05deg=first(deg>.5),first_changed_cmd=first((act!=orig[:n]).any(axis=1)),cmd_match_plan=1,result='',depth_mm='')
    profile=profiles[stations[i]['case']]
    assert profile['trace_sha256']==j['lock']['trace_sha256']
    out.update(archive_q0_deg=np.rad2deg(abs(init[:7]-profile['measured_arm_rad'])).max(),
               archive_jaw0_mm=1000*abs(init[7]-profile['measured_jaw_m']),
               mount_diff_mm=dist(t[:3,3],tref[:3,3]),converged_by='',prelift_max_mm='',prelift_max_deg='')
    if n>86:
        bad=np.flatnonzero((errs[:87].max(axis=1)>1)|(deg[:87]>.5))
        out.update(converged_by=int(bad[-1]+1) if len(bad) else 0,prelift_max_mm=errs[86:209].max(),prelift_max_deg=deg[86:209].max())
        s=read(f/'start.json')
        assert s['actor']==actor and np.allclose(state[86,:7],s['start_q'],atol=1e-7,rtol=0)
        links=np.stack([np.array(s['links'][k])[:3,3] for k,*_ in arm])
        out.update(start86_mm=max(dist(links,refpos[86])),q86_deg=deg[86],fk_check_mm=max(dist(links,pos[86])))
        assert out['fk_check_mm']<.1
    if n>=209:
        assert np.all(h[203:]) and len(h)==n
        out.update(hold209=1)
    if (f/'pass.json').exists():
        p=read(f/'pass.json')
        assert n==266 and p==read(f/'measured.json') and np.all(c[-7:]>=.017) and p['offset']<=.1
        assert max(deg[86],deg[265])<=.5 and max(p['base'],p['lift'])<=.001
        assert abs(c[-1]-p['clearance'])<1e-7 and np.array_equal(p['end_q'],state[-1,:7])
        out.update(result='handoff',end265_mm=max(errs[-1]),q265_deg=deg[-1],clearance_mm=1000*c[-1],offset=p['offset'],base_drift_mm=p['base']*1000,lift_drift_mm=p['lift']*1000)
    else:
        import ast
        msg=f.with_suffix('.log').read_text().splitlines()[-1]
        if 'target_neighbor' in msg:
            assert n==1 and not len(h)
            out['result']='neighbor'
        else:
            assert 'increasing collision' in msg and 'mixed_shelf' in msg
            problem=ast.literal_eval(msg[msg.index('{'):])
            out.update(result='shelf_guard_'+str(n),depth_mm=problem['depth']*1000)
    for idx,(name,*_) in enumerate(arm):
        out[name+'_0_mm']=errs[0,idx]
        out[name+'_peak_mm']=errs[:,idx].max()
    return out
profiles=read('reference96/recovery_v01/shelf_calibration.json')['profiles']
shelfhash=digest('scene/shelf_metal_lateral_gap2.glb')
import tempfile, shutil, zipfile
out=Path(tempfile.mkdtemp(dir=root,prefix="mjcf36_"))
print(out.name,flush=True)
(out/'assets').mkdir()
(out/'plays').mkdir()
tree=make_arm()
tree.set('model','Fetch - 36 SKU kinematic study')
tree.find('compiler').set('meshdir','assets')
tree.find('compiler').set('balanceinertia','true')
tree.find('compiler').set('inertiafromgeom','false')
asset=ET.SubElement(tree,'asset')
world=tree.find('worldbody')
ET.SubElement(tree,'statistic',center="0 -0.4 0.98",extent="3")
ET.SubElement(tree,'option',gravity='0 0 0',timestep='.002')
ET.SubElement(world,'light',pos='0 -1 3',dir='0 0.3 -1',diffuse='.65 .65 .65')
ET.SubElement(world,'geom',name='ground',type='plane',size='3 3 .1',rgba='.21 .26 .32 1',contype='0',conaffinity='0')
def addmesh(name,m):
    m.export(str(out/'assets'/(name+'.stl')))
    ET.SubElement(asset,'mesh',name=name,file=name+'.stl',inertia='shell')
m=trimesh.load('scene/shelf_metal_lateral_gap2.glb',force='scene').to_mesh()
addmesh('shelf',m)
ET.SubElement(world,'geom',name='shelf_visual',type='mesh',mesh='shelf',rgba='.63 .68 .76 1',contype='0',conaffinity='0')
tops=[]
for sign in (-1,1):
    a=m.triangles[(m.face_normals[:,2]*sign>.99)&(m.area_faces>.10)]
    assert len(a)==10
    aa=np.array(sorted(a,key=lambda x:x[:,2].mean())).reshape(5,-1,3)
    tops.append(aa)
for i,(lo,hi) in enumerate(zip(*tops)):
    p,q=lo.min(0),hi.max(0)
    ET.SubElement(world,'geom',name='deck_'+str(i),type='box',pos=line((p+q)/2),size=line((q-p)/2),rgba='0 0 0 0',contype='2',conaffinity='1')
robot=ET.parse('liftD/00/vision/fetch_basket_lift800.urdf')
base=world.find('body')
for side in ['l','r']:
    finger=side+'_gripper_finger'
    j=robot.find("joint[@name='%s_joint']"%finger)
    node=ET.SubElement(base.find(".//body[@name='gripper_link']"),'body',name=finger+'_link',pos=j.find('origin').get('xyz'))
    ET.SubElement(node,'joint',type='slide',axis=j.find('axis').get('xyz'),name=finger+'_joint',range='0 .05')
for idx,node in enumerate(base.iter('body')):
    name=node.get('name')
    link=robot.find("link[@name='%s']"%name)
    if node.find('inertial') is None:
        inertia=link.find('inertial')
        mat=inertia.find('inertia')
        ET.SubElement(node,'inertial',pos=inertia.find('origin').get('xyz'),mass=inertia.find('mass').get('value'),fullinertia=line([mat.get(k) for k in ['ixx','iyy','izz','ixy','ixz','iyz']]))
    col,=link.findall('collision')
    addmesh(name,trimesh.load(col.find('geometry/mesh').get('filename'),force='mesh'))
    ET.SubElement(node,'geom',name='arm_'+name,type='mesh',mesh=name,pos=col.find('origin').get('xyz'),quat=quat(col.find('origin').get('rpy')),contype='1',conaffinity='6',rgba='.18 .28 .42 1' if idx%2==0 else '.84 .9 .97 1')
g=read('scene/pick_to_basket_1_c018431d_5_mixed_shelf.json')['graph']
gap=read('row_gap3.json')['rows']
assert len(g)==108
palette=['.83 .14 .14 1','.16 .65 .44 1','.16 .44 .82 1','.78 .64 .23 1','.36 .78 .86 1','.75 .42 .2 1']
feet=[]
keys=[]
for i in range(36):
    f=root/'liftD'/('%02d'%i)
    actor=read(f/'station.json')['job']['actor']
    sku=actor.split(':')[0].split('.')[-1]
    parts=hulls(sku,rec[actor])
    xyz=np.vstack(parts)
    keys.append(sku)
    for k,h in enumerate(parts):
        name=sku+'_'+str(k)
        ET.SubElement(asset,'mesh',name=name,vertex=line(h.ravel()))
    for ix in range(3):
        _,name,obj=g[i*3+ix]
        assert actor[:-1]+str(ix)=='[ENV#0]_'+name
        M=np.array(obj['matrix'])
        M[:3,3]+=np.array(gap['[ENV#0]_'+name]['shift_mm'])*.001
        if ix==0:
            slot=np.load(f/'initial.npz')['slot_in_arm']
            M[:3,:3]=R.from_matrix(basis(np.pi/2+job0['errors'][2])@slot[:3,:3]).as_matrix()
        v=xyz@M[:3,:3].T
        z=v[:,2].min()
        M[2,3]=tops[1][stations[i]['level']-1,:,2].mean()-z
        if ix==0:
            xy=(v[v[:,2]<=z+.003]@basis(yaw_shelf).T)[:,:2]
            feet.append(M[:3,3]+basis(yaw_shelf).T@np.r_[(xy.min(0)+xy.max(0))/2,z])
        objbody=ET.SubElement(world,'body',name='%02d_%d_'%(i,ix)+sku,pos=line(M[:3,3]),quat=line(np.roll(R.from_matrix(M[:3,:3]).as_quat(),1)))
        for k in range(len(parts)):
            ET.SubElement(objbody,'geom',name='sku_%02d_%d_%d'%(i,ix,k),type='mesh',mesh=sku+'_'+str(k),contype='4',conaffinity='1',rgba=palette[(i+i//12)%len(palette)])
base.set('pos',line(feet[0]+tref[:3,3]))
base.set('quat',line(np.roll(R.from_matrix(tref[:3,:3]).as_quat(),1)))
ET.SubElement(ET.SubElement(tree,'keyframe'),'key',name='start',qpos=line(np.r_[old['state'][0],old['state'][0,-1]]))
ET.indent(tree)
ET.ElementTree(tree).write(out/'shelf.xml',encoding='utf-8')
sim=mj.MjModel.from_xml_path(str(out/'shelf.xml'))
print(sim.ngeom,sim.nbody,sim.nq,flush=True)
assert sim.nq==9 and sim.nbody==120
np.savez_compressed(out/'reference.npz',state=old['state'],action=old['action'],feet=feet,sku=keys,mount=tref,refpos=refpos)
for i,sku in enumerate(keys):
    f=root/'liftD'/('%02d'%i)
    actor=read(f/'station.json')['job']['actor']
    cloud=np.vstack(hulls(sku,rec[actor]))
    for ver in ['bottomC','liftD']:
        g=root/ver/('%02d'%i)
        mount=frame(np.load(g/'initial.npz')['slot_in_arm'],cloud,job0['errors'])
        with np.load(g/'movie.npz') as d:
            np.savez_compressed(out/'plays'/('%s_%02d.npz'%(ver,i)),mount=mount,**{k:d[k] for k in ['state','action','phase','held','clearance']})

shutil.copyfile(Path(__file__).with_name('play.py'),out/'play.py')
