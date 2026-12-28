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
rows=[]
for i in range(36):
    actor=read('liftD/%02d/station.json'%i)['job']['actor']
    cloud=np.vstack(hulls(actor.split(':')[0].split('.')[-1],rec[actor]))
    for ver in ['bottomC','liftD']:
        rows.append(audit(ver,i,cloud,actor))
assert len(set(x['sku'] for x in rows))==36
w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
w.writeheader()
for row in rows:w.writerow({k:round(float(v),7) if isinstance(v,(np.floating,float)) else v for k,v in row.items()})
