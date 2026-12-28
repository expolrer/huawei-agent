from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as E,trimesh
from scipy.spatial.transform import Rotation
import mujoco as mj
P=json.load(open('physics.json'))
ref=np.load('reference.npz')
U=E.parse('robot.urdf')
def fmt(x):return ' '.join('%.12g'%t for t in np.asarray(x).flatten())
def quat(a):return fmt(np.roll(Rotation.from_euler('xyz',np.fromstring(a,sep=' ')).as_quat(),1))
def el(n,tag,**kw):return E.SubElement(n,tag,**{k:str(v) for k,v in kw.items()})
xml=E.Element('mujoco',model='Full shelf Fetch | dynamic replay')
el(xml,'compiler',angle='radian',inertiafromgeom='false',autolimits='true')
opt=el(xml,'option',gravity=fmt(P['gravity']),integrator='implicitfast',timestep='.002',cone='elliptic',impratio='5',iterations='24',tolerance='1e-8',solver='Newton',jacobian='sparse')
el(opt,'flag',sleep='enable',multiccd='enable')
el(xml,'size',memory='80M')
el(xml,'statistic',extent='3.25',center='0 -.4 .98')
vis=el(xml,'visual')
el(vis,'global',offwidth='1280',offheight='720',azimuth='125',elevation='-15')
el(vis,'quality',offsamples='2',shadowsize='1024')
el(vis,'map',znear='.005',zfar='8')
el(vis,'headlight',ambient='.42 .42 .45',diffuse='.49 .49 .48',specular='.12 .12 .12')
a=el(xml,'asset')
w=el(xml,'worldbody')
ct=el(xml,'contact')
eq=el(xml,'equality')
act=el(xml,'actuator')
el(a,'texture',type='skybox',builtin='gradient',rgb1='.23 .32 .44',rgb2='.54 .63 .74',width='256',height='1536')
el(w,'light',pos='-1 -2 3.8',dir='.2 .5 -1',diffuse='.52 .50 .46',specular='.16 .16 .14',castshadow='true')
el(w,'geom',name='floor',type='plane',size='4 4 .1',rgba='.23 .27 .32 1',contype='8',conaffinity='4',friction='.3 0 0')
def mesh(n,v):
    el(a,'mesh',name=n,vertex=fmt(v),inertia='shell',maxhullvert=max(64,len(v)))
def geom(body,n,color,kind,mu,**kw):
    # Bits robot=1 fixture=2 product=4 floor=8. Mobile base is a planar joint.
    mask={1:7,2:5,4:15}
    return el(body,'geom',name=n,rgba=color,contype=kind,conaffinity=mask[kind],friction=fmt([mu,0,0]),condim='3',solref='.006 1',solimp='.96 .995 .0006',**kw)
def mass(body,item):
    inertia=np.array(item['inertia'])
    if 2*inertia.max()>=inertia.sum():
        assert 'finger' in body.get('name')
        # Nearest realizable principal moments in Euclidean distance, preserving axes.
        axes=np.where(inertia==inertia.max(),1.,-1.)
        inertia-=axes*(inertia@axes+1e-9)/3
    el(body,'inertial',pos=fmt(item['cm'][0]),quat=fmt(item['cm'][1]),mass=item['mass'],diaginertia=fmt(inertia))
s=P['shelf']['shapes'][0]
shelf=trimesh.Trimesh(s['v'],np.reshape(s['tri'],(-1,3)))
shelf.export('shelf.stl')
el(a,'mesh',name='rack',file='shelf.stl',inertia='shell')
el(w,'geom',name='rack_visual',type='mesh',mesh='rack',contype=0,conaffinity=0,rgba='.59 .66 .74 1',group=2)
parts=shelf.split(only_watertight=False)
for i,t in enumerate(sorted(parts,key=lambda v:-v.area)):
    name='rack_%03d'%i
    v=t.vertices
    center=t.bounds.mean(axis=0)
    if len(v)==8 and t.is_watertight and np.allclose(abs(v-center),t.extents*.5,atol=2e-7):
        kwargs=dict(type='box',size=fmt(t.extents*.5))
    else:
        v=v-center
        if np.linalg.matrix_rank(v-v.mean(0),tol=1e-6)<3:
            normal=t.face_normals[0]
            v=np.vstack([v,v-normal*.00002])
        mesh(name,v)
        kwargs=dict(type='mesh',mesh=name)
    geom(w,name,'0 0 0 0',2,s['mu'][1],group=3,pos=fmt(center),**kwargs)
print('shelf',len(parts))
def addjoint(body,j):
    n=j.get('name')
    b=P['joints'][n]
    l=j.find('limit')
    kwargs={'ref':'-2'} if n=='root_y_axis_joint' else {}
    if l is not None and 'lower' in l.attrib:kwargs['range']=l.get('lower')+' '+l.get('upper')
    el(body,'joint',name=n,type='slide' if j.get('type')=='prismatic' else 'hinge',axis=j.find('axis').get('xyz'),frictionloss=b['friction'],**kwargs)
    force=min(50,b['force_limit']) if 'finger' in n else b['force_limit']
    if n.startswith('root_') or n=='torso_lift_joint':
        el(eq,'joint',joint1=n,name='park_'+n,polycoef='0 0 0 0 0',solref='.004 1',solimp='.9999 .9999 .0001')
    if n.startswith('root_'):
        el(act,'velocity',name=n,joint=n,kv=b['damping'],forcerange=fmt([-force,force]))
    else:
        el(act,'position',name=n,joint=n,kp=b['stiffness'],kv=b['damping'],forcerange=fmt([-force,force]))
def robot(parent,n,j=None):
    kw=dict(name=n,gravcomp=1)
    if j is not None and j.find('origin') is not None:
        orig=j.find('origin')
        kw.update(pos=orig.get('xyz','0 0 0'),quat=quat(orig.get('rpy','0 0 0')))
    body=el(parent,'body',**kw)
    obj=P['robot'][n]
    if n=='base_link':body.set('pos','0 -2 0')
    mass(body,obj)
    if n=='base_link':
        for rootj in U.findall('joint')[:3]:addjoint(body,rootj)
    elif j.get('type')!='fixed':addjoint(body,j)
    for k,sh in enumerate(obj['shapes']):
        nm=n+'_'+str(k);mesh(nm,sh['v'])
        color='.84 .89 .94 1'
        if any(x in n for x in ['wheel','laser','forearm','torso_fixed','bellows','wrist_roll','shoulder_pan','base_link','head_pan']):color='.17 .24 .32 1'
        if 'finger' in n:color='.09 .13 .17 1'
        if 'basket' in n:color='.17 .52 .62 1'
        geom(body,nm,color,1,sh['mu'][1],type='mesh',mesh=nm,group=1)
    for child in U.findall('joint'):
        if child.find('parent').get('link')==n:robot(body,child.find('child').get('link'),child)
robot(w,'base_link')
for v,u in [('bellows_link2','base_link'),('bellows_link2','torso_fixed_link'),('torso_fixed_link','torso_lift_link')]:
    el(ct,'exclude',body1=v,body2=u)
palette=['b72735','1d9c6e','214cad','8fbc35','27aec5','4991c9','d8af5b','ad743b','ac2852','764dab','293546','f97a59','598733','b82239','e7820d','599d66','b88439','dab62b','413835','ad7551','c84456','38ac94','f99414','9aae2e','6c2348','be432d','ad641e','e8b75a','78a049','b2b954','e5c952','a2567c','c3ccce','d88551','3d7eb6','b8e3eb']
for index,(nm,pro) in enumerate(P['products'].items()):
    i,k=divmod(index,3)
    sku=ref['sku'][i]
    assert sku in nm and int(nm[-1])==k
    name='sku_%02d_%d'%(i,k)
    body=el(w,'body',name=name,pos=fmt(pro['pose'][0]),quat=fmt(pro['pose'][1]))
    el(body,'freejoint',name='free_'+name)
    mass(body,pro)
    for j,sh in enumerate(pro['shapes']):
        gname=name+'_'+str(j)
        meshname=sku+'_'+str(j)
        if k==0:mesh(meshname,sh['v'])
        else:assert sh['v']==list(P['products'].values())[i*3]['shapes'][j]['v']
        col=np.array(list(bytes.fromhex(palette[i])))/255
        if j==len(pro['shapes'])-1 and len(pro['shapes'])>=4:col=col*.68
        geom(body,gname,fmt([*col,1]),4,sh['mu'][1],type='mesh',mesh=meshname)
for finger in ['l_gripper_finger_link','r_gripper_finger_link']:
    mat=P['robot'][finger]['shapes'][0]
    for geo in w.iter('geom'):
        n=geo.get('name')
        if n.startswith('sku_'):
            mu=(mat['mu'][1]+float(geo.get('friction').split()[0]))/2
            el(ct,'pair',geom1=finger+'_0',geom2=n,condim=4,friction=fmt([mu,mu,mu*mat['patch'],0,0]),solref='.006 1',solimp='.96 .995 .0006')
E.indent(xml)
E.ElementTree(xml).write('dynamic.xml',encoding='utf-8')
m=mj.MjModel.from_xml_path('dynamic.xml')
assert m.nq==15+108*7
print('model',m.nbody,m.ngeom,m.nu,m.nq)
print([m.joint(i).name for i in range(15)])
