import json,os,sys,shutil
from pathlib import Path
import numpy as np
out=Path.cwd()
root=out.parent
vis=root/'liftD/00/vision'
rbm=root/'reference96/shelf_recovery_assets_v01/RoboBenchMart'
sys.path.insert(0,str(rbm))
os.environ.update(CONTACT_PROFILE='1',CONTACT_SECTIONS='1',CONTACT_ASSETS=str(rbm/'assets/preprocessed'),ROBOBENCHMART_ROOT=str(rbm))
if not (out/'vision').exists():shutil.copytree(vis,out/'vision')
vis=out/'vision'
os.chdir(rbm)
from dsynth.robots.ds_fetch import DSFetchBasket
import dsynth.envs, gymnasium as gym
from mani_skill.envs.scene import ManiSkillScene
ManiSkillScene.add_area_light_for_ray_tracing=lambda *a,**k:None
from mani_skill.envs.sapien_env import BaseEnv
BaseEnv._setup_sensors=lambda *a,**k:None
import probe_simulation as ps
from shelf_base_repair import install,prepare_rear_gap
from bottle_base_probe import points
from sapien import physx as px
def vals(x):return np.asarray(x).tolist()
def pose(p):return [vals(p.p),vals(p.q)]
def info(body):
    mat=[]
    for s in body.collision_shapes:
        a=s.physical_material
        shape=dict(kind=type(s).__name__,mu=[a.static_friction,a.dynamic_friction,a.restitution],group=s.get_collision_groups(),density=s.density,patch=s.patch_radius,offset=s.contact_offset,rest=s.rest_offset)
        if isinstance(s,px.PhysxCollisionShapeConvexMesh):shape['v']=vals(points(s))
        if isinstance(s,px.PhysxCollisionShapeTriangleMesh):
            shape['v']=vals(points(s));shape['tri']=vals(s.triangles)
        mat.append(shape)
    r=dict(shapes=mat)
    if hasattr(body,'mass'):r.update(mass=body.mass,cm=pose(body.cmass_local_pose),inertia=vals(body.inertia),damp=[body.linear_damping,body.angular_damping])
    return r
with ps.archived_lift(DSFetchBasket,vis/'fetch_basket_lift800.urdf'),install('recovery',vis):
    env=gym.make('PickToBasketContFantaEnv',robot_uids='ds_fetch_basket',config_dir_path=str(vis/'scene'),num_envs=1,control_mode='pd_joint_pos',sim_backend='cpu',render_backend='none',render_mode=None,obs_mode='none',parallel_in_single_scene=False)
    env.reset(seed=1,options={'reconfigure':True})
    b=env.unwrapped
    shelf=b.actors['fixtures']['shelves'][b.active_shelves[0][0]]
    products=b.actors['products']
    gap=prepare_rear_gap(shelf,products,vis/'scene/shelf_metal_lateral_gap2.glb')
    assert gap['counts']==[36]*3
    result=dict(sim_hz=b.sim_freq,control_hz=b.control_freq,gravity=vals(b.scene.px.get_config().gravity),shelf=info(shelf._objs[0].find_component_by_type(px.PhysxRigidStaticComponent)),products={},robot={},joints={})
    for name,a in products.items():
        r=info(a._objs[0].find_component_by_type(px.PhysxRigidDynamicComponent))
        r['pose']=pose(shelf.pose.sp.inv()*a.pose.sp)
        result['products'][name]=r
    for l in b.agent.robot.get_links():
        result['robot'][l.name]=info(l._objs[0])
    for j in b.agent.robot.get_active_joints():
        jj=j._objs[0]
        result['joints'][j.name]={k:float(getattr(jj,k)) for k in ['stiffness','damping','force_limit','friction'] if hasattr(jj,k)}
    print(b.agent.controller.controllers['arm'].config)
    print(result['joints'],len(products),result['sim_hz'])
    (out/'physics.json').write_text(json.dumps(result,allow_nan=False))
    env.close()
