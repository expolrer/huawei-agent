"""Simulation-only coordinate docking. No SLAM or root resets after initial spawn."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from probe_disturbance import StationHold
from dataset_station import dataset_reset,as_array,STATION
from full_shelf_recipe_close96 import entity_names,scene_contacts,matrix

def heading(mat):return np.arctan2(mat[1,0],mat[0,0])
def wrap(x):return np.arctan2(np.sin(x),np.cos(x))
def dock_matrix(station):
    t=np.eye(4)
    t[:3,3]=station['base_world_xyz']
    t[:3,:3]=Rotation.from_quat(np.roll(station['base_world_quaternion_wxyz'],-1)).as_matrix()
    return t

class Drive:
    def __init__(self,env,profile,station,shelf,products,out,record=None):
        self.env=env.unwrapped
        self.frames=[]
        self.out=out
        self.record=record
        self.robot=self.env.agent.robot
        self.joints={j.name:j for j in self.robot.get_active_joints()}
        self.limits={n:as_array(self.joints[n].get_limits()).copy() for n in STATION}
        goal=dock_matrix(station)
        spawn=goal[:3,3]-.38*goal[:3,0]
        dataset_reset(env,dict(profile,lift_m=.39,base_world_xyz=spawn.tolist()))
        hold=StationHold(env)
        self.hold=hold
        self.head=np.asarray(profile['dataset_station_pose_joint_targets'][:2])
        self.cmd=hold.command.copy()
        self.cmd[8:10]=self.head
        self.fixture=set(entity_names(shelf))
        for obj in products.values():self.fixture.update(entity_names(obj))
        self.links={n for link in self.robot.get_links() for n in entity_names(link)}
        self.basket=entity_names(next(x for x in self.robot.get_links() if x.name=='basket'))
        self.delivered=set()
        self.phase='start'
        self.action_scale=3.14 if self.env.agent.controller.controllers['base'].config.normalize_action else 1.
        print('drive limits',self.limits,self.action_scale,flush=True)
    def save(self):
        self.out.write_text(json.dumps(self.frames))
    def tick(self,v=0.,w=0.):
        self.cmd[-2:]=[v,w/self.action_scale]
        def inspect():
            old()
            for pair in scene_contacts(self.env):
                names=set(pair)
                if names&self.links and names&self.fixture and not (names&self.basket and names&self.delivered):
                    raise RuntimeError('unexpected docking contact '+str(pair))
        old=self.env._after_simulation_step
        mode=self.env._obs_mode
        self.env._after_simulation_step=inspect
        self.env._obs_mode='none'
        try:self.env.step(self.cmd)
        finally:
            self.env._after_simulation_step=old
            self.env._obs_mode=mode
        pose=matrix(self.hold.base)
        q=self.hold.joints_now()
        self.frames.append(dict(stage=self.phase,xy=pose[:2,3].tolist(),yaw=float(heading(pose)),v=float(v),w=float(w),q=q.tolist()))
        if self.record:self.record(self.env,self.phase)
        if not np.isfinite(q).all() or max(abs(q[4:11]-self.cmd[:7]))>.025:raise RuntimeError('home tracking')
    def lock(self,names,closed):
        for name in names:
            joint=self.joints[name]
            q=self.hold.joints_now()[STATION.index(name)]
            limits=self.limits[name].copy()
            if closed:
                limits[0]=np.clip([q-.000001,q+.000001],*limits[0])
            joint.set_limits(limits)
    def approach(self,station):
        goal=dock_matrix(station)
        self.phase='base'
        self.lock(STATION[:3],False)
        for i in range(270):
            pose=matrix(self.hold.base)
            delta=goal[:2,3]-pose[:2,3]
            along,lateral=goal[:2,:2].T@delta
            yaw=wrap(heading(goal)-heading(pose))
            if abs(along)<.00008 and abs(yaw)<.00008:break
            v=np.clip(1.6*along,-.13,.13)
            w=np.clip(3*yaw+np.clip(8*lateral,-.04,.04)*min(1,abs(along)/.08),-.18,.18)
            self.tick(v,w)
        for _ in range(15):self.tick()
        pose=matrix(self.hold.base)
        print('dock',goal[:2,3]-pose[:2,3],heading(goal)-heading(pose),flush=True)
        if np.linalg.norm(goal[:2,3]-pose[:2,3])>.0004 or abs(wrap(heading(goal)-heading(pose)))>.00025:
            raise RuntimeError('dock outside calibration')
        self.lock(STATION[:3],True)
        self.lift(station['lift_m'])
    def lift(self,z):
        self.phase='lift'
        self.lock(STATION[3:],False)
        initial=self.hold.joints_now()[3]
        n=max(30,int(abs(z-initial)*250))
        for t in np.minimum(1,np.arange(1,n+41)/n):
            self.cmd[10]=initial+(z-initial)*(t**3*(10-15*t+6*t*t))
            self.tick()
        print('lift',self.hold.joints_now()[3],z)
        if abs(self.hold.joints_now()[3]-z)>.0003:raise RuntimeError('lift error')
        self.lock(STATION[3:],True)
