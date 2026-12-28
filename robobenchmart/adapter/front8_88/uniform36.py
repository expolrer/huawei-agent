import csv, hashlib, json, os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import full_shelf_visual_probe as probe
from shelf_base_repair import install
from probe_disturbance import StationHold
from dataset_station import dataset_reset
import collect_depth_grasp_pilot as pilot

root=Path(__file__).resolve().parent.parent
ref=root/'reference96'
assets=ref/'shelf_recovery_assets_v01'
published=ref/'data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work'
os.environ.update(CONTACT_PROFILE='1',CONTACT_SECTIONS='1',CONTACT_ASSETS=str(assets/'RoboBenchMart/assets/preprocessed'),
                  ROBOBENCHMART_ROOT=str(assets/'RoboBenchMart'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def trial(env,shelf,products,record,key,profile,*args,**kw):
    from transforms3d.quaternions import mat2quat
    from scipy.spatial.transform import Rotation
    import collect_fixed_arm as c, mplib, sapien, guards
    from frame_consistent_planner import FrameConsistentPlanner
    from unified_transport_math import safe_reference_targets
    pilot.mplib,pilot.sapien,pilot.mat2quat=mplib,sapien,mat2quat
    pilot.FrameConsistentPlanner=FrameConsistentPlanner
    pilot.safe_reference_targets=safe_reference_targets
    pilot.collect=c
    pilot.contact_depths=guards.contact_depths
    pilot.validate_contact_escape=guards.validate_contact_escape
    assert len(products)==108 and record['actor']==job['actor'] and env.unwrapped.control_freq==20
    gap,refgap=[json.loads((p/'row_gap3.json').read_bytes()) for p in (out,root)]
    assert gap['counts']==refgap['counts']==[36,36,36]
    assert gap['rows'].keys()==refgap['rows'].keys()
    for name,row in gap['rows'].items():
        assert row.keys()==refgap['rows'][name].keys()
        for k,v in row.items():
            np.testing.assert_allclose(v,refgap['rows'][name][k],rtol=0,atol=1e-9,equal_nan=False)
    for f in (root/'scene').rglob('*'):
        if f.is_file() and f.suffix!='.yaml':
            assert sha(f)==sha(out/f.relative_to(root)),f
    assert (out/'fetch_basket_lift800.urdf').read_bytes().replace(str(ref).encode(),b'REF')==(root/'fetch_basket_lift800.urdf').read_bytes().replace(b'/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96',b'REF')
    reference=root/'episode-000-agl3qvy9/ep_000.npz'
    assert sha(reference)=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
    with np.load(reference) as old:
        idle=old['state'][0,:8].copy()
        original=old['action'][:266].copy()
        start,finish=old['state'][[86,265],:7]
        actions=old['action'][:266].copy()
        from lift_path import generate
        actions=generate(root,actions)
        phases=old['phase'][:266].copy()
        assert actions.shape==(266,8) and np.isfinite(actions).all()
        assert abs(np.diff(actions[:,:7],axis=0)).max()*20<=.9
        assert abs(np.diff(actions[:,:7],axis=0,n=2)).max()*400<=2.5
    baseline=root/'liftD/00/movie.npz'
    assert sha(baseline)=='f020c8d756610ef9cfb83e1bd716da76ac1554db183af38e27ec6f7d7d9902b6'
    with np.load(baseline) as hist:
        np.testing.assert_array_equal(actions,hist['action'])
    np.testing.assert_array_equal(actions[:209],original[:209])
    np.testing.assert_array_equal(actions[259:],original[259:])
    def bottom(obj):
        v=pilot.cloud(obj)
        z=v[:,2].min()
        foot=v[v[:,2]<=z+.003,:2]
        if len(foot)<3:raise ValueError('insufficient bottom support vertices')
        return np.r_[(foot.min(0)+foot.max(0))/2,z]
    target=products[record['actor']]
    settling=StationHold(env)
    for _ in range(60):settling.step()
    foot0=bottom(target)
    correction=foot0-np.array(data['poses'][idx]['target_world_m'])+[0,0,.060]
    print('foot correction',correction,flush=True)
    assert abs(correction).max()<.03
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[correction[:2],0]).tolist()
    profile['lift_m']+=correction[2]
    rng=np.random.default_rng(job['seed'])
    err=rng.uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[err[:2],0]).tolist()
    q=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1))
    profile['base_world_quaternion_wxyz']=np.roll((Rotation.from_rotvec([0,0,err[2]])*q).as_quat(),1).tolist()
    profile['lift_m']+=err[3]
    archive=np.r_[profile['measured_arm_rad'],profile['measured_jaw_m']]
    profile.update(measured_arm_rad=idle[:7].tolist(),measured_jaw_m=float(idle[7]))
    lock=dataset_reset(env,profile)
    hold=StationHold(env)
    for _ in range(60):hold.step()
    obs=env.unwrapped.get_obs()
    target=products[record['actor']]
    slot=pilot.transform(target.pose)
    (work/'station.json').write_text(json.dumps(dict(job=job,errors=err.tolist(),lock=lock)))
    class Capture(pilot.Capture):
        def monitor(self):
            super().monitor()
            for co in self.unwrapped.scene.get_contacts():
                x,y=[getattr(v,'entity',v).name for v in co.bodies]
                if y in self.target:x,y=y,x
                if x in self.target and y in self.neighbors and any(np.linalg.norm(v.impulse)>5e-4 for v in co.points):
                    self.contacts.add(('target_neighbor',x,y))
        def read(self,cmd):
            frame=super().read(cmd)
            for label,camera in [('head',c.HEAD_CAMERA),('wrist',c.WRIST_CAMERA)]:
                self.frames.setdefault(label+'_rgb',[]).append(c.as_numpy(self.obs['sensor_data'][camera]['rgb'])[0].copy())
            return frame
        def tick(self,q,g):
            super().tick(q,g)
            if self.contacts or self.events[-1]['target_neighbor_contact'] or self.max_base_drift>.001 or self.max_lift_drift>.001:
                raise pilot.Rejected('station or neighbor guard '+str(self.contacts))
        def __exit__(self,*args):
            if trajectory:
                np.savez(work/'relative.npz',frame=[v[0] for v in trajectory],q=[v[1] for v in trajectory],
                         links=[v[2] for v in trajectory],attached=[v[3] for v in trajectory],
                         origin=origin,reference=original,command=actions,perturbation=err)
            super().__exit__(*args)
            if self.frames.get('head_rgb'):
                np.savez(work/'movie.npz',**{k:self.frames[k] for k in ('head_rgb','wrist_rgb','phase','state','action')},
                        held=[e['held'] for e in self.events], clearance=[e['clearance_m'] for e in self.events])
    b=env.unwrapped
    def measure():
        frame=pilot.transform(shelf.pose)
        frame[:3,3]=bottom(target)
        return frame,np.linalg.solve(frame,pilot.transform(b.agent.torso_lift_link.pose))
    origin,mount=measure()
    names=['shoulder_pan_link','shoulder_lift_link','upperarm_roll_link','elbow_flex_link','forearm_roll_link','wrist_flex_link','wrist_roll_link','gripper_link']
    links_by_name={l.name:l for l in b.agent.robot.get_links()}
    inverse=np.linalg.inv(origin)
    def snapshot():
        return np.stack([inverse@pilot.transform(links_by_name[k].pose) for k in names])
    def record(i):
        q=hold.joints_now()
        poses=snapshot()
        item=dict(frame=i,case=key,actor=job['actor'],origin=origin.tolist(),mount=mount.tolist(),
                  base_world=pilot.transform(b.agent.base_link.pose).tolist(),lift=float(q[3]),
                  archive=archive.tolist(),reference=idle.tolist(),actual=q[4:13].tolist(),
                  links=poses.tolist(),names=names,error=err.tolist(),lock=lock)
        (work/f'pose{i}.json').write_text(json.dumps(item,allow_nan=False))
        if idx:
            refpose=json.loads((work.parent/'00'/f'pose{i}.json').read_bytes())
            delta=np.linalg.solve(np.array(refpose['links']),poses)
            distance=np.linalg.norm(delta[:,:3,3],axis=1).max()
            angle=Rotation.from_matrix(delta[:,:3,:3]).magnitude().max()
            if distance>.001 or angle>np.deg2rad(.5):
                raise pilot.Rejected('fixed-frame link alignment')
        if i==0:
            np.testing.assert_allclose(q[4:11],idle[:7],atol=1e-5,rtol=0)
            np.testing.assert_allclose(q[11:13],idle[7],atol=1e-5,rtol=0)
    record(0)
    trajectory=[]
    with Capture(env,obs,target,shelf,slot,body_target=hold.command[8:11]) as cap:
        cap.register_rear(job)
        pp=FrameConsistentPlanner(env,debug=False,vis=False,print_env_info=False,verbose=False,
                                  joint_vel_limits=.9,joint_acc_limits=2.5)
        def guard(path,escape=False):
            pp.sync_world()
            world=pp.planner.planning_world
            now=c.arm_state(b,cap.joint_names)[:7]
            world.set_qpos_all(now)
            contacts=guards.contact_depths(world)
            for pair,depth in contacts.items():
                if not (escape and name in pair and 'mixed_shelf' in str(pair) and depth<=.003):
                    raise pilot.Rejected('initial collision '+str(contacts))
            probes=np.stack([(np.vstack([now,path[:-1]])+path)/2,path],axis=1).reshape(-1,7)
            try: guards.validate_contact_escape(world,probes,contacts)
            except ValueError as e:raise pilot.Rejected(str(e))
        name=c.get_fcl_object_name(target)
        def play(lo,hi):
            for i in range(lo,hi):
                cap.phase=int(phases[i])
                cap.strict_preparation=i<86
                trajectory.append((i,hold.joints_now(),snapshot(),bool(i>=209 and world.is_object_attached(name))))
                cap.tick(actions[i,:7],float(actions[i,7]))
                if i>=209 and not cap.events[-1]['held']:raise pilot.Rejected('lost hold')
        cap.read(actions[0])
        initial={k:v.pop() for k,v in cap.frames.items()}
        np.savez(work/'initial.npz',**initial)
        if pilot.check_opening_clearance(cap,pp,actions[0,7]):raise pilot.Rejected('opening blocked')
        guard(actions[:12,:7])
        play(0,12)
        guard(actions[12:86,:7])
        play(12,86)
        record(86)
        mount=inverse@pilot.transform(b.agent.torso_lift_link.pose)
        joints=c.arm_state(b,cap.joint_names)[:7]
        links={l.name:np.linalg.solve(origin,pilot.transform(l.pose)).tolist() for l in b.agent.robot.get_links() if l.name in ['shoulder_pan_link','shoulder_lift_link','upperarm_roll_link','elbow_flex_link','forearm_roll_link','wrist_flex_link','wrist_roll_link','gripper_link']}
        assert len(links)==8
        error=float(np.rad2deg(abs(joints-start)).max())
        info=dict(case=key,actor=job['actor'],start=86,end=265,start_q=joints.tolist(),links=links,mount=mount.tolist(),foot=origin[:3,3].tolist(),
                  start_error=error,sha=hashlib.sha256(actions[86:265].tobytes()).hexdigest())
        (work/'start.json').write_text(json.dumps(info))
        if idx:
            refinfo=json.loads((work.parent/'00/start.json').read_bytes())
            assert info['sha']==refinfo['sha']
            dist=max(np.linalg.norm(np.array(v)[:3,3]-np.array(refinfo['links'][k])[:3,3]) for k,v in links.items())
            print('max link error',dist,flush=True)
            if dist>.001:raise pilot.Rejected('bottom-relative links exceed 1 mm: '+str(dist))
        if error>.5:raise pilot.Rejected('start posture')
        guard(actions[86:150,:7])
        play(86,150)
        world=pp.planner.planning_world
        for finger in ('l_gripper_finger_link','r_gripper_finger_link'):
            world.get_allowed_collision_matrix().set_entry(finger,name,True)
        guard(actions[150:195,:7])
        play(150,209)
        tcp=c.get_tcp_pose(b)
        print('height above initial bottom mm',1000*(tcp.p[2]-origin[2,3]),flush=True)
        if not all(e['held'] for e in cap.events[-6:]):raise pilot.Rejected('could not grasp')
        pp.sync_world()
        world.attach_object(name,pp.planner.robot.get_name(),pp.planner.move_group_link_id,
                            ['gripper_link','l_gripper_finger_link','r_gripper_finger_link'])
        pp.tracked_actor=target
        pp.tracked_object_name=name
        assert world.is_object_attached(name)
        guard(actions[209:221,:7],True)
        play(209,221)
        guard(actions[221:259,:7],True)
        play(221,259)
        guard(actions[259:266,:7])
        play(259,265)
        pilot.verify_held_exit(cap)
        endq=c.arm_state(b,cap.joint_names)[:7]
        enderr=float(np.rad2deg(abs(endq-finish)).max())
        play(265,266)
        y,x=np.where(cap.frames['wrist_mask'][86].squeeze()>0)
        offset=float(abs(x.mean()-63.5)/128) if len(x) else 1.
        np.testing.assert_array_equal(np.array(cap.frames['action']),actions)
        info.update(end_q=endq.tolist(),max_errors_deg=[error,enderr],offset=offset,clearance=cap.events[-1]['clearance_m'],base=cap.max_base_drift,lift=cap.max_lift_drift)
        (work/'measured.json').write_text(json.dumps(info))
        if enderr>.5 or offset>.1:raise pilot.Rejected('end posture or start centering')
        return dict(case=key,info=info)

if __name__=='__main__':
    idx=int(sys.argv[1])
    data=json.loads((root/'aligned_stations.json').read_bytes())
    row=data['poses'][idx]
    key=row['case']
    tail=f":0:{row['level']-1}:{row['column']-1}:0"
    actor,=[s for s in json.loads((root/'row_gap3.json').read_bytes())['rows'] if s.endswith(tail)]
    job=dict(id=idx,row=1,seed=881000,actor=actor,sku=key)
    work=Path(sys.argv[2]).resolve()/f'{idx:02d}'
    work.mkdir()
    out=work/'vision'
    assert hashlib.sha256(json.dumps(data['poses'],sort_keys=True).encode()).hexdigest()=='ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f'
    data['source_shelf']=str(published)
    station=work/'stations.json';station.write_text(json.dumps(data))
    class Scene:
        rear_gap3=True
    import sapien
    gpu=int(sys.argv[3])
    device=f'cuda:{gpu}'
    assert sapien.Device(device).pci_string=={1:'0000:09:00.0',2:'0000:0e:00.0'}[gpu]
    with patch.object(probe,'PREVIEWS',[key]),patch.object(probe,'trial',trial),install('recovery',out):
        probe.run(assets,ref/'recovery_v01/shelf_calibration.json',out,device,selected_case=key,
                  selected_impulse='tip',published_shelf=published,aligned_stations=(station,sha(station)),disturbance=Scene())
    t,=json.loads((out/'full_shelf_visual_readback.json').read_bytes())['trials']
    if 'error' in t: raise RuntimeError(t['error'])
    assert t['info']['case']==key
    (work/'pass.json').write_text(json.dumps(t['info']))
    print(t,flush=True)
