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
    rng=np.random.default_rng(job['seed'])
    err=rng.uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[err[:2],0]).tolist()
    q=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1))
    profile['base_world_quaternion_wxyz']=np.roll((Rotation.from_rotvec([0,0,err[2]])*q).as_quat(),1).tolist()
    profile['lift_m']+=err[3]
    lock=dataset_reset(env,profile)
    hold=StationHold(env)
    for _ in range(60):hold.step()
    obs=env.unwrapped.get_obs()
    target=products[record['actor']]
    slot=pilot.transform(target.pose)
    (work/'station.json').write_text(json.dumps(dict(job=job,errors=err.tolist(),lock=lock)))
    class Capture(pilot.Capture):
        def read(self,cmd):
            frame=super().read(cmd)
            for label,camera in [('head',c.HEAD_CAMERA),('wrist',c.WRIST_CAMERA)]:
                self.frames.setdefault(label+'_rgb',[]).append(c.as_numpy(self.obs['sensor_data'][camera]['rgb'])[0].copy())
            return frame
        def tick(self,q,g):
            super().tick(q,g)
            if self.events[-1]['target_neighbor_contact'] or self.max_base_drift>.001 or self.max_lift_drift>.001:
                raise pilot.Rejected('station or neighbor guard')
    with patch.object(pilot,'Capture',Capture):
        if len(sys.argv)>2:
            source=np.load(root/sys.argv[2])
            with Capture(env,obs,target,shelf,slot,body_target=hold.command[8:11]) as cap:
                cap.register_rear(job)
                for i,(a,phase) in enumerate(zip(source['action'],source['phase'],strict=True)):
                    cap.phase=int(phase)
                    cap.strict_preparation=i<12
                    cap.tick(a[:7],float(a[7]))
                pilot.verify_held_exit(cap)
                n=len(cap.events)
                errors={}
                for field in ('state','action','head_mask','head_depth_raw_mm','wrist_depth_raw_mm','head_rgb','wrist_rgb'):
                    errors[field]=float(np.max(np.abs(np.asarray(cap.frames[field],dtype=float)-source[field])))
                print('replay',errors,flush=True)
                assert not any(errors.values())
                pp=FrameConsistentPlanner(env,debug=False,vis=False,print_env_info=False,verbose=False,
                                          joint_vel_limits=.9,joint_acc_limits=2.5)
                pp.sync_world()
                world=pp.planner.planning_world
                name=c.get_fcl_object_name(target)
                world.attach_object(name,pp.planner.robot.get_name(),pp.planner.move_group_link_id,
                                    ["gripper_link","l_gripper_finger_link","r_gripper_finger_link"])
                pp.tracked_actor=target
                pp.tracked_object_name=name
                assert world.is_object_attached(name)
                tcp=c.get_tcp_pose(env.unwrapped)
                cap.phase=4
                # The traditional segment starts from the held, measured arm pose.
                q0=c.arm_state(env.unwrapped,cap.joint_names)[:7]
                cap.tick(q0,-1.)
                print('handoff',q0,cap.events[-1],flush=True)
                pilot.go(cap,pp,tcp.p-.060*cap.inward+np.array([0.,0.,.020]),tcp.q,-1.,escape=True)
                assert all(e['held'] and e['clearance_m']>=.017 for e in cap.events[n:])
                info=pilot.persist(cap,job,work)
                info.update(learning_start=86,traditional_start=n,errors=errors,first_traditional_q=q0.tolist())
                return dict(case=key,info=info)
        info=pilot.demonstration(env,obs,target,shelf,slot,job,work,use_connected_insert=True,
                                 guarded_sequence=True,body_target=hold.command[8:11])
    return dict(case=key,info=info)

if __name__=='__main__':
    idx=int(sys.argv[1])
    job=list(csv.DictReader((root/'planned.csv').open()))[idx]
    job.update(id=idx,row=1,seed=int(job['seed']))
    work=Path(tempfile.mkdtemp(prefix=f"episode-{idx:03d}-",dir=root))
    print(work,flush=True)
    out=work/'vision'
    data=json.loads((root/'aligned_stations.json').read_bytes())
    assert hashlib.sha256(json.dumps(data['poses'],sort_keys=True).encode()).hexdigest()=='ffb1bf27f5d92c915a87c62d4b2c0f1b94b75dce15d7b0bba4a87f6425df1f4f'
    data['source_shelf']=str(published)
    station=work/'stations.json';station.write_text(json.dumps(data))
    key='cola' if job['sku']=='CocaColaPETProxy' else job['sku']
    class Scene:
        rear_gap3=True
    with patch.object(probe,'PREVIEWS',[key]),patch.object(probe,'trial',trial),install('recovery',out):
        probe.run(assets,ref/'recovery_v01/shelf_calibration.json',out,'cuda:0',selected_case=key,
                  selected_impulse='tip',published_shelf=published,aligned_stations=(station,sha(station)),disturbance=Scene())
    t,=json.loads((out/'full_shelf_visual_readback.json').read_bytes())['trials']
    if 'error' in t: raise RuntimeError(t['error'])
    print(t,flush=True)
