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
        start,finish=old['state'][[86,265],:7]
        actions=old['action'][:266].copy()
        from lift_path import generate
        actions=generate(root,actions)
        phases=old['phase'][:266].copy()
        assert actions.shape==(266,8) and np.isfinite(actions).all()
        assert abs(np.diff(actions[:,:7],axis=0)).max()*20<=.9
        assert abs(np.diff(actions[:,:7],axis=0,n=2)).max()*400<=2.5
    def bottom(obj):
        v=pilot.cloud(obj)
        z=v[:,2].min()
        foot=v[v[:,2]<=z+.003,:2]
        if len(foot)<3:raise ValueError('insufficient bottom support vertices')
        return np.r_[(foot.min(0)+foot.max(0))/2,z]
    target=products[record['actor']]
    from variation88 import shifted
    from dataset_station import as_array
    # Translate the lane in depth, keeping its existing spacing.
    rng=np.random.default_rng(job['seed'])
    variation=rng.uniform(-1,1,2)*[.006,.002]
    if wide:
        variation*=2
        (work/'variation.json').write_text(json.dumps(dict(seed=job['seed'],offset_m=variation.tolist())))
    rot=pilot.transform(shelf.pose)[:3,:3]
    basefoot=bottom(target)
    refs={}
    for number in range(3):
        obj=products[pilot.row_actor_name(job,number+1)]
        pose=obj.pose.sp
        move=rot@np.array([variation[0] if number==0 else 0,variation[1],0.])
        refs[number]=pose.p.copy()+move
        obj.set_pose(sapien.Pose(p=refs[number],q=pose.q))
    from seat88 import seat
    seat(job,root,shelf,rot,products,refs,bottom,pilot.row_actor_name,sapien.Pose,lime=lime)
    settling=StationHold(env)
    for _ in range(60):settling.step()
    foot0=bottom(target)
    correction=basefoot-np.array(data['poses'][idx]['target_world_m'])+[0,0,.060]
    correction[2]=foot0[2]-data['poses'][idx]['target_world_m'][2]+.060
    print('foot correction',correction,flush=True)
    assert abs(correction).max()<.03
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[correction[:2],0]).tolist()
    profile['lift_m']+=correction[2]
    err=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    if cohort=='centered' or mode=='probe86':
        err[:]=0
    err+=rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
    profile=dict(profile)
    profile['base_world_xyz']=(np.array(profile['base_world_xyz'])+np.r_[err[:2],0]).tolist()
    q=Rotation.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1))
    profile['base_world_quaternion_wxyz']=np.roll((Rotation.from_rotvec([0,0,err[2]])*q).as_quat(),1).tolist()
    profile['lift_m']+=err[3]
    if (lime or fanta) and not fresh_pair:
        original=dataset/'transfer_dev01'/cohort/'lift8'/f'{eid:03}'/'station.json'
        assert sha(original)==config['stations'][cohort]
        previous_lift=json.loads(original.read_bytes())['lock']['lift_reference_m']
        assert abs(profile['lift_m']-previous_lift)<.002
        if fanta:
            assert profile['lift_m']==previous_lift
        profile['lift_m']=previous_lift
    if fixed_station:
        from paired_station import fixed_lift
        profile['lift_m']=fixed_lift(config['station_refs'],job,err,profile,wide)
    if prep_control:
        assert job['sku']=='GenericRedWineBottle' and job['seed']==2026150024
        assert profile['lift_m']==config['original_lift']
        profile['lift_m']=config['control_lift']
    lock=dataset_reset(env,profile)
    hold=StationHold(env)
    for _ in range(60):hold.step()
    obs=env.unwrapped.get_obs()
    target=products[record['actor']]
    slot=pilot.transform(target.pose)
    for number in range(3):
        settled=products[pilot.row_actor_name(job,number+1)].pose.sp.p
        if np.linalg.norm(settled-refs[number])>.005:raise pilot.Rejected('stock unstable before approach')
    (work/'station.json').write_text(json.dumps(dict(job=job,errors=err.tolist(),lock=lock)))
    if (lime or fanta) and not fresh_pair:
        assert (work/'station.json').read_bytes()==original.read_bytes()
    record_post=os.getenv('DEV_POST_STATE')=='1'
    post=[]
    if carry_dev:
        rear=products[pilot.row_actor_name(job,2)]
        palm,=[link for link in env.unwrapped.agent.robot.get_links() if link.name=='gripper_link']
        audit_poses=[]
        def snapshot():
            return np.stack([pilot.transform(obj.pose) for obj in (palm,target,rear)])
        # For post-run geometry only. Never feed these poses to the controller.
        audit_poses.append(snapshot())
        np.savez(work/'geometry.npz',shelf=pilot.transform(shelf.pose),
                 front=pilot.cloud(target),rear=pilot.cloud(rear))
    assert orange and not carry_dev
    rear=products[pilot.row_actor_name(job,2)]
    actors=[target,rear]
    for name in ('gripper_link','l_gripper_finger_link','r_gripper_finger_link'):
        link,=[x for x in env.unwrapped.agent.robot.get_links() if x.name==name]
        actors.append(link)
    # Post-hoc diagnostics only. Do not expose actor transforms to inference.
    substeps=[]
    (work/'clock.json').write_text(json.dumps(dict(hz=int(env.unwrapped.sim_freq),control=int(env.unwrapped.control_freq))))
    class Capture(pilot.Capture):
        def monitor(self):
            super().monitor()
            tick=dict(frame=len(self.events),poses=[pilot.transform(x.pose).tolist() for x in actors],pairs=[])
            substeps.append(tick)
            for co in self.unwrapped.scene.get_contacts():
                x,y=[getattr(v,'entity',v).name for v in co.bodies]
                if {x,y} & (self.target | self.rear_entities):
                    tick['pairs'].append([x,y,max((float(np.linalg.norm(pt.impulse)) for pt in co.points),default=0.)])
                if y in self.target:x,y=y,x
                if x in self.target and y in self.neighbors and any(np.linalg.norm(v.impulse)>5e-4 for v in co.points):
                    self.contacts.add(('target_neighbor',x,y))
        def read(self,cmd):
            frame=super().read(cmd)
            for label,camera in [('head',c.HEAD_CAMERA),('wrist',c.WRIST_CAMERA)]:
                self.frames.setdefault(label+'_rgb',[]).append(c.as_numpy(self.obs['sensor_data'][camera]['rgb'])[0].copy())
            return frame
        def tick(self,q,g):
            try:
                super().tick(q,g)
            finally:
                if carry_dev:
                    audit_poses.append(snapshot())
            if record_post:
                post.append(np.r_[c.arm_state(self.unwrapped,self.joint_names),c.fixed_body_state(self.unwrapped)])
            if self.contacts or self.events[-1]['target_neighbor_contact'] or self.max_base_drift>.001 or self.max_lift_drift>.001:
                raise pilot.Rejected('station or neighbor guard '+str(self.contacts))
        def __exit__(self,*args):
            super().__exit__(*args)
            with (work/'substeps.jsonl').open('x') as f:
                for tick in substeps:
                    print(json.dumps(tick,allow_nan=False),file=f)
            if carry_dev:
                np.save(work/'poses.npy',np.stack(audit_poses))
            if record_post and post:
                np.savez(work/'post_step.npz',after=np.stack(post),before=initial_body)
            if self.frames.get('head_rgb'):
                np.savez(work/'movie.npz',**{k:self.frames[k] for k in ('head_rgb','wrist_rgb','phase','state','action')},
                        held=[e['held'] for e in self.events], clearance=[e['clearance_m'] for e in self.events])
    b=env.unwrapped
    def measure():
        frame=pilot.transform(shelf.pose)
        frame[:3,3]=bottom(target)
        return frame,np.linalg.solve(frame,pilot.transform(b.agent.torso_lift_link.pose))
    with Capture(env,obs,target,shelf,slot,body_target=hold.command[8:11]) as cap:
        if record_post:
            initial_body=c.fixed_body_state(b).copy()
        cap.register_rear(job)
        pp=FrameConsistentPlanner(env,debug=False,vis=False,print_env_info=False,verbose=False,
                                  joint_vel_limits=.9,joint_acc_limits=2.5)
        def guard(path,escape=False):
            pp.sync_world()
            world=pp.planner.planning_world
            now=c.arm_state(b,cap.joint_names)[:7]
            world.set_qpos_all(now)
            contacts=guards.contact_depths(world)
            if escape and early and contacts:
                with (work/'support.jsonl').open('a') as log:
                    print(json.dumps(dict(frame=len(cap.events),depth_m={str(k):float(v) for k,v in contacts.items()})),file=log)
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
                cap.tick(actions[i,:7],float(actions[i,7]))
                if i>=209 and not cap.events[-1]['held']:raise pilot.Rejected('lost hold')
        cap.read(actions[0])
        initial={k:v.pop() for k,v in cap.frames.items()}
        np.savez(work/'initial.npz',**initial)
        if pilot.check_opening_clearance(cap,pp,actions[0,7]):raise pilot.Rejected('opening blocked')
        play(0,12)
        guard(actions[12:86,:7])
        play(12,86)
        origin,mount=measure()
        joints=c.arm_state(b,cap.joint_names)[:7]
        links={l.name:np.linalg.solve(origin,pilot.transform(l.pose)).tolist() for l in b.agent.robot.get_links() if l.name in ['shoulder_pan_link','shoulder_lift_link','upperarm_roll_link','elbow_flex_link','forearm_roll_link','wrist_flex_link','wrist_roll_link','gripper_link']}
        assert len(links)==8
        error=float(np.rad2deg(abs(joints-start)).max())
        reference_info=json.loads((root/'liftD/00/start.json').read_bytes())
        refmount=np.array(reference_info['mount'])
        delta=np.linalg.inv(mount)[:3,3]-np.linalg.inv(refmount)[:3,3]
        if mode=='probe86':
            nominal=np.asarray(data['poses'][idx]['measured_reference_in_mount_m'])-[0,0,.060]
            offset=np.linalg.inv(mount)[:3,3]-nominal
            return dict(case=key,info=dict(diagnostic=True,id=eid,seed=job['seed'],actor=job['actor'],
                frame=86,q=joints.tolist(),error_deg=error,links=links,foot=origin[:3,3].tolist(),
                mount=mount.tolist(),nominal_delta_m=offset.tolist(),reference_delta_m=delta.tolist(),
                reference_within_14mm=bool(np.linalg.norm(delta)<.014),motion_authorized=False))
        if cohort or wide:
            (work/'alignment.json').write_text(json.dumps(dict(delta_m=delta.tolist(),variation_m=variation.tolist())))
            if not np.linalg.norm(delta)<.014:
                raise pilot.Rejected('relative station outside 14 mm')
        assert np.linalg.norm(delta)<.014
        print('relative delta',delta,flush=True)
        if mode=='accepted':
            actions=shifted(root,actions,delta)
        elif mode=='replay':
            saved=dataset/'accepted'/work.name/'ep.npz'
            source_sha=sha(saved)
            assert source_sha==json.loads(saved.with_name('result.json').read_bytes())['sha256']
            actions[86:265]=np.load(saved)['action']
        info=dict(case=key,actor=job['actor'],start=86,end=265,start_q=joints.tolist(),links=links,mount=mount.tolist(),foot=origin[:3,3].tolist(),
                  start_error=error,sha=hashlib.sha256(actions[86:265].tobytes()).hexdigest())
        (work/'start.json').write_text(json.dumps(info))
        if error>.5:raise pilot.Rejected('start posture')
        if prep_control:
            return dict(case=key,info=dict(diagnostic=True,frame=86,id=eid,seed=job['seed']))
        # Match demo88.play at frame 86, after the guarded preparation.
        cap.strict_preparation=False
        if fanta and not fresh_pair:
            assert key=='FantaSaborNaranja2L'
            for filename in ('alignment.json','start.json'):
                assert (work/filename).read_bytes()==(original.parent/filename).read_bytes()
        if lateral or depth_dev:
            from lateral_rgbd import estimate, center_command
            from lift_path import kinematics
            fk,_=kinematics(root)
            torso=pilot.transform(b.agent.torso_lift_link.pose).copy()
            fit=estimate(initial['head_rgb'],initial['head_depth_raw_mm'],initial['head_intrinsic_cv'],
                         initial['head_cam2world_gl'],segment)
            if fit is None or fit[1]<.5:raise pilot.Rejected('uncertain lateral fit')
            center,ratio,radius=fit
            if depth_dev:
                from depth_brake import limit
                center_depth=torso[:2,0] @ (center/1000-torso[:2,3])
                if not (ratio>=.75 and 32<=radius<=39 and abs(torso[2,0])<1e-4):
                    raise pilot.Rejected('unreliable cylinder estimate')
            (work/'lateral.json').write_text(json.dumps(dict(center=center.tolist(),ratio=ratio,radius=radius,torso=torso.tolist())))
        if fanta and not lateral:
            actions=shifted(root,actions,delta)
            close=86+int(np.flatnonzero(actions[86:,7]<0)[0])
            assert close==195 and np.all(actions[86:close,7]>0)
            world=pp.planner.planning_world
            for finger in ('l_gripper_finger_link','r_gripper_finger_link'):
                world.get_allowed_collision_matrix().set_entry(finger,name,True)
            for tick in range(86,close):
                guard(actions[tick:tick+1,:7])
                play(tick,tick+1)
            return dict(case=key,info=dict(diagnostic=True,passed=False,id=eid,
                        reason='diagnostic stopped before closure',frames=len(cap.events)))
        from train88 import load_policy,KEYS
        from contextlib import suppress
        if not cohort and not wide:
            saved=dataset/'accepted'/work.name/'ep.npz'
            assert sha(saved)==json.loads((dataset/'gate.json').read_bytes())['manifest'][str(saved.relative_to(dataset))]
            with np.load(saved) as z:
                expert=z['action'].copy()
                np.testing.assert_allclose(z['state'][0,:7],joints,atol=1e-5,rtol=0)
        if mode.startswith('probe'):
            boundary=int(mode[5:])
            assert boundary in (115,123)
            actions[86:265]=expert
            guard(actions[86:150,:7])
            play(86,150)
            world=pp.planner.planning_world
            for finger in ('l_gripper_finger_link','r_gripper_finger_link'):
                world.get_allowed_collision_matrix().set_entry(finger,name,True)
            guard(actions[150:195,:7])
            play(150,86+boundary)
            assert all(e['held'] for e in cap.events[-6:])
            pp.sync_world()
            world.attach_object(name,pp.planner.robot.get_name(),pp.planner.move_group_link_id,
                                ['gripper_link','l_gripper_finger_link','r_gripper_finger_link'])
            pp.tracked_actor=target
            pp.tracked_object_name=name
            assert world.is_object_attached(name)
            checks={}
            for window in (1,12):
                try:
                    guard(expert[boundary:boundary+window,:7],True)
                    checks[window]='clear'
                except pilot.Rejected as exc:
                    checks[window]=str(exc)
            return dict(case=key,info=dict(diagnostic=True,boundary=boundary,checks=checks,id=eid))
        trace=(work/'trace.jsonl').open('x',buffering=1)
        checkpoint=dataset/'train/best.pt'
        if os.getenv('DEV_TRAIN_DWELL_SHA'):
            checkpoint=dataset/'train_dwell01/best.pt'
            assert sha(checkpoint)==os.environ['DEV_TRAIN_DWELL_SHA']
        policy=load_policy(checkpoint,'cpu')
        world=pp.planner.planning_world
        names=[j.name for j in b.agent.robot.get_active_joints()]
        limits=np.array([c.as_numpy(b.agent.robot.get_active_joints()[names.index(n)].get_limits()).reshape(-1,2)[0] for n in cap.joint_names[:7]])
        previous=actions[85,:7].copy()
        if deeper_dev or lower_dev:
            from lift_path import kinematics
            from outward_lift import deeper
            approach_fk=kinematics(root)[0]
            assert mode=='lift8'
        velocity=np.zeros(7)
        held=0
        attached=False
        good=0
        refresh=0
        horizon=179 if mode=='expert' else 300
        prefix={'c12':12,'c16':16,'lift8':16,'lift12':16}.get(mode,6)
        lift_end=-1
        terminal_start=None
        settle=os.getenv('DEV_SETTLE')=='1'
        if settle:
            assert terminal and record_post
            if sweep:
                assert work.parents[1].name==cohort and work.parents[2].name==('orange_contact01' if orange else 'fixed_route01' if fixed_station and improved else 'fixed_base01' if fixed_station else 'matched_route01' if improved else 'matched_base03' if matched else carry_tag if carry_dev else 'depth01' if depth_dev else 'milk_out01' if milk_dev else 'jaw_dev01' if jaw_dev else 'fleet36_v01' if fresh_pair else 'fanta_retreat02' if retreat else 'fanta_extend01' if extend else 'fanta_full01' if lat_full else 'fanta_lateral01' if lateral else 'lime_transfer01' if lime else 'transfer_dev01' if transfer else 'offset_holdout05')
            else:
                assert work.parents[1].name==('dev_wide01' if wide else 'dev_settle01')
            with np.load(reference) as baseline:
                handoff_limit=np.max(abs(np.diff(baseline['state'][264:266,:7].astype(float),axis=0)))
            assert 0 < handoff_limit < np.deg2rad(.5)
            aligned_ticks=0
        last_closed=None
        before_close=True
        for step in range(horizon):
            if attached and os.getenv('DEV_DWELL')=='8' and step+8>=horizon:
                break
            if terminal and attached and good>=6 and terminal_start is None:
                actual=c.arm_state(b,cap.joint_names)[:7]
                if (np.max(abs(actual-finish))<=np.deg2rad(2.)
                        and np.max(abs(previous-finish))<=np.deg2rad(2.)
                        and np.max(abs(velocity))<=.2 and cmd[7]<0):
                    pilot.verify_held_exit(cap)
                    terminal_start=step
                    grip=float(cmd[7])
                    (work/'terminal.json').write_text(json.dumps(dict(step=step,frame=len(cap.events),
                        measured=actual.tolist(),target=actions[264,:7].tolist(),velocity=velocity.tolist())))
            if terminal_start is not None:
                if step-terminal_start>=16:
                    raise pilot.Rejected('terminal alignment timeout')
                pilot.verify_held_exit(cap)
                cmd=np.r_[previous+.25*(actions[264,:7]-previous),grip]
            elif step<lift_end:
                # Advance only the first lift sample; reconnect at sample 3.
                t=step-lift_start
                cmd=np.r_[lift_origin+shift[1 if early and not (milk_dev or carry_dev) and t==0 else t],-1.]
            elif (step-refresh)%prefix==0:
                cap.read(np.r_[previous,0.])
                frame={k:v.pop() for k,v in cap.frames.items()}
                if segment is not None:
                    prediction=segment(frame['head_rgb'],frame['head_depth_raw_mm'])
                    truth=frame['head_mask']
                    frame['head_mask']=prediction
                    with (work/'mask_audit.jsonl').open('a') as audit:
                        print(json.dumps(dict(step=step,hit=int((prediction & truth).sum()),
                            pred=int(prediction.sum()),gt=int(truth.sum()),
                            digest=hashlib.sha256(prediction.tobytes()).hexdigest())),file=audit)
                    if not prediction.any():
                        raise pilot.Rejected('RGB-D target lost')
                if not frame['head_mask'].any() and not attached:raise pilot.Rejected('target lost')
                chunk=expert[step:step+6] if mode=='expert' else policy({k:frame[k] for k in KEYS})
                if mode in ('c12','c16','lift8','lift12'):
                    with (work/'chunks.jsonl').open('a') as log:
                        print(json.dumps(dict(step=step,prediction=chunk.tolist())),file=log)
            if terminal_start is None and step>=lift_end:
                cmd=chunk[(step-refresh)%prefix]
            raw=cmd
            if (deeper_dev or lower_dev) and not held and not attached and 96<=step<112:
                cmd=cmd.astype(float,copy=True)
                cmd[:7]=deeper(approach_fk,cmd[:7],step,lower=lower_dev)
            if jaw_dev and before_close:
                if cmd[7]<0:
                    before_close=False
                elif cmd[7]>0 and not held and not attached:
                    cmd=cmd.copy()
                    cmd[7]=config['open_before_first_close']
            if lateral and not attached and not held:
                if not lat_full and (cmd[7]<0 or step>=110):
                    return dict(case=key,info=dict(diagnostic=True,passed=False,id=eid,
                                reason='model stopped before closure',frames=len(cap.events)))
                cmd=cmd.copy()
                cmd[:7]=center_command(fk,np.array(cmd[:7],dtype=float),torso,center[0],step)
            if combined and (held or attached):
                if not held or not cap.events[-1]['held'] or last_closed is None:
                    raise pilot.Rejected('lost confirmed contact before interlock')
                if cmd[7]>=0:
                    cmd=cmd.copy()
                    cmd[7]=last_closed
            if abs(cmd[:7]-previous).max()>.3:raise pilot.Rejected('joint jump')
            vel=np.clip((cmd[:7]-previous)*20,-.9,.9)
            if brake and not attached and held:
                if cmd[7]>=0:
                    raise pilot.Rejected('open command during grasp brake')
                vel=np.zeros_like(velocity)
            proposal=np.clip(vel,velocity-.125,velocity+.125)
            if depth_dev and not attached and not held:
                try:
                    bounded=limit(fk,previous,velocity,proposal,center_depth)
                except ValueError as exc:
                    raise pilot.Rejected(str(exc)) from exc
                if not np.array_equal(bounded,proposal):
                    with (work/'brake.jsonl').open('a') as stream:
                        print(json.dumps(dict(step=step,center_m=center_depth,
                              requested=proposal.tolist(),sent=bounded.tolist())),file=stream)
                proposal=bounded
            velocity=proposal
            q=previous+velocity/20
            if (q<limits[:,0]).any() or (q>limits[:,1]).any():raise pilot.Rejected('joint limits')
            if not attached:
                for finger in ('l_gripper_finger_link','r_gripper_finger_link'):
                    world.get_allowed_collision_matrix().set_entry(finger,name,True)
            jaw=float(cmd[7])
            if latch and attached and jaw>=0:
                if held<6 or not cap.events[-1]['held']:
                    raise pilot.Rejected('unconfirmed hold at jaw interlock')
                jaw=-1.
            trace.write(json.dumps(dict(step=step,raw=raw.tolist(),jaw=jaw,limited=q.tolist(),attached=attached,held=held,clearance=float(cap.events[-1]['clearance_m'])))+'\n')
            guard(q[None],attached)
            cap.phase=2 if attached else int(cmd[7]<0)
            if settle:
                before_tick=c.arm_state(b,cap.joint_names)[:7].copy()
            cap.tick(q,jaw)
            previous=q
            e=cap.events[-1]
            if combined:
                if (held or attached) and not e['held']:
                    raise pilot.Rejected('lost confirmed contact during interlock')
                last_closed=jaw if jaw<0 else None
            if terminal_start is not None:
                pilot.verify_held_exit(cap)
            held=held+1 if e['held'] else 0
            if held>=6 and not attached:
                if os.getenv('DEV_DWELL')=='8':
                    if cmd[7]>=0 or abs(velocity).max()>.125:
                        raise pilot.Rejected('unsafe dwell transition')
                    for _ in range(8):
                        guard(q[None])
                        cap.tick(q,float(cmd[7]))
                        if not cap.events[-1]['held']:
                            raise pilot.Rejected('lost grasp during stationary dwell')
                    velocity[:]=0
                    if mode=='expert':
                        if not np.allclose(expert[step+1:step+9],cmd,rtol=0,atol=1e-6):
                            raise pilot.Rejected('expert dwell mismatch')
                        expert=expert.copy()
                        expert[step+1:-8]=expert[step+9:].copy()
                        expert[-8:]=expert[-1]
                    refresh=step+1
                    if mode.startswith('lift'):
                        lift_origin=q.copy()
                        if measured_lift:
                            lift_origin=c.arm_state(b,cap.joint_names)[:7].astype(float)
                            if not np.isfinite(lift_origin).all() or np.max(abs(lift_origin-q))>=.01:
                                raise pilot.Rejected('lift origin tracking error')
                        shift=np.load(work.parents[1]/'lift.npy')
                        if milk_dev or carry_dev:
                            from lift_path import kinematics
                            from outward_lift import outward
                            shift=outward(kinematics(root)[0],lift_origin,diagonal=diagonal,wide=wide_lift)
                            np.save(work/'outward.npy',shift)
                        if retreat:
                            extended=np.load(work.parents[1]/'retreat.npy')
                            assert hashlib.sha256(extended.tobytes()).hexdigest()=='f286f837cde505920f3656e4989914338268573884e244659afd80939e29b3b8'
                            np.testing.assert_array_equal(extended[:12],shift)
                            shift=extended
                        lift_start=refresh
                        lift_end=refresh+(config['lift_steps'] if extend else int(mode[4:]))
                        refresh=lift_end
                pp.sync_world()
                world.attach_object(name,pp.planner.robot.get_name(),pp.planner.move_group_link_id,
                                    ['gripper_link','l_gripper_finger_link','r_gripper_finger_link'])
                pp.tracked_actor=target
                pp.tracked_object_name=name
                attached=True
            good=good+1 if attached and e['held'] and e['clearance_m']>=.017 else 0
            if good>=6 and np.rad2deg(abs(c.arm_state(b,cap.joint_names)[:7]-finish)).max()<=.5:
                pilot.verify_held_exit(cap)
                if settle:
                    if terminal_start is None:
                        raise pilot.Rejected('handoff before terminal alignment')
                    change=np.max(abs(c.arm_state(b,cap.joint_names)[:7]-before_tick))
                    aligned_ticks=aligned_ticks+1 if change<=handoff_limit else 0
                    if aligned_ticks<2:
                        continue
                return dict(case=key,info=dict(passed=True,steps=step+1))
            elif settle:
                aligned_ticks=0
        raise pilot.Rejected('closed loop horizon')
if __name__=='__main__':
    prep_control=os.getenv('DEV_PREP_CONTROL')
    orange=os.getenv('DEV_ORANGE_CONTACT')=='1'
    fixed_station=os.getenv('DEV_FIXED_STATION')=='1'
    eid=int(sys.argv[1])
    dataset=Path(sys.argv[2]).resolve()
    mode=sys.argv[4]
    cohort=sys.argv[5] if len(sys.argv)==6 else None
    wide=os.getenv('DEV_WIDE')=='1'
    transfer=cohort in ('transfer_nominal','transfer_double')
    lime=os.getenv('DEV_LIME_SEAT')=='1'
    fanta=os.getenv('DEV_FANTA_PREFIX')=='1'
    lateral=os.getenv('DEV_LATERAL')=='1'
    lat_full=os.getenv('DEV_LAT_FULL')=='1'
    extend=os.getenv('DEV_LAT_EXTEND')=='1'
    retreat=os.getenv('DEV_RETREAT')=='1'
    assert not retreat or extend
    assert not extend or lat_full
    assert not lat_full or lateral
    assert not lateral or fanta
    fresh_pair=os.getenv('DEV_FRESH_PAIR')=='1'
    jaw_dev=os.getenv('DEV_JAW_PAIR')=='1'
    matched=os.getenv('DEV_MATCHED_BASE')=='1'
    improved=os.getenv('DEV_MATCHED_ROUTE')=='1'
    assert not improved or matched
    milk_dev=os.getenv('DEV_MILK_OUT')=='1'
    depth_dev=os.getenv('DEV_DEPTH')=='1'
    carry_dev=os.getenv('DEV_CARRY_OUT')=='1'
    diagonal=os.getenv('DEV_DIAGONAL')=='1'
    assert not diagonal or carry_dev
    measured_lift=os.getenv('DEV_MEASURED_LIFT')=='1'
    assert not measured_lift or diagonal
    wide_lift=os.getenv('DEV_WIDE_LIFT')=='1'
    if os.getenv('DEV_WIDE_LIFT')=='11':
        wide_lift=11
    assert not wide_lift or measured_lift
    carry_tag='carry_wide01' if wide_lift else 'carry_measured01' if measured_lift else 'carry_diag01' if diagonal else 'carry_out01'
    if wide_lift==11:
        carry_tag='carry_wide11'
    deeper_dev=os.getenv('DEV_DEEPER')=='1'
    if deeper_dev:
        assert wide_lift==11
        carry_tag='carry_deeper02'
    lower_dev=os.getenv('DEV_LOWER')=='1'
    if lower_dev:
        assert wide_lift==11 and not deeper_dev
        carry_tag='carry_lower01'
    coverage=os.getenv('DEV_COVERAGE')=='1'
    if coverage:
        assert wide_lift==11 and not deeper_dev
        carry_tag='carry_lowcoverage01' if lower_dev else 'carry_coverage01'
    if carry_dev:
        assert fresh_pair and transfer and not any((depth_dev,milk_dev,jaw_dev,lime,fanta,lateral))
    if depth_dev:
        assert fresh_pair and transfer and not any((milk_dev,jaw_dev,lime,fanta,lateral))
    if milk_dev:
        assert fresh_pair and transfer and not jaw_dev and eid==19 and not lime and not fanta
    if jaw_dev:
        assert fresh_pair and transfer and eid in range(0,10,2) and not lime and retreat and fanta
    elif fresh_pair:
        assert transfer and 0<=eid<180 and lime==(eid%36==3) and retreat==fanta==(eid%36==14)
    elif fanta:
        assert transfer and not lime and eid==10
    elif lime:
        assert transfer and eid==2
    sweep=transfer or cohort in ('nominal_offset','double_offset')
    if wide or sweep:
        assert (not cohort or sweep and wide==(cohort in ('double_offset','transfer_double'))) and mode=='lift8' and all(os.getenv(k)=='1' for k in
            ('DEV_EARLY','DEV_POST_STATE','DEV_SETTLE','DEV_TERMINAL','DEV_RGBD'))
    timing=cohort in ('standard','accelerated')
    visual=sweep or timing or cohort in ('truth','predicted')
    assert len(sys.argv) in (5,6) and (visual or cohort in (None,'matched','centered','baseline','combined'))
    assert mode in ('expert','policy','probe86','probe115','probe123','c12','c16','lift8','lift12')
    assert sha(dataset/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    if cohort:
        from paired_holdout import plan,controller_plan,visual_plan,early_plan
        assert mode in ('c16','lift8') and os.environ['DEV_DWELL']=='8'
        comparison=cohort in ('baseline','combined')
        batch=dataset/('controller_holdout02' if comparison else 'paired_holdout01')
        if visual:
            batch=dataset/('early_holdout04' if timing else 'visual_holdout03')
        if sweep:
            from paired_holdout import offset_plan,transfer_plan
            batch=dataset/('lime_transfer01' if lime else 'transfer_dev01' if transfer else 'offset_holdout05')
            if fanta:
                batch=dataset/('fanta_retreat02' if retreat else 'fanta_extend01' if extend else 'fanta_full01' if lat_full else 'fanta_lateral01' if lateral else 'fanta_prefix02')
        if fresh_pair:
            from paired_holdout import repair_plan as transfer_plan
            batch=dataset/'fleet36_v01'
            if matched:
                assert not any((carry_dev,jaw_dev,milk_dev,depth_dev))
                from next_plan import paired_rows as transfer_plan
                batch=dataset/'dev_controls/matched_base03'
                if improved:
                    batch=batch.parent/'matched_route01'
            if carry_dev:
                batch=dataset/'dev_controls'/carry_tag
            if depth_dev:
                batch=dataset/'dev_controls/depth01'
            if milk_dev:
                batch=dataset/'dev_controls/milk_out01'
            if jaw_dev:
                from paired_holdout import jaw_dev_plan as transfer_plan
                batch=dataset/'jaw_dev01'
        if fixed_station:
            assert matched and fresh_pair and not prep_control
            batch=dataset/'dev_controls'/('fixed_route01' if improved else 'fixed_base01')
        if orange:
            assert fixed_station and not improved and not prep_control and mode=='lift8' and eid in range(22,180,36)
            batch=batch.parent/'orange_contact01'
        if prep_control:
            assert matched and not improved and wide and eid==24 and cohort=='transfer_double'
            assert prep_control in ('prep024_repeat02','prep024_fixed02') and mode=='lift8'
            batch=dataset/'dev_controls'/prep_control
        config=json.loads((batch/'protocol.json').read_bytes())
        if fixed_station:
            assert config['station_code']==sha(Path(__file__).with_name('paired_station.py'))
        if matched:
            assert fresh_pair and config['development_only']
            assert config['matched_plan']==sha(Path(__file__).with_name('next_plan.py'))
        if jaw_dev:
            assert config['development_only'] and eid in config['run_ids']
            assert config['open_before_first_close']==0.793408989906311
        if fresh_pair:
            assert config['seat']==sha(Path(__file__).with_name('seat88.py'))
            assert config['steps_by_id'][eid]==(48 if retreat else 8)
        if lateral:
            assert config['lift_steps']==(48 if retreat else 12 if extend else 8)
            assert config['lateral']==sha(Path(__file__).with_name('lateral_rgbd.py'))
        assert config['rows']==(transfer_plan(dataset) if transfer else offset_plan(dataset) if sweep else early_plan(dataset) if timing else visual_plan(dataset) if visual else controller_plan(dataset) if comparison else plan(dataset)) and config['mode']==mode
        if sweep:
            assert config['wide_validation']==sha(dataset/'dev_wide01/validation.json')
            assert config['driver']==sha(Path(__file__).with_name('paired_holdout.py'))
        if visual:
            assert (os.getenv('DEV_RGBD')=='1')==(sweep or timing or cohort=='predicted')
            if timing:
                assert (os.getenv('DEV_EARLY')=='1')==(cohort=='accelerated')
                assert config['early_validation']==sha(dataset/'dev_early01/validation.json')
            assert config['frontend']==sha(dataset/'rgbd_front01/model.json')
        assert config['checkpoint']==os.environ['DEV_TRAIN_DWELL_SHA']
        assert config['worker']==sha(Path(__file__)) and config['lift']==sha(batch/cohort/'lift.npy')
        job=config['rows'][eid]
        if orange:
            assert job['sku']=='OrangeJuicePET' and config['run_ids']==list(range(22,180,36))
            assert config['control']==sha(Path(__file__).with_name('orange_control.py'))
        if carry_dev:
            assert config['development_only'] and config['diagonal']==diagonal and config['measured']==measured_lift
            assert config.get('wide',False)==wide_lift
            assert config.get('deeper_m',0)==(.004 if deeper_dev else 0)
            assert config.get('lower_m',0)==(.008 if lower_dev else 0)
            if coverage:
                if lower_dev:
                    assert config['coverage_of']==sha(dataset/'dev_controls/carry_lower01/results.json')
                else:
                    assert config['coverage_of']=='3b048e074bb9e045c2a2acc03c9f032da9cb25cde89b22e6744fc22dc3c7d906'
                assert config['run_ids']==[2,8,38,44,74,80,110,152]
            else:
                assert config['run_ids']==([19,55,91,116,127,146,163] if diagonal else [116,146])
            assert eid in config['run_ids'] and job['sku']=={8:'CherrySodaCan',2:'PepsiPETProxy',19:'MilkCoffeeCan'}[eid%36]
            assert config['outward']==sha(Path(__file__).with_name('outward_lift.py'))
        if depth_dev:
            assert job['sku']=='SpritePETProxy' and config['development_only'] and eid in config['run_ids']
            assert config['depth']==sha(Path(__file__).with_name('depth_brake.py'))
            assert config['lateral']==sha(Path(__file__).with_name('lateral_rgbd.py'))
        if milk_dev:
            assert job['sku']=='MilkCoffeeCan' and config['development_only'] and config['run_ids']==[19]
            assert config['outward']==sha(Path(__file__).with_name('outward_lift.py'))
        assert job['split']==('transfer_dev' if transfer else 'fresh') and job['id']==eid
        if improved:
            from matched_route import route
            assert config['routing']==sha(Path(__file__).with_name('matched_route.py'))
            kind=route(job['sku'])
            assert kind==config['routes'][eid]
            jaw_dev=kind=='jaw'
            assert jaw_dev==fanta and config['open_before_first_close']==0.793408989906311
            depth_dev=kind=='depth'
            assert config['depth']==sha(Path(__file__).with_name('depth_brake.py'))
            assert config['outward']==sha(Path(__file__).with_name('outward_lift.py'))
            assert config['lower_m']==.008 and config['wide']==11
            if kind in ('lower','wide'):
                lower_dev=kind=='lower'
                carry_dev=diagonal=measured_lift=True
                wide_lift=11
    else:
        job=list(csv.DictReader((dataset/'planned.csv').open()))[eid]
        job.update(id=eid,seed=int(job['seed']),row=int(job['row']))
        assert job['split']=='val'
    idx=(int(job['level'])-2)*12+int(job['column'])-1
    data=json.loads((root/'aligned_stations.json').read_bytes())
    row=data['poses'][idx]
    key=row['case']
    tail=f":0:{row['level']-1}:{row['column']-1}:0"
    actor,=[s for s in json.loads((root/'row_gap3.json').read_bytes())['rows'] if s.endswith(tail)]
    assert actor==job['actor'] and job['row']==1
    work=dataset/('dev_dwell01' if os.getenv('DEV_DWELL')=='8' else 'dev_pair01')/mode/f'{eid:03}'
    if mode in ('c12','c16'):
        assert os.getenv('DEV_DWELL')=='8'
        work=dataset/'dev_chunks01'/mode/f'{eid:03}'
        if os.getenv('DEV_RESUME_CHUNKS')=='1':
            work=dataset/'dev_chunks02'/mode/f'{eid:03}'
    if mode.startswith('lift'):
        assert os.getenv('DEV_DWELL')=='8'
        work=dataset/'dev_lift01'/mode/f'{eid:03}'
    if os.getenv('DEV_TRAIN_DWELL_SHA'):
        assert mode in ('c16','lift8') and os.getenv('DEV_DWELL')=='8'
        work=dataset/'dev_retrained01'/mode/f'{eid:03}'
    if cohort:
        work=batch/cohort/mode/f'{eid:03}'
    if os.getenv('DEV_RETIME')=='1':
        assert not cohort and mode=='lift8' and not os.getenv('DEV_TRAIN_DWELL_SHA')
        assert job['split']=='val' and os.environ['DEV_DWELL']=='8'
        work=dataset/'dev_retime02'/mode/f'{eid:03}'
        assert sha(work.parents[1]/'lift.npy')==os.environ['DEV_RETIME_SHA']
    terminal=os.getenv('DEV_TERMINAL')=='1'
    brake=os.getenv('DEV_BRAKE')=='1'
    latch=os.getenv('DEV_LATCH')=='1'
    combined=os.getenv('DEV_COMBINED')=='1'
    early=os.getenv('DEV_EARLY')=='1'
    if early:
        assert combined and os.getenv('DEV_RGBD')=='1'
        assert sweep or cohort=='accelerated' or (not cohort and job['split']=='val')
    segment=None
    if os.getenv('DEV_RGBD')=='1':
        assert combined and mode=='lift8' and (sweep or timing or cohort=='predicted' or (not cohort and job['split']=='val'))
        from rgbd_segment import Segment
        frontend=dataset/'rgbd_front01'
        assert sha(frontend/'model.json')=='4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1'
        assert sha(Path(__file__).with_name('rgbd_segment.py'))==json.loads((frontend/'model.json').read_bytes())['source']
        segment=Segment(frontend)
    if cohort:
        assert (combined,brake,terminal)==(visual or cohort=='combined',)*3 and not latch
    if combined:
        assert terminal and brake and not latch and (visual or cohort in (None,'combined'))
    if latch:
        assert not (terminal or brake or cohort or os.getenv('DEV_RETIME'))
        assert job['split']=='val' and os.environ['DEV_DWELL']=='8'
        assert os.environ['DEV_TRAIN_DWELL_SHA']=='dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060'
        work=dataset/'dev_latch02'/mode/f'{eid:03}'
        protocol=json.loads((work.parents[1]/'protocol.json').read_bytes())
        assert protocol['worker']==sha(Path(__file__)) and f'{mode}/{eid:03}' in protocol['windows']
        assert sha(work.parents[1]/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    if (terminal or brake) and not cohort:
        assert combined or not (terminal and brake)
        assert not cohort and mode=='lift8' and not os.getenv('DEV_RETIME')
        assert job['split']=='val' and os.environ['DEV_DWELL']=='8'
        assert os.environ['DEV_TRAIN_DWELL_SHA']=='dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060'
        work=dataset/('dev_brake02' if brake else 'dev_terminal02')/mode/f'{eid:03}'
        if combined:
            work=dataset/('dev_rgbd01' if segment is not None else 'dev_combined01')/mode/f'{eid:03}'
            if early:
                assert segment is not None
                work=dataset/('dev_post01' if os.getenv('DEV_POST_STATE')=='1' else 'dev_early01')/mode/f'{eid:03}'
                if os.getenv('DEV_SETTLE')=='1':
                    work=dataset/('dev_wide01' if wide else 'dev_settle01')/mode/f'{eid:03}'
            protocol=json.loads((work.parents[1]/'protocol.json').read_bytes())
            if wide:
                assert protocol['variation_scale']==2 and protocol['split']=='val'
            assert protocol.get('early',False)==early
            assert protocol['worker']==sha(Path(__file__)) and str(eid) in protocol['windows']
        assert sha(work.parents[1]/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    if mode=='probe86':
        assert not cohort and job['split']=='val' and eid%50==40
        work=dataset/'dev_station02'/f'{eid:03}'
        protocol=json.loads((work.parent/'protocol.json').read_bytes())
        assert protocol['worker']==sha(Path(__file__)) and eid in protocol['ids']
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
    try:
        with patch.object(probe,'PREVIEWS',[key]),patch.object(probe,'trial',trial),install('recovery',out):
            probe.run(assets,ref/'recovery_v01/shelf_calibration.json',out,device,selected_case=key,
                  selected_impulse='tip',published_shelf=published,aligned_stations=(station,sha(station)),disturbance=Scene())
    except pilot.Rejected as exc:
        (work/'result.json').write_text(json.dumps(dict(passed=False,reason=str(exc),id=eid)))
        if os.getenv('DEV_RESUME_CHUNKS')=='1':
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        sys.exit(0)
    t,=json.loads((out/'full_shelf_visual_readback.json').read_bytes())['trials']
    if 'error' in t: raise RuntimeError(t['error'])
    assert t['case']==key
    if prep_control or mode.startswith('probe') or (fanta and not lat_full):
        assert t['info']['diagnostic'] is True
    else:
        assert t['info']['passed'] is True
    (work/'result.tmp').write_text(json.dumps(t['info']))
    (work/'result.tmp').rename(work/'result.json')
    print(t,flush=True)
    if os.getenv('DEV_RESUME_CHUNKS')=='1':
        # The standalone simulator occasionally spins in native teardown after commit.
        sys.stderr.flush()
        os._exit(0)
