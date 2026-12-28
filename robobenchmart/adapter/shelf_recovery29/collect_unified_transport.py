"""Keep the recorded grasp prefix, then physically recollect a common transport skill."""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import mplib
import numpy as np
import sapien

ROOT=Path('/work/robot/robobenchmart-dexgraspvla')
RBM=Path.home()/'robot/RoboBenchMart'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(RBM))
import collect_fixed_arm as collect
from analyze_training_transport import grasp_cut
from unified_transport_math import DEFAULT_CONFIG,retime,release_stability
from frame_consistent_planner import FrameConsistentPlanner
from adaptive_exit import execute_reference_exit
from mplib.collision_detection.fcl import CollisionRequest

CONTACT_REQUEST=CollisionRequest(num_max_contacts=100,enable_contact=True)
# A common training-only IK initialization, not a copied target or motion label.
PLACEMENT_IK_SEED=np.array([1.3408235311508179,-1.060562252998352,
    -.8257027268409729,2.188800096511841,.5997893810272217,
    .679452657699585,.09332048147916794])


class NoSafePath(ValueError):
    """All candidates rejected before any physical action was executed."""


def contact_depths(world):
    result={}
    for collision in world.check_collision(CONTACT_REQUEST):
        pair=tuple(sorted([collision.link_name1,collision.link_name2]))
        contacts=collision.res.get_contacts()
        if not contacts:raise ValueError('Collision depth unavailable')
        depths=[float(c.penetration_depth) for c in contacts]
        if not np.isfinite(depths).all() or min(depths)<0:raise ValueError('Invalid contact depth')
        result[pair]=max(result.get(pair,0.),max(depths))
    return result


def admissible_support_contacts(capture,planner,name):
    world=planner.planner.planning_world
    world.set_qpos_all(collect.arm_state(capture.unwrapped,capture.joint_names)[:7])
    initial=contact_depths(world)
    obj=collect.get_fcl_object_name(capture.actor)
    if not initial:return {}
    if name!='withdraw':raise ValueError('Non-withdrawal stage starts in collision: '+str(initial))
    for pair,depth in initial.items():
        if obj not in pair or not any('mixed_shelf' in x for x in pair) or depth>.003:
            raise ValueError('Initial collision is not shallow target-support contact: '+str(initial))
    return initial


def validate_contact_escape(world,targets,initial):
    previous=dict(initial);cleared=set()
    for index,q in enumerate(targets):
        world.set_qpos_all(q);current=contact_depths(world)
        for pair,depth in current.items():
            if pair not in initial or pair in cleared or depth>previous.get(pair,0.)+.0001:
                raise ValueError('New/recurrent/increasing collision: '+str(dict(index=index,pair=pair,depth=depth)))
            if index>=len(targets)//2:raise ValueError('Support contact did not clear during withdrawal')
            previous[pair]=min(previous[pair],depth)
        cleared.update(set(initial)-set(current))
    if set(initial)-cleared:raise ValueError('Support contact not cleared')


def save(path,value):
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(value,indent=2));p.replace(path)


class Capture(collect.CapturingEnv):
    def __init__(self,env,actor):
        super().__init__(env);self.actor=actor;self.events=[];self.skill_phase='grasp_prefix';self.lost_count=0

    def step(self,action):
        demo=self.phase=='demo';result=super().step(action)
        if demo:
            base=self.unwrapped;held=bool(collect.as_numpy(base.agent.is_grasping(self.actor)).reshape(-1)[0])
            self.events.append(dict(step=len(self.full_actions),phase=self.skill_phase,held=held,
                object_xyz=self.actor.pose.sp.p.tolist(),tcp_xyz=collect.get_tcp_pose(base).p.tolist(),
                gripper_command=float(np.asarray(action)[7])))
            if self.skill_phase in ['withdraw','lift','carry','descend']:
                self.lost_count=0 if held else self.lost_count+1
                if self.lost_count>3:raise ValueError('Physical grasp lost during '+self.skill_phase)
            if self.max_body_drift>.03 or self.max_base_translation>.02:raise ValueError('Locked body drifted')
        return result


def execute_phase(capture,planner,goal,name,steps,config):
    capture.skill_phase=name
    start=collect.arm_state(capture.unwrapped,capture.joint_names)[:7].astype(np.float64)
    failures=[]
    for solver in ['move_to_pose_with_screw','move_to_pose_with_RRTConnect']:
        planner.sync_world()
        initial=admissible_support_contacts(capture,planner,name)
        matrix=planner.planner.planning_world.get_allowed_collision_matrix()
        for pair in initial:matrix.set_entry(*pair,True)
        try:
            if solver=='move_to_pose_with_screw':
                result=getattr(planner,solver)(goal,dry_run=True)
            else:
                pp=planner.planner
                local=planner._transform_pose_for_planning(goal)
                full=collect.as_numpy(capture.unwrapped.agent.robot.get_qpos()).reshape(-1)[4:]
                mask=np.ones(len(full),dtype=bool);mask[pp.move_group_joint_indices]=False
                initialized=full.copy();initialized[pp.move_group_joint_indices]=PLACEMENT_IK_SEED
                goals=[];statuses=[]
                for seed in [full,initialized]:
                    status,joint_goal=pp.IK(mplib.Pose(p=local.p,q=local.q),seed.copy(),mask,
                        n_init_qpos=30,return_closest=True)
                    statuses.append(status)
                    if status=='Success':goals.append(joint_goal)
                if goals:
                    goals.sort(key=lambda q:float(np.linalg.norm(q[pp.move_group_joint_indices]-full[pp.move_group_joint_indices])))
                    result=pp.plan_qpos(goals,full,time_step=.01,
                        planning_time=10,rrt_range=.02,simplify=True)
                else:result=dict(status='; '.join(statuses))
        finally:
            for pair in initial:matrix.set_entry(*pair,False)
        if isinstance(result,int) or result.get('status')!='Success':
            failures.append(dict(solver=solver,reason=str(result) if isinstance(result,int) else result.get('status')));continue
        try:
            targets=retime(result['position'],start,steps,hz=int(capture.unwrapped.control_freq),
                max_velocity=config['max_joint_velocity'],max_acceleration=config['max_joint_acceleration'])
            validate_contact_escape(planner.planner.planning_world,targets,initial)
        except ValueError as exc:
            failures.append(dict(solver=solver,reason=str(exc)));continue
        print(json.dumps(dict(event='unified_phase_accepted',phase=name,solver=solver,steps=steps,
            initial_support_contacts=[dict(pair=p,depth_m=d) for p,d in initial.items()])),flush=True)
        planner.follow_path(dict(position=targets),refine_steps=0)
        return
    raise NoSafePath(name+': all shared planners rejected '+json.dumps(failures))


def main():
    p=argparse.ArgumentParser();p.add_argument('--entry',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();entry=json.loads(args.entry.read_text());config=json.loads(args.config.read_text())
    if set(config)!=set(DEFAULT_CONFIG):raise ValueError('Unexpected template configuration')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'attempt.json').exists():raise RuntimeError('Attempt already exists; do not overwrite')
    with np.load(entry['source_npz'],allow_pickle=False) as d:
        original={k:d[k] for k in d.files}
    seed=int(original['seed']);action=original['action'];_,cut,release=grasp_cut(action)
    env_id=str(original['env_id']) if 'env_id' in original else 'PickToBasketContFantaEnv'
    scene=str(original['scene_dir']) if 'scene_dir' in original else str(RBM/'demo_envs/pick_to_basket_train')
    os.chdir(RBM)
    env=collect.gym.make(env_id,robot_uids='ds_fetch_basket',config_dir_path=scene,
        num_envs=1,control_mode='pd_joint_pos',sim_backend='cpu',render_backend='cuda:0',
        render_mode='rgb_array',obs_mode='rgb+segmentation',parallel_in_single_scene=False)
    capture=None;record=dict(item=entry['item'],seed=seed,source_npz=entry['source_npz'],
        source_grasp_prefix_steps=cut,config=config,success=False,source_unchanged=True)
    try:
        obs,_=env.reset(seed=seed,options={'reconfigure':True});base=env.unwrapped
        identity=int(original['instance_id'])
        actors={name:base.actors['products'][name] for name in set(base.target_products_df['actor_name'])}
        candidates=[(name,a) for name,a in actors.items() if int(collect.as_numpy(a.per_scene_id).reshape(-1)[0])==identity]
        if len(candidates)!=1:raise ValueError('Original target instance ID not found in task candidates')
        name,actor=candidates[0]
        if entry.get('target_actor') is not None and name!=entry['target_actor']:raise ValueError('Target actor identity changed')
        capture=Capture(env,actor);capture.obs=obs
        for command in original['setup_actions']:capture.step(command)
        capture.freeze(actor)
        for command in original['full_actions'][:cut]:capture.step(command)
        if not np.array_equal(np.asarray(capture.action),action[:cut]):raise ValueError('Original action prefix changed')
        state_error=float(np.abs(np.asarray(capture.robot_state)-original['robot_state'][:cut]).max())
        if state_error>.01:raise ValueError('Original prefix physical state mismatch')
        if not capture.events[-1]['held']:raise ValueError('Original grasp prefix did not establish physical contact')
        record.update(target_actor=name,instance_id=identity,prefix_action_error=0,prefix_state_max_error=state_error)
        if hasattr(mplib,'set_global_seed'):mplib.set_global_seed(0)
        planner=FrameConsistentPlanner(capture,debug=False,vis=False,print_env_info=False,verbose=False)
        planner.gripper_state=planner.CLOSED
        world=planner.planner.planning_world;object_name=collect.get_fcl_object_name(actor)
        world.attach_object(object_name,planner.planner.robot.get_name(),planner.planner.move_group_link_id,
                            ['gripper_link','l_gripper_finger_link','r_gripper_finger_link'])
        planner.tracked_actor=actor;planner.tracked_object_name=object_name
        if not world.is_object_attached(object_name):raise ValueError('Held object not attached in collision world')
        proxy_error=float(np.linalg.norm(np.asarray(planner.attached_world_pose(object_name).p)-actor.pose.sp.p))
        if proxy_error>.001:raise ValueError('Held collision proxy frame mismatch')
        record['held_proxy_initial_error_m']=proxy_error
        tcp=collect.get_tcp_pose(base)
        front=np.asarray(base.directions_to_shelf[0],dtype=float);front[2]=0;front/=np.linalg.norm(front)
        retreat=sapien.Pose(p=tcp.p-config['retreat_m']*front+np.array([0,0,config['lift_m']]),q=tcp.q)
        record['adaptive_withdrawal']=execute_reference_exit(capture,planner,original,cut,release,
            retreat,config,validate_contact_escape,admissible_support_contacts)
        print('ADAPTIVE_EXIT '+json.dumps(record['adaptive_withdrawal']),flush=True)
        grasp_tcp=tcp
        basket=base.calc_target_pose().sp.p.copy()
        closing=-collect.get_base_pose(base).to_transformation_matrix()[:3,1]
        down=base.agent.build_grasp_pose(np.array([0.,0.,-1.]),closing,basket)
        rotation=sapien.Pose(q=down.q).to_transformation_matrix()[:3,:3]
        record['release_height_candidates_m']=[.45,.55,.65,.35,.75,.25,.85]
        record['carry_candidate_rejections']=[]
        record['adaptive_exit_trials']=[]
        carry_executed=False
        # Extend shelf clearance only after all shared carry goals reject without moving.
        for distance in [None,.24,.30,.36]:
            if distance is not None:
                adaptive=sapien.Pose(p=grasp_tcp.p-distance*front+np.array([0,0,config['lift_m']]),q=grasp_tcp.q)
                trial=dict(retreat_distance_m=distance,executed=False)
                record['adaptive_exit_trials'].append(trial)
                try:execute_phase(capture,planner,adaptive,'withdraw',config['retreat_steps'],config)
                except NoSafePath as exc:
                    trial['failure']=str(exc);continue
                trial['executed']=True
            tcp=collect.get_tcp_pose(base)
            center=np.asarray(collect.get_actor_obb(actor).primitive.transform)[:3,3]
            offset=(np.linalg.inv(tcp.to_transformation_matrix())@np.r_[center,1])[:3]
            for height in record['release_height_candidates_m']:
                goal=sapien.Pose(p=basket+np.array([0,0,height])-rotation@offset,q=down.q)
                try:execute_phase(capture,planner,goal,'carry',config['carry_steps'],config)
                except NoSafePath as exc:
                    record['carry_candidate_rejections'].append(dict(retreat_distance_m=distance,height_m=height,reason=str(exc)));continue
                record['selected_object_release_height_m']=height
                carry_executed=True
                break
            if carry_executed:break
        if not carry_executed:raise NoSafePath('Bounded scene-adaptive exits exhausted before shared carry')
        world.detach_object(object_name)
        capture.skill_phase='open';planner.open_gripper(t=config['open_steps'])
        capture.skill_phase='settle';planner.idle_steps(t=config['settle_steps'])
        post=[e for e in capture.events if e['phase'] in ['open','settle']]
        stability=release_stability([e['object_xyz'] for e in post],[e['held'] for e in post],basket,
            tolerance=float(base.TARGET_POS_THRESH),window=config['stable_steps'],motion_limit=config['stable_motion_m'])
        evaluation={k:bool(collect.as_numpy(v).reshape(-1)[0]) for k,v in base.evaluate().items()}
        record.update(stability=stability,evaluation=evaluation,success=bool(stability['passed'] and evaluation['success']),
            body_lock_valid=capture.max_body_drift<=config['max_body_drift'],max_body_drift=capture.max_body_drift,
            max_base_translation_m=capture.max_base_translation,source_control_hz=int(base.control_freq),
            frames=len(capture.action),phase_counts={phase:sum(e['phase']==phase for e in capture.events)
                for phase in ['grasp_prefix','withdraw','carry','descend','open','settle']})
        if not record['success']:record['failure']='Goal, release or one-second stability criterion not met'
    except Exception as exc:
        import traceback
        record.update(failure=repr(exc),traceback=traceback.format_exc())
    finally:
        if capture is not None and capture.action:
            np.savez_compressed(out/'recording.npz',seed=seed,env_id=env_id,scene_dir=scene,
                setup_actions=original['setup_actions'],full_actions=np.asarray(capture.full_actions),
                head_rgbm=np.asarray(capture.head_rgbm),wrist_rgb=np.asarray(capture.wrist_rgb),
                robot_state=np.asarray(capture.robot_state),action=np.asarray(capture.action),
                instance_id=identity,target_actor=record.get('target_actor',''),
                arm_joint_names=np.asarray(capture.joint_names),body_target=capture.body_target,
                head_camera=collect.HEAD_CAMERA,wrist_camera=collect.WRIST_CAMERA,
                phase=np.asarray([e['phase'] for e in capture.events]))
            save(out/'physical_events.json',capture.events)
        env.close();save(out/'attempt.json',record)
    print(json.dumps(record),flush=True)


if __name__=='__main__':main()
