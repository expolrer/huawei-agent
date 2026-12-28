"""Recollect the last seed with a small, collision-checked grasp adjustment."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
DATA = ROOT / 'data/unified_transport_v2'
PRIOR = DATA / 'unified_v20'
OUT = DATA / 'unified_v21'
PREVIOUS_CODE = ROOT / 'versions/unified_transport_v2/stationary_repair_v20'
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(PREVIOUS_CODE))
from unified_repair_v20 import queue

ADJUSTMENTS = ((.002,.001), (.004,.001), (.006,.002), (.003,.004), (.002,.006), (.008,.003))

RECOLLECT = '''
def recollect_grasp(capture,original,close_start,original_cut,entry,config):
    prefix = close_start - 8
    if prefix < 1 or entry['item'] != 'slam' or entry['seed'] != 210012:
        raise ValueError('Unexpected original regrasp case')
    for command in original['full_actions'][:prefix]:
        capture.step(command)
    if not np.array_equal(np.asarray(capture.full_actions),original['full_actions'][:prefix]):
        raise ValueError('Original approach prefix changed')
    state_error = float(np.abs(np.asarray(capture.robot_state)-original['robot_state'][:prefix]).max())
    if state_error > .01 or capture.events[-1]['held']:
        raise ValueError('Original approach mismatch or target already held')
    prefix_evidence = verify_grasp_prefix(capture,original,prefix)
    base = capture.unwrapped
    target_name = entry['target_actor']
    neighbor_name = target_name.rsplit(':',1)[0]+':1'
    neighbor = base.actors['products'][neighbor_name]
    capture.regrasp_neighbor = neighbor
    capture.regrasp_neighbor_origin = neighbor.pose.sp.p.copy()
    capture.regrasp_neighbor_max_m = 0.
    outward = np.asarray(capture.actor.pose.sp.p-neighbor.pose.sp.p,dtype=float)
    outward[2]=0.
    separation = float(np.linalg.norm(outward))
    if not .01 < separation < .25:
        raise ValueError('Unexpected neighboring instance geometry')
    outward /= separation
    if hasattr(mplib,'set_global_seed'):
        mplib.set_global_seed(0)
    planner = FrameConsistentPlanner(capture,debug=False,vis=False,print_env_info=False,verbose=False)
    planner.gripper_state = planner.OPEN
    pp = planner.planner
    q = collect.as_numpy(base.agent.robot.get_qpos()).reshape(-1)[4:].copy()
    q[pp.move_group_joint_indices] = original['action'][close_start,:7]
    pp.pinocchio_model.compute_forward_kinematics(q)
    reference = planner.world_from_plan*pp.pinocchio_model.get_link_pose(pp.move_group_link_id)
    away, up = entry['regrasp_offset_m']
    if (away,up) not in ((.002,.001),(.004,.001),(.006,.002),(.003,.004),(.002,.006),(.008,.003)):
        raise ValueError('Unapproved regrasp offset')
    goal = sapien.Pose(p=reference.p+away*outward+np.array([0,0,up]),q=reference.q)
    execute_phase(capture,planner,goal,'grasp_prefix',40,config)
    if capture.events[-1]['held']:
        raise ValueError('Target unexpectedly held before closure')
    planner.close_gripper(t=original_cut-close_start)
    if not all(e['held'] for e in capture.events[-3:]):
        raise ValueError('Recollected grasp did not hold the designated target for three steps')
    return len(capture.action),state_error,prefix_evidence,dict(
        original_verified_prefix_steps=prefix, original_close_start=close_start,
        original_grasp_prefix_steps=original_cut, neighbor_actor=neighbor_name,
        offset_away_m=away,offset_up_m=up,initial_neighbor_center_distance_m=separation,
        target_actor=target_name)


def regrasp_withdraw(capture,planner,original,cut,release,goal,config,check,contacts,tcp,front):
    errors = []
    side = np.array([-front[1],front[0],0.])
    for d,z,l in ((.18,.10,0.),(.18,.07,0.),(.24,.14,0.),(.16,.12,.025),(.16,.12,-.025)):
        target = sapien.Pose(p=tcp.p-d*front+np.array([0,0,z])+l*side,q=tcp.q)
        try:
            execute_phase(capture,planner,target,'withdraw',config['retreat_steps'],config)
        except NoSafePath as exc:
            if len(capture.action)!=cut:
                raise
            errors.append(str(exc))
        else:
            return dict(method='recollected_grasp_collision_checked_withdrawal',
                        distance_m=d,lift_m=z,lateral_m=l,rejected=errors)
    raise NoSafePath('No checked withdrawal from recollected grasp: '+repr(errors))
'''


def write_new(name, source):
    compile(source, name, 'exec')
    p = CODE / name
    if p.exists():
        if p.read_text() != source:
            raise ValueError(f'Different source already exists: {p}')
    else:
        with p.open('x') as f:
            f.write(source)


def prepare():
    for name, expected in queue.load(PRIOR / 'plan.json')['code_sha256'].items():
        if queue.sha(PREVIOUS_CODE / name) != expected:
            raise ValueError(f'V20 source changed: {name}')
    for name in ('adaptive_exit.py','analyze_training_transport.py','frame_consistent_planner.py',
                 'unified_transport_math.py'):
        write_new(name,(PREVIOUS_CODE/name).read_text())
    source = (PREVIOUS_CODE/'collect_unified_transport.py').read_text()
    start = source.index("        for command in original['full_actions'][:cut]:capture.step(command)")
    end = source.index("        if hasattr(mplib,'set_global_seed'):mplib.set_global_seed(0)",start)
    source = source[:start] + """        cut,state_error,prefix_evidence,regrasp = recollect_grasp(capture,original,close_start,cut,entry,config)
        record.update(target_actor=name,instance_id=identity,source_grasp_prefix_steps=cut,
                      prefix_action_error=0,prefix_state_max_error=state_error,
                      verified_grasp_prefix=prefix_evidence,grasp_recollected=regrasp)
""" + source[end:]
    source = queue.change(source,
        "        demo=self.phase=='demo';result=super().step(action)\n        if demo:",
        """        demo=self.phase=='demo';result=super().step(action)
        if hasattr(self,'regrasp_neighbor'):
            shift=float(np.linalg.norm(self.regrasp_neighbor.pose.sp.p-self.regrasp_neighbor_origin))
            self.regrasp_neighbor_max_m=max(self.regrasp_neighbor_max_m,shift)
            if shift>.001:raise ValueError('Neighbor moved during recollected grasp or transport')
        if demo:""")
    source = queue.change(source, "record['adaptive_withdrawal']=stationary_repair_exit(",
                           "record['adaptive_withdrawal']=regrasp_withdraw(")
    source = queue.change(source, "        if not record['success']:record['failure']=",
                           "        record['grasp_recollected']['max_neighbor_shift_m']=capture.regrasp_neighbor_max_m\n"
                           "        if not record['success']:record['failure']=")
    source = queue.change(source, "if __name__=='__main__':main()", RECOLLECT+"\nif __name__=='__main__':main()")
    write_new('collect_trial.py',source)
    write_new('collect_unified_transport.py',"from unified_repair_v21 import trial_main\n"
              "if __name__ == '__main__':\n    trial_main()\n")
    tests=(PREVIOUS_CODE/'test_unified_transport.py').read_text().replace(
        'import collect_unified_transport as target','import collect_trial as target')
    write_new('test_unified_transport.py',tests)
    replay=(PREVIOUS_CODE/'verify_unified_recording.py').read_text()
    replay=queue.change(replay,"        for i,command in enumerate(data['full_actions']):",
        """        recollect=attempt['grasp_recollected']
        neighbor=base.actors['products'][recollect['neighbor_actor']]
        prefix=recollect['original_verified_prefix_steps']
        neighbor_max=0.
        for i,command in enumerate(data['full_actions']):
            if i==prefix:neighbor_origin=neighbor.pose.sp.p.copy()""")
    replay=queue.change(replay,"        config=attempt['config'];stability=release_stability(",
        """            if i>=prefix:
                neighbor_max=max(neighbor_max,float(np.linalg.norm(neighbor.pose.sp.p-neighbor_origin)))
        cut=attempt['source_grasp_prefix_steps']
        assert prefix<cut and all(held[cut-3:cut]), 'Recollected grasp lost in independent replay'
        if neighbor_max>.001:raise ValueError('Neighbor moved during independent replay')
        report['regrasp_replay']=dict(held_before_withdrawal=True,max_neighbor_shift_m=neighbor_max)
        config=attempt['config'];stability=release_stability(""")
    write_new('verify_unified_recording.py',replay)
    print(json.dumps(dict(prepared=True,offsets=ADJUSTMENTS)),flush=True)


def trial_main():
    p=argparse.ArgumentParser()
    p.add_argument('--entry',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    entry=queue.load(args.entry)
    failed=[]
    for i,offset in enumerate(ADJUSTMENTS):
        if shutil.disk_usage(args.output).free < 8*1024**3:
            raise OSError('Low disk reserve')
        case=args.output/'trials'/f'grasp_{i}'
        case.mkdir(parents=True)
        queue.save(case/'entry.json',{**entry,'regrasp_offset_m':offset})
        cmd=[queue.PY,'-B','-u',str(CODE/'collect_trial.py'),'--entry',str(case/'entry.json'),
             '--config',str(args.config),'--output',str(case)]
        with (case/'collect.log').open('xb') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360)
        a=queue.load(case/'attempt.json')
        if a['success']:
            for name in ('recording.npz','physical_events.json'):
                os.link(case/name,args.output/name)
            queue.save(args.output/'attempt.json',{**a,'accepted_trial':str(case),'failed_trials':failed})
            return
        failed.append(dict(offset=offset,case=str(case),failure=a.get('failure')))
        print(json.dumps(failed[-1]),flush=True)
    queue.save(args.output/'attempt.json',dict(item=entry['item'],seed=entry['seed'],success=False,
               failure='All bounded grasp adjustments rejected',failed_trials=failed))


def main():
    if sys.argv[1:]==['--prepare']:
        prepare()
        return
    with (ROOT/'data/after_contact_collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=queue.load(PRIOR/'status.json')
        if state['status']!='partial_train_not_promoted' or not state['all_owned_children_exited']:
            raise RuntimeError('V20 not confirmed terminal')
        accepted=queue.load(PRIOR/'collection_manifest.json')['successful_episodes']
        keys={queue.key(e) for e in accepted}
        baseline,planned=queue.cases()
        jobs=[e for e in planned if queue.key(e) not in keys]
        if (len(keys)!=len(accepted) or len(keys)!=149 or [queue.key(e) for e in jobs]!=[('slam',210012)]
                or not {queue.key(e) for e in baseline}<=keys):
            raise ValueError('Unexpected remaining seed set')
        owner='unified-repair-'+uuid.uuid4().hex
        queue.check_gpu(owner)
        OUT.mkdir()
        queue.OUT,queue.CODE=OUT,CODE
        queue.save(OUT/'config.json',queue.load(PRIOR/'config.json'))
        queue.save(OUT/'plan.json',dict(source=str(PRIOR),preserved=len(accepted),pending=jobs,
                   owner_token=owner,code_sha256={p.name:queue.sha(p) for p in CODE.glob('*.py')}))
        queue.collect(accepted,jobs,owner)


if __name__=='__main__':
    main()
