"""Attempt a bounded stationary grasp settle before collision-checked withdrawal."""
import fcntl
import json
from pathlib import Path
import sys
import uuid

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
DATA = ROOT / 'data/unified_transport_v2'
V19 = DATA / 'unified_v19'
V19_CODE = ROOT / 'versions/unified_transport_v2/withdrawal_repair_v19_release'
CODE = Path(__file__).resolve().parent
OUT = DATA / 'unified_v20'
sys.path.insert(0, str(V19_CODE))
from unified_repair_v19 import queue, write_new as v19_write_new


HELPERS = '''
def require_stationary_contact(current, initial):
    if any(pair not in initial or depth > initial[pair] + .000003
           for pair, depth in current.items()):
        raise ValueError('Stationary settle introduced new or deepening contact')


def stationary_repair_exit(capture, planner, original, cut, release, goal, config,
                           check, contacts, tcp, front):
    planner.sync_world()
    world = planner.planner.planning_world
    world.set_qpos_all(collect.arm_state(capture.unwrapped,capture.joint_names)[:7])
    initial = contact_depths(world)
    target = collect.get_fcl_object_name(capture.actor)
    others = {collect.get_fcl_object_name(a):a for a in capture.unwrapped.actors['products'].values()}
    neighbor_pairs = {}
    for pair, depth in initial.items():
        if target not in pair:
            raise ValueError('Non-target contact at stationary settle start')
        other = pair[0] if pair[1] == target else pair[1]
        if 'mixed_shelf' in other and depth <= .003:
            continue
        if other not in others or 'SlamLuncheonMeat:' not in other or depth > .00003:
            raise ValueError('Unverified neighbor contact at stationary settle start')
        neighbor_pairs[pair] = others[other]
    if not neighbor_pairs:
        return repair_exit(capture,planner,original,cut,release,goal,config,check,contacts,tcp,front)
    if len(neighbor_pairs) != 1:
        raise ValueError('Expected exactly one preexisting neighboring product contact')
    neighbor = next(iter(neighbor_pairs.values()))
    origin = neighbor.pose.sp.p.copy()
    object_origin = capture.actor.pose.sp.p.copy()
    command = np.asarray(capture.full_actions[-1]).copy()
    if not np.array_equal(command,original['full_actions'][cut-1]):
        raise ValueError('Stationary settle would change the grasp command')
    capture.skill_phase = 'withdraw'
    depth_history = []
    clean_steps = 0
    for i in range(80):
        capture.step(command.copy())
        if not capture.events[-1]['held']:
            raise ValueError('Grasp lost during stationary settle')
        if (np.linalg.norm(neighbor.pose.sp.p-origin) > .001
                or np.linalg.norm(capture.actor.pose.sp.p-object_origin) > .001):
            raise ValueError('A product moved during stationary settle')
        planner.sync_world()
        world.set_qpos_all(collect.arm_state(capture.unwrapped,capture.joint_names)[:7])
        current = contact_depths(world)
        require_stationary_contact(current,initial)
        depth_history.append(max((current.get(p,0.) for p in neighbor_pairs),default=0.))
        try:
            contacts(capture,planner,'withdraw')
        except ValueError:
            clean_steps = 0
        else:
            clean_steps += 1
        if clean_steps >= 3:
            break
    else:
        print('SETTLE_DEPTHS '+json.dumps(depth_history),flush=True)
        raise NoSafePath('Neighbor contact persisted through stationary settle')
    print('SETTLE_DEPTHS '+json.dumps(depth_history),flush=True)
    start = len(capture.action)
    tcp = collect.get_tcp_pose(capture.unwrapped)
    rejected = []
    for distance,lift in ((.18,.10),(.18,.07),(.24,.10),(.18,.14)):
        destination = sapien.Pose(p=tcp.p-distance*front+np.array([0,0,lift]),q=tcp.q)
        try:
            execute_phase(capture,planner,destination,'withdraw',config['retreat_steps'],config)
        except NoSafePath as exc:
            if len(capture.action) != start:
                raise
            rejected.append(str(exc))
        else:
            return dict(method='stationary_settle_then_original_collision_gate',
                        hold_steps=len(depth_history),neighbor_depth_m=depth_history,
                        executed_exit_frames=len(capture.action)-cut,rejected=rejected)
    raise NoSafePath('No collision-checked withdrawal after settling: '+repr(rejected))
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
    for name, expected in queue.load(V19 / 'plan.json')['code_sha256'].items():
        if queue.sha(V19_CODE / name) != expected:
            raise ValueError(f'V19 source changed: {name}')
    for name in ('adaptive_exit.py', 'analyze_training_transport.py', 'frame_consistent_planner.py',
                 'unified_transport_math.py', 'verify_unified_recording.py'):
        write_new(name, (V19_CODE / name).read_text())
    tests = (V19_CODE / 'test_unified_transport.py').read_text().replace(
        'import collect_trial as target', 'import collect_unified_transport as target')
    write_new('test_unified_transport.py', tests)
    source = (V19_CODE / 'collect_trial.py').read_text()
    source = queue.change(source, "record['adaptive_withdrawal']=repair_exit(",
                           "record['adaptive_withdrawal']=stationary_repair_exit(")
    source = queue.change(source, "if __name__=='__main__':main()", HELPERS + "\nif __name__=='__main__':main()")
    write_new('collect_unified_transport.py', source)
    scope = {}
    exec(HELPERS,scope)
    test = scope['require_stationary_contact']
    pair = ('a','b')
    test({pair:.00001},{pair:.00001})
    test({},{pair:.00001})
    for current in ({pair:.00002},{('c','d'):.000001}):
        try:
            test(current,{pair:.00001})
        except ValueError:
            pass
        else:
            raise AssertionError('Stationary contact guard failed')
    print(json.dumps({'prepared':True,'stationary_contact_tests':4}),flush=True)


def main():
    if sys.argv[1:] == ['--prepare']:
        prepare()
        return
    with (ROOT / 'data/after_contact_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = queue.load(V19 / 'status.json')
        if state['status'] != 'partial_train_not_promoted' or not state['all_owned_children_exited']:
            raise RuntimeError('V19 has not ended with unresolved cases')
        accepted = queue.load(V19 / 'collection_manifest.json')['successful_episodes']
        keys = {queue.key(e) for e in accepted}
        baseline, planned = queue.cases()
        jobs = [e for e in planned if queue.key(e) not in keys]
        if len(keys) != len(accepted) or len(keys) + len(jobs) != 150 or not jobs:
            raise ValueError('Invalid remaining seed set')
        if not {queue.key(e) for e in baseline} <= keys:
            raise ValueError('A verified V17 seed was lost')
        if not all(e['item']=='slam' and e['seed'] in (210012,210013) for e in jobs):
            raise ValueError('Unexpected unresolved case')
        owner = 'unified-repair-' + uuid.uuid4().hex
        queue.check_gpu(owner)
        OUT.mkdir()
        queue.OUT, queue.CODE = OUT, CODE
        queue.save(OUT/'config.json',queue.load(V19/'config.json'))
        queue.save(OUT/'plan.json',dict(source=str(V19),preserved=len(accepted),pending=jobs,owner_token=owner,
                   code_sha256={p.name:queue.sha(p) for p in CODE.glob('*.py')}))
        queue.collect(accepted,jobs,owner)


if __name__ == '__main__':
    main()
