"""Try collision-checked withdrawal joins only for unresolved original seeds."""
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
V18 = DATA / 'unified_v18'
V18_CODE = ROOT / 'versions/unified_transport_v2/scene_repair_v18'
CODE = Path(__file__).resolve().parent
OUT = DATA / 'unified_v19'
sys.path.insert(0, str(V18_CODE))
import unified_repair_v18 as queue


def write_new(name, source):
    compile(source, name, 'exec')
    path = CODE / name
    if path.exists():
        if path.read_text() != source:
            raise ValueError(f'Different source already exists: {path}')
        return
    with path.open('x') as stream:
        stream.write(source)


def prepare():
    for name, expected in queue.load(V18 / 'plan.json')['code_sha256'].items():
        if queue.sha(V18_CODE / name) != expected:
            raise ValueError(f'V18 source changed: {name}')
    for name in ('adaptive_exit.py', 'analyze_training_transport.py', 'frame_consistent_planner.py',
                 'unified_transport_math.py', 'verify_unified_recording.py'):
        write_new(name, (V18_CODE / name).read_text())
    tests = (V18_CODE / 'test_unified_transport.py').read_text()
    write_new('test_unified_transport.py', tests.replace('import collect_unified_transport as target',
                                                        'import collect_trial as target'))
    source = (V18_CODE / 'collect_unified_transport.py').read_text()
    source = queue.change(source, "_,cut,release=grasp_cut(action)",
        "close_start,cut,release=grasp_cut(action)\n"
        "    trim=int(entry.get('withdraw_join_trim',0))\n"
        "    if not 0<=trim<=7 or cut-trim-close_start<3:raise ValueError('Invalid withdrawal join')\n"
        "    cut-=trim")
    source = queue.change(source, "        record['verified_grasp_prefix']=verify_grasp_prefix",
        "        if len(capture.events)<3 or not all(e['held'] for e in capture.events[-3:]):\n"
        "            raise ValueError('Target not held for three steps at candidate withdrawal join')\n"
        "        record['withdraw_join_trim']=trim\n"
        "        record['verified_grasp_prefix']=verify_grasp_prefix")
    source = queue.change(source, """    for distance, lift in ((.18, .10), (.18, .04), (.24, .10), (.24, .14)):
        target = sapien.Pose(p=tcp.p-distance*front+np.array([0,0,lift]), q=tcp.q)""",
        """    side = np.array([-front[1],front[0],0.])
    for distance, lift, lateral in ((.18,.10,0),(.18,.04,0),(.24,.10,0),(.24,.14,0),
                                    (.16,.12,.025),(.16,.12,-.025),(.20,.16,0)):
        target = sapien.Pose(p=tcp.p-distance*front+np.array([0,0,lift])+lateral*side, q=tcp.q)""")
    write_new('collect_trial.py', source)
    write_new('collect_unified_transport.py', "from unified_repair_v19 import trial_main\n"
              "if __name__ == '__main__':\n    trial_main()\n")
    print(json.dumps({'prepared': True, 'unchanged_collision_checker': True}), flush=True)


def trial_main():
    p = argparse.ArgumentParser()
    p.add_argument('--entry', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    original = queue.load(args.entry)
    failure = original.get('v18_failure') or ''
    # Prefer earlier joins for initial contacts; preserve the original join for other failures.
    variants = (2, 4, 6, 1, 3, 5, 7) if 'Initial collision' in failure else (0, 2, 4, 6)
    max_trim = original['grasp_prefix_end'] - original['close_start'] - 3
    errors = []
    for trim in variants:
        if trim > max_trim:
            continue
        if shutil.disk_usage(args.output).free < 8 * 1024**3:
            raise OSError('Low disk reserve')
        case = args.output / 'trials' / f'join_minus_{trim}'
        case.mkdir(parents=True)
        queue.save(case / 'entry.json', {**original, 'withdraw_join_trim': trim})
        argv = [queue.PY, '-B', '-u', str(CODE / 'collect_trial.py'), '--entry', str(case / 'entry.json'),
                '--config', str(args.config), '--output', str(case)]
        with (case / 'collect.log').open('xb') as log:
            subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=330)
        attempt = queue.load(case / 'attempt.json')
        if attempt['success']:
            for name in ('recording.npz', 'physical_events.json'):
                os.link(case / name, args.output / name)
            queue.save(args.output / 'attempt.json', {**attempt, 'failed_trials': errors,
                                                      'accepted_trial': str(case)})
            print(json.dumps({'case': str(case), 'passed_collection': True}), flush=True)
            return
        errors.append({'trim': trim, 'case': str(case), 'failure': attempt.get('failure')})
    queue.save(args.output / 'attempt.json', {'item': original['item'], 'seed': original['seed'],
        'success': False, 'failure': 'All bounded original-grasp joins rejected', 'failed_trials': errors})


def main():
    if sys.argv[1:] == ['--prepare']:
        prepare()
        return
    with (ROOT / 'data/after_contact_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = queue.load(V18 / 'status.json')
        if status['status'] != 'partial_train_not_promoted' or not status['all_owned_children_exited']:
            raise RuntimeError('V18 has not ended with unresolved seeds')
        if not (CODE / 'collect_trial.py').is_file():
            raise RuntimeError('V19 preparation missing')
        baseline, pending = queue.cases()
        accepted = queue.load(V18 / 'collection_manifest.json')['successful_episodes']
        keys = {queue.key(row) for row in accepted}
        if len(keys) != len(accepted) or not {queue.key(row) for row in baseline} <= keys:
            raise ValueError('Invalid prior accepted set')
        for row in accepted:
            case = Path(row['case'])
            attempt = queue.load(case / 'attempt.json')
            replay = queue.load(case / 'replay.json')
            if not (attempt['success'] and replay['verified'] and replay['release_stability']['passed']
                    and queue.key(row) == queue.key(attempt) and row['seed'] == replay['seed']):
                raise ValueError(f'Prior replay evidence missing: {case}')
        failures = {queue.key(e): e.get('failure') for e in status['cases'].values() if not e['passed']}
        jobs = [{**e, 'v18_failure': failures.get(queue.key(e))} for e in pending if queue.key(e) not in keys]
        if not jobs or len(jobs) + len(keys) != 150:
            raise ValueError('Unexpected unresolved seed set')
        owner = 'unified-repair-' + uuid.uuid4().hex
        queue.check_gpu(owner)
        OUT.mkdir()
        queue.OUT, queue.CODE = OUT, CODE
        queue.save(OUT / 'config.json', queue.load(V18 / 'config.json'))
        queue.save(OUT / 'plan.json', dict(source=str(V18), preserved=len(accepted), pending=jobs,
             owner_token=owner, code_sha256={p.name: queue.sha(p) for p in CODE.glob('*.py')},
             inherited_queue_sha256=queue.sha(V18_CODE / 'unified_repair_v18.py')))
        queue.collect(accepted, jobs, owner)


if __name__ == '__main__':
    main()
