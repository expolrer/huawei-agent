"""Recover failed V17 seeds in a separate output; retain original acceptance gates."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path.home() / 'robot/robobenchmart-dexgraspvla'
RBM = ROOT.parent / 'RoboBenchMart'
DATA = ROOT / 'data/unified_transport_v2'
V17 = DATA / 'unified_v17'
OUT = DATA / 'unified_v18'
CODE = Path(__file__).resolve().parent
PY = str(RBM / '.venv/bin/python')


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(e):
    return e['item'], int(e['seed'])


def cases():
    statuses = list(load(V17 / 'status.json')['cases'].values())
    master = load(ROOT / 'data/multi5_training_manifest.json')['datasets']
    expected = {(d['item'], s) for d in master for s in d['train_seeds']}
    assert len(expected) == len(statuses) == 150 and {key(x) for x in statuses} == expected
    accepted, pending = [], []
    for row in statuses:
        case = Path(row['case'])
        entry = load(case / 'entry.json')
        attempt = load(case / 'attempt.json')
        assert key(entry) == key(attempt) == key(row)
        if row['passed']:
            replay = load(case / 'replay.json')
            assert replay['verified'] and replay['release_stability']['passed']
            assert replay['seed'] == row['seed'] and attempt['success'] and (case / 'recording.npz').is_file()
            accepted.append(row)
            continue
        failure = attempt.get('failure', '')
        if 'instance ID not found' in failure or 'Target actor identity changed' in failure:
            report = ROOT / 'audits/strict_mask_check/rerender' / f'fanta_{entry["seed"]:06d}.json'
            audit = load(report)
            assert key(audit) == key(entry) and audit['source'] == entry['source_npz']
            assert audit['status'] == 'complete' and audit['min_visible_iou'] >= .95
            assert audit['max_state_error'] <= .01 and audit['held_designated_frames'] > 0
            assert audit['source_instance_id'] == audit['replay_instance_id']
            assert entry['target_actor'] in (None, audit['actor'])
            entry.update(target_actor=audit['actor'], legacy_scene=str(RBM / 'demo_envs/pick_to_basket'),
                         legacy_identity_evidence=str(report))
        pending.append({**entry, 'prior_case': str(case), 'prior_failure': failure})
    assert len(accepted) == 126 and len(pending) == 24
    pending.sort(key=lambda e: (e['seed'] not in (9, 210034), e['seed']))
    return accepted, pending


def change(src, before, after):
    assert src.count(before) == 1, before
    return src.replace(before, after, 1)


def prepare():
    plan = load(V17 / 'plan.json')
    for p, expected in plan['source_sha256'].items():
        assert sha(Path(p)) == expected, p
    old = ROOT / 'versions/unified_transport_v2/adaptive_safe_v17'
    for name in ('collect_unified_transport.py', 'adaptive_exit.py', 'analyze_training_transport.py',
                 'frame_consistent_planner.py', 'unified_transport_math.py', 'verify_unified_recording.py',
                 'assemble_unified_training.py', 'test_unified_transport.py', 'export_unified_video.py'):
        s = (old / name).read_text()
        if name == 'collect_unified_transport.py':
            s = change(s, '    os.chdir(RBM)\n    env=',
                       "    if entry.get('legacy_scene'):\n"
                       "        if 'scene_dir' in original or entry['item'] != 'fanta':\n"
                       "            raise ValueError('Unexpected legacy scene override')\n"
                       "        scene=entry['legacy_scene']\n"
                       "    os.chdir(RBM)\n    env=")
            s = change(s, "        if hasattr(mplib,",
                       "        record['verified_grasp_prefix']=verify_grasp_prefix(capture,original,cut)\n"
                       "        if hasattr(mplib,")
            s = change(s, "        record['adaptive_withdrawal']=execute_reference_exit",
                       "        record['adaptive_withdrawal']=repair_exit")
            s = change(s, "retreat,config,validate_contact_escape,admissible_support_contacts)",
                       "retreat,config,validate_contact_escape,admissible_support_contacts,tcp,front)")
            s = change(s, "if __name__=='__main__':main()", HELPERS + "\nif __name__=='__main__':main()")
        compile(s, name, 'exec')
        p = CODE / name
        if p.exists():
            assert p.read_text() == s, p
        else:
            with p.open('x') as f:
                f.write(s)
    _, pending = cases()
    print(json.dumps(dict(preflight=True, pending=len(pending),
                          legacy=sum('legacy_scene' in e for e in pending))), flush=True)


HELPERS = '''
def verify_grasp_prefix(capture, original, cut):
    actual = np.asarray(capture.head_rgbm)
    saved = original['head_rgbm'][:cut]
    a, b = actual[..., 3].astype(bool), saved[..., 3].astype(bool)
    union = (a | b).sum(axis=(1, 2))
    visible = union >= 15
    iou = (a & b).sum(axis=(1, 2))[visible] / union[visible]
    head = np.abs(actual[..., :3].astype(np.int16) - saved[..., :3]).mean(axis=(1, 2, 3)).max()
    wrist = np.abs(np.asarray(capture.wrist_rgb).astype(np.int16) -
                   original['wrist_rgb'][:cut]).mean(axis=(1, 2, 3)).max()
    if not iou.size or iou.min() < .95 or head > 5 or wrist > 5:
        raise ValueError('Recovered scene/instance does not match the original grasp RGB/mask')
    return dict(frames=cut, minimum_mask_iou=float(iou.min()),
                maximum_head_rgb_error=float(head), maximum_wrist_rgb_error=float(wrist))


def repair_exit(capture, planner, original, cut, release, goal, config, check, contacts, tcp, front):
    try:
        return execute_reference_exit(capture, planner, original, cut, release, goal, config, check, contacts)
    except ValueError as exc:
        if len(capture.action) != cut:
            raise
        failed = [str(exc)]
    for distance, lift in ((.18, .10), (.18, .04), (.24, .10), (.24, .14)):
        target = sapien.Pose(p=tcp.p-distance*front+np.array([0,0,lift]), q=tcp.q)
        try:
            execute_phase(capture, planner, target, 'withdraw', config['retreat_steps'], config)
        except NoSafePath as exc:
            if len(capture.action) != cut:
                raise
            failed.append(str(exc))
        else:
            return dict(method='replanned_collision_checked_exit', distance_m=distance,
                        lift_m=lift, executed_exit_frames=len(capture.action)-cut, rejected=failed)
    raise NoSafePath('Bounded exits rejected: '+repr(failed))
'''


def check_gpu(owner):
    pids = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True).split()
    for pid in pids:
        try:
            env = Path(f'/proc/{int(pid)}/environ').read_bytes().split(b'\0')
        except FileNotFoundError:
            continue
        if ('FORCE_OWNER_TOKEN=' + owner).encode() not in env:
            raise RuntimeError(f'Foreign GPU process: {pid}')


def collect(accepted, pending, owner):
    state = dict(status='running', preserved=len(accepted), expected=len(pending),
                 active={}, cases={}, pid=os.getpid(), owner_token=owner)
    mutex, stop, jobs = threading.Lock(), threading.Event(), iter(pending)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    save(OUT / 'status.json', state)

    def child(script, args, env, log):
        with log.open('xb') as f:
            p = subprocess.Popen([PY, '-B', '-u', str(CODE / script), *args], cwd=ROOT, env=env,
                                 stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 1800
            try:
                while p.poll() is None:
                    if stop.wait(1) or time.monotonic() > deadline:
                        raise RuntimeError(f'Stopped or timed out: {log}')
            finally:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(30)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
        return p.returncode

    def lane(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), FORCE_OWNER_TOKEN=owner,
                   PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(map(str, [CODE, ROOT])),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        while not stop.is_set() and not (OUT / 'STOP').exists():
            with mutex:
                e = next(jobs, None)
                if e is None:
                    return
                name = f'{e["item"]}_{e["seed"]:06d}'
                state['active'][str(gpu)] = name
                save(OUT / 'status.json', state)
            case = OUT / 'train' / name
            result = dict(item=e['item'], seed=e['seed'], case=str(case), passed=False)
            try:
                check_gpu(owner)
                if shutil.disk_usage(OUT).free < 8 * 1024**3:
                    raise OSError('Low disk reserve')
                case.mkdir(parents=True)
                save(case / 'entry.json', e)
                rc = child('collect_unified_transport.py', ['--entry', str(case / 'entry.json'),
                           '--config', str(OUT / 'config.json'), '--output', str(case)], env, case / 'collect.log')
                if rc:
                    raise RuntimeError(f'Collector infrastructure failure {rc}')
                a = load(case / 'attempt.json')
                replay = {}
                if a['success']:
                    rc = child('verify_unified_recording.py', ['--case', str(case)], env, case / 'replay.log')
                    if rc not in (0, 2):
                        raise RuntimeError(f'Replay infrastructure failure {rc}')
                    replay = load(case / 'replay.json')
                result.update(collection_success=a['success'], replay_verified=replay.get('verified', False),
                              passed=bool(a['success'] and replay.get('verified')),
                              failure=a.get('failure') or replay.get('error'))
            except Exception as exc:
                result['infrastructure_error'] = repr(exc)
                stop.set()
            with mutex:
                state['cases'][name] = result
                state['active'].pop(str(gpu))
                save(OUT / 'status.json', state)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, gpu) for gpu in (0, 1)]
        for f in futures:
            f.result()
    all_passed = accepted + [e for e in state['cases'].values() if e['passed']]
    ready = len(all_passed) == len({key(e) for e in all_passed}) == 150
    save(OUT / 'collection_manifest.json', dict(successful_episodes=all_passed,
         source_dataset_replaced=False, validation_unchanged=True, ready_for_zarr_assembly=ready))
    state.update(status='150_train_episodes_replayed' if ready else 'partial_train_not_promoted',
                 verified=len(all_passed), all_owned_children_exited=True)
    save(OUT / 'status.json', state)
    print(json.dumps(dict(verified=len(all_passed), ready=ready)), flush=True)


def main():
    if sys.argv[1:] == ['--prepare']:
        prepare()
        return
    import fcntl
    with (ROOT / 'data/after_contact_collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = 'unified-repair-' + uuid.uuid4().hex
        check_gpu(owner)
        accepted, pending = cases()
        OUT.mkdir()
        save(OUT / 'config.json', load(V17 / 'config.json'))
        save(OUT / 'plan.json', dict(source=str(V17), preserved=len(accepted), pending=pending,
             owner_token=owner, code_sha256={p.name: sha(p) for p in CODE.glob('*.py')}))
        collect(accepted, pending, owner)


if __name__ == '__main__':
    main()
