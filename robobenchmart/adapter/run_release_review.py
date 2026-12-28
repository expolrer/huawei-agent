"""Recheck censored release observations, after the original diagnostic exits."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import uuid

from evaluate_oracle_check10 import save, sha
from evaluate_selected_comparison import complete_result_rows, designated_success, export_videos
from release_review_rules import censored_candidate, derive_evaluator

ROOT = Path(__file__).resolve().parent
DEX = Path.home()/'robot/dexgraspvla'
RBM = Path.home()/'robot/RoboBenchMart'


def identity_alive(record):
    try:
        p = Path('/proc')/str(record['pid'])
        ticks = p.joinpath('stat').read_text().split(')')[-1].split()[19]
        command = [x.decode() for x in p.joinpath('cmdline').read_bytes().split(b'\0') if x]
        return ticks == record['start_ticks'] and command == record['command']
    except (OSError, ProcessLookupError):
        return False


def gpu_apps():
    result = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                      '--format=csv,noheader'], text=True)
    return [line for line in result.splitlines() if line.strip()]


def select_cases(primary, diagnostic, protocol):
    cases = []
    for model in protocol['models']:
        for item, spec in protocol['items'].items():
            group = primary/f'{model}_{item}_oracle10'
            rows = complete_result_rows(group)
            if (len(rows) != 10 or {r['seed'] for r in rows} != set(spec['seeds'])
                    or any(r.get('status') == 'exception' for r in rows)):
                raise RuntimeError('Incomplete original fixed-seed evaluation')
            for row in rows:
                if censored_candidate(row, protocol['horizon']):
                    cases.append(dict(id=f'primary_{model}_{item}_{row["seed"]}',
                        original_group=str(group), original_row=row, model=model, item=item,
                        seed=row['seed'], chunk=protocol['action_chunk'], horizon=protocol['horizon'],
                        source='primary250'))
    plan = json.loads((diagnostic/'plan.json').read_text())
    for config in plan['cases']:
        group = diagnostic/config['id']
        rows = complete_result_rows(group)
        if len(rows) != 1 or rows[0].get('status') == 'exception':
            raise RuntimeError('Incomplete original chunk diagnostic')
        if censored_candidate(rows[0], config['horizon']):
            cases.append(dict(id='diagnostic_'+config['id'], original_group=str(group),
                original_row=rows[0], model='scratch_latest', item='stars', seed=config['seed'],
                chunk=config['chunk'], horizon=config['horizon'], source='chunk15'))
    return cases


def verify_reproduction(case, config, row):
    import numpy as np
    from chunk_trace_metrics import delivered_error
    seed = config['seed']
    original = Path(config['original_group'])
    filename = f'seed_{seed:06d}_oracle_actions.npz'
    with np.load(original/filename, allow_pickle=False) as d:
        old = d['full_actions']
    with np.load(case/filename, allow_pickle=False) as d:
        new = d['full_actions']
    if len(new) < len(old):
        raise ValueError('Review ended before original endpoint; cannot attribute effect to stop rule')
    prefix_error = float(np.abs(new[:len(old)]-old).max())
    if prefix_error != 0:
        raise ValueError('Original action prefix changed; do not merge or interpret as paired continuation')
    if row['target_actor'] != config['original_row']['target_actor']:
        raise ValueError('Target instance changed')
    queries = [json.loads(x) for x in (case/'trace/queries.jsonl').read_text().splitlines() if x.strip()]
    blocks = []
    mask_queries = 0
    with np.load(original/f'seed_{seed:06d}_oracle_audit_masks.npz', allow_pickle=False) as d:
        masks = d['masks']
        for i, q in enumerate(queries):
            if q['query_index'] != i or q['control_step'] != i*config['chunk']:
                raise ValueError('Trace query order changed')
            with np.load(q['trace_file'], allow_pickle=False) as trace:
                blocks.append(trace['action32'])
                if q['control_step'] < len(old):
                    if not np.array_equal(trace['head_mask'], masks[q['control_step'], ..., 0]):
                        raise ValueError('Policy head GT mask differs before original endpoint')
                    mask_queries += 1
    if delivered_error(blocks, new, config['chunk']) != 0:
        raise ValueError('Actually delivered actions differ from saved forecasts')
    if row['first_environment_success_step'] != config['original_row']['steps']:
        raise ValueError('First environment success no longer matches original endpoint')
    return dict(action_prefix_max_error=prefix_error, prefix_steps=len(old),
                matching_pre_endpoint_mask_queries=mask_queries,
                additional_control_steps=len(new)-len(old), full_forecasts_saved=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    out = args.plan.parent
    primary, diagnostic = Path(plan['primary']), Path(plan['diagnostic'])
    lock = (out/'agent.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'status.json').exists():
        raise RuntimeError('Review already initialized; do not duplicate')
    state = dict(status='waiting_for_chunk_diagnostic', cases={}, gpu_used=False,
                 original_results_modified=False, selected_review_not_benchmark=True)
    def persist():
        save(out/'status.json', state)
    persist()
    start = time.monotonic()
    while True:
        if (out/'STOP').exists():
            state['status'] = 'stopped_before_launch'; persist(); return
        dependency = json.loads((diagnostic/'status.json').read_text())
        if dependency['status'] == 'blocked':
            raise RuntimeError('Original diagnostic blocked; no review GPU work launched')
        if dependency['status'] == 'complete' and not identity_alive(plan['protected_agent']):
            if not dependency.get('all_diagnostic_children_exited'):
                raise RuntimeError('Original child cleanup not confirmed')
            break
        if dependency['status'] != 'complete' and not identity_alive(plan['protected_agent']):
            raise RuntimeError('Original diagnostic exited without completion')
        if time.monotonic()-start > 48*3600:
            raise RuntimeError('Dependency wait expired')
        state['dependency_status'] = dependency['status']; persist(); time.sleep(15)
    for name, digest in plan['source_sha256'].items():
        if sha(Path(name)) != digest:
            raise RuntimeError('Pinned source identity changed: '+name)
    if sha(primary/'protocol.json') != plan['primary_protocol_sha256']:
        raise RuntimeError('Primary protocol changed')
    main_state = json.loads((primary/'queue_status.json').read_text())
    if main_state['status'] != 'complete' or not main_state.get('all_owned_children_exited'):
        raise RuntimeError('Primary not safely completed')
    if gpu_apps():
        raise RuntimeError('Other compute owner present; no sharing/preemption')
    shared = (ROOT/'data/after_contact_collection.lock').open('a')
    fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads((primary/'protocol.json').read_text())
    cases = select_cases(primary, diagnostic, protocol)
    source = primary/'eval_selected_oracle.py'
    if sha(source) != protocol['evaluator_sha256']:
        raise RuntimeError('Original evaluator changed')
    evaluator = out/'eval_release_v2.py'
    evaluator.write_text(derive_evaluator(source.read_text()))
    original_hashes = {}
    for config in cases:
        g = Path(config['original_group'])
        for name in ['results_oracle.jsonl', f'seed_{config["seed"]:06d}_oracle_actions.npz',
                     f'seed_{config["seed"]:06d}_oracle_audit_masks.npz']:
            original_hashes[str(g/name)] = sha(g/name)
    save(out/'protocol.json', dict(version='release_v2', cases=cases,
        primary_protocol_sha256=plan['primary_protocol_sha256'], original_sha256=original_hashes,
        evaluator_sha256=sha(evaluator), source_sha256=plan['source_sha256'],
        change='Defer success-only termination while held; stop at release plus current success, '
               'original horizon, explicit failure, other termination, truncation or body drift',
        selected_censored_cases_only=True, not_a_new_success_rate_estimate=True,
        original_results_immutable=True, no_retries=True, mask_mode='oracle',
        action_sampling_and_horizon_unchanged=True, no_settling_test_claimed=True))
    state.update(status='review_running', expected=len(cases), gpu_used=bool(cases))
    owner = 'release-review-'+uuid.uuid4().hex
    state['owner_token'] = owner; persist()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES':'0', 'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2',
           'XFORMERS_DISABLED':'1', 'PYTHONDONTWRITEBYTECODE':'1', 'FORCE_OWNER_TOKEN':owner,
           'PYTHONPATH':os.pathsep.join(map(str, [ROOT, DEX, DEX/'scripts']))}
    policy = simulation = None
    interrupted = False
    def interrupt(*_):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    def stop_owned(child):
        if child is None or child.poll() is not None:
            return
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if os.getpgid(int(proc.name)) != child.pid:
                    continue
                flags = dict(x.split(b'=', 1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
                if flags.get(b'FORCE_OWNER_TOKEN', b'').decode() != owner:
                    raise RuntimeError('Refusing to signal foreign process group')
            except (FileNotFoundError, ProcessLookupError):
                pass
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
    try:
        for index, config in enumerate(cases):
            if interrupted or (out/'STOP').exists():
                raise RuntimeError('Review stopped')
            if gpu_apps():
                raise RuntimeError('New compute owner between cases; do not share')
            if shutil.disk_usage(out).free < 8*1024**3:
                raise OSError('Insufficient reserve; preserve results')
            model = protocol['models'][config['model']]
            if sha(Path(model['path'])) != model['sha256']:
                raise RuntimeError('Model identity changed')
            case = out/config['id']; case.mkdir()
            state['active'] = config; persist()
            port = 19320+index
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', port))
            cmd = [str(DEX/'venvs/dexgraspvla-full/bin/python'), '-u', '-B', str(ROOT/'trace_oracle_chunk_server.py'),
                   '--checkpoint', model['path'], '--port', str(port), '--chunk', str(config['chunk']),
                   '--trace', str(case/'trace')]
            with (case/'policy.log').open('ab', buffering=0) as log:
                policy = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(case/'policy_launch.json', dict(pid=policy.pid, command=cmd, owner_token=owner))
            deadline = time.monotonic()+600
            while True:
                if policy.poll() is not None:
                    raise RuntimeError('Review controller failed')
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=1):
                        break
                except OSError:
                    pass
                if interrupted or time.monotonic() > deadline:
                    raise RuntimeError('Controller startup timed out/stopped')
                time.sleep(2)
            spec = protocol['items'][config['item']]
            cmd = [str(RBM/'.venv/bin/python'), '-u', '-B', str(evaluator), '--scene-dir', spec['scene'],
                   '--env-id', spec['env_id'], '--seeds-json', spec['seeds_json'],
                   '--validation-manifest', spec['manifest'], '--output', str(case), '--mask-mode', 'oracle',
                   '--policy-port', str(port), '--first', str(spec['seeds'].index(config['seed'])), '--count', '1',
                   '--horizon', str(config['horizon']), '--save-video', '--video-size', '512', '--highres-grounding',
                   '--audit-targets', '--audit-stride', '1', '--save-audit-masks', '--verified-video-mode', '--fail-fast']
            if config['item'] in ['nestle', 'slam']:
                cmd.append('--no-debug-seed')
            with (case/'eval.log').open('ab', buffering=0) as log:
                simulation = subprocess.Popen(cmd, env=env, cwd=RBM, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(case/'eval_launch.json', dict(pid=simulation.pid, command=cmd, owner_token=owner))
            deadline = time.monotonic()+3600
            while simulation.poll() is None:
                if interrupted or (out/'STOP').exists() or time.monotonic() > deadline:
                    raise RuntimeError('Review case timed out/stopped')
                time.sleep(2)
            if simulation.returncode:
                raise RuntimeError('Review infrastructure error; preserve evidence, no retry')
            simulation = None
            rows = complete_result_rows(case)
            if len(rows) != 1 or rows[0].get('status') == 'exception' or rows[0]['seed'] != config['seed']:
                raise RuntimeError('Review result identity/completion mismatch')
            row = rows[0]
            reproduction = verify_reproduction(case, config, row)
            export_videos(case, row)
            summary = dict(config=config, environment_success=row['environment_success'],
                           full_pick_place_release=designated_success(row), steps=row['steps'],
                           terminal_reason=row['terminal_reason'], reproduction=reproduction)
            save(case/'review_summary.json', summary)
            state['cases'][config['id']] = summary; persist()
            stop_owned(policy); policy = None; time.sleep(3)
        for name, digest in original_hashes.items():
            if sha(Path(name)) != digest:
                raise RuntimeError('Original result identity changed')
        state.update(status='complete', active=None, original_results_verified_unchanged=True,
                     all_review_children_exited=True)
        persist(); save(out/'results_summary.json', state)
    finally:
        stop_owned(simulation); stop_owned(policy)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import sys
        import traceback
        traceback.print_exc()
        if '--plan' in sys.argv:
            out = Path(sys.argv[sys.argv.index('--plan')+1]).parent
            state = json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
            state.update(status='blocked', error=repr(exc), original_processes_not_signaled=True)
            save(out/'status.json', state)
        raise
