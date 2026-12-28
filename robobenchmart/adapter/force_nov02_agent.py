"""One fixed Beijing window, truthful venv process names, task-owned cleanup only."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


ROOT = Path('/ssd/force')


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)


def environment():
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('CUDA_LAUNCH_BLOCKING', None)
    env.update(HOME=str(ROOT/'home'), TMPDIR=str(ROOT/'tmp'),
        PYTHONPATH=':'.join(str(ROOT/p) for p in ['runtime/overlay', 'project', 'dexgraspvla', 'control']),
        PYTHONPYCACHEPREFIX=str(ROOT/'cache/pycache'), LD_LIBRARY_PATH=str(ROOT/'runtime/base/lib'),
        PATH=str(ROOT/'.venv/bin')+':/usr/bin:/bin', XDG_CACHE_HOME=str(ROOT/'cache'),
        TORCH_HOME=str(ROOT/'cache/torch'), HF_HOME=str(ROOT/'cache/huggingface'),
        CUDA_CACHE_PATH=str(ROOT/'cache/cuda'), XFORMERS_DISABLED='1', OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline',
        NCCL_IB_DISABLE='1', NCCL_DEBUG='WARN', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    return env


def resource_gate():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    inventory = {int(parts[0]): (parts[1].strip(), int(parts[2]))
                 for parts in [line.split(',') for line in rows.splitlines() if line.strip()]}
    if not all(index in inventory for index in range(4, 8)):
        return False, 'GPU4-7 missing', {}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                                    '--format=csv,noheader'], text=True)
    busy = [line for line in apps.splitlines() if any(inventory[index][0] in line for index in range(4, 8))]
    if busy or any(inventory[index][1] > 128 for index in range(4, 8)):
        return False, 'GPU4-7 occupied: '+str(busy), inventory
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            command = (proc/'cmdline').read_bytes().replace(b'\0', b' ').decode()
        except (OSError, UnicodeError):
            continue
        if 'lingbot-va-validation' in command and ('run_performance.py' in command or 'launch_eight_gpu.py' in command):
            return False, 'Protected LingBot-VA performance evaluation is active', inventory
        if '/ssd/force/control/force_ddp_train.py' in command or '/ssd/force/control/force_fast_train.py' in command:
            return False, 'Existing FORCE training process', inventory
    return True, 'GPU4-7 free; no protected evaluation or existing trainer', inventory


def ticks(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    return text[text.rfind(')')+2:].split()[19]


def owned(run, token):
    try:
        return (ticks(run['pid']) == run['start_ticks']
                and os.getpgid(run['pid']) == run['pgid']
                and ('FORCE_OWNER_TOKEN='+token).encode() in Path(f"/proc/{run['pid']}/environ").read_bytes().split(b'\0'))
    except (OSError, ProcessLookupError):
        return False


def cleanup_groups(control, plan, sig):
    registry = control/'owned_training_groups.json'
    if not registry.exists():
        return []
    data = json.loads(registry.read_text())
    if data['owner_token'] != plan['owner_token']:
        raise RuntimeError('Wrong ownership registry')
    signals = []
    for run in data['runs']:
        # Verify every still-live member even if its parent has already exited.
        matches = []
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                pid = int(proc.name)
                if os.getpgid(pid) != run['pgid']:
                    continue
                if ('FORCE_OWNER_TOKEN='+plan['owner_token']).encode() in (proc/'environ').read_bytes().split(b'\0'):
                    matches.append(pid)
            except (OSError, ProcessLookupError):
                continue
        if matches:
            os.killpg(run['pgid'], sig)
            signals.append({'pgid': run['pgid'], 'signal': int(sig), 'verified_members': matches})
    return signals


def watchdog(plan_path, plan, control):
    now = time.time()-plan['clock_offset_seconds']
    end = time.monotonic()+plan['end_epoch']-now
    save = end-(plan['end_epoch']-plan['save_stop_epoch'])
    while time.monotonic() < save:
        time.sleep(min(2, save-time.monotonic()))
    (control/'STOP').touch()
    signals = []
    for sig, due in [(signal.SIGTERM, end-10), (signal.SIGKILL, end-.2)]:
        while time.monotonic() < due:
            time.sleep(min(1, due-time.monotonic()))
        signals.extend(cleanup_groups(control, plan, sig))
    write(control/'deadline_report.json', {'window_closed': True, 'signals': signals,
          'time_client_epoch': time.time()-plan['clock_offset_seconds'], 'plan': str(plan_path)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--watchdog', action='store_true')
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    control = Path(plan['control_dir'])
    if plan['root'] != str(ROOT) or not control.resolve().is_relative_to(ROOT/'control'):
        raise RuntimeError('All task paths must remain under /ssd/force')
    if args.watchdog:
        return watchdog(plan_path, plan, control)
    lock = (ROOT/'control/training_global.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (control/'owned_training_groups.json').exists():
        raise RuntimeError('Existing ownership registry; no automatic duplicate or restart')
    env = environment()
    env['CUDA_VISIBLE_DEVICES'] = ''
    watch_log = (control/'watchdog.log').open('a')
    watch = subprocess.Popen([sys.executable, '-u', str(ROOT/'control/force_nov02_agent.py'),
        '--plan', str(plan_path), '--watchdog'], cwd=ROOT, env=env, stdout=watch_log,
        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    state = {'status': 'armed_waiting_0230', 'training_started': False, 'pid': os.getpid(),
             'watchdog_pid': watch.pid, 'start_client_epoch': plan['start_epoch'], 'end_client_epoch': plan['end_epoch']}
    write(control/'status.json', state)
    begin = time.monotonic()+plan['start_epoch']-(time.time()-plan['clock_offset_seconds'])
    end = time.monotonic()+plan['end_epoch']-(time.time()-plan['clock_offset_seconds'])
    while time.monotonic() < begin:
        time.sleep(min(.5, begin-time.monotonic()))
    current = time.time()-plan['clock_offset_seconds']
    free, reason, inventory = resource_gate()
    state.update(gate_time_client_epoch=current, resource_gate=reason)
    if current > plan['start_epoch']+10:
        free, reason = False, 'Missed exact start gate; no late catch-up training'
    benchmarks = {}
    for variant in ['scratch', 'warm']:
        path = control/f'{variant}_benchmark.json'
        if not path.exists():
            free, reason = False, 'Required finite H100 preflight/benchmark missing: '+variant
        else:
            benchmarks[variant] = json.loads(path.read_text())
    if not (control/'cpu_preflight_passed.json').exists():
        free, reason = False, 'CPU/data/checkpoint preflight missing'
    for variant in ['scratch', 'warm']:
        for rank in range(2):
            p = control/f'{variant}_rank{rank}_ddp_preflight.json'
            if not p.exists() or json.loads(p.read_text()).get('passed') is not True:
                free, reason = False, 'Required finite two-rank H100 preflight missing'
    children = []
    registry = {'owner_token': plan['owner_token'], 'runs': []}
    if free:
        for port in plan['master_ports'].values():
            with socket.socket() as test:
                test.bind(('127.0.0.1', port))
        for variant, devices in [('scratch', [4, 5]), ('warm', [6, 7])]:
            for rank in range(2):
                run_env = environment()
                run_env.update(CUDA_VISIBLE_DEVICES=','.join(inventory[gpu][0] for gpu in devices),
                    FORCE_OWNER_TOKEN=plan['owner_token'], RANK=str(rank), LOCAL_RANK=str(rank),
                    WORLD_SIZE='2', MASTER_ADDR='127.0.0.1', MASTER_PORT=str(plan['master_ports'][variant]))
                log = (control/f'{variant}_rank{rank}.log').open('a')
                child = subprocess.Popen(['.venv/bin/python', '-u', 'control/force_fast_train.py',
                    '--plan', str(plan_path), '--variant', variant], cwd=ROOT, env=run_env,
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                run = {'variant': variant, 'rank': rank, 'physical_gpu': devices[rank], 'pid': child.pid,
                       'pgid': child.pid, 'start_ticks': ticks(child.pid), 'launched_at': time.time()-plan['clock_offset_seconds']}
                registry['runs'].append(run)
                children.append((run, child))
                write(control/'owned_training_groups.json', registry)
        state.update(status='training_starting', training_started=True, runs=registry['runs'], benchmarks=benchmarks)
    else:
        state.update(status='start_gate_blocked_no_training_this_window', resource_gate=reason, skip_late_start=True)
    write(control/'status.json', state)
    checked_names = False
    while time.monotonic() < end:
        if children:
            exits = {f"{run['variant']}_{run['rank']}": child.poll() for run, child in children}
            state['exit_codes'] = exits
            if any(value not in (None, 0) for value in exits.values()):
                (control/'STOP').touch()
                state['status'] = 'training_failed_stop_requested'
            elif all(value == 0 for value in exits.values()):
                state['status'] = 'training_completed_or_saved'
            if not checked_names:
                rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                                '--format=csv,noheader'], text=True)
                names = {int(row.split(',', 1)[0]): row.split(',', 1)[1].strip()
                         for row in rows.splitlines() if row.split(',', 1)[0].strip().isdigit()}
                if all(run['pid'] in names for run, child in children):
                    observed = {str(run['physical_gpu']): names[run['pid']] for run, child in children}
                    state['nvidia_process_names'] = observed
                    checked_names = True
                    if set(observed.values()) != {'.venv/bin/python'}:
                        (control/'STOP').touch()
                        state['status'] = 'unexpected_interpreter_display_stop_requested'
                    elif not any(value not in (None, 0) for value in exits.values()):
                        state['status'] = 'training'
        state['updated_at_client_epoch'] = time.time()-plan['clock_offset_seconds']
        write(control/'status.json', state)
        time.sleep(min(5, max(0, end-time.monotonic())))
    watch.wait(timeout=15)
    for run, child in children:
        child.wait(timeout=15)
    state.update(window_closed=True, status='window_closed_training_saved' if children else 'window_closed_training_not_started',
                 final_time_client_epoch=time.time()-plan['clock_offset_seconds'])
    state['final_checkpoints'] = {}
    for variant in ['scratch', 'warm']:
        path = ROOT/'outputs/20261102'/variant/'progress.json'
        if path.exists():
            state['final_checkpoints'][variant] = json.loads(path.read_text())
    state['all_owned_children_exited'] = all(child.poll() is not None for run, child in children)
    write(control/'status.json', state)


if __name__ == '__main__':
    main()
