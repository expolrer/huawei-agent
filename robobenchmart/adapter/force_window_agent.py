"""CPU-only unpack/preflight; launch only inside the authorized free-GPU window."""
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

ROOT = Path('/ssd/force')


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


class Chunks(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def read(self, count=-1):
        if count < 0: raise ValueError('Streaming reads must be bounded')
        data = []
        while count:
            if self.current is None:
                try: self.current = next(self.paths).open('rb')
                except StopIteration: break
            block = self.current.read(count)
            if block:
                data.append(block); count -= len(block)
            else:
                self.current.close(); self.current = None
        return b''.join(data)

    def close(self):
        if self.current: self.current.close()
        super().close()


def unpack(phase):
    if (ROOT/'migration'/f'{phase}.extracted.json').exists(): return True
    folder = ROOT/'_incoming'/phase
    complete = folder/'complete.json'
    if not complete.exists(): return False
    metadata = json.loads(complete.read_text())
    paths = []
    for chunk in metadata['chunks']:
        path = folder/chunk['name']
        if path.parent != folder or path.stat().st_size != chunk['bytes']:
            raise RuntimeError('Invalid archive chunk path or length')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''): digest.update(block)
        if digest.hexdigest() != chunk['sha256']: raise RuntimeError('Archive chunk hash mismatch')
        paths.append(path)
    with Chunks(paths) as stream, tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            target = ROOT/member.name
            if not target.resolve().is_relative_to(ROOT) or member.isdev() or member.isfifo():
                raise RuntimeError('Unsafe archive member: '+member.name)
            if member.issym():
                linked = target.parent/member.linkname
                if not linked.resolve().is_relative_to(ROOT):
                    raise RuntimeError('Archive symlink escapes /ssd/force: '+member.name)
            if member.islnk() and not (ROOT/member.linkname).resolve().is_relative_to(ROOT):
                raise RuntimeError('Archive hardlink escapes /ssd/force')
            archive.extract(member, path=ROOT, set_attrs=True)
    write(ROOT/'migration'/f'{phase}.extracted.json', metadata)
    return True


def environment():
    env = os.environ.copy()
    env.update(HOME=str(ROOT/'home'), TMPDIR=str(ROOT/'tmp'),
        XDG_CACHE_HOME=str(ROOT/'cache'), TORCH_HOME=str(ROOT/'cache/torch'),
        HF_HOME=str(ROOT/'cache/huggingface'), CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
        PYTHONPYCACHEPREFIX=str(ROOT/'cache/pycache'), PYTHONHOME=str(ROOT/'runtime/base'),
        PYTHONPATH=':'.join(str(ROOT/p) for p in ['runtime/overlay', 'project', 'dexgraspvla', 'control']),
        LD_LIBRARY_PATH=str(ROOT/'runtime/base/lib'),
        PATH=str(ROOT/'runtime/base/bin')+':/usr/bin:/bin',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', XFORMERS_DISABLED='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline',
        WANDB_DIR=str(ROOT/'outputs'), NCCL_IB_DISABLE='1')
    return env


def resource_gate():
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                         '--format=csv,noheader,nounits'], text=True)
    uuid = {int(row.split(',')[0]): row.split(',')[1].strip() for row in inventory.splitlines() if row.strip()}
    if not all(index in uuid for index in range(4, 8)): return False, 'GPU4-7 missing', uuid
    busy = [row for row in rows.splitlines() if any(uuid[index] in row for index in range(4, 8))]
    if busy: return False, 'GPU4-7 occupied: '+'; '.join(busy), uuid
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try: cmd = (proc/'cmdline').read_bytes().replace(b'\0', b' ').decode()
        except (OSError, UnicodeError): continue
        if 'lingbot-va-validation' in cmd and ('run_performance.py' in cmd or 'launch_eight_gpu.py' in cmd):
            return False, 'Protected LingBot-VA performance evaluation still active', uuid
    return True, 'No competing GPU4-7 process or protected evaluation', uuid


def main():
    import fcntl
    lock = (ROOT/'control/agent.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_path = ROOT/'control/window_plan.json'
    plan = json.loads(plan_path.read_text())
    corrected_now = lambda: time.time()-plan['clock_offset_seconds']
    end_monotonic = time.monotonic()+plan['end_epoch']-corrected_now()
    begin_monotonic = time.monotonic()+plan['start_epoch']-corrected_now()
    stop_monotonic = time.monotonic()+plan['save_stop_epoch']-corrected_now()
    registry_path = ROOT/'control/owned_training_groups.json'
    if registry_path.exists():
        raise RuntimeError('Training ownership registry exists; inspect before any restart')
    watch = subprocess.Popen([sys.executable, '-u', str(ROOT/'control/force_window_agent.py'), '--watchdog'],
        cwd=ROOT, stdout=(ROOT/'logs/watchdog.log').open('a'), stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True)
    write(ROOT/'control/watchdog_launch.json', {'pid': watch.pid})
    state = {'status': 'receiving', 'training_started': False, 'extracted': [], 'watchdog_pid': watch.pid}
    children = []
    ready = False
    while True:
        try:
            source_plan = ROOT/'_incoming/plan.json'
            if source_plan.exists():
                transfer = json.loads(source_plan.read_text())
                for phase in transfer['phases']:
                    if phase in state['extracted']: continue
                    if unpack(phase):
                        state['extracted'].append(phase)
                        write(ROOT/'control/status.json', state)
                    else: break
                if not ready and set(transfer['essentials']).issubset(state['extracted']):
                    state['status'] = 'cpu_preflight'
                    write(ROOT/'control/status.json', state)
                    py = ROOT/'runtime/base/bin/python'
                    env = environment(); env['CUDA_VISIBLE_DEVICES'] = ''
                    code = ('import sys,torch,torchvision,dill,hydra,zarr,numcodecs,diffusers,accelerate,einops; '
                            'import controller.policy.dexgraspvla_controller,multi_item_train_val_dataset; '
                            'print(sys.prefix,torch.__version__)')
                    with (ROOT/'logs/cpu_preflight.log').open('w') as log:
                        subprocess.run([str(py), '-u', '-c', code], cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=180, check=True)
                        subprocess.run([str(py), '-u', str(ROOT/'control/test_force_ddp.py')], cwd=ROOT,
                                       env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=True)
                    snapshot = transfer['snapshot']
                    for run in snapshot['runs']:
                        path = ROOT/'snapshots/20261024_214321'/run['variant']/'checkpoint.ckpt'
                        digest = hashlib.sha256()
                        with path.open('rb') as stream:
                            for block in iter(lambda: stream.read(8*1024*1024), b''): digest.update(block)
                        if digest.hexdigest() != run['checkpoint_sha256']: raise RuntimeError('Checkpoint hash mismatch')
                    ready = True
                    state['status'] = 'ready_waiting_window_and_free_gpus'
            if ready and not children and not state['training_started'] and begin_monotonic <= time.monotonic() < stop_monotonic:
                free, reason, uuid = resource_gate()
                state['resource_gate'] = reason
                if free:
                    env = environment()
                    for variant, gpus in [('scratch', [4, 5]), ('warm', [6, 7])]:
                        env_run = env.copy()
                        env_run.update(CUDA_VISIBLE_DEVICES=','.join(uuid[gpu] for gpu in gpus),
                                       FORCE_OWNER_TOKEN=plan['owner_token'])
                        command = [str(ROOT/'runtime/base/bin/python'), '-u', '-m', 'torch.distributed.run',
                            '--standalone', '--nnodes=1', '--nproc-per-node=2', str(ROOT/'control/force_ddp_train.py'),
                            '--plan', str(plan_path), '--variant', variant]
                        stream = (ROOT/'logs'/f'{variant}_ddp.log').open('a')
                        child = subprocess.Popen(command, cwd=ROOT, env=env_run, stdout=stream,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                        children.append((variant, child))
                        write(registry_path, {'owner_token': plan['owner_token'],
                            'runs': [{'variant': v, 'pid': p.pid, 'pgid': p.pid} for v, p in children]})
                    state.update(status='training', training_started=True,
                                 runs=[{'variant': v, 'pid': p.pid} for v, p in children])
                else: state['status'] = 'blocked_protected_evaluation_or_busy_gpu'
            if children:
                state['exit_codes'] = {variant: child.poll() for variant, child in children}
                if any(code is not None and code != 0 for code in state['exit_codes'].values()):
                    (ROOT/'control/STOP').touch()
                    state['status'] = 'training_failed_stop_requested'
                elif all(code is not None for code in state['exit_codes'].values()):
                    state['status'] = 'training_stopped_with_checkpoints'
            state['updated_at_client_epoch'] = corrected_now()
            write(ROOT/'control/status.json', state)
            if time.monotonic() >= end_monotonic:
                if not state['training_started']: state['status'] = 'window_expired_training_not_started'
                state['window_closed'] = True
                write(ROOT/'control/status.json', state)
                break
        except Exception as exc:
            state.update(status='preparation_failed_training_blocked', error=repr(exc))
            write(ROOT/'control/status.json', state)
            raise
        time.sleep(15)


def watchdog():
    plan = json.loads((ROOT/'control/window_plan.json').read_text())
    end = time.monotonic()+plan['end_epoch']-(time.time()-plan['clock_offset_seconds'])
    save = end-(plan['end_epoch']-plan['save_stop_epoch'])
    while time.monotonic() < save: time.sleep(min(5, save-time.monotonic()))
    (ROOT/'control/STOP').touch()
    while time.monotonic() < end-10: time.sleep(min(2, end-10-time.monotonic()))
    signals = []
    for sig, deadline in [(signal.SIGTERM, end-10), (signal.SIGKILL, end)]:
        while time.monotonic() < deadline: time.sleep(min(1, deadline-time.monotonic()))
        path = ROOT/'control/owned_training_groups.json'
        if not path.exists(): continue
        registry = json.loads(path.read_text())
        if registry['owner_token'] != plan['owner_token']: raise RuntimeError('Wrong ownership registry')
        for run in registry['runs']:
            members = []
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit(): continue
                try:
                    if os.getpgid(int(proc.name)) != run['pgid']: continue
                    environment = (proc/'environ').read_bytes().split(b'\0')
                    if ('FORCE_OWNER_TOKEN='+plan['owner_token']).encode() in environment: members.append(int(proc.name))
                except (OSError, ProcessLookupError): continue
            if members:
                os.killpg(run['pgid'], sig)
                signals.append({'pgid': run['pgid'], 'signal': int(sig), 'verified_members': members})
    write(ROOT/'control/deadline_report.json', {'window_closed': True, 'signals': signals,
          'time_client_epoch': time.time()-plan['clock_offset_seconds']})


if __name__ == '__main__':
    if '--watchdog' in sys.argv: watchdog()
    else: main()
