"""One-shot comparison recovery after the OBSERVED_RELATIVE scoping error."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import symtable
import sys
import time


ROOT = Path('/work/storage/depth')
PREFIX = 'depth_grasp_pilot50_'
OUT = ROOT / (PREFIX + 'eval_import_recovery_v01')
CASES = ('late_corrective_dit_v01', 'corrective_grip_latch_v01',
         'corrective_velocity_dit_v01', 'target_relative_observation_dit_v01',
         'corrective_arm_dynamics_v01')
EVAL = 'evaluate_depth_grasp_rebuilt_scene.py'
BAD = b'        from depth_grasp_action_encoding import OBSERVED_RELATIVE'
ERROR = "UnboundLocalError: local variable 'OBSERVED_RELATIVE' referenced before assignment"


def original(name):
    return ROOT / (PREFIX + name)


def fixed_source(data):
    lines = data.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.rstrip(b'\r\n') == BAD]
    if len(matches) != 1:
        raise ValueError('Expected one redundant local import')
    del lines[matches[0]]
    fixed = b''.join(lines)
    compile(fixed, EVAL, 'exec')
    table = symtable.symtable(fixed.decode('utf-8'), EVAL, 'exec')
    main = next(child for child in table.get_children() if child.get_name() == 'main')
    if not main.lookup('OBSERVED_RELATIVE').is_global():
        raise ValueError('Relative action constant is still locally shadowed')
    return fixed


def helpers():
    sys.path.insert(0, str(original(CASES[1]) / 'code'))
    import queue_depth_grasp_endpoint_probe as h
    return h


def verify_old(h, source):
    if not h.quiescent(source) or h.read(source / 'status.json')['phase'] != 'failed':
        raise ValueError(f'Original job is not terminal: {source}')
    if ERROR not in (source / 'run.log').read_text(encoding='utf-8'):
        raise ValueError(f'Original failure is not the verified import error: {source}')
    if any((source / 'comparison').iterdir()) or (source / 'STOP').exists():
        raise ValueError(f'Original job has result evidence or STOP: {source}')
    launch = h.read(source / 'launch.json')
    if h.sha((source / 'code_hashes.json').read_bytes()) != launch['code_manifest_sha256']:
        raise ValueError(f'Original manifest differs from its launch receipt: {source}')
    h.check_frozen(source / 'code', h.read(source / 'code_hashes.json'))


def comparison_command(h, case, child):
    early = original('corrective_relative_dit_v03')
    aligned = original('opening_aligned_dit_v01') / 'aligned'
    base = early / 'comparison'
    command = [str(h.PY), '-B', '-u', str(child / 'code' / EVAL),
               '--run', str(h.RUN), '--rebuilt', str(h.BASE), '--output', str(child / 'comparison'),
               '--aligned', str(aligned)]
    fit = (early if case in (CASES[1], CASES[4]) else original(case)) / 'fit'
    if case != CASES[3]:
        command += ['--corrective', str(early / 'capture')]
    flags = {
        CASES[0]: ['--late-corrective', str(original(case) / 'capture')],
        CASES[1]: ['--paired-grip-latch-baseline', str(base)],
        CASES[2]: ['--joint-velocity'],
        CASES[3]: ['--target-relative-observation'],
        CASES[4]: ['--arm-dynamics-baseline', str(base)],
    }
    return command + ['--prefix-dit', str(fit)] + flags[case], fit


def gpu_free(h):
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0'
            or h.command('nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader') != h.GPU_UUID
            or h.command('nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader')):
        raise RuntimeError('GPU0 unavailable; no existing process modified')


def worker():
    import fcntl
    h = helpers()
    results = {}

    def status(phase, **fields):
        h.write(OUT / 'status.json', dict(pid=os.getpid(), phase=phase, results=results, **fields))

    try:
        end = time.monotonic() + 30
        while not (OUT / 'launch.json').is_file():
            if time.monotonic() >= end:
                raise TimeoutError('Missing recovery launch receipt')
            time.sleep(.1)
        receipt = h.read(OUT / 'launch.json')
        if (receipt['pid'] != os.getpid() or receipt['start_ticks'] != h.identity(Path('/proc/self'))[1]
                or receipt['owner_token_sha256'] != h.sha(os.environ['FORCE_OWNER_TOKEN'].encode())
                or receipt['source_sha256'] != h.sha(Path(__file__).read_bytes())):
            raise ValueError('Recovery launch identity changed')
        with ExitStack() as stack:
            for path in (h.RUN.parent / 'after_contact_collection.lock', h.RUN / 'evaluations/replay_gpu0.lock'):
                lock = stack.enter_context(path.open('rb'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for case in CASES:
                if (OUT / 'STOP').exists():
                    status('not_started', reason='STOP requested between comparisons')
                    return
                h.check_volume(OUT)
                gpu_free(h)
                source, child = original(case), OUT / case
                verify_old(h, source)
                child.mkdir()
                code = child / 'code'
                code.mkdir()
                hashes = h.read(source / 'code_hashes.json')
                for name in hashes:
                    raw = (source / 'code' / name).read_bytes()
                    if h.sha(raw) != hashes[name]:
                        raise ValueError(f'Frozen source changed during copy: {name}')
                    (code / name).write_bytes(fixed_source(raw) if name == EVAL else raw)
                original_eval_sha = hashes[EVAL]
                hashes[EVAL] = h.sha((code / EVAL).read_bytes())
                h.check_frozen(code, hashes)
                argv, fit = comparison_command(h, case, child)
                weight_hash = h.read(fit / 'finished.json')['candidate_sha256']
                if h.sha((fit / 'latest.pt').read_bytes()) != weight_hash:
                    raise ValueError('Saved checkpoint no longer matches training receipt')
                h.write(child / 'plan.json', dict(argv=argv, old_evaluator_sha256=original_eval_sha,
                        code_hashes=hashes, checkpoint_sha256=weight_hash, old_comparison=str(source / 'comparison')))
                status('evaluating', case=case, checkpoint_sha256=weight_hash)
                with (child / 'run.log').open('xb') as log:
                    run = subprocess.run(argv, cwd=child, stdout=log, stderr=subprocess.STDOUT, timeout=21600)
                if run.returncode:
                    results[case] = dict(status='failed', returncode=run.returncode)
                    continue
                output = child / 'comparison'
                final = h.read(output / 'finished.json')
                protocol = h.read(output / 'protocol.json')
                if (final['columns'] != 36 or len(h.read(output / 'summary.json')) != 36
                        or final['promoted'] or protocol['checkpoint_sha256'] != weight_hash):
                    raise ValueError('Recovered comparison receipt does not match its fixed roster or weight')
                results[case] = dict(status='finished', comparison=final)
        status('failed' if any(v['status'] == 'failed' for v in results.values()) else 'finished')
    except Exception as exc:
        status('failed', reason=str(exc))
        raise


def stage(source):
    h = helpers()
    h.check_volume(ROOT)
    for case in CASES:
        old = original(case)
        verify_old(h, old)
        fixed_source((old / 'code' / EVAL).read_bytes())
    OUT.mkdir(mode=0o700)
    script = OUT / 'recover_depth_grasp_eval_import.py'
    script.write_bytes(source)
    (OUT / 'tmp').mkdir()
    token = secrets.token_hex(32)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TMPDIR=str(OUT / 'tmp'), FORCE_OWNER_TOKEN=token)
    with (OUT / 'run.log').open('xb') as log:
        proc = subprocess.Popen([str(h.PY), '-B', '-u', str(script)], cwd=OUT, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    receipt = dict(pid=proc.pid, start_ticks=h.identity(Path('/proc') / str(proc.pid))[1], gpu=0,
                   source_sha256=h.sha(source), owner_token_sha256=h.sha(token.encode()))
    h.write(OUT / 'launch.json', receipt)
    print(json.dumps(dict(output=str(OUT), **receipt)))


if __name__ == '__main__':
    worker()
