"""Exclusive two-lane perception optimization; never starts a robot evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--version', type=Path, required=True)
    p.add_argument('--recover-gpu0', action='store_true', help='One explicit recovery of a failed preparation lane')
    args = p.parse_args()
    version = args.version.resolve()
    lock = (version / ('optimization_gpu0_recovery.lock' if args.recover_gpu0 else 'optimization.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code = version / 'code'
    dex = Path.home() / 'robot/dexgraspvla'
    full = dex / 'venvs/dexgraspvla-full/bin/python'
    qwen = dex / 'venvs/qwen3vl4b/bin/python'
    simulator = Path.home() / 'robot/RoboBenchMart/.venv/bin/python'
    manifest = version / 'data/manifest.json'
    data = json.loads(manifest.read_text())
    if data.get('official_validation_used') is not False or len(data['episodes']) != 150:
        raise ValueError('Unapproved supervision dataset')
    smoke = {**data, 'episodes': []}
    for item in ('fanta','nivea','stars','nestle','slam'):
        for split in ('train','dev'):
            smoke['episodes'].append(next(e for e in data['episodes'] if e['item']==item and e['split']==split))
    smoke_manifest = version / 'data/smoke_manifest.json'
    smoke_manifest.write_text(json.dumps(smoke, indent=2))
    state = dict(status='running', lanes={}, controller_training_resumed=False,
                 closed_loop_evaluation_started=False)
    state_file = version / ('grounding_recovery_status.json' if args.recover_gpu0 else 'optimization_status.json')
    if args.recover_gpu0:
        old = json.loads((version/'optimization_status.json').read_text())
        lane = old['lanes']['gpu0']
        pid = lane.get('pid')
        if lane['status'] != 'blocked' or (pid and Path(f'/proc/{pid}').exists()):
            raise RuntimeError('Original GPU0 lane has not demonstrably exited')
        if (version/'gpu0_recovery_receipt.json').exists():
            raise RuntimeError('Recovery already attempted; inspect without another automatic retry')
        failed = version/'render_initial_launch.json'
        failed.rename(version/'render_initial_failed_launch.json')
        (version/'gpu0_recovery_receipt.json').write_text(json.dumps(dict(
            reason='Legacy Fanta scene metadata compatibility', original_lane=lane),indent=2))
    mutex = threading.Lock()
    def update(lane, **fields):
        with mutex:
            state['lanes'].setdefault(lane, {}).update(fields)
            temporary = state_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(state, indent=2)); temporary.replace(state_file)
    env = {**os.environ, 'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2',
           'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
           'PYTHONPATH':os.pathsep.join(map(str,(version/'deps',code,version.parents[1])))}
    gpus = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    uuids = {int(line.split(',')[0]):line.split(',')[1].strip() for line in gpus.splitlines()}
    def gpu_free(gpu):
        text = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        conflicts = [line for line in text.splitlines() if line.split(',')[0].strip()==uuids[gpu]]
        if conflicts:
            raise RuntimeError('GPU conflict; will not share or stop another process: '+str(conflicts))
    def run(lane, name, command, gpu):
        if (version/'STOP_OPTIMIZATION').exists():
            raise RuntimeError('User stop marker present')
        gpu_free(gpu)
        launch = version / (name+'_launch.json')
        if launch.exists():
            raise RuntimeError('Stage already launched; inspect before any explicit resume: '+name)
        with (version/'logs'/(name+'.log')).open('ab',buffering=0) as log:
            child = subprocess.Popen([str(x) for x in command],stdout=log,stderr=subprocess.STDOUT,
                       start_new_session=True,env=env,cwd=str(code))
            launch.write_text(json.dumps(dict(pid=child.pid,command=[str(x) for x in command]),indent=2))
            update(lane,stage=name,pid=child.pid,status='running')
            while child.poll() is None:
                if (version/'STOP_OPTIMIZATION').exists():
                    child.terminate()  # Only this exact subprocess; trainers save on SIGTERM.
                    child.wait(timeout=180)
                    raise RuntimeError('User stopped optimization')
                time.sleep(3)
            if child.returncode:
                raise RuntimeError(f'{name} exited {child.returncode}; inspect its preserved log')
        update(lane,last_completed=name,pid=None)
    def lane0():
        run('gpu0','render_initial',[simulator,'-u','-B',code/'render_initial.py','--manifest',manifest,
                '--output',version/'data/grounding','--gpu','0'],0)
        grounding = version/'data/grounding/grounding_manifest.json'
        common = [qwen,'-u','-B',code/'train_qwen.py','--manifest',grounding,
                   '--base-model',dex/'assets/full_pipeline_weights/Qwen3-VL-4B-Instruct','--device','cuda:0']
        run('gpu0','qwen_smoke',common+['--output',version/'smoke/qwen','--max-steps','2',
                '--validate-every','2','--dev-limit','2','--accumulation','1'],0)
        run('gpu0','qwen_train',common+['--output',version/'qwen','--max-steps','300'],0)
        update('gpu0',status='complete')
    def lane1():
        common = [full,'-u','-B',code/'train_sam.py','train',
                  '--checkpoint',dex/'assets/full_pipeline_weights/sam_vit_h_4b8939.pth',
                  '--device','cuda:1','--no-negative-point']
        run('gpu1','sam_smoke',common+['--manifest',smoke_manifest,'--output',version/'smoke/sam','--smoke2steps'],1)
        run('gpu1','sam_train',common+['--manifest',manifest,'--output',version/'sam',
                '--max-steps','1000','--max-frames-per-episode','12'],1)
        common = [full,'-u','-B',code/'train_cutie.py','--weights',
                  dex/'third_party/Cutie/weights/cutie-base-mega.pth','--device','cuda:1']
        run('gpu1','cutie_smoke',common+['--manifest',smoke_manifest,'--output-dir',version/'smoke/cutie','--smoke'],1)
        run('gpu1','cutie_train',common+['--manifest',manifest,'--output-dir',version/'cutie',
                 '--max-steps','2000','--validation-windows','150'],1)
        update('gpu1',status='complete')
    def guard(lane, fn):
        try:
            fn()
        except Exception as exc:
            update(lane,status='blocked',error=repr(exc))
            print(lane,repr(exc),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(guard,'gpu0',lane0)]
        if not args.recover_gpu0:
            tasks.append(pool.submit(guard,'gpu1',lane1))
        for task in tasks:task.result()
    with mutex:
        state['status']='complete' if all(x['status']=='complete' for x in state['lanes'].values()) else 'blocked'
    update('queue',status=state['status'])
    print(json.dumps(state),flush=True)
    return 0 if state['status']=='complete' else 1


if __name__=='__main__':
    raise SystemExit(main())
