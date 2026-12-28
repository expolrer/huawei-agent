"""Explicit, bounded two-GPU continuation; export and import never start training."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['scratch', 'warm'], required=True)
    parser.add_argument('--gpus', type=int, nargs=2, required=True)
    parser.add_argument('--hours', type=float, default=4)
    parser.add_argument('--port', type=int, default=29565)
    args = parser.parse_args()
    root = Path('/ssd/force')
    if Path(__file__).resolve().parent != root / 'control' or len(set(args.gpus)) != 2 or args.hours <= 0:
        raise ValueError('Restore at /ssd/force and specify two distinct GPUs and a positive duration')
    from force_training_agent import environment
    checkpoint = root / 'outputs/continuation' / args.variant / 'latest.ckpt'
    progress = json.loads(checkpoint.with_name('progress.json').read_text())
    if progress['epoch'] >= 125:
        raise ValueError('Original 125-epoch schedule already finished; do not extend it at zero learning rate')
    if progress['world_size'] != 2 or progress['per_rank_batch'] != 8:
        raise ValueError('Mid-epoch continuation requires the saved two-rank, batch-eight layout')
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    inventory = {int(row.split(',')[0]): (row.split(',')[1].strip(), int(row.split(',')[2])) for row in rows.splitlines()}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    for gpu in args.gpus:
        if gpu not in inventory or inventory[gpu][1] > 128 or inventory[gpu][0] in apps:
            raise RuntimeError('Requested GPU is not free: ' + str(gpu))
    with socket.socket() as check:
        check.bind(('127.0.0.1', args.port))
    control = root / 'control' / ('resume_' + args.variant)
    control.mkdir(exist_ok=False)
    plan = json.loads((root / 'control/training_window/plan.json').read_text())
    plan.update(control_dir=str(control), clock_offset_seconds=0,
                start_epoch=time.time(), save_stop_epoch=time.time() + args.hours * 3600)
    (control / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    benchmark = root / 'control/training_window' / (args.variant + '_benchmark.json')
    (control / benchmark.name).write_bytes(benchmark.read_bytes())
    children = []
    try:
        for rank in range(2):
            env = environment()
            env.update(CUDA_VISIBLE_DEVICES=','.join(inventory[gpu][0] for gpu in args.gpus),
                       RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE='2',
                       MASTER_ADDR='127.0.0.1', MASTER_PORT=str(args.port))
            log = (control / ('rank' + str(rank) + '.log')).open('a')
            children.append(subprocess.Popen(['.venv/bin/python', '-u', 'control/force_fast_train.py',
                '--plan', str(control / 'plan.json'), '--variant', args.variant,
                '--resume-checkpoint', str(checkpoint)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                (control / 'STOP').touch()
            time.sleep(1)
        codes = [child.returncode for child in children]
        print(json.dumps({'exit_codes': codes, 'checkpoint': str(checkpoint)}))
        if any(codes):
            raise RuntimeError('Continuation failed; inspect rank logs before any retry')
    except KeyboardInterrupt:
        (control / 'STOP').touch()
        for child in children:
            child.wait()


if __name__ == '__main__':
    main()
