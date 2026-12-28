"""Wait for the immutable baseline and training-only checks before a v4 pilot."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--version',type=Path,required=True);args=parser.parse_args()
    version=args.version.resolve();root=Path.home()/'robot/robobenchmart-dexgraspvla'
    lock=(version/'waiter.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    baseline=root/'evaluations/latest_s125_w93_matched'
    plan=json.loads((version/'plan.json').read_text());status=version/'status.json'
    output=Path(plan['new_output'])
    while True:
        probe_path=version/'training_probe/status.json'
        probe=json.loads(probe_path.read_text()) if probe_path.exists() else {'status':'starting'}
        if probe.get('status')=='complete' and not probe.get('ready_for_closed_loop_pilot'):
            save(status,dict(status='blocked_training_probe',probe=probe,baseline_untouched=True));return
        original=json.loads((baseline/'queue_status.json').read_text())
        if original['status']=='complete' and probe.get('ready_for_closed_loop_pilot'):
            break
        save(status,dict(status='waiting_for_baseline_and_training_probe',baseline_status=original['status'],
                         training_probe=probe,baseline_untouched=True,pid=os.getpid()))
        time.sleep(30)
    digest=hashlib.sha256((baseline/'protocol.json').read_bytes()).hexdigest()
    if digest!=plan['baseline_protocol_sha256']:raise ValueError('Baseline protocol changed')
    proto=json.loads((baseline/'protocol.json').read_text());groups=[]
    for variant in proto['models']:
        for item,spec in proto['items'].items():
            for mode in proto['modes']:
                p=baseline/f'{variant}_{item}_{mode}50'/f'results_{mode}.jsonl'
                rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
                if len(rows)!=50 or {x['seed'] for x in rows}!=set(spec['seeds']) or any(x.get('status')=='exception' for x in rows):
                    raise ValueError('Baseline not fully complete')
                groups.append(dict(group=p.parent.name,results_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    output.mkdir(exist_ok=True)
    comparison=dict(baseline=str(baseline),baseline_protocol_sha256=digest,baseline_groups=groups,
                    immutable_baseline=True,oracle_comparison='Use baseline oracle only; do not claim new oracle runs',
                    models=proto['models'],training_probe=probe)
    save(output/'baseline_comparison.json',comparison)
    cmd=[str(Path.home()/'robot/dexgraspvla/venvs/dexgraspvla-full/bin/python'),'-u','-B',
         str(version/'code/evaluate_instance_v4_queue.py'),'--bundle','/media/operator/OPERATOR/DexGraspVLA-latest',
         '--output',str(output)]
    if (output/'launch.json').exists():raise RuntimeError('v4 already launched; inspect rather than duplicate')
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    env.pop('CUDA_VISIBLE_DEVICES',None)
    # Baseline finally closes its owned services shortly after marking complete.
    time.sleep(10)
    with (output/'queue.log').open('a') as log:
        p=subprocess.Popen(cmd,cwd=version/'code',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(output/'launch.json',dict(pid=p.pid,command=cmd))
    save(status,dict(status='pilot_queue_launched',pid=p.pid,output=str(output),baseline_untouched=True))


if __name__=='__main__':main()
