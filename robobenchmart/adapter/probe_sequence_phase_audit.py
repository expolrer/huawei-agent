"""Read-only CPU checkpoint and process audit for the fixed serial window."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import gc
import hashlib
import json
import subprocess
import time
import dill
import torch

torch.set_num_threads(2)
root=Path('/ssd/force')
control=root/'control/sequence_window'
plan=json.loads((control/'plan.json').read_text())
report={'client_epoch':time.time()-plan['clock_offset_seconds'],
        'control':{},'outputs':{},'processes':{}}
for name in ['status.json','agent_launch.json','owned_training_groups.json','deadline_report.json']:
    p=control/name
    report['control'][name]=json.loads(p.read_text()) if p.exists() else None
for name in ['agent.log','watchdog.log']:
    p=control/name
    report['control'][name]=p.read_text()[-6000:] if p.exists() else None
report['stderr']={p.name:p.read_text()[-7000:] for p in control.glob('*phase*_rank*.log')}
for variant,out in plan['outputs'].items():
    directory=Path(out)
    record={'exists':directory.exists(),'ranks':{}}
    for rank in range(4):
        log=directory/f'rank{rank}.jsonl'
        if not log.exists():continue
        rows=[json.loads(line) for line in log.read_text().splitlines() if line]
        events={}
        for row in rows:events[row['event']]=row
        losses=[row for row in rows if 'loss' in row]
        durable=[row for row in rows if row['event']=='checkpoint_durable']
        record['ranks'][str(rank)]={
            'first':rows[0],'last':rows[-1],
            'latest_events':events,
            'restored_count':sum(row['event']=='restored' for row in rows),
            'nonfinite_loss_count':sum(not __import__('math').isfinite(row['loss']) for row in losses),
            'first_durable_checkpoint':durable[0] if durable else None,
        }
    ckpt=directory/'latest.ckpt'
    if ckpt.exists():
        with ckpt.open('rb') as stream:
            stat=os.fstat(stream.fileno())
            payload=torch.load(stream,map_location='cpu',pickle_module=dill)
        state=payload['state_dicts']
        record['checkpoint']={
            'path':str(ckpt),'bytes':stat.st_size,'mtime':stat.st_mtime,
            'progress':payload['force_progress'],
            'optimizer_steps':sorted({int(v['step']) for v in state['optimizer']['state'].values() if 'step' in v}),
            'scheduler_last_epoch':state['lr_scheduler']['last_epoch'],
            'learning_rates':[g['lr'] for g in state['optimizer']['param_groups']],
            'model_tensor_count':len(state['model']),
            'model_floats_finite':all(torch.isfinite(v).all().item() for v in state['model'].values()
                                      if isinstance(v,torch.Tensor) and v.is_floating_point()),
        }
        del payload,state
        gc.collect()
    best=directory/'best_validation.json'
    record['best_validation']=json.loads(best.read_text()) if best.exists() else None
    record['files']=[{'name':p.name,'bytes':p.stat().st_size} for p in directory.iterdir()] if directory.exists() else []
    report['outputs'][variant]=record
launch=report['control']['agent_launch.json']
registry=report['control']['owned_training_groups.json'] or {'runs':[]}
registered={str(run['pid']):run for run in registry['runs']}
for pid in [launch['pid'],launch['watchdog_pid']]+[run['pid'] for run in registry['runs']]:
    p=Path('/proc')/str(pid)
    try:
        env=dict(item.split(b'=',1) for item in (p/'environ').read_bytes().split(b'\0') if b'=' in item)
        actual_ticks=(p/'stat').read_text().split(')')[-1].split()[19]
        report['processes'][str(pid)]={
            'command':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(),
            'start_ticks':actual_ticks,'pgid':os.getpgid(pid),
            'owner_matches':env.get(b'FORCE_OWNER_TOKEN',b'').decode()==plan['owner_token'],
            'world_size':env.get(b'WORLD_SIZE',b'').decode(),
            'cuda_visible_devices':env.get(b'CUDA_VISIBLE_DEVICES',b'').decode(),
            'registered_ticks_match':str(pid) not in registered or actual_ticks==registered[str(pid)]['start_ticks'],
        }
    except OSError:report['processes'][str(pid)]={'exited':True}
report['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
report['gpu_apps']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
report['code_hashes_match']=all(hashlib.sha256((root/'control'/name).read_bytes()).hexdigest()==digest
                                 for name,digest in plan['code_sha256'].items())
report['source_stat_matches']={variant:(Path(spec['path']).stat().st_size==spec['bytes'] and
    Path(spec['path']).stat().st_mtime_ns==spec['mtime_ns']) for variant,spec in plan['initial_checkpoints'].items()}
print(json.dumps(report,indent=2))
