"""Read-only monitoring evidence; never starts or signals training processes."""
from pathlib import Path
import hashlib
import json
import os
import subprocess

root=Path('/ssd/force');control=root/'control/restart_window'
plan=json.loads((control/'plan.json').read_text())
state=json.loads((control/'status.json').read_text())
out=dict(state=state,variants={},process_identity=[],source_identity={},guards={})
for name in ['agent_launch.json','owned_training_groups.json','deadline_report.json']:
    path=control/name
    out['guards'][name]=json.loads(path.read_text()) if path.exists() else None
for label,pid,start in [('agent',state['pid'],state['start_ticks']),('watchdog',state['watchdog_pid'],state['watchdog_start_ticks'])]+[
        (r['variant']+'_'+str(r['rank']),r['pid'],r['start_ticks']) for r in state.get('runs',[])]:
    proc=Path('/proc')/str(pid)
    if not proc.exists():
        out['process_identity'].append(dict(label=label,pid=pid,alive=False));continue
    stat=(proc/'stat').read_text();actual=stat[stat.rfind(')')+2:].split()[19]
    out['process_identity'].append(dict(label=label,pid=pid,alive=True,start_ticks_matches=actual==start,
        command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),
        owner_token_matches=('FORCE_OWNER_TOKEN='+plan['owner_token']).encode() in (proc/'environ').read_bytes().split(b'\0')))
for variant,output in plan['outputs'].items():
    folder=Path(output)
    rows=[json.loads(x) for x in (folder/'rank0.jsonl').read_text().splitlines() if x]
    train=[x for x in rows if x['event']=='train']
    saves=[x for x in rows if x['event']=='checkpoint_durable']
    out['variants'][variant]=dict(restored=rows[0],first_training=train[0],latest_training=train[-1],
        first_save=saves[0],latest_save=saves[-1],validation=[x for x in rows if x['event']=='validation'],
        progress=json.loads((folder/'progress.json').read_text()),
        files=[dict(name=p.name,bytes=p.stat().st_size) for p in folder.glob('*.ckpt')],
        best_validation=json.loads((folder/'best_validation.json').read_text()) if (folder/'best_validation.json').exists() else None)
for variant,spec in plan['initial_checkpoints'].items():
    path=Path(spec['path']);h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
    out['source_identity'][variant]=dict(path=str(path),sha256=h.hexdigest(),unchanged=h.hexdigest()==spec['sha256'])
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
out['compute']=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True)
out['errors']={p.name:[x for x in p.read_text(errors='replace').splitlines() if any(marker in x for marker in [
    'Traceback (most recent call last)','OutOfMemoryError','FloatingPointError','NCCL error','RuntimeError:'])]
    for p in control.glob('*rank*.log')}
print(json.dumps(out,indent=2))
