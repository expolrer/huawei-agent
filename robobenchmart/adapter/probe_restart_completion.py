"""CPU-only final checkpoint audit after the bounded training window."""
import subprocess
import sys

sys.path.insert(0,'/ssd/force/control')
from force_training_agent import environment

env=environment();env['CUDA_VISIBLE_DEVICES']=''
code='''
import gc
import hashlib
import json
from pathlib import Path
import dill
import torch
torch.set_num_threads(2)
root=Path('/ssd/force')
control=root/'control/restart_window'
state=json.loads((control/'status.json').read_text())
deadline=json.loads((control/'deadline_report.json').read_text())
assert state['window_closed'] and state['all_owned_training_processes_exited']
assert not deadline['signals']
checks={}
for variant,folder,epoch,batch,updates in [
    ('scratch','scratch_restart',78,1618,178522),('warm','warm_resume',125,0,283500)]:
    output=root/'outputs'/folder
    path=output/'latest.ckpt'
    payload=torch.load(path,map_location='cpu',pickle_module=dill)
    progress=json.loads((output/'progress.json').read_text())
    assert progress==payload['force_progress']
    counters=sorted({int(v['step']) for v in payload['state_dicts']['optimizer']['state'].values() if 'step' in v})
    scheduler=payload['state_dicts']['lr_scheduler']['last_epoch']
    assert (progress['epoch'],progress['next_batch'])==(epoch,batch)
    assert counters==[updates] and scheduler==updates
    bad=[k for k,v in payload['state_dicts']['model'].items() if v.is_floating_point() and not torch.isfinite(v).all()]
    assert not bad
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):digest.update(block)
    checks[variant]=dict(path=str(path),sha256=digest.hexdigest(),bytes=path.stat().st_size,
        progress=progress,optimizer_steps=counters,scheduler_last_epoch=scheduler,
        learning_rates=[g['lr'] for g in payload['state_dicts']['optimizer']['param_groups']],
        state_tensors=len(payload['state_dicts']['model']),nonfinite_tensors=bad,
        best_validation=json.loads((output/'best_validation.json').read_text()))
    del payload
    gc.collect()
print(json.dumps(dict(passed=True,checkpoints=checks,window_state=state,deadline=deadline),indent=2))
'''
result=subprocess.run(['.venv/bin/python','-u','-B','-c',code],cwd='/ssd/force',env=env,capture_output=True,text=True)
print(result.stdout)
print(result.stderr,file=sys.stderr)
raise SystemExit(result.returncode)
