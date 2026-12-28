"""Read a completed checkpoint on CPU, without importing a training entry point."""
import subprocess
import sys

sys.path.insert(0,'/ssd/force/control')
from force_training_agent import environment

env=environment();env['CUDA_VISIBLE_DEVICES']=''
code='''
import json
from pathlib import Path
import dill
import torch
torch.set_num_threads(2)
root=Path('/ssd/force/outputs/warm_resume')
payload=torch.load(root/'latest.ckpt',map_location='cpu',pickle_module=dill)
progress=json.loads((root/'progress.json').read_text())
assert progress==payload['force_progress']
updates=sorted({int(v['step']) for v in payload['state_dicts']['optimizer']['state'].values() if 'step' in v})
scheduler=payload['state_dicts']['lr_scheduler']['last_epoch']
assert progress['epoch']==125 and progress['next_batch']==0 and updates==[283500] and scheduler==283500
bad=[k for k,v in payload['state_dicts']['model'].items() if v.is_floating_point() and not torch.isfinite(v).all()]
assert not bad
print(json.dumps(dict(passed=True,progress=progress,optimizer_steps=updates,scheduler_last_epoch=scheduler,
    learning_rates=[g['lr'] for g in payload['state_dicts']['optimizer']['param_groups']],
    model_state_tensors=len(payload['state_dicts']['model']),nonfinite_tensors=bad,
    checkpoint_bytes=(root/'latest.ckpt').stat().st_size)))
'''
result=subprocess.run(['.venv/bin/python','-u','-B','-c',code],cwd='/ssd/force',env=env,capture_output=True,text=True)
print(result.stdout)
print(result.stderr,file=sys.stderr)
raise SystemExit(result.returncode)
