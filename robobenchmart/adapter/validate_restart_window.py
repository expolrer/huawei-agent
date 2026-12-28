"""CPU validation of the exact loader/optimizer paths that will run at the gate."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU validation only')
    import torch
    from force_scheduled_train import load_model
    from force_ddp_train import atomic_json,schedule_steps
    from controller.model.common.lr_scheduler import get_scheduler
    torch.set_num_threads(2)
    root=Path('/ssd/force');control=root/'control/restart_window'
    plan=json.loads((control/'plan.json').read_text())
    result=subprocess.run([sys.executable,'-B','-m','unittest','test_force_ddp','test_force_fast','test_restart_window','-v'],
        cwd=root/'control',text=True,capture_output=True)
    (control/'unit_tests.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('CPU unit tests failed; read unit_tests.log')
    checks={}
    for variant in ['scratch','warm']:
        spec=plan['initial_checkpoints'][variant]
        model,dataset,cfg,payload,source=load_model(root,variant,torch.device('cpu'),spec['path'])
        optimizer=model.get_optimizer(**cfg.optimizer)
        optimizer.load_state_dict(payload['state_dicts']['optimizer'])
        counters={int(v['step']) for v in optimizer.state.values() if 'step' in v}
        updates=0 if not counters else next(iter(counters))
        if counters and len(counters)!=1:raise ValueError('Optimizer counters differ')
        expected=0 if variant=='scratch' else 212549
        if updates!=expected:raise ValueError('Wrong initialization mode')
        lrs=[g['lr'] for g in optimizer.param_groups]
        scheduler=get_scheduler(cfg.training.lr_scheduler,optimizer=optimizer,
            num_warmup_steps=int(cfg.training.lr_warmup_steps),num_training_steps=schedule_steps(len(dataset))*125,last_epoch=updates-1)
        scheduler.load_state_dict(payload['state_dicts']['lr_scheduler'])
        for group,lr in zip(optimizer.param_groups,lrs):group['lr']=lr
        if scheduler.last_epoch!=updates:raise ValueError('Scheduler position mismatch')
        if variant=='scratch' and (payload.get('initialization')!='fresh_pretrained_dino_only' or cfg.training.resume_checkpoint_path is not None):
            raise ValueError('Scratch would inherit old continuation state')
        checks[variant]=dict(source=str(source),progress=payload['force_progress'],optimizer_updates=updates,
            scheduler_last_epoch=scheduler.last_epoch,learning_rates=lrs,actual_loader_passed=True,
            initial_head_sha256=hashlib.sha256(model.state_dict()['model.head.weight'].numpy().tobytes()).hexdigest())
        del model,dataset,payload,optimizer,scheduler;gc.collect()
    atomic_json(control/'loader_preflight_passed.json',dict(passed=True,gpu_used=False,optimizer_updates_performed=0,
        unit_test_modules=3,unit_tests=16,checks=checks))
    print(json.dumps(dict(passed=True,unit_tests=16,checks=checks)))


if __name__=='__main__':main()
