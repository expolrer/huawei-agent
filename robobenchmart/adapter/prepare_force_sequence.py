"""Prepare a new Fanta-initialized Warm without modifying previous runs."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path('/ssd/force')
CONTROL=ROOT/'control/sequence_window'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()


def identity(path):
    s=path.stat()
    return dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha(path))


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU preparation only')
    import dill,hydra,torch
    from omegaconf import OmegaConf
    from force_ddp_train import atomic_json,migrate,schedule_steps
    from controller.model.common.lr_scheduler import get_scheduler
    from force_flexible_train import load_model
    torch.set_num_threads(2)
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    path=CONTROL/'plan.json';plan=json.loads(path.read_text())
    if (CONTROL/'cpu_preflight_passed.json').exists():raise RuntimeError('Already prepared; inspect instead')
    raw=ROOT/'snapshots/fanta_initial/checkpoint.ckpt'
    transfer=json.loads((raw.parent/'transfer_verified.json').read_text())
    if sha(raw)!=transfer['sha256']:raise ValueError('Fanta source transfer checksum mismatch')
    source=torch.load(raw,map_location='cpu',pickle_module=dill)
    cfg=OmegaConf.create(migrate(OmegaConf.to_container(OmegaConf.load(ROOT/'snapshots/baseline/warm/config.yaml'),resolve=False),ROOT))
    cfg.policy.start_ckpt_path=None;cfg.training.resume_checkpoint_path=None
    cfg.training.resume=False;cfg.training.num_epochs=125
    cfg.fanta_init_checkpoint=str(raw)
    for view,name in [('head','dinov2_vitb14_pretrain.pth'),('wrist','dinov2_vitl14_pretrain.pth')]:
        cfg.policy.obs_encoder.model_config[view].local_weights_path=str(ROOT/'cache/torch/hub/checkpoints'/name)
    torch.manual_seed(42)
    original=torch.hub.load
    def offline(repo,name,*args,**kwargs):
        if repo!='facebookresearch/dinov2:main':raise RuntimeError('Unexpected network dependency')
        kwargs.pop('force_reload',None);kwargs.pop('trust_repo',None)
        return original(str(ROOT/'cache/torch/hub/facebookresearch_dinov2_main'),name,*args,source='local',**kwargs)
    torch.hub.load=offline
    try:model=hydra.utils.instantiate(cfg.policy)
    finally:torch.hub.load=original
    model.load_state_dict(source['state_dicts']['model'],strict=True)
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    if len(dataset)!=36274 or len(dataset.get_validation_dataset())!=61011:raise ValueError('Dataset changed')
    learned_keys=[k for k in model.state_dict() if not k.startswith('normalizer.')]
    if not all(torch.equal(model.state_dict()[k],source['state_dicts']['model'][k]) for k in learned_keys):
        raise ValueError('Fanta network parameters changed during initialization')
    model.set_normalizer(dataset.get_normalizer())
    model.eval()
    with torch.no_grad():
        sample=dataset[0]
        sample={'obs':{k:v[None] for k,v in sample['obs'].items()},'action':sample['action'][None]}
        initial_loss=float(model(sample,training=False))
    if not __import__('math').isfinite(initial_loss):raise ValueError('Warm initialization CPU loss nonfinite')
    optimizer=model.get_optimizer(**cfg.optimizer)
    scheduler=get_scheduler(cfg.training.lr_scheduler,optimizer=optimizer,num_warmup_steps=2000,
                            num_training_steps=schedule_steps(len(dataset))*125,last_epoch=-1)
    if optimizer.state or scheduler.last_epoch!=0:raise ValueError('Warm optimizer not fresh')
    progress=dict(epoch=0,next_batch=0,global_step=0,optimizer_updates=0,effective_batch=16,
        world_size=2,per_rank_batch=8,accumulation=1,reason='fanta_weights_fresh_optimizer',backend='fast')
    init=ROOT/'snapshots/warm_fanta_initial/checkpoint.ckpt'
    init.parent.mkdir(parents=True,exist_ok=True)
    if init.exists():raise RuntimeError('Warm initial snapshot exists; refuse overwrite')
    payload=dict(cfg=cfg,state_dicts=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),lr_scheduler=scheduler.state_dict()),
        pickles=dict(epoch=dill.dumps(-1),global_step=dill.dumps(-1)),force_progress=progress,
        initialization='fanta_weights_fresh_optimizer',fanta_source=transfer)
    with init.with_suffix('.partial').open('wb') as f:
        torch.save(payload,f,pickle_module=dill);f.flush();os.fsync(f.fileno())
    init.with_suffix('.partial').replace(init)
    warm_identity=identity(init)
    del model,source,payload,optimizer,scheduler,dataset;gc.collect()
    scratch=ROOT/'outputs/scratch_restart/latest.ckpt'
    scratch_identity=identity(scratch)
    if scratch_identity['sha256']!='2f4b087fd19140723ba46a97092632737e78bae924d5ba3d7d2fead5501b39dd':
        raise ValueError('Scratch continuation source changed')
    plan['initial_checkpoints']=dict(scratch=scratch_identity,warm=warm_identity)
    atomic_json(path,plan)
    checks={}
    for variant,expected in [('scratch',178522),('warm',0)]:
        model,dataset,cfg,payload,source=load_model(ROOT,variant,torch.device('cpu'),plan['initial_checkpoints'][variant]['path'])
        optimizer=model.get_optimizer(**cfg.optimizer)
        optimizer.load_state_dict(payload['state_dicts']['optimizer'])
        counters={int(v['step']) for v in optimizer.state.values() if 'step' in v}
        if counters!={expected} and not (expected==0 and not counters):raise ValueError('Optimizer recovery mismatch')
        if payload['state_dicts']['lr_scheduler']['last_epoch']!=expected:raise ValueError('Scheduler mismatch')
        normalizer=dataset.get_normalizer().state_dict()
        if not all(torch.equal(v,payload['state_dicts']['model']['normalizer.'+k]) for k,v in normalizer.items()):
            raise ValueError('Normalizer differs from five-item training data')
        checks[variant]=dict(progress=payload['force_progress'],optimizer_updates=expected,
            source=plan['initial_checkpoints'][variant],normalizer_training_only=True)
        del model,dataset,payload,optimizer;gc.collect()
    run=subprocess.run([str(ROOT/'.venv/bin/python'),'-B','-m','unittest','test_force_ddp',
        'test_force_fast','test_restart_window','test_force_sequence','-v'],cwd=ROOT/'control',capture_output=True,text=True)
    (CONTROL/'unit_tests.log').write_text(run.stdout+run.stderr)
    if run.returncode:raise RuntimeError('CPU tests failed; gate must stay blocked')
    atomic_json(CONTROL/'cpu_preflight_passed.json',dict(passed=True,gpu_used=False,
        real_controller_optimizer_updates_performed=0,checks=checks,
        global_batch_membership_2_vs_4_verified=True,gloo_gradient_equivalence_2_and_4=True,
        fanta_network_parameters_loaded_exactly=True,warm_cpu_initial_loss=initial_loss,
        fanta_source=transfer,source_epoch=int(json.loads((raw.parent/'source_metadata.json').read_text())['epoch'])
        if (raw.parent/'source_metadata.json').exists() else None))
    print(json.dumps(dict(passed=True,checks=checks)))


if __name__=='__main__':main()
