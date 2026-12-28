"""CPU-only preparation of a fresh Scratch snapshot and pinned Warm resume."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random

ROOT=Path('/ssd/force')
CONTROL=ROOT/'control/restart_window'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):h.update(block)
    return h.hexdigest()


def identity(path):
    stat=path.stat()
    return dict(path=str(path),sha256=sha(path),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('Preparation must not access GPUs')
    import dill
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from force_ddp_train import atomic_json,migrate,schedule_steps
    from controller.model.common.lr_scheduler import get_scheduler
    torch.set_num_threads(2)
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    plan_path=CONTROL/'plan.json'
    plan=json.loads(plan_path.read_text())
    initial=ROOT/'snapshots/scratch_initial/checkpoint.ckpt'
    if initial.exists() or (CONTROL/'cpu_preflight_passed.json').exists():
        raise RuntimeError('Preparation already exists; verify rather than overwrite')
    cfg=OmegaConf.create(migrate(OmegaConf.to_container(OmegaConf.load(ROOT/'snapshots/baseline/scratch/config.yaml'),resolve=False),ROOT))
    cfg.training.resume_checkpoint_path=None
    cfg.policy.start_ckpt_path=None
    cfg.training.num_epochs=125
    cfg.multi_run.run_dir=plan['outputs']['scratch']
    for view,name in [('head','dinov2_vitb14_pretrain.pth'),('wrist','dinov2_vitl14_pretrain.pth')]:
        cfg.policy.obs_encoder.model_config[view].local_weights_path=str(ROOT/'cache/torch/hub/checkpoints'/name)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    original=torch.hub.load
    def offline(repo,name,*args,**kwargs):
        if repo!='facebookresearch/dinov2:main':raise RuntimeError('Network dependency prohibited')
        kwargs.pop('force_reload',None);kwargs.pop('trust_repo',None)
        return original(str(ROOT/'cache/torch/hub/facebookresearch_dinov2_main'),name,*args,source='local',**kwargs)
    torch.hub.load=offline
    try:model=hydra.utils.instantiate(cfg.policy)
    finally:torch.hub.load=original
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    validation=dataset.get_validation_dataset()
    if len(dataset)!=36274 or len(validation)!=61011:
        raise ValueError('Five-item training/validation frame counts changed')
    normalizer=dataset.get_normalizer();model.set_normalizer(normalizer)
    membership=[]
    import zarr
    for train,val in zip(cfg.task.dataset.zarr_paths,cfg.task.dataset.validation_zarr_paths):
        if not Path(train).resolve().is_relative_to(ROOT) or not Path(val).resolve().is_relative_to(ROOT):
            raise ValueError('Dataset outside /ssd/force')
        a=zarr.open_group(train,mode='r');b=zarr.open_group(val,mode='r')
        seeds_a=a.attrs['episode_seeds'];seeds_b=b.attrs['episode_seeds']
        if set(seeds_a)&set(seeds_b):raise ValueError('Train/validation seed overlap')
        membership.append(dict(train=train,validation=val,train_episodes=len(seeds_a),validation_episodes=len(seeds_b)))
    if sum(x['train_episodes'] for x in membership)!=150 or sum(x['validation_episodes'] for x in membership)!=250:
        raise ValueError('Trajectory membership changed')
    frozen={name:bool(p.requires_grad) for name,p in model.named_parameters() if name.startswith(('obs_encoder.dino_head.','obs_encoder.dino_wrist.'))}
    if not frozen or any(frozen.values()):raise ValueError('DINO must remain frozen')
    from torch.utils.data._utils.collate import default_collate
    from force_scheduled_train import raw_dataset,device_batch
    model.eval()
    sample=device_batch(default_collate([raw_dataset(dataset)[0]]),torch.device('cpu'))
    with torch.no_grad():loss=model(sample,training=False)
    if not torch.isfinite(loss):raise ValueError('Fresh CPU inference loss is nonfinite')
    cpu_loss=float(loss)
    dino_equality={}
    for view,name in [('head','dinov2_vitb14_pretrain.pth'),('wrist','dinov2_vitl14_pretrain.pth')]:
        source=torch.load(ROOT/'cache/torch/hub/checkpoints'/name,map_location='cpu',weights_only=True)
        actual=getattr(model.obs_encoder,'dino_'+view).state_dict()
        exact=actual.keys()==source.keys() and all(torch.equal(actual[k],source[k]) for k in actual)
        if not exact:raise ValueError('DINO initial weights changed')
        dino_equality[view]=exact
        del source
    optimizer=model.get_optimizer(**cfg.optimizer)
    scheduler=get_scheduler(cfg.training.lr_scheduler,optimizer=optimizer,
        num_warmup_steps=int(cfg.training.lr_warmup_steps),num_training_steps=schedule_steps(len(dataset))*125,last_epoch=-1)
    if optimizer.state or scheduler.last_epoch!=0:raise ValueError('Scratch optimizer is not fresh')
    progress=dict(epoch=0,next_batch=0,global_step=0,optimizer_updates=0,effective_batch=16,
        world_size=2,per_rank_batch=8,accumulation=1,reason='fresh_initialization',backend='fast')
    initial.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(cfg=cfg,state_dicts=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),lr_scheduler=scheduler.state_dict()),
        pickles=dict(epoch=dill.dumps(-1),global_step=dill.dumps(-1)),force_progress=progress,
        initialization='fresh_pretrained_dino_only')
    temp=initial.with_suffix('.ckpt.partial')
    with temp.open('wb') as stream:
        torch.save(payload,stream,pickle_module=dill);stream.flush();os.fsync(stream.fileno())
    temp.replace(initial)
    scratch=identity(initial)
    scratch.update(mode='fresh_pretrained_dino_only',progress=progress,
        tensor_fingerprints={k:hashlib.sha256(model.state_dict()[k].numpy().tobytes()).hexdigest()
            for k in ['model.head.weight','obs_encoder.mask_process_net.patch_embed.0.weight']})
    atomic_json(initial.parent/'initialization.json',scratch)
    del model,payload,optimizer,scheduler;gc.collect()
    warm_path=ROOT/'outputs/continuation/warm/latest.ckpt'
    warm=identity(warm_path)
    if warm['sha256']!='785d0e5490e988f40bdecdd8df6619980d757413925d9b4c30404cd205d3b481':
        raise ValueError('Warm checkpoint differs from audited latest export')
    payload=torch.load(warm_path,map_location='cpu',pickle_module=dill)
    warm_progress=payload['force_progress']
    updates={int(v['step']) for v in payload['state_dicts']['optimizer']['state'].values() if 'step' in v}
    if warm_progress['epoch']!=93 or warm_progress['next_batch']!=1625 or updates!={212549}:
        raise ValueError('Unexpected Warm continuation progress')
    if payload['state_dicts']['lr_scheduler']['last_epoch']!=212549:
        raise ValueError('Warm scheduler counter mismatch')
    expected=normalizer.state_dict();actual=payload['state_dicts']['model']
    if not all(torch.equal(v,actual['normalizer.'+k]) for k,v in expected.items()):
        raise ValueError('Warm normalizer no longer matches the same training data')
    warm.update(mode='warm_full_optimizer_continuation',progress=warm_progress)
    plan['initial_checkpoints']=dict(scratch=scratch,warm=warm)
    atomic_json(plan_path,plan)
    atomic_json(CONTROL/'cpu_preflight_passed.json',dict(passed=True,preflight_optimizer_updates=0,
        initialization='Scratch fresh DINO-only; Warm full optimizer resume',datasets=membership,
        train_frames=len(dataset),validation_frames=len(validation),dino_pretrained_exact=dino_equality,
        initial_checkpoints=plan['initial_checkpoints'],gpu_used=False))
    atomic_json(CONTROL/'fresh_cpu_inference.json',dict(passed=True,loss=cpu_loss,optimizer_updates_performed=0))
    print(json.dumps(dict(passed=True,scratch_initial_sha256=scratch['sha256'],warm_source=warm_progress)))


if __name__=='__main__':main()
