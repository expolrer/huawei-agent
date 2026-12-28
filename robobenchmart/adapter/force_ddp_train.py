"""Two-rank continuation of a saved controller; original optimizer is mandatory."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def migrate(value, root):
    if isinstance(value, str):
        return value.replace('/work/robot/robobenchmart-dexgraspvla', str(root/'project'))
    if isinstance(value, dict):
        return {key: migrate(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [migrate(item, root) for item in value]
    return value


def schedule_steps(length, batch=2, original_accumulation=8):
    return math.ceil(math.ceil(length/batch)/original_accumulation)


def loss_scale(actual_batch, per_rank_batch=2, accumulation=4):
    return actual_batch/(per_rank_batch*accumulation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--variant', choices=['scratch', 'warm'], required=True)
    args = parser.parse_args()
    import dill
    import hydra
    import numpy as np
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from controller.model.common.lr_scheduler import get_scheduler
    from controller.common.pytorch_util import dict_apply
    plan = json.loads(args.plan.read_text())
    root = Path(plan['root']).resolve()
    if root != Path('/ssd/force') or args.plan.resolve().parent != root/'control':
        raise RuntimeError('All task writes must stay under /ssd/force')
    rank, local_rank, world = (int(os.environ[key]) for key in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE'])
    if world != 2:
        raise RuntimeError('Expected exactly two ranks per model')
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    if args.variant == 'warm':
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cudnn.benchmark = False
    dist.init_process_group('nccl', timeout=timedelta(seconds=180))
    device = torch.device('cuda', local_rank)
    torch.manual_seed(42+rank)
    np.random.seed(42+rank)
    import random
    random.seed(42+rank)
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    snapshot = root/'snapshots/20261024_214321'/args.variant
    cfg = OmegaConf.create(migrate(OmegaConf.to_container(OmegaConf.load(snapshot/'config.yaml'), resolve=False), root))
    if cfg.dataloader.batch_size != 2 or cfg.training.gradient_accumulate_every != 8 or cfg.training.use_ema:
        raise RuntimeError('Unexpected source training contract')
    # Preserve global batch 2 * 8 = 2 ranks * 2 samples * 4 accumulation steps.
    accumulation = 4
    output = root/'outputs'/args.variant
    output.mkdir(parents=True, exist_ok=True)
    source = output/'latest.ckpt' if (output/'latest.ckpt').exists() else snapshot/'checkpoint.ckpt'
    payload = torch.load(source, map_location='cpu', pickle_module=dill)
    states = payload['state_dicts']
    if not {'model', 'optimizer', 'lr_scheduler'}.issubset(states):
        raise RuntimeError('Cannot continue without optimizer and scheduler state')
    cfg.policy.obs_encoder.model_config.head.local_weights_path = str(root/'cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
    cfg.policy.obs_encoder.model_config.wrist.local_weights_path = str(root/'cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
    original_hub_load = torch.hub.load
    def offline_hub(repo, model, *values, **kwargs):
        if repo != 'facebookresearch/dinov2:main':
            raise RuntimeError('Unexpected external torch hub repository')
        kwargs.pop('force_reload', None)
        kwargs.pop('trust_repo', None)
        return original_hub_load(str(root/'cache/torch/hub/facebookresearch_dinov2_main'), model,
                                 *values, source='local', **kwargs)
    torch.hub.load = offline_hub
    model = hydra.utils.instantiate(cfg.policy)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    validation = dataset.get_validation_dataset()
    model.set_normalizer(dataset.get_normalizer())
    model.load_state_dict(states['model'], strict=True)
    model.to(device)
    optimizer = model.get_optimizer(**cfg.optimizer)
    optimizer.load_state_dict(states['optimizer'])
    counters = {float(value['step']) for value in optimizer.state.values() if 'step' in value}
    if len(counters) != 1:
        raise RuntimeError('Inconsistent optimizer update counters')
    updates = int(next(iter(counters)))
    old_lrs = [group['lr'] for group in optimizer.param_groups]
    total_updates = schedule_steps(len(dataset))*int(cfg.training.num_epochs)
    scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=int(cfg.training.lr_warmup_steps), num_training_steps=total_updates, last_epoch=updates-1)
    scheduler.load_state_dict(states['lr_scheduler'])
    for group, lr in zip(optimizer.param_groups, old_lrs):
        group['lr'] = lr
    progress = payload.get('force_progress')
    epoch = progress['epoch'] if progress else int(dill.loads(payload['pickles']['epoch']))+1
    first_batch = progress['next_batch'] if progress else 0
    global_step = progress['global_step'] if progress else int(dill.loads(payload['pickles']['global_step']))+1
    del payload, states
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler, num_workers=2,
                        pin_memory=True, persistent_workers=True)
    val_sampler = DistributedSampler(validation, num_replicas=world, rank=rank, shuffle=False)
    val_loader = DataLoader(validation, batch_size=2, sampler=val_sampler, num_workers=1, pin_memory=True)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    clock_offset = float(plan['clock_offset_seconds'])
    save_deadline = time.monotonic()+plan['save_stop_epoch']-(time.time()-clock_offset)
    last_save = time.monotonic()
    fresh_updates = 0
    logs = (output/f'rank{rank}.jsonl').open('a', buffering=1)
    def log(data):
        data.update(time=time.time()-clock_offset, rank=rank, epoch=epoch, optimizer_updates=updates)
        logs.write(json.dumps(data)+'\n')
    log({'event': 'restored', 'checkpoint': str(source), 'learning_rates': old_lrs,
         'effective_batch': 16, 'world_size': world, 'start_batch': first_batch,
         'rng_exact_continuation': False, 'scheduler_total_updates': total_updates})

    def cpu_copy(value):
        if isinstance(value, torch.Tensor): return value.detach().cpu()
        if isinstance(value, dict): return {key: cpu_copy(v) for key, v in value.items()}
        if isinstance(value, list): return [cpu_copy(v) for v in value]
        if isinstance(value, tuple): return tuple(cpu_copy(v) for v in value)
        return value

    def save(next_epoch, next_batch, reason):
        nonlocal last_save
        dist.barrier()
        if rank == 0:
            data = {'cfg': cfg, 'state_dicts': {'model': cpu_copy(model.state_dict()),
                    'optimizer': cpu_copy(optimizer.state_dict()), 'lr_scheduler': scheduler.state_dict()},
                    'pickles': {'epoch': dill.dumps(next_epoch-1), 'global_step': dill.dumps(global_step-1)},
                    'force_progress': {'epoch': next_epoch, 'next_batch': next_batch, 'global_step': global_step,
                        'optimizer_updates': updates, 'effective_batch': 16, 'world_size': 2,
                        'reason': reason, 'saved_at': time.time()-clock_offset}}
            temporary = output/'latest.ckpt.tmp'
            torch.save(data, temporary, pickle_module=dill)
            temporary.replace(output/'latest.ckpt')
            atomic_json(output/'progress.json', data['force_progress'])
            del data
        dist.barrier()
        last_save = time.monotonic()

    stop = False
    for current_epoch in range(epoch, int(cfg.training.num_epochs)):
        epoch = current_epoch
        sampler.set_epoch(epoch)
        ddp.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(loader):
            if batch_idx < first_batch:
                continue
            batch = dict_apply(batch, lambda value: value.to(device, non_blocking=True))
            boundary = (batch_idx+1)%accumulation == 0 or batch_idx+1 == len(loader)
            with nullcontext() if boundary else ddp.no_sync():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = ddp(batch, training=True)
                finite = torch.isfinite(loss.detach()).all().int()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError('Nonfinite loss on a rank; no unsafe update')
                (loss*loss_scale(len(batch['action']), accumulation=accumulation)).backward()
            global_step += max(1, len(batch['action'])*world//2)
            if boundary:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                valid = torch.isfinite(norm).int()
                dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                if not valid.item():
                    raise FloatingPointError('Nonfinite gradients; original checkpoint preserved')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1
                fresh_updates += 1
                if fresh_updates <= 2 or fresh_updates%20 == 0:
                    log({'event': 'train', 'loss': float(loss.detach()), 'batch': batch_idx,
                         'lr': optimizer.param_groups[0]['lr']})
                signal = torch.tensor(int(time.monotonic() >= save_deadline or (root/'control/STOP').exists()), device=device)
                dist.all_reduce(signal, op=dist.ReduceOp.MAX)
                stop = bool(signal.item())
                ended = batch_idx+1 == len(loader)
                if stop or fresh_updates == 2 or time.monotonic()-last_save >= 900:
                    save(epoch+1 if ended else epoch, 0 if ended else batch_idx+1,
                         'window_deadline' if stop else 'periodic_optimizer_boundary')
                if stop:
                    break
        first_batch = 0
        if stop:
            break
        save(epoch+1, 0, 'completed_epoch')
        if epoch%int(cfg.training.val_every) == 0:
            ddp.eval()
            values = torch.zeros(2, device=device)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for batch in val_loader:
                    if time.monotonic() >= save_deadline: break
                    batch = dict_apply(batch, lambda value: value.to(device, non_blocking=True))
                    # No DDP forward collectives: validation ranks may finish at different times.
                    val_loss = model(batch, training=False)
                    count = len(batch['action'])
                    values[0] += val_loss*count
                    values[1] += count
            dist.all_reduce(values)
            log({'event': 'validation', 'val_loss': float(values[0]/values[1].clamp_min(1))})
    log({'event': 'stopped', 'deadline_stop': stop})
    logs.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
