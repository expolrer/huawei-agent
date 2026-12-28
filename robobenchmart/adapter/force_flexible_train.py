"""Two/four-rank continuation with exact global-batch membership and owned handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import json
import hashlib
import math
import os
from pathlib import Path
import random
import time

from force_ddp_train import atomic_json, migrate, schedule_steps


def pair_assignment(data, noise):
    import torch
    flat, other = data.flatten(1).float(), noise.flatten(1).float()
    count = len(flat)
    pairs = count // 2
    result = torch.arange(count, device=data.device)
    if pairs:
        # The source controller matches noise inside microbatches of two, not eight.
        a, b = flat[:pairs*2].reshape(pairs, 2, -1), other[:pairs*2].reshape(pairs, 2, -1)
        distances = torch.linalg.vector_norm(a[:, :, None] - b[:, None, :], dim=-1)
        swap = distances[:, 0, 0] + distances[:, 1, 1] > distances[:, 0, 1] + distances[:, 1, 0]
        base = torch.arange(pairs, device=data.device) * 2
        result[:pairs*2] = torch.stack([base + swap.long(), base + (~swap).long()], dim=1).flatten()
    return result


def configure(backend):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(backend != 'math')
    torch.backends.cuda.enable_mem_efficient_sdp(backend != 'math')
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)


def load_model(root, variant, device, resume_checkpoint=None):
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf
    from torch import nn
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    snapshot = root/'snapshots/baseline'/variant
    cfg = OmegaConf.create(migrate(OmegaConf.to_container(OmegaConf.load(snapshot/'config.yaml'), resolve=False), root))
    if int(cfg.dataloader.batch_size) != 2 or int(cfg.training.gradient_accumulate_every) != 8 or cfg.training.use_ema:
        raise RuntimeError('Original effective batch 16 / no EMA contract changed')
    cfg.policy.obs_encoder.model_config.head.local_weights_path = str(root/'cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
    cfg.policy.obs_encoder.model_config.wrist.local_weights_path = str(root/'cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
    original_load = torch.hub.load
    def offline_load(repo, name, *args, **kwargs):
        if repo != 'facebookresearch/dinov2:main':
            raise RuntimeError('Unexpected network dependency')
        kwargs.pop('force_reload', None)
        kwargs.pop('trust_repo', None)
        return original_load(str(root/'cache/torch/hub/facebookresearch_dinov2_main'), name,
                             *args, source='local', **kwargs)
    torch.hub.load = offline_load
    try:
        model = hydra.utils.instantiate(cfg.policy)
    finally:
        torch.hub.load = original_load
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    model.set_normalizer(dataset.get_normalizer())
    checkpoint = Path(resume_checkpoint).resolve() if resume_checkpoint else snapshot/'checkpoint.ckpt'
    if not checkpoint.resolve().is_relative_to(root):
        raise RuntimeError('Resume checkpoint must stay under /ssd/force')
    payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
    if not {'model', 'optimizer', 'lr_scheduler'}.issubset(payload['state_dicts']):
        raise RuntimeError('Missing full continuation state')
    model.load_state_dict(payload['state_dicts']['model'], strict=True)
    if variant == 'warm':
        cfg.fanta_init_checkpoint = str(root/'snapshots/fanta_initial/checkpoint.ckpt')
    if payload.get('initialization') in ('fresh_pretrained_dino_only', 'fanta_weights_fresh_optimizer'):
        cfg.training.resume_checkpoint_path = None
        cfg.policy.start_ckpt_path = None
    # Keep per-pair augmentation draws when combining four old microbatches.
    class PairJitter(nn.Module):
        def __init__(self, transform):
            super().__init__()
            self.transform = transform
        def forward(self, images):
            return torch.cat([self.transform(part) for part in images.split(2)], dim=0)
    model.obs_encoder.color_jitter = PairJitter(model.obs_encoder.color_jitter)
    import controller.policy.dexgraspvla_controller as implementation
    implementation.noise_assignment = pair_assignment
    model.to(device)
    return model, dataset, cfg, payload, checkpoint


def raw_dataset(dataset):
    import numpy as np
    import torch
    class RawDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(dataset)
        def __getitem__(self, index):
            for sampler, length in zip(dataset.samplers, dataset.sampler_lens):
                if index < length:
                    sample = sampler.sample_sequence(index)
                    obs = {key: torch.from_numpy(np.ascontiguousarray(sample[key][:dataset.n_obs_steps].transpose(0, 3, 1, 2)))
                           for key in [dataset.HEAD_KEY, dataset.WRIST_KEY]}
                    obs[dataset.STATE_KEY] = torch.from_numpy(sample[dataset.STATE_KEY][:dataset.n_obs_steps].astype(np.float32))
                    return {'obs': obs, 'action': torch.from_numpy(sample[dataset.ACTION_KEY].astype(np.float32))}
                index -= length
            raise IndexError(index)
    return RawDataset()


def device_batch(batch, device, image_size=(518, 518)):
    import torch.nn.functional as F
    batch = {'obs': {k: v.to(device, non_blocking=True) for k, v in batch['obs'].items()},
             'action': batch['action'].to(device, non_blocking=True)}
    for key in ['head_rgbm', 'wrist_rgb']:
        x = batch['obs'][key]
        b, t, channels = x.shape[:3]
        x = x.flatten(0, 1)
        rgb = F.interpolate(x[:, :3].float()/255.0, size=image_size, mode='bilinear', align_corners=False)
        if channels == 4:
            import torch
            mask = (F.interpolate(x[:, 3:4].float(), size=image_size, mode='nearest') > 0).float()
            rgb = torch.cat([rgb, mask], dim=1)
        batch['obs'][key] = rgb.reshape(b, t, channels, *image_size)
    return batch


def cpu_copy(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def real_batch_count(length, world, rank, batch_size, index):
    real_rank_samples = max(0, (length + world - 1 - rank)//world)
    return min(batch_size, max(0, real_rank_samples-index*batch_size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--variant', choices=['scratch', 'warm'], required=True)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--ddp-preflight', action='store_true')
    parser.add_argument('--resume-checkpoint', type=Path)
    args = parser.parse_args()
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/ssd/force/cache/torchinductor'
    os.environ['TRITON_CACHE_DIR'] = '/ssd/force/cache/triton'
    import dill
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from controller.model.common.lr_scheduler import get_scheduler
    plan = json.loads(args.plan.read_text())
    root = Path(plan['root']).resolve()
    if root != Path('/ssd/force') or not args.plan.resolve().is_relative_to(root/'control'):
        raise RuntimeError('Project paths must remain under /ssd/force')
    control = Path(plan['control_dir'])
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    configure('fast')
    torch.manual_seed(42+rank)
    np.random.seed(42+rank)
    random.seed(42+rank)
    source_spec = plan['initial_checkpoints'][args.variant]
    source_path = args.resume_checkpoint or Path(source_spec['path'])
    model, dataset, cfg, payload, source = load_model(root, args.variant, device, source_path)
    cfg.multi_run.run_dir = plan['outputs'][args.variant]
    if args.benchmark:
        from torch.utils.data._utils.collate import default_collate
        raw = raw_dataset(dataset)
        checks = []
        for index in [0, len(dataset)//2, len(dataset)-1]:
            reference = dataset[index]
            actual = device_batch(default_collate([raw[index]]), device)
            errors = {key: float((actual['obs'][key][0].cpu()-reference['obs'][key]).abs().max())
                      for key in reference['obs']}
            if max(errors.values()) > 2e-5:
                raise RuntimeError('GPU resize disagrees with original dataset: '+str(errors))
            checks.append(errors)
        results = []
        for backend in ['fast', 'math']:
            configure(backend)
            for batch_size in [2, 4, 8]:
                try:
                    batch = device_batch(default_collate([raw[index] for index in range(batch_size)]), device)
                    model.train()
                    torch.cuda.reset_peak_memory_stats()
                    samples = []
                    for iteration in range(4):
                        model.zero_grad(set_to_none=True)
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            loss = model(batch, training=True)
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
                        torch.cuda.synchronize()
                        if not torch.isfinite(loss) or not torch.isfinite(norm):
                            raise FloatingPointError('Nonfinite benchmark')
                        if any(p.requires_grad and p.grad is None for p in model.parameters()):
                            raise RuntimeError('Trainable unused parameter; static DDP unsafe')
                        if iteration:
                            samples.append(time.perf_counter()-start)
                    seconds = sorted(samples)[len(samples)//2]
                    results.append({'backend': backend, 'batch': batch_size, 'seconds': seconds,
                                    'images_per_second': batch_size/seconds,
                                    'peak_bytes': torch.cuda.max_memory_allocated(), 'finite': True})
                except (torch.cuda.OutOfMemoryError, RuntimeError, FloatingPointError) as exc:
                    results.append({'backend': backend, 'batch': batch_size, 'error': str(exc)[:250]})
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
            if backend == 'fast' and any(r.get('finite') for r in results):
                # A small math reference establishes whether the legacy workaround is needed.
                continue
        good = [r for r in results if r.get('finite')]
        if not good:
            raise RuntimeError('No finite H100 configuration')
        selected = max(good, key=lambda r: r['images_per_second'])
        atomic_json(control/f'{args.variant}_benchmark.json', {'variant': args.variant,
                    'results': results, 'selected': selected, 'resize_errors': checks,
                    'optimizer_updates_performed': 0, 'source_checkpoint_unchanged': True})
        return
    if world not in (2, 4):
        raise RuntimeError('Expected two or four ranks')
    selected = json.loads((control/f'{args.variant}_benchmark.json').read_text())['selected']
    configure(selected['backend'])
    if selected.get('compiled_dit'):
        import torch._inductor.config
        torch._inductor.config.compile_threads = 4
        model.model.compile(mode='reduce-overhead', fullgraph=True, dynamic=False)
    batch_size = 16//world
    accumulation = 1
    if world*batch_size*accumulation != 16:
        raise RuntimeError('Effective batch changed')
    dist.init_process_group('nccl', timeout=timedelta(seconds=120))
    optimizer = model.get_optimizer(**cfg.optimizer)
    optimizer.load_state_dict(payload['state_dicts']['optimizer'])
    counters = {float(v['step']) for v in optimizer.state.values() if 'step' in v}
    initialization_mode = payload.get('initialization', 'full_optimizer_continuation')
    fresh_initialization = initialization_mode in ('fresh_pretrained_dino_only', 'fanta_weights_fresh_optimizer')
    if not counters and fresh_initialization:
        counters = {0.0}
    if len(counters) != 1:
        raise RuntimeError('Inconsistent optimizer counters')
    updates = int(next(iter(counters)))
    old_lrs = [g['lr'] for g in optimizer.param_groups]
    scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=int(cfg.training.lr_warmup_steps),
        num_training_steps=schedule_steps(len(dataset))*int(cfg.training.num_epochs), last_epoch=updates-1)
    scheduler.load_state_dict(payload['state_dicts']['lr_scheduler'])
    for group, lr in zip(optimizer.param_groups, old_lrs):
        group['lr'] = lr
    if args.ddp_preflight:
        from torch.utils.data._utils.collate import default_collate
        raw = raw_dataset(dataset)
        probe = DDP(model, device_ids=[local_rank], find_unused_parameters=False,
                    gradient_as_bucket_view=True, broadcast_buffers=False)
        values = []
        for probe_size in [batch_size, batch_size, batch_size, 1]:
            batch = device_batch(default_collate([raw[i+rank*batch_size] for i in range(probe_size)]), device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = probe(batch, training=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
            valid = (torch.isfinite(loss) & torch.isfinite(norm)).int()
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if not valid.item():
                raise FloatingPointError('DDP preflight found nonfinite loss/gradients')
            values.append(float(loss.detach()))
        after = {float(v['step']) for v in optimizer.state.values() if 'step' in v}
        if after != counters or [g['lr'] for g in optimizer.param_groups] != old_lrs:
            raise RuntimeError('Preflight changed optimizer counters or learning rates')
        atomic_json(control/f'{args.variant}_rank{rank}_ddp_preflight.json',
                    {'passed': True, 'losses': values, 'optimizer_updates_performed': 0,
                     'restored_optimizer_steps': updates, 'learning_rates': old_lrs,
                     'backend': selected['backend'], 'batch': batch_size, 'world_size': world,
                     'compiled_dit': selected.get('compiled_dit', False), 'tail_batch_verified': True})
        dist.destroy_process_group()
        return
    progress = payload.get('force_progress')
    if progress and (int(progress['effective_batch']) != 16 or int(progress.get('accumulation', 1)) != 1):
        raise RuntimeError('Recovery requires the same global-batch sequence')
    epoch = int(progress['epoch']) if progress else int(dill.loads(payload['pickles']['epoch']))+1
    first_batch = int(progress['next_batch']) if progress else 0
    global_step = int(progress['global_step']) if progress else int(dill.loads(payload['pickles']['global_step']))+1
    hasher = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(16*1024*1024), b''):
            hasher.update(block)
    actual_source_sha = hasher.hexdigest()
    del payload
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=42)
    workers = int(plan.get('workers_per_rank', 4))
    loader = DataLoader(raw_dataset(dataset), batch_size=batch_size, sampler=sampler, num_workers=workers,
                        pin_memory=True, persistent_workers=True, prefetch_factor=3)
    validation = dataset.get_validation_dataset()
    val_sampler = DistributedSampler(validation, num_replicas=world, rank=rank, shuffle=False)
    val_loader = DataLoader(raw_dataset(validation), batch_size=batch_size, sampler=val_sampler,
                           num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=False,
              gradient_as_bucket_view=True, broadcast_buffers=False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    output = Path(plan['outputs'][args.variant]).resolve()
    if not output.is_relative_to(root/'outputs'):
        raise RuntimeError('Output must stay under /ssd/force/outputs')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'latest.ckpt').exists() and not args.resume_checkpoint:
        raise RuntimeError('Existing run checkpoint: explicit recovery is required, never overwrite')
    clock = lambda: time.time()-float(plan['clock_offset_seconds'])
    deadline = time.monotonic()+plan['save_stop_epoch']-clock()
    logs = (output/f'rank{rank}.jsonl').open('a', buffering=1)
    def log(data):
        data.update(time=clock(), rank=rank, epoch=epoch, optimizer_updates=updates)
        logs.write(json.dumps(data)+'\n')
    log({'event': 'restored', 'source': str(source), 'learning_rates': old_lrs,
         'effective_batch': 16, 'per_rank_batch': batch_size, 'accumulation': accumulation,
         'backend': selected['backend'], 'precision': 'bf16', 'train_samples': len(dataset),
         'validation_samples': len(validation), 'optimizer_state_restored': True,
         'rng_exact_continuation': False, 'pairwise_noise_matching_and_jitter_preserved': True,
         'initialization': initialization_mode,
         'source_epoch': epoch, 'source_batch': first_batch,
         'source_optimizer_updates': updates, 'source_sha256': actual_source_sha})
    executor = ThreadPoolExecutor(max_workers=1) if rank == 0 else None
    pending = None
    last_save = time.monotonic()
    def write_checkpoint(data, name):
        temporary = output/(name+'.ckpt.tmp')
        with temporary.open('wb') as handle:
            torch.save(data, handle, pickle_module=dill)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(output/(name+'.ckpt'))
        atomic_json(output/('progress.json' if name == 'latest' else name+'_progress.json'), data['force_progress'])
        log({'event': 'checkpoint_durable', 'checkpoint_name': name, 'progress': data['force_progress']})
    def save(next_epoch, next_batch, reason, final=False, name='latest'):
        nonlocal pending, last_save
        dist.barrier()
        if rank == 0:
            if pending is not None:
                pending.result()
            progress = {'epoch': next_epoch, 'next_batch': next_batch, 'global_step': global_step,
                        'optimizer_updates': updates, 'effective_batch': 16, 'world_size': world,
                        'per_rank_batch': batch_size, 'accumulation': accumulation,
                        'reason': reason, 'saved_at': clock(), 'backend': selected['backend']}
            data = {'cfg': cfg, 'state_dicts': {'model': cpu_copy(model.state_dict()),
                    'optimizer': cpu_copy(optimizer.state_dict()), 'lr_scheduler': cpu_copy(scheduler.state_dict())},
                    'pickles': {'epoch': dill.dumps(next_epoch-1), 'global_step': dill.dumps(global_step-1)},
                    'force_progress': progress}
            pending = executor.submit(write_checkpoint, data, name)
            if final:
                pending.result()
        dist.barrier()
        last_save = time.monotonic()
    fresh = 0
    stop = False
    reconfigure_stop = False
    best_validation = float('inf')
    best_path = output/'best_validation.json'
    if best_path.exists():
        best_validation = float(json.loads(best_path.read_text())['loss'])
    requested_stop = lambda: (control/'STOP').exists() or (control/(args.variant+'_STOP')).exists()
    last_tick = time.perf_counter()
    for current_epoch in range(epoch, int(cfg.training.num_epochs)):
        epoch = current_epoch
        sampler.set_epoch(epoch)
        ddp.train()
        epoch_totals = torch.zeros(2, device=device, dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        for index, raw in enumerate(loader):
            if index < first_batch:
                continue
            valid_count = real_batch_count(len(dataset), world, rank, batch_size, index)
            if 0 < valid_count < len(raw['action']):
                raw = {'obs': {k:v[:valid_count] for k,v in raw['obs'].items()}, 'action': raw['action'][:valid_count]}
            batch = device_batch(raw, device, tuple(dataset.image_size))
            boundary = (index+1)%accumulation == 0 or index+1 == len(loader)
            with nullcontext() if boundary else ddp.no_sync():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = ddp(batch, training=True)
                (loss*(valid_count/(batch_size*accumulation))).backward()
            epoch_totals[0] += loss.detach().double()*valid_count
            epoch_totals[1] += valid_count
            global_step += min(16, max(0, len(dataset)-index*16))//2
            if boundary:
                norm = torch.nn.utils.clip_grad_norm_(parameters, .5)
                finite = (torch.isfinite(loss.detach()) & torch.isfinite(norm)).int()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError('Nonfinite loss/gradients; no optimizer update performed')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                updates += 1
                fresh += 1
                if fresh <= 3 or fresh%20 == 0:
                    now = time.perf_counter()
                    global_loss = torch.tensor([float(loss.detach())*valid_count, valid_count], device=device, dtype=torch.float64)
                    dist.all_reduce(global_loss)
                    log({'event': 'train', 'loss': float(loss.detach()),
                         'global_batch_loss': float(global_loss[0]/global_loss[1].clamp_min(1)), 'batch': index,
                         'lr': optimizer.param_groups[0]['lr'], 'fresh_updates': fresh,
                         'interval_seconds': now-last_tick,
                         'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
                    last_tick = now
                requested = torch.tensor(int(time.monotonic() >= deadline or requested_stop()), device=device)
                dist.all_reduce(requested, op=dist.ReduceOp.MAX)
                stop = bool(requested.item())
                ended = index+1 == len(loader)
                if stop or fresh == 2 or time.monotonic()-last_save >= 900:
                    save(epoch+1 if ended else epoch, 0 if ended else index+1,
                         'window_deadline' if stop else 'periodic_optimizer_boundary', final=stop)
                if stop:
                    break
        if stop:
            break
        dist.all_reduce(epoch_totals)
        log({'event': 'epoch_training_loss', 'loss': float(epoch_totals[0]/epoch_totals[1].clamp_min(1)),
             'samples': int(epoch_totals[1]), 'partial_epoch_after_resume': first_batch != 0})
        first_batch = 0
        save(epoch+1, 0, 'completed_epoch')
        if (control/(args.variant+'_RECONFIGURE')).exists():
            save(epoch+1, 0, 'epoch_boundary_reconfigure', final=True)
            reconfigure_stop = True
            stop = True
            break
        if (epoch+1)%int(plan.get('milestone_every_epochs', 20)) == 0:
            save(epoch+1, 0, 'milestone', name=f'epoch_{epoch+1:03d}')
        if epoch%int(cfg.training.val_every) == 0:
            ddp.eval()
            values = torch.zeros(2, device=device)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for raw in val_loader:
                    if time.monotonic() >= deadline or requested_stop():
                        stop = True
                        break
                    batch = device_batch(raw, device, tuple(dataset.image_size))
                    loss = model(batch, training=False)
                    values[0] += loss*len(batch['action'])
                    values[1] += len(batch['action'])
            dist.all_reduce(values)
            validation_loss = float(values[0]/values[1].clamp_min(1))
            if rank == 0:
                log({'event': 'validation', 'loss': validation_loss,
                     'samples': int(values[1]), 'complete': not stop})
            stopped = torch.tensor(int(stop), device=device)
            dist.all_reduce(stopped, op=dist.ReduceOp.MAX)
            stop = bool(stopped.item())
            if not stop and math.isfinite(validation_loss) and validation_loss < best_validation:
                best_validation = validation_loss
                save(epoch+1, 0, 'best_validation', final=True, name='best_val')
                if rank == 0:
                    atomic_json(best_path, {'loss': validation_loss, 'logged_epoch': epoch,
                        'completed_epochs': epoch+1, 'optimizer_updates': updates,
                        'checkpoint': str(output/'best_val.ckpt'),
                        'selection': 'validation diffusion loss, not closed-loop task success'})
            if stop:
                break
    if rank == 0:
        if pending is not None:
            pending.result()
        executor.shutdown(wait=True)
    dist.barrier()
    log({'event': 'stopped', 'deadline_stop': stop and not reconfigure_stop, 'reconfigure_stop': reconfigure_stop,
         'checkpoint_writer_flushed': True})
    logs.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
