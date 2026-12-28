"""No-update compile comparison; write all compiler artifacts inside /ssd/force."""
import argparse
import os
from pathlib import Path
import time
import traceback

os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/ssd/force/cache/torchinductor'
os.environ['TRITON_CACHE_DIR'] = '/ssd/force/cache/triton'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['scratch', 'warm'], required=True)
    args = parser.parse_args()
    import torch
    import torch._inductor.config
    from torch.utils.data._utils.collate import default_collate
    from force_fast_train import configure, load_model, raw_dataset, device_batch, atomic_json
    torch._inductor.config.compile_threads = 4
    root = Path('/ssd/force')
    control = root/'control/window_20261102'
    start = time.monotonic()
    try:
        configure('fast')
        device = torch.device('cuda')
        torch.manual_seed(42)
        model, dataset, cfg, payload, source = load_model(root, args.variant, device)
        raw = raw_dataset(dataset)
        keys = list(model.state_dict())
        model.model.compile(mode='reduce-overhead', fullgraph=True, dynamic=False)
        assert keys == list(model.state_dict())
        results = []
        for size in [8, 1]:
            batch = device_batch(default_collate([raw[i] for i in range(size)]), device)
            model.train()
            samples = []
            warmup = None
            for iteration in range(6):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                tick = time.perf_counter()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(batch, training=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], .5)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-tick
                if not torch.isfinite(loss) or not torch.isfinite(norm):
                    raise FloatingPointError('Compiled forward/backward is not finite')
                if iteration == 0:
                    warmup = seconds
                if iteration >= 2:
                    samples.append(seconds)
            median = sorted(samples)[len(samples)//2]
            results.append({'batch': size, 'seconds': median, 'images_per_second': size/median,
                            'warmup_seconds': warmup})
        atomic_json(control/f'{args.variant}_compile_benchmark.json',
                    {'passed': True, 'variant': args.variant, 'results': results,
                     'wall_seconds': time.monotonic()-start, 'optimizer_updates_performed': 0,
                     'state_dict_keys_preserved': True})
    except Exception as exc:
        atomic_json(control/f'{args.variant}_compile_benchmark.json',
                    {'passed': False, 'error': repr(exc), 'traceback': traceback.format_exc(),
                     'wall_seconds': time.monotonic()-start})
        raise


if __name__ == '__main__':
    main()
