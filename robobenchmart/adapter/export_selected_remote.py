"""CPU-only immutable exports; no archive or physical transfer chunks on server."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                  TORCH_HOME='/ssd/force/cache/torch', XFORMERS_DISABLED='1')
from pathlib import Path
import gc
import hashlib
import json
import sys
import fcntl

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path('/ssd/force')
OUT = ROOT / 'exports/selected_controllers'
SELECTION = {
    'scratch_latest': ('scratch_continued', 'latest.ckpt', 125, 0),
    'scratch_best': ('scratch_continued', 'best_val.ckpt', 81, 0),
    'warm_best': ('warm_restarted', 'best_val.ckpt', 11, 0),
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'export.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for folder in ['project', 'dexgraspvla', 'control']:
        sys.path.insert(0, str(ROOT / folder))
    from portable_controller import prepare_observation
    torch.set_num_threads(2)
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    manifest = {'format': 'selected-controller-overlay-v1', 'variants': {},
                'files': [], 'gpu_used': False, 'physical_transfer_chunks': False,
                'shared_dependencies_reused': True}
    selected_files = []
    for variant, (folder, filename, epoch, batch) in SELECTION.items():
        source = ROOT / 'outputs' / folder / filename
        stat = source.stat()
        source_sha = digest(source)
        payload = torch.load(source, map_location='cpu', pickle_module=dill)
        progress = payload['force_progress']
        assert (progress['epoch'], progress['next_batch']) == (epoch, batch), progress
        state = payload['state_dicts']['model']
        assert any(k.startswith('normalizer.') for k in state)
        assert all(torch.isfinite(v).all().item() for v in state.values()
                   if isinstance(v, torch.Tensor) and v.is_floating_point())
        config = OmegaConf.to_container(payload['cfg'].policy, resolve=True)
        directory = OUT / 'force/deployment' / variant
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / 'model.pt'
        if not target.exists():
            tmp = target.with_name('model.pt.tmp')
            with tmp.open('wb') as f:
                torch.save({'state_dict': state, 'policy_config': config,
                            'progress': progress, 'source_sha256': source_sha}, f)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(target)
        exported = torch.load(target, map_location='cpu', weights_only=True)
        assert exported['source_sha256'] == source_sha
        assert exported['progress'] == progress
        assert exported['policy_config'] == config
        assert set(state) == set(exported['state_dict'])
        assert all(torch.equal(state[k], exported['state_dict'][k]) for k in state)
        cfg = OmegaConf.create(config)
        cfg.obs_encoder.model_config.head.local_weights_path = str(
            ROOT / 'cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
        cfg.obs_encoder.model_config.wrist.local_weights_path = str(
            ROOT / 'cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
        original = torch.hub.load

        def offline(repo, name, *args, **kwargs):
            assert repo == 'facebookresearch/dinov2:main'
            kwargs.pop('force_reload', None)
            kwargs.pop('trust_repo', None)
            return original(str(ROOT / 'cache/torch/hub/facebookresearch_dinov2_main'),
                            name, *args, source='local', **kwargs)

        torch.hub.load = offline
        try:
            model = hydra.utils.instantiate(cfg)
        finally:
            torch.hub.load = original
        model.load_state_dict(exported['state_dict'], strict=True)
        model.eval()
        obs = prepare_observation(np.zeros((256, 256, 3), np.uint8),
                                  np.zeros((256, 256, 3), np.uint8),
                                  np.ones((256, 256), np.uint8), np.zeros(8, np.float32))
        with torch.inference_mode():
            action = model.predict_action(obs)
        assert tuple(action.shape) == (1, 32, 8) and torch.isfinite(action).all()
        assert (source.stat().st_size, source.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
        record = {'source': str(source), 'source_sha256': source_sha,
                  'progress': progress, 'strict_load': True, 'exact_state_match': True,
                  'cpu_inference_finite': True, 'action_shape': list(action.shape),
                  'contains_optimizer_in_checkpoint': True,
                  'closed_loop_evaluation_performed': False}
        atomic_json(directory / 'config.json', {'policy': config})
        atomic_json(directory / 'progress.json', progress)
        atomic_json(directory / 'verification.json', record)
        manifest['variants'][variant] = record
        selected_files.extend((str(p.relative_to(OUT)), p) for p in sorted(directory.iterdir())
                              if p.is_file() and not p.name.endswith('.tmp'))
        selected_files.append((f'force/checkpoints/{variant}/checkpoint.ckpt', source))
        print('CPU_EXPORT_VERIFIED', variant, progress['epoch'], flush=True)
        del model, payload, exported, state, action, obs
        gc.collect()
    for name in ['portable_controller.py']:
        selected_files.append(('force/control/' + name, ROOT / 'control' / name))
    for name in ['environment.json', 'requirements.freeze.txt']:
        if (ROOT / name).is_file():
            selected_files.append(('force/' + name, ROOT / name))
    for relative, path in selected_files:
        h = hashlib.sha256()
        ranges = []
        offset = 0
        with path.open('rb') as f:
            for block in iter(lambda: f.read(16 * 1024 * 1024), b''):
                h.update(block)
                ranges.append({'offset': offset, 'bytes': len(block),
                               'sha256': hashlib.sha256(block).hexdigest()})
                offset += len(block)
        manifest['files'].append({'path': relative, 'remote_path': str(path), 'bytes': offset,
                                  'sha256': h.hexdigest(), 'ranges': ranges})
    atomic_json(OUT / 'manifest.json', manifest)
    print('EXPORT_READY', sum(r['bytes'] for r in manifest['files']), flush=True)


if __name__ == '__main__':
    main()
