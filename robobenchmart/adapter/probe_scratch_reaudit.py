"""Read-only CPU audit of fresh initialization, normalization and saved state."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['XFORMERS_DISABLED'] = '1'
os.environ['TORCH_HOME'] = '/ssd/force/cache/torch'
from pathlib import Path
import gc
import hashlib
import json
import math
import random
import sys

ROOT = Path('/ssd/force')
for name in ['project', 'dexgraspvla', 'control']:
    sys.path.insert(0, str(ROOT/name))
import dill
import hydra
import numpy as np
import torch
import zarr
from omegaconf import OmegaConf
torch.set_num_threads(2)
OmegaConf.register_new_resolver('eval', eval, replace=True)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


initial_path = ROOT/'snapshots/scratch_initial/checkpoint.ckpt'
latest_path = ROOT/'outputs/scratch_restart/latest.ckpt'
initial = torch.load(initial_path, map_location='cpu', pickle_module=dill)
latest = torch.load(latest_path, map_location='cpu', pickle_module=dill)
cfg = initial['cfg']
state0 = initial['state_dicts']['model']
state1 = latest['state_dicts']['model']
report = {
    'gpu_used': False, 'files_modified_on_server': False,
    'initial_sha256': sha(initial_path), 'latest_sha256': sha(latest_path),
    'initial_progress': initial['force_progress'],
    'latest_progress': latest['force_progress'],
    'initial_optimizer_state_entries': len(initial['state_dicts']['optimizer']['state']),
    'initial_scheduler': initial['state_dicts']['lr_scheduler'],
    'latest_optimizer_steps': sorted({int(v['step']) for v in latest['state_dicts']['optimizer']['state'].values()}),
    'latest_learning_rates': [g['lr'] for g in latest['state_dicts']['optimizer']['param_groups']],
    'latest_scheduler': latest['state_dicts']['lr_scheduler'],
    'groups': {}, 'datasets': [],
}
for prefix in ['obs_encoder.dino_head.', 'obs_encoder.dino_wrist.',
               'obs_encoder.mask_process_net.', 'obs_encoder.head_net.',
               'obs_encoder.wrist_net.', 'obs_encoder.state_net.', 'model.', 'normalizer.']:
    keys = [k for k in state0 if k.startswith(prefix)]
    equal = [k for k in keys if torch.equal(state0[k], state1[k])]
    report['groups'][prefix] = {'tensors': len(keys), 'unchanged': len(equal),
                               'changed': len(keys)-len(equal)}

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
original = torch.hub.load
def offline(repo, name, *args, **kwargs):
    assert repo == 'facebookresearch/dinov2:main'
    kwargs.pop('force_reload', None)
    kwargs.pop('trust_repo', None)
    return original(str(ROOT/'cache/torch/hub/facebookresearch_dinov2_main'),
                    name, *args, source='local', **kwargs)
torch.hub.load = offline
try:
    model = hydra.utils.instantiate(cfg.policy)
finally:
    torch.hub.load = original
candidate = model.state_dict()
train_names = {k for k, p in model.named_parameters() if p.requires_grad}
report['fresh_constructor_matches_all_trainable_parameters'] = all(
    torch.equal(candidate[k], state0[k]) for k in train_names)
report['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
report['frozen_parameters'] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
report['dino_requires_grad'] = any(p.requires_grad for k, p in model.named_parameters()
                                  if k.startswith(('obs_encoder.dino_head.', 'obs_encoder.dino_wrist.')))
del model, candidate
gc.collect()
dataset = hydra.utils.instantiate(cfg.task.dataset)
normalizer = dataset.get_normalizer().state_dict()
report['normalizer_matches_training_only_statistics'] = all(
    torch.equal(value, state1['normalizer.'+k]) for k, value in normalizer.items())
report['normalizer'] = {k: v.tolist() for k, v in normalizer.items()}
total = len(dataset)
for train_path, val_path, sampler_length in zip(cfg.task.dataset.zarr_paths,
        cfg.task.dataset.validation_zarr_paths, dataset.sampler_lens):
    train = zarr.open_group(train_path, mode='r')
    val = zarr.open_group(val_path, mode='r')
    actions = np.asarray(train['data/action'])
    states = np.asarray(train['data/robot_state'])
    val_actions = np.asarray(val['data/action'])
    ends = np.asarray(train['meta/episode_ends'])
    starts = np.r_[0, ends[:-1]]
    mins, maxs = actions.min(axis=0), actions.max(axis=0)
    masks = []
    phases = []
    for start, end in zip(starts, ends):
        indices = sorted({int(start), int((start+end-1)//2), int(end-1)})
        for idx in indices:
            frame = np.asarray(train['data/head_rgbm'][idx])
            m = frame[..., 3]
            masks.append({'frame': idx, 'nonzero_fraction': float(np.mean(m>0)),
                          'binary': bool(np.isin(m, [0, 1, 255]).all())})
        grip = actions[int(start):int(end), -1]
        midpoint = (float(grip.min())+float(grip.max()))/2
        changes = np.diff((grip > midpoint).astype(np.int8))
        phases.append({'has_close': bool((changes<0).any()),
                       'has_open': bool((changes>0).any()),
                       'close_then_open': bool(any(a<b for a in np.flatnonzero(changes<0)
                                                   for b in np.flatnonzero(changes>0))),
                       'end_grip': float(grip[-1]),
                       'last_30_grip_min': float(grip[-30:].min())})
    report['datasets'].append({
        'train_path': str(train_path), 'validation_path': str(val_path),
        'train_frames': len(actions), 'validation_frames': len(val_actions),
        'train_episodes': len(ends), 'sampler_samples': sampler_length,
        'sampling_weight': sampler_length/total,
        'seed_overlap': sorted(set(train.attrs['episode_seeds']) & set(val.attrs['episode_seeds'])),
        'train_attrs_keys': list(train.attrs.keys()),
        'finite_actions_states': bool(np.isfinite(actions).all() and np.isfinite(states).all()),
        'action_min': mins.tolist(), 'action_max': maxs.tolist(),
        'validation_outside_training_limits_fraction_per_dim':
            np.mean((val_actions<mins) | (val_actions>maxs), axis=0).tolist(),
        'sampled_masks': masks,
        'episodes_with_close_then_open': sum(p['close_then_open'] for p in phases),
        'episode_gripper_phase': phases,
    })
report['step_arithmetic'] = {'samples': total, 'two_rank_samples_each': math.ceil(total/2),
    'batches_per_epoch': math.ceil(math.ceil(total/2)/8),
    'planned_total_optimizer_updates': math.ceil(total/16)*125,
    'actual_update_progress_expected': 78*math.ceil(total/16)+1618,
    'validation_frame_count': len(dataset.get_validation_dataset()),
    'ddp_validation_sample_count': 2*math.ceil(len(dataset.get_validation_dataset())/2)}
print(json.dumps(report, indent=2))
