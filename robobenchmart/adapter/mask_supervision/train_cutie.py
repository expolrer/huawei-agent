"""Standalone supervised Cutie fine-tuning; upstream Cutie is imported only in main."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, default_collate


OFFICIAL_ROOT = Path('/work/robot/dexgraspvla/third_party/Cutie')
TRAINABLE = ('mask_decoder', 'pixel_fuser', 'object_transformer', 'object_summarizer')
SIZE = 256
MIN_VISIBLE = 8
MAX_CONSECUTIVE_OVERFLOWS = 32


def load_manifest(path):
    raw = Path(path).read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or not isinstance(document.get('episodes'), list):
        raise ValueError('Manifest must contain an episodes list')
    episodes, ids, directories = [], set(), {}
    for entry in document['episodes']:
        if not isinstance(entry, dict):
            raise ValueError('Each episode must be an object')
        for name in ('id', 'item', 'frames_dir', 'masks_dir'):
            if not isinstance(entry.get(name), str) or not entry[name]:
                raise ValueError(f'Episode requires a nonempty string {name}')
        if entry['id'] in ids:
            raise ValueError(f'Duplicate episode id: {entry["id"]}')
        ids.add(entry['id'])
        if entry.get('split') not in ('train', 'dev'):
            raise ValueError(f'Invalid split for {entry["id"]}')
        count = entry.get('frame_count')
        if type(count) is not int or count < 1:
            raise ValueError('frame_count must be a positive integer')
        for name in ('frames_dir', 'masks_dir'):
            directory = Path(entry[name])
            if not directory.is_absolute():
                raise ValueError(f'{name} must be absolute: {directory}')
            key = (name, os.path.normcase(str(directory.resolve())))
            if key in directories:
                raise ValueError(f'Reused {name} leaks or duplicates an episode: {directory}')
            directories[key] = entry['split']
        episodes.append(dict(entry))
    return episodes, hashlib.sha256(raw).hexdigest()


def read_mask(path, size=None):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        if pixels.dtype != np.uint8 or pixels.ndim != 2:
            raise ValueError(f'Mask must be grayscale uint8: {path}')
        if not np.all((pixels == 0) | (pixels == 255)):
            raise ValueError(f'Mask must contain only 0/255: {path}')
        if size is not None:
            pixels = np.asarray(image.resize((size, size), Image.Resampling.NEAREST))
        return (pixels == 255).astype(np.int64)


def temporal_indices(start, frame_count, seq_length, rng):
    """Forward-only windows, allowing every gap 1..5 without overrunning the clip."""
    if seq_length < 2 or start < 0 or start + seq_length > frame_count:
        raise ValueError('Not enough frames for a temporal window')
    indices = [start]
    for position in range(1, seq_length):
        remaining = seq_length - position - 1
        max_gap = min(5, frame_count - 1 - remaining - indices[-1])
        indices.append(indices[-1] + rng.randint(1, max_gap))
    return tuple(indices)


class TemporalMaskDataset(Dataset):
    def __init__(self, episodes, split, seq_length=4, max_windows=None):
        if split not in ('train', 'dev') or seq_length < 2:
            raise ValueError('Expected train/dev and seq_length >= 2')
        if max_windows is not None and max_windows < 1:
            raise ValueError('max_windows must be positive')
        self.split, self.seq_length = split, seq_length
        self.episodes = tuple(e for e in episodes if e['split'] == split)
        self.starts, self.windows = [], []
        for episode in self.episodes:
            for t in range(episode['frame_count']):
                for name in ('frames_dir', 'masks_dir'):
                    path = Path(episode[name]) / f'{t:06d}.png'
                    if not path.is_file():
                        raise FileNotFoundError(path)
            for start in range(episode['frame_count'] - seq_length + 1):
                path = Path(episode['masks_dir']) / f'{start:06d}.png'
                if read_mask(path).sum() < MIN_VISIBLE:
                    continue
                if read_mask(path, SIZE).sum() < MIN_VISIBLE:
                    continue
                self.starts.append((episode, start))
                if split == 'dev':
                    for gap in range(1, 6):
                        indices = tuple(start + gap * i for i in range(seq_length))
                        if indices[-1] < episode['frame_count']:
                            self.windows.append((episode, indices))
        if split == 'dev' and max_windows and len(self.windows) > max_windows:
            # Allocate the cap across episodes before spreading windows along each clip.
            groups = {}
            for episode, indices in self.windows:
                groups.setdefault(episode['id'], []).append((episode, indices))
            quotas = dict.fromkeys(groups, 0)
            remaining = max_windows
            while remaining:
                for episode_id, windows in groups.items():
                    if remaining and quotas[episode_id] < len(windows):
                        quotas[episode_id] += 1
                        remaining -= 1
            self.windows = []
            for episode_id, windows in groups.items():
                selected = np.linspace(0, len(windows) - 1, quotas[episode_id], dtype=int)
                self.windows.extend(windows[i] for i in selected)
        if not len(self):
            raise ValueError(f'No valid {split} temporal windows with a visible first mask')

    def __len__(self):
        return len(self.starts) if self.split == 'train' else len(self.windows)

    def __getitem__(self, index):
        if self.split == 'train':
            episode, start = self.starts[index]
            indices = temporal_indices(start, episode['frame_count'], self.seq_length, random)
        else:
            episode, indices = self.windows[index]
        frames, masks = [], []
        for t in indices:
            frame_path = Path(episode['frames_dir']) / f'{t:06d}.png'
            mask_path = Path(episode['masks_dir']) / f'{t:06d}.png'
            mask = read_mask(mask_path)
            with Image.open(frame_path) as image:
                pixels = np.asarray(image)
                if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
                    raise ValueError(f'Frame must be RGB uint8: {frame_path}')
                if pixels.shape[:2] != mask.shape:
                    raise ValueError(f'Frame/mask dimensions differ: {frame_path}')
                pixels = np.array(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR))
            frames.append(torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0)
            masks.append(torch.from_numpy(read_mask(mask_path, SIZE)))
        labels = torch.stack(masks).unsqueeze(1)
        first_frame_gt = torch.zeros(1, 2, SIZE, SIZE)
        first_frame_gt[0, 0] = labels[0, 0]
        return {
            'rgb': torch.stack(frames),
            'first_frame_gt': first_frame_gt,
            'cls_gt': labels,
            'selector': torch.tensor([1.0, 0.0]),
            'info': {'num_objects': torch.tensor(1), 'id': episode['id'], 'item': episode['item'],
                     'indices': torch.tensor(indices)},
        }


def model_input(batch, device):
    # Only the initial annotation is available to the temporal model.
    return {name: batch[name].to(device) for name in ('rgb', 'first_frame_gt', 'selector')} | {
        'info': {'num_objects': batch['info']['num_objects']},
    }


def check_logits(output, batch):
    b, t, _, h, w = batch['rgb'].shape
    if output['num_filled_objects'] != [1] * b:
        raise ValueError('The wrapper must truncate padded slots to one real object')
    for ti in range(1, t):
        if tuple(output[f'logits_{ti}'].shape) != (b, 2, h, w):
            raise ValueError('Expected background/target logits, not three-class padded logits')


def complete_transformer_aux(module, inputs, output):
    # Upstream read_memory indexes this metadata even in eval; AuxComputer only passes it through.
    readout, auxiliary = output
    if auxiliary is not None and 'attn_mask' not in auxiliary:
        return readout, {**auxiliary, 'attn_mask': None}
    return output


def advance_training_step(step, consecutive_overflows, skipped, grad_norm):
    if skipped:
        consecutive_overflows += 1
        if consecutive_overflows >= MAX_CONSECUTIVE_OVERFLOWS:
            raise FloatingPointError(
                f'AMP skipped {consecutive_overflows} consecutive optimizer attempts')
        return step, consecutive_overflows
    if not math.isfinite(float(grad_norm)):
        raise FloatingPointError('Nonfinite gradient norm without an AMP-skipped update')
    return step + 1, 0


def configure_trainable(model):
    for name in TRAINABLE:
        if not hasattr(model, name):
            raise ValueError(f'Official model is missing {name}')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.split('.')[0] in TRAINABLE)
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    set_train_mode(model)
    return [p for p in model.parameters() if p.requires_grad]


def set_train_mode(model):
    model.train()
    for name, module in model.named_children():
        if name not in TRAINABLE:
            module.eval()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, dataset, device, stop_requested=lambda: False):
    rng = capture_rng()
    modes = [(module, module.training) for module in model.modules()]
    try:
        seed_rng(1729)
        model.eval()
        scores, episode_scores = [], {}
        with torch.no_grad():
            for index in range(len(dataset)):
                if stop_requested():
                    return None
                sample = dataset[index]
                info = sample['info']
                entry = episode_scores.setdefault(info['id'],
                                                   {'item': info['item'], 'scores': [], 'windows': 0})
                entry['windows'] += 1
                batch = default_collate([sample])
                output = model(model_input(batch, device))
                check_logits(output, batch)
                for ti in range(1, dataset.seq_length):
                    prediction = output[f'logits_{ti}'].argmax(1).cpu().bool()
                    target = batch['cls_gt'][:, ti, 0].bool()
                    union = (prediction | target).sum().item()
                    if union:
                        score = (prediction & target).sum().item() / union
                        scores.append(score)
                        entry['scores'].append(score)
        if stop_requested():
            return None
        per_episode, items = {}, {}
        for episode_id, entry in episode_scores.items():
            values = entry['scores']
            per_episode[episode_id] = {
                'item': entry['item'], 'mean_iou': sum(values) / len(values) if values else None,
                'scored_frames': len(values), 'windows': entry['windows']}
            items.setdefault(entry['item'], []).append(per_episode[episode_id])
        per_item = {}
        for item, entries in items.items():
            values = [e['mean_iou'] for e in entries if e['mean_iou'] is not None]
            per_item[item] = {'mean_iou': sum(values) / len(values) if values else None,
                              'episodes': len(entries), 'scored_episodes': len(values),
                              'scored_frames': sum(e['scored_frames'] for e in entries)}
        episode_means = [e['mean_iou'] for e in per_episode.values() if e['mean_iou'] is not None]
        item_means = [e['mean_iou'] for e in per_item.values() if e['mean_iou'] is not None]
        return {'mean_iou': sum(episode_means) / len(episode_means) if episode_means else None,
                'frame_mean_iou': sum(scores) / len(scores) if scores else None,
                'item_mean_iou': sum(item_means) / len(item_means) if item_means else None,
                'scored_frames': len(scores), 'windows': len(dataset),
                'per_episode': per_episode, 'per_item': per_item,
                'selection_metric': 'episode_macro_temporal_mean_iou'}
    finally:
        restore_rng(rng)
        for module, training in modes:
            module.training = training


def atomic_write(path, writer):
    path = Path(path)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False) as stream:
            name = stream.name
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def atomic_save(value, path):
    atomic_write(path, lambda stream: torch.save(value, stream))


class ProgressLog:
    def __init__(self, output):
        self.output = Path(output)

    def emit(self, event, **fields):
        record = {'event': event, 'time': time.time(), **fields}
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        print(line, flush=True)
        with (self.output / 'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
            stream.flush()
        atomic_write(self.output / 'progress.json', lambda stream: stream.write(line.encode('utf-8')))


@contextmanager
def training_lock(output):
    """OS advisory lock survives a stale file and is released even after SIGKILL."""
    path = Path(output) / 'train.lock'
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b' ')
            stream.flush()
        stream.seek(0)
        acquired = False
        try:
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError as error:
                raise RuntimeError(f'Another trainer holds {path}') from error
            yield
        finally:
            if acquired:
                stream.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def cached_backbones_only(cfg):
    """Allow official cache reads, but never let torch.hub fetch a missing file."""
    from torch.utils import model_zoo
    from cutie.model.utils import resnet

    cache = Path.home() / '.cache/torch/hub/checkpoints'
    required = {resnet.model_urls[cfg.model[name].type].rsplit('/', 1)[-1]
                for name in ('pixel_encoder', 'mask_encoder')}
    missing = sorted(name for name in required if not (cache / name).is_file())
    if missing:
        raise FileNotFoundError(f'Required cached ResNet checkpoints missing in {cache}: {missing}')
    from omegaconf import open_dict
    with open_dict(cfg.model):
        cfg.model.resnet_model_path = str(cache)

    def forbidden(*args, **kwargs):
        raise RuntimeError('Checkpoint downloads are prohibited; populate the local cache first')

    def load_cached(url, model_dir=None, map_location=None, **kwargs):
        filename = url.rsplit('/', 1)[-1]
        if filename not in required:
            raise RuntimeError(f'Unexpected backbone checkpoint: {url}')
        return torch.load(cache / filename, map_location=map_location or 'cpu', weights_only=True)

    with patch.object(torch.hub, 'download_url_to_file', forbidden), \
            patch.object(torch.hub, 'load_state_dict_from_url', load_cached), \
            patch.object(model_zoo, 'load_url', load_cached):
        yield


def build_config(root, args):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str((root / 'cutie/config').resolve()), version_base='1.3'):
        cfg = compose(config_name='train_config', overrides=[
            f'main_training.seq_length={args.seq_length}', 'main_training.num_objects=2',
            'main_training.num_ref_frames=2', 'main_training.train_num_points=1024',
            'main_training.amp=true', 'main_training.point_supervision=true',
            'main_training.crop_size=[256,256]', 'main_training.learning_rate=1e-5',
            f'main_training.batch_size={args.batch_size}', 'main_training.clip_grad_norm=3.0',
        ])
    return cfg, cfg.main_training


def verify_official_imports(root, wrapper_class, loss_class):
    # Cutie is a namespace package in upstream: cutie.__file__ can be None.
    for cls, filename in ((wrapper_class, 'train_wrapper.py'), (loss_class, 'losses.py')):
        module = sys.modules[cls.__module__]
        expected = (root / 'cutie/model' / filename).resolve()
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f'An unexpected Cutie installation supplied {cls.__name__}')


def save_best_if_improved(output, model, score, best_iou, baseline=False):
    # An undefined baseline cannot justify replacing the original with a later model.
    if baseline or (score is not None and best_iou is not None and score > best_iou):
        atomic_save(model.state_dict(), Path(output) / 'best.pth')
        return score
    return best_iou


def save_checkpoint(output, model, optimizer, scheduler, scaler, step, best_iou,
                    manifest_sha256, contract, baseline_metrics=None):
    # last_resume.pt is the commit point and the authoritative full checkpoint.
    atomic_save(model.state_dict(), Path(output) / 'last.pth')
    atomic_save({'version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                 'rng': capture_rng(), 'step': step, 'best_iou': best_iou,
                 'manifest_sha256': manifest_sha256, 'contract': contract,
                 'baseline_metrics': baseline_metrics},
                Path(output) / 'last_resume.pt')


def restore_checkpoint(path, model, optimizer, scheduler, scaler, manifest_sha256, contract):
    # Full resume files contain Python/NumPy RNG objects; only load trusted local files.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('version') != 1:
        raise ValueError('Unsupported resume checkpoint version')
    if checkpoint.get('manifest_sha256') != manifest_sha256:
        raise ValueError('Resume manifest SHA256 mismatch')
    if checkpoint.get('contract') != contract:
        raise ValueError('Resume training contract mismatch')
    model.load_state_dict(checkpoint['model'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    scaler.load_state_dict(checkpoint['scaler'])
    restore_rng(checkpoint['rng'])
    return checkpoint['step'], checkpoint['best_iou'], checkpoint['baseline_metrics']


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path,
                        help='Exact pretrained cutie-base-mega.pth (plain multiobject state_dict)')
    parser.add_argument('--cutie-root', type=Path, default=OFFICIAL_ROOT)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--resume', type=Path, help='Trusted local last_resume.pt')
    parser.add_argument('--max-steps', type=int, default=2000,
                        help='Number of successful optimizer updates (AMP skips do not count)')
    parser.add_argument('--seq-length', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--validation-windows', type=int, default=64)
    parser.add_argument('--seed', type=int, default=14159265)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='Two successful updates and two dev windows')
    args = parser.parse_args(argv)
    if args.smoke:
        args.max_steps, args.validation_windows = 2, 2
    if min(args.max_steps, args.batch_size, args.validation_windows) < 1 or args.seq_length < 2:
        parser.error('Steps, batch size, and validation windows must be positive; seq-length >= 2')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = args.cutie_root.resolve()
    if not (root / 'cutie/model/train_wrapper.py').is_file():
        raise FileNotFoundError(f'Official Cutie source not found: {root}')
    if args.weights.name != 'cutie-base-mega.pth' or not args.weights.is_file():
        raise ValueError('--weights must point to the existing cutie-base-mega.pth')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Official AMP training requires CUDA; CPU unit tests do not call main')
    torch.cuda.set_device(device)
    episodes, manifest_sha256 = load_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with training_lock(args.output_dir):
        if not args.resume and (args.output_dir / 'last_resume.pt').exists():
            raise ValueError('Output already has a checkpoint; use --resume or a new output directory')
        progress = ProgressLog(args.output_dir)
        stopped = []

        def request_stop(signum, frame):
            stopped.append(signum)

        previous = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            seed_rng(args.seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            sys.path.insert(0, str(root))
            from cutie.model.train_wrapper import CutieTrainWrapper
            from cutie.model.losses import LossComputer
            verify_official_imports(root, CutieTrainWrapper, LossComputer)
            cfg, stage = build_config(root, args)
            train = TemporalMaskDataset(episodes, 'train', args.seq_length)
            dev = TemporalMaskDataset(episodes, 'dev', args.seq_length, args.validation_windows)
            with cached_backbones_only(cfg):
                model = CutieTrainWrapper(cfg, stage)
            model.object_transformer.register_forward_hook(complete_transformer_aux)
            weights = torch.load(args.weights, map_location='cpu', weights_only=True)
            if not isinstance(weights, dict) or 'mask_encoder.conv1.weight' not in weights:
                raise ValueError('Pretrained weights must be a plain official model state_dict')
            if weights['mask_encoder.conv1.weight'].shape[1] != 5:
                raise ValueError('Expected pretrained multiobject five-channel mask encoder')
            model.load_state_dict(weights, strict=True)
            del weights
            model.to(device)
            parameters = configure_trainable(model)
            optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=stage.weight_decay,
                                          eps=1e-6)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
            scaler = torch.amp.GradScaler('cuda', enabled=True, init_scale=8192)
            loss_computer = LossComputer(cfg, stage)
            contract = {'seq_length': args.seq_length, 'batch_size': args.batch_size,
                        'size': SIZE, 'num_objects': 2, 'num_ref_frames': 2,
                        'train_num_points': 1024, 'amp': True, 'lr': 1e-5,
                        'weight_decay': float(stage.weight_decay), 'grad_clip': 3.0,
                        'adam_eps': 1e-6,
                        'trainable': list(TRAINABLE), 'seed': args.seed,
                        'selection_metric': 'episode_macro_temporal_mean_iou',
                        'step_unit': 'successful_optimizer_updates',
                        'max_consecutive_overflows': MAX_CONSECUTIVE_OVERFLOWS,
                        'validation_windows': args.validation_windows}
            step, best_iou, baseline_metrics = 0, None, None
            if args.resume:
                step, best_iou, baseline_metrics = restore_checkpoint(
                    args.resume, model, optimizer, scheduler, scaler, manifest_sha256, contract)
            progress.emit('start', step=step, max_steps=args.max_steps,
                          manifest_sha256=manifest_sha256, train_starts=len(train),
                          dev_windows=len(dev), trainable_parameters=sum(p.numel() for p in parameters))
            if baseline_metrics is None and not stopped:
                if step != 0:
                    raise ValueError('Resume checkpoint is missing its zero-step dev baseline')
                baseline_metrics = evaluate(model, dev, device, stop_requested=lambda: bool(stopped))
                if baseline_metrics is not None:
                    best_iou = save_best_if_improved(args.output_dir, model,
                                                     baseline_metrics['mean_iou'], None, baseline=True)
                    baseline_record = {'step': 0, 'manifest_sha256': manifest_sha256, **baseline_metrics}
                    atomic_write(args.output_dir / 'baseline.json', lambda stream: stream.write(
                        json.dumps(baseline_record, sort_keys=True, allow_nan=False).encode('utf-8')))
                    progress.emit('baseline', best_iou=best_iou, **baseline_record)
                    save_checkpoint(args.output_dir, model, optimizer, scheduler, scaler,
                                    step, best_iou, manifest_sha256, contract, baseline_metrics)
            attempts, consecutive_overflows = 0, 0
            while step < args.max_steps and not stopped:
                attempts += 1
                batch = default_collate([train[random.randrange(len(train))]
                                         for _ in range(args.batch_size)])
                optimizer.zero_grad(set_to_none=True)
                # Frozen recurrent encoders still carry gradients from earlier predictions.
                output = model(model_input(batch, device))
                check_logits(output, batch)
                losses = loss_computer.compute(
                    {'rgb': batch['rgb'], 'cls_gt': batch['cls_gt'].to(device), **output},
                    output['num_filled_objects'])
                loss = losses['total_loss']
                if not torch.isfinite(loss).item():
                    raise FloatingPointError('Nonfinite official Cutie loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 3.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                skipped = scale_after < scale_before
                if skipped:
                    progress.emit('amp_overflow', step=step, attempt=attempts,
                                  consecutive_overflows=consecutive_overflows + 1,
                                  amp_skipped=True, scale_before=scale_before, scale_after=scale_after,
                                  loss=float(loss.detach()),
                                  grad_norm=float(grad_norm) if torch.isfinite(grad_norm) else None)
                try:
                    step, consecutive_overflows = advance_training_step(
                        step, consecutive_overflows, skipped, grad_norm)
                except FloatingPointError as error:
                    save_checkpoint(args.output_dir, model, optimizer, scheduler, scaler,
                                    step, best_iou, manifest_sha256, contract, baseline_metrics)
                    progress.emit('failed', step=step, attempt=attempts, error=str(error))
                    raise
                if skipped:
                    continue
                scheduler.step()
                progress.emit('train', step=step, attempt=attempts, lr=optimizer.param_groups[0]['lr'],
                              losses={k: float(v.detach()) for k, v in losses.items()},
                              grad_norm=float(grad_norm), amp_skipped=False, scale=scale_after)
                if not stopped and (step % 200 == 0 or step == args.max_steps):
                    metrics = evaluate(model, dev, device, stop_requested=lambda: bool(stopped))
                    if metrics is not None:
                        score = metrics['mean_iou']
                        best_iou = save_best_if_improved(args.output_dir, model, score, best_iou)
                        progress.emit('validation', step=step, best_iou=best_iou, **metrics)
                if step % 200 == 0:
                    save_checkpoint(args.output_dir, model, optimizer, scheduler, scaler,
                                    step, best_iou, manifest_sha256, contract, baseline_metrics)
            save_checkpoint(args.output_dir, model, optimizer, scheduler, scaler,
                            step, best_iou, manifest_sha256, contract, baseline_metrics)
            progress.emit('stopped' if stopped else 'complete', step=step, best_iou=best_iou,
                          signal=stopped[0] if stopped else None,
                          checkpoint=str(args.output_dir / 'last_resume.pt'))
            return 128 + stopped[0] if stopped else 0
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
