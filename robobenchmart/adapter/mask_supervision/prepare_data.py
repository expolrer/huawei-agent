"""Separate perception data from audited controller TRAIN episodes only."""
import argparse
import hashlib
import json
from pathlib import Path

ITEMS = ('fanta', 'nivea', 'stars', 'nestle', 'slam')
PRODUCTS = {'fanta': 'Fanta Sabor Naranja 2L bottle', 'nivea': 'Nivea Body Milk bottle',
            'stars': 'Nestle Honey Stars cereal box', 'nestle': 'Nestle Fitness Chocolate Cereals box',
            'slam': 'SLAM luncheon meat can'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def split_episodes(entries, item):
    ordered = sorted(entries, key=lambda e: hashlib.sha256(
        f'mask-supervised-v1/{item}/{int(e["seed"])}'.encode()).hexdigest())
    dev = {int(e['seed']) for e in ordered[:max(1, len(entries) // 5)]}
    return [(e, 'dev' if int(e['seed']) in dev else 'train') for e in entries]


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    import fcntl
    import cv2
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'prepare.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    audit = args.root / 'audits/strict_mask_check/strict_mask_summary.json'
    result = json.loads(audit.read_text())
    if not result['complete'] or result['possible_label_error_frames'] or result['min_visible_iou'] != 1:
        raise ValueError('Require completed independent all-frame training-mask audit')
    episodes = []
    for item in ITEMS:
        source_manifest = args.root / 'data' / ('fanta_100' if item == 'fanta' else item + '_75') / 'split_manifest.json'
        manifest = json.loads(source_manifest.read_text())
        for entry, split in split_episodes(manifest['train']['episodes'], item):
            seed = int(entry['seed'])
            name = f'{item}_{seed:06d}'
            folder = args.output / 'episodes' / name
            complete = folder / 'complete.json'
            if complete.exists():
                record = json.loads(complete.read_text())
                if record['source_sha256'] != digest(entry['npz']):
                    raise ValueError('Source changed: ' + name)
            else:
                frames, masks = folder / 'rgb', folder / 'masks'
                frames.mkdir(parents=True, exist_ok=True)
                masks.mkdir(exist_ok=True)
                with np.load(entry['npz'], allow_pickle=False) as data:
                    head = data['head_rgbm']
                    if head.ndim != 4 or head.shape[-1] != 4 or not np.isin(head[..., 3], [0, 1]).all():
                        raise ValueError('Invalid audited RGBM source')
                    visible = []
                    for t, image in enumerate(head):
                        if not cv2.imwrite(str(frames / f'{t:06d}.png'), cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2BGR)):
                            raise IOError('RGB write failed')
                        if not cv2.imwrite(str(masks / f'{t:06d}.png'), image[..., 3] * 255):
                            raise IOError('Mask write failed')
                        if np.count_nonzero(image[..., 3]) >= 8:
                            visible.append(t)
                    record = dict(id=name, item=item, seed=seed, split=split,
                                  product=PRODUCTS[item], source=str(Path(entry['npz']).resolve()),
                                  source_sha256=digest(entry['npz']), source_manifest=str(source_manifest),
                                  source_manifest_sha256=digest(source_manifest), frame_count=len(head),
                                  frames_dir=str(frames.resolve()), masks_dir=str(masks.resolve()),
                                  visible_frames=visible, collection_entry=entry,
                                  default_scene=manifest.get('train_scene_dir'))
                    if not visible:
                        raise ValueError('No visible training mask: ' + name)
                atomic_json(complete, record)
            if record['split'] != split:
                raise ValueError('Existing split differs from fixed protocol')
            episodes.append(record)
            atomic_json(args.output / 'prepare_status.json', dict(status='exporting', episodes=len(episodes), expected=150))
            print(json.dumps(dict(event='episode_exported', id=name, split=split, frames=record['frame_count'])), flush=True)
    if len(episodes) != 150 or len({e['id'] for e in episodes}) != 150:
        raise ValueError('Expected exactly 150 unique audited training episodes')
    output = dict(version='mask_supervised_v1', mask_source='audited_simulator_target_instance',
                  source_audit_sha256=digest(audit), official_validation_used=False,
                  development_scope='held-out perception episodes from existing controller training pool, not unseen controller tasks',
                  split_unit='whole episode; deterministic SHA256, 20 percent per item for dev', episodes=episodes)
    atomic_json(args.output / 'manifest.json', output)
    atomic_json(args.output / 'prepare_status.json', dict(status='complete', episodes=150,
                frames=sum(e['frame_count'] for e in episodes), train=sum(e['split']=='train' for e in episodes),
                dev=sum(e['split']=='dev' for e in episodes)))


if __name__ == '__main__':
    main()
