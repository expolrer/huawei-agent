"""Produce immutable chunked archives for LAN relay; never changes source runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time

CHUNK_SIZE = 256 * 1024 * 1024


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class ChunkWriter:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True)
        self.records = []
        self.stream = None
        self.size = 0

    def write(self, data):
        original = len(data)
        while data:
            if self.stream is None:
                self.path = self.folder / f'chunk_{len(self.records):05d}'
                self.stream = self.path.with_suffix('.part').open('xb')
                self.digest = hashlib.sha256()
                self.size = 0
            piece, data = data[:CHUNK_SIZE-self.size], data[CHUNK_SIZE-self.size:]
            self.stream.write(piece)
            self.digest.update(piece)
            self.size += len(piece)
            if self.size == CHUNK_SIZE:
                self.finish_chunk()
        return original

    def finish_chunk(self):
        if self.stream is None:
            return
        self.stream.close()
        self.path.with_suffix('.part').replace(self.path)
        record = {'name': self.path.name, 'bytes': self.size, 'sha256': self.digest.hexdigest()}
        atomic_json(self.path.with_suffix('.json'), record)
        self.records.append(record)
        self.stream = None

    def flush(self):
        if self.stream is not None:
            self.stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path('/work/robot/robobenchmart-dexgraspvla')
    dex = Path('/work/robot/dexgraspvla')
    home = Path('/work/operator')
    snapshot = root/'outputs/training_pauses/20261024_214321'
    phases = [
        ('000_code', [(dex/'controller', 'dexgraspvla/controller'), (dex/'train.py', 'dexgraspvla/train.py')]
         + [(p, 'project/'+p.name) for p in sorted(root.glob('*.py'))]
         + [(snapshot, 'snapshots/20261024_214321')]),
        ('001_runtime', [(home/'miniconda3/envs/dexgraspvla', 'runtime/base'),
                         (dex/'venvs/dexgraspvla-full/lib/python3.10/site-packages', 'runtime/overlay')]),
        ('002_dino', [(home/'.cache/torch/hub/facebookresearch_dinov2_main', 'cache/torch/hub/facebookresearch_dinov2_main')]
         + [(home/'.cache/torch/hub/checkpoints'/name, 'cache/torch/hub/checkpoints/'+name)
            for name in ['dinov2_vitb14_pretrain.pth', 'dinov2_vitl14_pretrain.pth']]),
    ]
    raw = {}
    for split in ['train', 'validation']:
        entries = []
        for item in ['fanta', 'nivea', 'stars', 'nestle', 'slam']:
            folder = 'fanta_100' if item == 'fanta' else item+'_75'
            base = root/'data'/folder
            count = 50 if item == 'fanta' or split == 'validation' else 25
            name = f'train_{count}.zarr' if split == 'train' else 'val_50.zarr'
            entries.append((base/name, 'project/data/'+folder+'/'+name))
            entries.append((base/'split_manifest.json', 'project/data/'+folder+'/split_manifest.json'))
            manifest = json.loads((base/'split_manifest.json').read_text())
            for row in manifest[split]['episodes']:
                for key in ['npz', 'report']:
                    path = Path(row[key])
                    if not path.is_relative_to(root):
                        raise ValueError(f'Source outside project: {path}')
                    raw[str(path)] = (path, 'project/'+str(path.relative_to(root)))
        phases.append(('003_train' if split == 'train' else '004_validation', entries))
    phases.append(('005_provenance', list(raw.values()) + [
        (root/'audits/training_mask_resume_20261024_v1', 'project/audits/training_mask_resume_20261024_v1')]))
    atomic_json(output/'plan.json', {'phases': [name for name, _ in phases],
                'essentials': [name for name, _ in phases[:-1]],
                'source_root': str(root), 'created_at': time.time(),
                'snapshot': json.loads((snapshot/'pause_manifest.json').read_text())})
    for phase, entries in phases:
        folder = output/phase
        writer = ChunkWriter(folder)
        def fix_member(member):
            if member.name.endswith(('.pyc', '.pyo')) or '/__pycache__/' in member.name:
                return None
            if member.issym() and member.linkname.startswith('/work/operator/miniconda3/envs/dexgraspvla/'):
                relative = member.linkname.removeprefix('/work/operator/miniconda3/envs/dexgraspvla/')
                member.linkname = os.path.relpath('runtime/base/'+relative, os.path.dirname(member.name))
            return member
        with tarfile.open(fileobj=writer, mode='w|') as archive:
            for path, name in entries:
                archive.add(path, arcname=name, recursive=True, filter=fix_member)
        writer.finish_chunk()
        atomic_json(folder/'complete.json', {'phase': phase, 'chunks': writer.records,
                    'bytes': sum(row['bytes'] for row in writer.records)})
        print('PACKED', phase, sum(row['bytes'] for row in writer.records), flush=True)
    atomic_json(output/'complete.json', {'complete': True, 'phases': len(phases)})


if __name__ == '__main__':
    main()
