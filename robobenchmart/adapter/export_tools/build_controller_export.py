"""Create a verified, immutable offline deployment and continuation archive."""
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import time

ROOT = Path('/ssd/force')
EXPORT = ROOT / 'exports/latest'


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    import dill
    import torch
    from omegaconf import OmegaConf
    from force_ddp_train import migrate
    torch.set_num_threads(2)
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    lock = (EXPORT / 'export.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (EXPORT / 'manifest.json').exists():
        raise RuntimeError('An export already exists; verify it rather than overwriting')
    atomic(EXPORT / 'status.json', {'phase': 'exporting_models'})
    audit = json.loads((ROOT / 'control/training_window/final_checkpoint_audit.json').read_text())
    models = {}
    for variant in ['scratch', 'warm']:
        source = ROOT / 'outputs/continuation' / variant / 'latest.ckpt'
        payload = torch.load(source, map_location='cpu', pickle_module=dill)
        export_cfg = OmegaConf.create(migrate(OmegaConf.to_container(payload['cfg'], resolve=False), ROOT))
        export_cfg.multi_run.run_dir = str(ROOT / 'outputs/continuation' / variant)
        export_cfg.multi_run.wandb_name_base = 'fetch_controller_' + variant
        export_cfg.training.resume_checkpoint_path = str(source)
        cfg = OmegaConf.to_container(export_cfg, resolve=True)
        target = ROOT / 'deployment' / variant
        target.mkdir(parents=True, exist_ok=True)
        if (target / 'model.pt').exists():
            raise RuntimeError('Deployment output already exists: ' + str(target))
        progress = payload['force_progress']
        assert progress == json.loads(source.with_name('progress.json').read_text())
        assert progress['optimizer_updates'] == audit['variants'][variant]['progress']['optimizer_updates']
        torch.save({'format': 'fetch_controller_model_only', 'policy_config': cfg['policy'],
                    'state_dict': payload['state_dicts']['model'], 'progress': progress}, target / 'model.pt')
        (target / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
        atomic(target / 'progress.json', progress)
        models[variant] = {'resume_path': str(source.relative_to(ROOT)),
                           'resume_sha256': sha(source), 'resume_bytes': source.stat().st_size,
                           'deploy_path': 'deployment/' + variant + '/model.pt',
                           'deploy_sha256': sha(target / 'model.pt'),
                           'deploy_bytes': (target / 'model.pt').stat().st_size, 'progress': progress}
        del payload
        gc.collect()
    content = EXPORT / 'metadata'
    content.mkdir(exist_ok=True)
    environment = {'platform': platform.platform(), 'libc': platform.libc_ver(),
                   'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                   'runtime_target': 'Linux x86_64, compatible NVIDIA driver; not native Windows'}
    atomic(content / 'environment.json', environment)
    with (content / 'requirements.freeze.txt').open('w') as handle:
        subprocess.run([str(ROOT / '.venv/bin/python'), '-m', 'pip', 'freeze'], stdout=handle, check=True)
    atomic(content / 'MODEL_MANIFEST.json', {'models': models, 'environment': environment,
           'scope': 'Two low-level Fetch controllers; inference and full optimizer continuation',
           'not_included': ['Qwen3-VL', 'SAM/Cutie', 'RoboBenchMart assets', 'GPU driver',
                            'old incoming archives', 'obsolete checkpoints']})
    for variant in ['scratch', 'warm']:
        atomic(EXPORT / 'status.json', {'phase': 'cpu_inference_validation', 'variant': variant})
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        result = subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'control/portable_controller.py'),
            '--variant', variant, '--smoke'], env=env, capture_output=True, text=True)
        log = EXPORT / (variant + '_inference_validation.log')
        log.write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError('Inference validation failed: ' + str(log))
        atomic(content / (variant + '_inference_validation.json'), json.loads(result.stdout.strip().splitlines()[-1]))
    archive = EXPORT / 'DexGraspVLA-full.tar'
    temporary = archive.with_suffix('.tar.partial')
    atomic(EXPORT / 'status.json', {'phase': 'packing'})
    roots = ['project', 'dexgraspvla', 'runtime', '.venv', 'cache/torch', 'control',
             'outputs/continuation', 'deployment']
    def select(info):
        parts = Path(info.name).parts
        if '__pycache__' in parts or info.name.endswith('.pyc') or 'path_cleanup_staging' in parts:
            return None
        if info.name.endswith('.lock') or not (info.isfile() or info.isdir() or info.issym() or info.islnk()):
            return None
        return info
    with tarfile.open(temporary, 'w', format=tarfile.PAX_FORMAT) as bundle:
        for relative in roots:
            atomic(EXPORT / 'status.json', {'phase': 'packing', 'current': relative})
            bundle.add(ROOT / relative, arcname='force/' + relative, filter=select)
        for variant in ['scratch', 'warm']:
            snapshot = ROOT / 'snapshots/baseline' / variant
            for path in snapshot.iterdir():
                if path.is_file() and path.suffix not in ['.ckpt', '.pt', '.pth']:
                    bundle.add(path, arcname='force/' + str(path.relative_to(ROOT)), filter=select)
        for path in content.iterdir():
            bundle.add(path, arcname='force/' + path.name, filter=select)
        for name in ['run_python.sh', 'README_EXPORT.md']:
            bundle.add(ROOT / name, arcname='force/' + name, filter=select)
    temporary.replace(archive)
    atomic(EXPORT / 'status.json', {'phase': 'hashing', 'bytes': archive.stat().st_size})
    chunk_size = 64 * 1024 * 1024
    whole = hashlib.sha256()
    chunks = []
    with archive.open('rb') as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            whole.update(block)
            chunks.append({'offset': len(chunks) * chunk_size, 'size': len(block),
                           'sha256': hashlib.sha256(block).hexdigest()})
    manifest = {'format': 'dexgraspvla_full_export', 'archive': archive.name, 'remote_archive': str(archive),
                'bytes': archive.stat().st_size, 'sha256': whole.hexdigest(), 'chunk_size': chunk_size,
                'chunks': chunks, 'models': models, 'inference_cpu_smoke_passed': True}
    atomic(EXPORT / 'manifest.json', manifest)
    (EXPORT / 'SHA256SUMS').write_text(manifest['sha256'] + '  ' + archive.name + '\n')
    atomic(EXPORT / 'status.json', {'phase': 'ready', 'bytes': manifest['bytes'], 'sha256': manifest['sha256']})
    print(json.dumps({'ready': True, 'bytes': manifest['bytes'], 'sha256': manifest['sha256']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        if EXPORT.exists():
            atomic(EXPORT / 'status.json', {'phase': 'failed', 'error': repr(error)})
        raise
