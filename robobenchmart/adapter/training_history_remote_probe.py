"""Collect existing evidence on server32; no writes or GPU operations."""
from pathlib import Path
import hashlib
import json

root = Path('/work/robot/robobenchmart-dexgraspvla')
dex = Path('/work/robot/dexgraspvla')
bundle = Path('/media/operator/OPERATOR/DexGraspVLA-latest/force')
report = dict(files={}, logs={}, inventory=[])
paths = [bundle/'MODEL_MANIFEST.json', bundle/'README_EXPORT.md']
for variant in ['scratch', 'warm']:
    for folder in ['deployment', 'outputs/continuation']:
        paths.append(bundle/folder/variant/'progress.json')
    paths.append(bundle/'deployment'/variant/'config.json')
for run in ['fetch_fixed_multi5_scratch150_v1', 'fetch_fixed_multi5_warm150_v1',
            'fetch_fixed_fanta_train50_fresh_from_epoch5_v4']:
    out = root/'outputs'/run
    paths += list((out/'.hydra').glob('*.yaml'))
    paths += [out/'training_data_manifest.json', out/'training_complete.json', out/'train.log']
    for path in sorted(out.glob('logs*.json.txt')):
        summary = dict(bytes=path.stat().st_size, lines=0, bad_lines=0, first=None, last=None,
                       epoch_summaries=[], validation=[], nonfinite=[], learning_rates=[])
        for line in path.open():
            try:
                row=json.loads(line)
            except (ValueError, TypeError):
                summary['bad_lines'] += 1
                continue
            summary['lines'] += 1
            summary['first'] = summary['first'] or row
            summary['last'] = row
            if 'val_loss' in row:
                summary['validation'].append(row)
            if any('nonfinite' in k and row[k] for k in row):
                summary['nonfinite'].append(row)
            if summary['lines'] % 20000 == 1:
                summary['learning_rates'].append({k:row.get(k) for k in ['epoch','global_step','lr','train_loss']})
        report['logs'][str(path)] = summary
for item in ['fanta', 'nivea', 'stars', 'nestle', 'slam']:
    folder = root/'data'/('fanta_100' if item=='fanta' else item+'_75')
    paths += list(folder.glob('*manifest*.json'))
    paths += list(folder.glob('*.summary.json'))
    if item=='fanta':paths += list((folder/'validation_preparation_v2').glob('*manifest*.json'))
    for path in folder.rglob('*.json'):
        if path.name.endswith('.replay.json'):
            continue
        if path.stat().st_size<50000 and any(x in path.name for x in ['audit','validation','contract']):
            paths.append(path)
for auditdir in ['training_mask_audit_20261023', 'training_mask_audit_20261024']:
    paths += list((root/auditdir).glob('*.json'))
for name in ['train_all_items_150.sh', 'training_resume.py', 'warm_start_fanta_workspace.py',
             'final_checkpoint_workspace.py', 'conservative_cuda_training.py', 'multi_item_train_val_dataset.py',
             'collect_fixed_arm.py', 'shelf_contact_expert.py', 'shelf_grasp_geometry.py',
             'convert_zarr.py', 'assemble_item_75.py', 'validate_all_item_data.py']:
    paths.append(root/name)
for name in ['controller/dataset/single_arm_mask_image_dataset.py',
             'controller/policy/dexgraspvla_controller.py',
             'controller/workspace/train_dexgraspvla_controller_workspace.py',
             'controller/config/train_single_arm_adjust_bottle_workspace.yaml',
             'scripts/dexgraspvla_robotwin_policy.py']:
    paths.append(dex/name)
for name in ['controller/model/vision/','controller/model/']:
    report['inventory'] += [str(p) for p in (dex/name).rglob('*obs*encoder*.py')]
ev = root/'evaluations/oracle_controller_check10'
paths += [ev/'protocol.json',ev/'eval_oracle_fixed_arm.py',ev/'queue_status.json']
paths += list(ev.glob('*_policy/policy.log'))
paths += list(ev.glob('*_policy/launch.json'))
paths += list((root/'outputs/training_resumes').glob('*/resume*.json'))
paths += list((root/'outputs/training_resumes').glob('*/launch*.json'))
for path in sorted(set(paths)):
    if path.is_file() and path.stat().st_size<1000000:
        raw = path.read_bytes()
        report['files'][str(path)] = dict(sha256=hashlib.sha256(raw).hexdigest(),text=raw.decode(errors='replace'))
    elif path.exists():
        report['inventory'].append(dict(path=str(path),bytes=path.stat().st_size))
print(json.dumps(report, indent=2))
