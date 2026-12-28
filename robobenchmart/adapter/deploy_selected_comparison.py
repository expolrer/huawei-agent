"""Copy five pinned controller exports from read-only OPERATOR, validate, then evaluate."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                  XFORMERS_DISABLED='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
from pathlib import Path
import argparse
import fcntl
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
from evaluate_oracle_check10 import save, sha


def selections(mount):
    selected = mount/'DexGraspVLA-selected-controllers'
    previous = mount/'DexGraspVLA-latest113'
    assert json.loads((selected/'EXPORT_COMPLETE_VERIFIED.json').read_text())['complete']
    assert json.loads((previous/'DOWNLOAD_COMPLETE_VERIFIED.json').read_text())['complete']
    records = []
    for package, name, entry, expected in [
        (selected,'scratch_latest','force/deployment/scratch_latest/model.pt',(125,0)),
        (selected,'scratch_best','force/deployment/scratch_best/model.pt',(81,0)),
        (selected,'warm_best','force/deployment/warm_best/model.pt',(11,0)),
        (previous,'scratch_latest113','deployment/scratch/model.pt',(78,1618)),
        (previous,'warm_latest113','deployment/warm/model.pt',(125,0)),
    ]:
        manifest = json.loads((package/'manifest.json').read_text())
        record = next(r for r in manifest['files'] if r['path']==entry)
        records.append(dict(name=name,source=str(package/entry),sha256=record['sha256'],
                            bytes=record['bytes'],expected_progress=expected))
    assert len({r['sha256'] for r in records})==5
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mount',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    lock = (output/'preparation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mount = args.mount.resolve()
    info = json.loads(subprocess.check_output(['findmnt','--json','--target',str(mount),'-o','UUID,OPTIONS'],text=True))['filesystems'][0]
    assert info['uuid']=='72FEDCF8FEDCB617' and 'ro' in info['options'].split(',')
    import torch
    import numpy as np
    sys.path[:0] = [str(ROOT),str(Path.home()/'robot/dexgraspvla'),str(Path.home()/'robot/dexgraspvla/scripts')]
    from latest_oracle_controller_server import OracleController
    torch.set_num_threads(2)
    records = selections(mount)
    models = {}
    destination = ROOT/'models/selected_controller_compare'
    destination.mkdir(parents=True,exist_ok=True)
    for record in records:
        name = record['name']; source = Path(record['source'])
        target = destination/name/'model.pt'; target.parent.mkdir(parents=True,exist_ok=True)
        save(output/'preparation_status.json',dict(status='copying_and_verifying',active=name,models=models))
        if not target.exists():
            if shutil.disk_usage(destination).free < record['bytes']+12*1024**3:
                raise OSError('Insufficient reserve for models and complete evaluation videos')
            temp = target.with_suffix('.partial')
            h = hashlib.sha256(); before = source.stat()
            with source.open('rb') as src,temp.open('wb') as dst:
                for block in iter(lambda:src.read(16*1024*1024),b''):
                    h.update(block); dst.write(block)
                dst.flush(); os.fsync(dst.fileno())
            assert h.hexdigest()==record['sha256']
            assert source.stat().st_mtime_ns==before.st_mtime_ns and source.stat().st_size==before.st_size
            assert temp.stat().st_size==record['bytes'] and sha(temp)==record['sha256']
            temp.replace(target)
        else:
            assert target.stat().st_size==record['bytes'] and sha(target)==record['sha256']
        save(output/'preparation_status.json',dict(status='cpu_strict_load_and_inference',active=name,models=models))
        payload = torch.load(target,map_location='cpu',weights_only=True)
        progress = payload['progress']
        assert (progress['epoch'],progress['next_batch'])==tuple(record['expected_progress'])
        del payload
        model = OracleController(target,'cpu')
        model.update_obs({'vision':{'cam_head':{'color':np.zeros((256,256,3),np.uint8)},
                                   'cam_left_wrist':{'color':np.zeros((256,256,3),np.uint8)}},
                          'state':{'left_arm_joint_state':np.zeros(7,np.float32),
                                   'left_ee_joint_state':np.zeros(1,np.float32)},
                          'oracle_mask':np.ones((256,256),np.uint8),
                          'additional_info':{'episode_seed':0}})
        actions = model.get_action()
        assert len(actions)==4
        for action in actions:
            assert np.asarray(action['left_arm_joint_state']).shape==(7,)
            assert np.isfinite(action['left_arm_joint_state']).all()
            assert np.isfinite(action['left_ee_joint_state']).all()
        models[name] = dict(path=str(target),sha256=record['sha256'],progress=progress,
                            source=str(source),cpu_strict_load_and_inference=True)
        save(output/'models.json',models)
        print('MODEL_DEPLOYED_CPU_VERIFIED',name,progress,flush=True)
        del model; gc.collect()
    save(output/'preparation_status.json',dict(status='complete',models=models,shared_files_reused=True))
    env = dict(os.environ)
    env.pop('CUDA_VISIBLE_DEVICES',None)
    command = [str(Path.home()/'robot/dexgraspvla/venvs/dexgraspvla-full/bin/python'),'-u','-B',
               str(ROOT/'evaluate_selected_comparison.py'),'--models',str(output/'models.json'),
               '--baseline',str(ROOT/'evaluations/latest_s125_w93_matched'),'--output',str(output)]
    result = subprocess.run(command,env=env,cwd=ROOT)
    if result.returncode:
        raise RuntimeError('Evaluation queue stopped; preserved evidence, no automatic retry')


if __name__=='__main__':
    args_output = None
    try:
        main()
    except Exception as exc:
        print('DEPLOYMENT_OR_EVALUATION_BLOCKED',repr(exc),flush=True)
        raise
