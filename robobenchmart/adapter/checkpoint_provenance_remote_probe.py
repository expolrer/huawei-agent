"""CPU-only comparison of exported weights against full continuation payloads."""
from pathlib import Path
import gc
import hashlib
import json
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import dill
import torch
torch.set_num_threads(2)

root=Path('/work/robot/robobenchmart-dexgraspvla')
bundle=Path('/media/operator/OPERATOR/DexGraspVLA-latest/force')
protocol=json.loads((root/'evaluations/oracle_controller_check10/protocol.json').read_text())
manifest=json.loads((bundle/'MODEL_MANIFEST.json').read_text())
report={}
for variant in ['scratch','warm']:
    deploy=Path(protocol['models'][variant]['path'])
    digest=hashlib.sha256()
    with deploy.open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):digest.update(block)
    full=torch.load(bundle/'outputs/continuation'/variant/'latest.ckpt',map_location='cpu',pickle_module=dill)
    payload=torch.load(deploy,map_location='cpu',weights_only=True)
    state=full['state_dicts']['model']
    exported=payload['state_dict']
    assert state.keys()==exported.keys()
    differences=[k for k in state if not torch.equal(state[k],exported[k])]
    bad=[k for k,v in exported.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    parameters=sum(v.numel() for k,v in exported.items() if not k.startswith('normalizer.'))
    dino=sum(v.numel() for k,v in exported.items() if k.startswith(('obs_encoder.dino_head.','obs_encoder.dino_wrist.')))
    report[variant]=dict(deploy_path=str(deploy),deploy_sha256=digest.hexdigest(),
        protocol_hash_matches=digest.hexdigest()==protocol['models'][variant]['sha256'],
        manifest_hash_matches=digest.hexdigest()==manifest['models'][variant]['deploy_sha256'],
        progress_matches=payload['progress']==full['force_progress']==protocol['models'][variant]['progress'],
        progress=payload['progress'],state_tensor_count=len(state),state_differences=differences,
        nonfinite_tensors=bad,model_tensor_elements=parameters,frozen_dino_elements=dino,
        remaining_tensor_elements=parameters-dino,
        optimizer_steps=sorted({int(v['step']) for v in full['state_dicts']['optimizer']['state'].values() if 'step' in v}),
        scheduler_last_epoch=full['state_dicts']['lr_scheduler']['last_epoch'])
    del full,payload,state,exported
    gc.collect()
print(json.dumps(report,indent=2))
