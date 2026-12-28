from pathlib import Path
import os,sys,subprocess as sp,hashlib
root=Path.cwd()
env=dict(os.environ,DEV_FIXED_STATION='1',DEV_MATCHED_BASE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH='reference96/runs_96/visibleBandsCherrySodaCan96.NFP68eZl:reference96/recovery_full_shelf.Je35cnRJ',XDG_CACHE_HOME=str(root/'cache'),MS_ASSET_DIR=str(root/'reference96/sim_runtime_v01/ms_assets'),VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
jobs=[('cherry','DEV_CHERRY_ORIGIN','e3b1dd1686b5595d6d16cceb92b5f5c2e880fc9df5ed134e6ae49efc884f2234'),('orange','DEV_ORANGE_CONTACT','496eb23b4b54e534843366f9cfc4364bb2c02e1d13b016acf29348abf0f7e39d')]
def run(job,mode):
 name,flag,key=job
 return sp.run([str(root/'reference96/sim_runtime_v01/venv/bin/python'),'-Bu',name+'02.g6eUs9cN/'+name+'_control.py',mode,key],env={**env,flag:'1'},check=True)

import select
env.pop('CUDA_VISIBLE_DEVICES',None)
assert __debug__ and root==Path('/work/operator/workspace/dexgraspvla_front8_v01')
fd=os.pidfd_open(2034544)
proc=Path('/proc/2034544')
assert (proc/'stat').read_text().split()[21]=='13724309'
assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'duff_follow02.log'
assert not any(Path('/proc',str(pid)).exists() for pid in (2154687,2350588))
print('waiting for Duff',flush=True)
if not select.select([fd],[],[],16*3600)[0]:
    raise TimeoutError('Duff wait')
os.close(fd)
for job in jobs:
    name=job[0]
    print('starting',name,flush=True)
    try:
        run(job,'--run')
    except sp.CalledProcessError as exc:
        print('failed',exc,flush=True)
print('diagnostic queue exited',flush=True)
