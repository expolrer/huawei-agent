"""Run the controller-dwell ablation after the two validation lanes finish."""
import fcntl, hashlib, json, os, shutil, subprocess as sp, time
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
out=data/'train_dwell01'
lock=(root/'collect.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
queue=(data/'queue.lock').open('a')
fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert (root/'dev_lift01.log').read_text().strip().endswith('finished')
assert not out.exists()
gate=data/'gate.json'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(gate)=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
audit=json.loads(gate.read_bytes())
assert audit['passed'] and audit['accepted']==400 and audit['replayed']==40
assert len(set(audit['replay_ids']))==40 and len(audit['manifest'])==841
for key,digest in audit['manifest'].items():
    if sha(data/key)!=digest:
        raise ValueError(key)
print('verified 841 hashes',flush=True)
env=os.environ.copy()
env.pop('PYTHONPATH',None)
env.update(CUDA_VISIBLE_DEVICES='1,2',PYTHONNOUSERSITE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',
           TMPDIR=str(data/'tmp'),TORCH_HOME=str(data/'cache'),CUDA_CACHE_PATH=str(data/'cache'))
for _ in range(120):
    if not sp.check_output(['nvidia-smi','-i','1,2','--query-compute-apps=pid','--format=csv,noheader']).strip():
        break
    time.sleep(15)
else:
    raise RuntimeError('GPU busy')
assert shutil.disk_usage(data).free>80*2**30
out.mkdir()
cmd=[Path.home()/'miniconda3/envs/env_lerobot/bin/python','-B','-m','torch.distributed.run',
     '--standalone','--nproc_per_node=2',here/'train88.py',data,out,'--controller-dwell']
sp.run(cmd,check=True,env=env,pass_fds=(lock.fileno(),queue.fileno()))
print('finished',sha(out/'best.pt'),sha(out/'last.pt'),flush=True)
