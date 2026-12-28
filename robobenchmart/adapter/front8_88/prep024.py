"""Diagnostic only: repeat double offset, then change just the lift reference."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess as sp
import sys
import numpy as np

code=Path(__file__).resolve().parent
root=code.parent
data=root/'front400_v2'
controls=data/'dev_controls'
base=controls/'matched_base03'
worker=code/'dev_pair_worker.py'
conditions=['transfer_nominal','transfer_double']
dirs=[base/c/'lift8/024' for c in conditions]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    assert __debug__ and Path.cwd()==root and root==Path('/work/operator/workspace/dexgraspvla_front8_v01')
    sp.run(['sha256sum','--quiet','-c','fixed.sha256'],cwd=code,check=True)
    assert sha(base/'protocol.json')=='821cef2b4703617b447e48d77f51780da10637f5f7c5083ec44e8fedcfd18870'
    p=json.loads((base/'protocol.json').read_bytes())
    assert p['development_only'] and p['rows'][24]['seed']==2026150024
    for name,hashes in {
        'station.json':['ccfb2ffba202839404f349b6ef39b9ac91ef61c5cf5d248790beeb361e8e6018','6ce6bb08ff92c2463a38b168efe2e7d792185232cc4947f39af27b631101bc8f'],
        'post_step.npz':['db0c1d55a2a26417cb0805f5151c292b2a96005500658da37846eb674f3a466b','99fcabf68454c6c532809a8bb9596a5d8e461c7923bc026a5c7c81cc5e6fd1ee'],
        'movie.npz':['ccca0828c414d22d375fd210c53ea43a409803c1042205e0bff013bf17646f68','83e4ac5198998ae11560b4bc505fbca4a9be5c5a01e7ba26acbefd51ed55d075']
    }.items():
        assert [sha(d/name) for d in dirs]==hashes
    stations=[json.loads((d/'station.json').read_bytes()) for d in dirs]
    assert stations[0]['errors']==stations[1]['errors']
    assert all(s['job']==p['rows'][24] for s in stations)
    return p,[s['lock']['lift_reference_m'] for s in stations]


def metrics(d):
    with np.load(d/'movie.npz') as m,np.load(d/'post_step.npz') as z:
        cmd=m['action'][:86]
        q=z['after'][:86,:7]
        assert q.shape==(86,7) and np.isfinite(q).all()
        values={}
        for c,src in zip(conditions,dirs):
            with np.load(src/'movie.npz') as a,np.load(src/'post_step.npz') as b:
                np.testing.assert_array_equal(cmd,a['action'][:86])
                delta=abs(q-b['after'][:86,:7])
                values[c]=dict(max_rad=float(delta.max()),start_rad=float(delta[-1].max()),
                               lift_delta_m=float(z['before'][2]-b['before'][2]))
        return values


def run(tag,height,lock):
    p,heights=inputs()
    assert not sp.check_output(['nvidia-smi','-i','2','--query-compute-apps=pid','--format=csv,noheader']).strip()
    out=controls/tag
    out.mkdir()
    p.update(worker=sha(worker),matched_plan=sha(code/'next_plan.py'),
             original_lift=heights[1],control_lift=height,diagnostic_only=True)
    (out/'protocol.json').write_text(json.dumps(p))
    dest=out/conditions[1]
    for name in ('tmp','cache','lift8'):
        (dest/name).mkdir(parents=True)
    shutil.copyfile(base/conditions[1]/'lift.npy',dest/'lift.npy')
    env=dict(os.environ,DEV_PREP_CONTROL=tag,DEV_FRESH_PAIR='1',DEV_TRAIN_DWELL_SHA=p['checkpoint'],
             DEV_DWELL='8',DEV_RESUME_CHUNKS='1',TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),
             CUDA_CACHE_PATH=str(dest/'cache'),DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',
             DEV_SETTLE='1',DEV_WIDE='1',DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1')
    with (dest/'024.log').open('xb') as log:
        sp.run([sys.executable,'-B',worker,'24',data,'2','lift8',conditions[1]],env=env,
               stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
    d=dest/'lift8/024'
    assert json.loads((d/'result.json').read_bytes())==dict(diagnostic=True,frame=86,id=24,seed=2026150024)
    assert sha(d/'variation.json')==sha(dirs[1]/'variation.json')
    assert json.loads((d/'station.json').read_bytes())['lock']['lift_reference_m']==height
    result=metrics(d)
    (out/'comparison.json').write_text(json.dumps(result,allow_nan=False))
    print(tag,result,flush=True)
    return result


if __name__=='__main__':
    p,h=inputs()
    print(h,metrics(dirs[1]),flush=True)
    assert os.environ['DEV_MATCHED_BASE']=='1' and 'DEV_MATCHED_ROUTE' not in os.environ
    fd=os.pidfd_open(1750679)
    proc=Path('/proc/1750679')
    assert (proc/'stat').read_text().split()[21]=='12868941'
    assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'matched_follow01.log'
    assert not any((controls/k).exists() for k in ('prep024_repeat','prep024_fixed','matched_route01'))
    if sys.argv[1:]==['--check']:
        sys.exit()
    assert sys.argv[1:]==['--follow']
    print('waiting for audit 1750679',flush=True)
    if not select.select([fd],[],[],8*3600)[0]:
        raise TimeoutError('baseline audit active')
    os.close(fd)
    with (root/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (controls/'matched_route01').exists()
        assert (root/'matched_base03.log').read_text().splitlines()[-1]=='finished '+sha(base/'results.json')
        assert 'Not equal to tolerance' in (root/'matched_follow01.log').read_text()
        repeat=run('prep024_repeat',h[1],lock)
        assert repeat[conditions[1]]['max_rad']==0
        fixed=run('prep024_fixed',h[0],lock)
        assert fixed[conditions[0]]['max_rad']<=1e-5
