"""Isolated, paired orange substep contact diagnosis."""
import os
import sys
import json
import select
import subprocess as sp
from pathlib import Path
import numpy as np
import repair_fresh as driver
from paired_holdout import root, here, sha, data

ids=list(range(22,180,36))
source=root/'fixed02.XzOKnR59'
base=data/'dev_controls/fixed_base01'
target=base.parent/'orange_contact01'


def verify():
    if not __debug__ or Path.cwd()!=root or 'PYTHONOPTIMIZE' in os.environ:
        raise RuntimeError('wrong environment')
    assert driver.fixed_station and not driver.improved and driver.out==base
    for d,name,key in [(source,'fixed.sha256','b64a92bda02f5eee878116c4cd9c1f308ca6d1fa64025c0fa37bc0fe66699c84'),
                       (here,'orange.sha256',sys.argv[2])]:
        assert sha(d/name)==key
        sp.run(['sha256sum','--quiet','-c',name],cwd=d,check=True)
    assert not target.exists()
    assert sha(base/'results.json')=='0abaff7c0cc5f6bd2fb52a2fde7b82020d00943d2fcdec5a88cfc18fe05df2c4'
    assert os.environ['DEV_ORANGE_CONTACT']=='1'


def compare(a,b,j,record):
    assert record['id']==j['id'] and record['seed']==j['seed'] and record['sku']==j['sku']=='OrangeJuicePET'
    for k,v in record['hashes'].items():
        assert sha(a/k)==v
    for name in ('station.json','alignment.json','start.json','variation.json'):
        assert (a/name).exists()==(b/name).exists()
        if (a/name).exists():
            assert sha(a/name)==sha(b/name)
    with np.load(a/'initial.npz') as x,np.load(b/'initial.npz') as y:
        for k in ('head_rgb','head_depth_raw_mm','head_cam2world_gl','head_intrinsic_cv'):
            np.testing.assert_array_equal(x[k],y[k])
    with np.load(a/'movie.npz') as x,np.load(b/'movie.npz') as y:
        for k in ('action','state','held','clearance'):
            np.testing.assert_array_equal(x[k],y[k])
        n=len(y['action'])
    with np.load(a/'post_step.npz') as x,np.load(b/'post_step.npz') as y:
        for k in ('before','after'):
            np.testing.assert_array_equal(x[k],y[k])
    assert json.loads((a/'result.json').read_bytes())==json.loads((b/'result.json').read_bytes())
    ticks=list(map(json.loads,(b/'substeps.jsonl').read_text().splitlines()))
    clock=json.loads((b/'clock.json').read_bytes())
    assert clock['control']==20 and clock['hz']>0 and clock['hz']%20==0
    ratio=clock['hz']//20
    assert len(ticks)==ratio*n
    for i,t in enumerate(ticks):
        assert t['frame']==i//ratio and np.shape(t['poses'])==(5,4,4) and np.isfinite(t['poses']).all()
    return n


def run():
    import fcntl
    import concurrent.futures as cf
    import shutil
    verify()
    with (root/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        driver.lock=lock
        verify()
        digest=sha(base/'results.json')
        assert ('verified fixed_base01 '+digest) in (root/'fixed_follow02.log').read_text().splitlines()
        p=driver.plan()
        assert json.loads((base/'protocol.json').read_bytes())==dict(p,worker=sha(source/'dev_pair_worker.py'),launcher=sha(source/'repair_fresh.py'))
        assert [j['id'] for j in p['rows'] if j['sku']=='OrangeJuicePET']==ids
        assert shutil.disk_usage(root).free>55*2**30
        driver.out=target
        driver.p=dict(p,run_ids=ids,baseline_results=digest,control=sha(Path(__file__)))
        driver.prior=json.loads((base/'results.json').read_bytes())
        driver.base=base
        target.mkdir()
        (target/'protocol.json').write_text(json.dumps(driver.p))
        with cf.ThreadPoolExecutor(2) as pool:
            result=dict(zip(p['conditions'],pool.map(driver.lane,(1,2))))
        assert all([r['id'] for r in rows]==ids for rows in result.values())
        (target/'results.json').write_text(json.dumps(result,allow_nan=False))
        print('finished',sha(target/'results.json'),flush=True)


if __name__=='__main__':
    verify()
    assert not (root/'orange_contact01.log').exists()
    proc=Path('/proc/2154687')
    fd=os.pidfd_open(2154687)
    assert (proc/'stat').read_text().split()[21]=='14036310'
    assert (proc/'cwd').resolve()==root and (proc/'fd/1').resolve()==root/'cherry_follow01.log'
    if sys.argv[1]=='--check':
        from next_plan import paired_rows
        assert [j['id'] for j in paired_rows(data) if j['sku']=='OrangeJuicePET']==ids
        print('checked',ids)
        sys.exit()
    assert sys.argv[1]=='--follow'
    print('waiting for fixed comparisons',flush=True)
    if not select.select([fd],[],[],16*3600)[0]:
        raise TimeoutError('fixed follow still active')
    os.close(fd)
    with (root/'orange_contact01.log').open('xb') as f:
        os.dup2(f.fileno(),1)
        os.dup2(f.fileno(),2)
    run()
