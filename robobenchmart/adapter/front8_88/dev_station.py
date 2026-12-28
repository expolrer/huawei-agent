"""Validation-only zero-bias station check. No commands beyond preparation."""
import concurrent.futures as cf
import csv, fcntl, hashlib, json, os, shutil, subprocess as sp, sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
out=data/'dev_station02'
worker=here/'dev_pair_worker.py'
ids=list(range(40,400,50))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def plan():
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(data/'dev_retrained01/validation.json')=='e826bbbd22d900d26c2187071f07f1a37b6d9f3b8c9fa397afd233319ba099d9'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    assert len({rows[i]['sku'] for i in ids})==8
    with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
        for i in ids:
            assert rows[i]['split']=='val'
            with np.load(data/f'dev_retrained01/c16/{i:03}/movie.npz') as old:
                np.testing.assert_array_equal(old['action'][:86],z['action'][:86])
    return rows

def lane(gpu,items,mode='probe86'):
    results=[]
    for i in items:
        assert shutil.disk_usage(out).free>55*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_RESUME_CHUNKS='1',TMPDIR=str(out/'tmp'),
                 XDG_CACHE_HOME=str(out/'cache'),CUDA_CACHE_PATH=str(out/'cache'))
        with (out/f'{i:03}.log').open('xb') as log:
            sp.run([sys.executable,'-B',worker,str(i),data,str(gpu),mode],env=env,
                   stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        folder=out/f'{i:03}'
        r=json.loads((folder/'result.json').read_bytes())
        assert r['id']==i
        if mode=='dev_slip01':
            assert r['passed'] and r['exact'] and r['actor']==rows[i]['actor'] and r['seed']==int(rows[i]['seed'])
            r.update(slip_metrics(np.load(folder/'poses.npy')))
            print(i,r['sku'],r['slip_mm'],r['rotation_deg'],r['rear_mm'],flush=True)
        elif r.get('diagnostic'):
            assert r['actor']==rows[i]['actor'] and r['seed']==int(rows[i]['seed'])
            assert r['frame']==86 and not r['motion_authorized'] and len(r['links'])==8
            with np.load(folder/'movie.npz') as new,np.load(data/f'dev_retrained01/c16/{i:03}/movie.npz') as old:
                np.testing.assert_array_equal(new['action'],old['action'][:86])
                r['max_prefix_deg']=float(np.rad2deg(abs(new['state'][:,:7]-old['state'][:86,:7])).max())
            print(i,r['error_deg'],np.linalg.norm(r['nominal_delta_m'])*1000,np.linalg.norm(r['reference_delta_m'])*1000,flush=True)
        else:
            assert r['passed'] is False
            print(i,r['reason'],flush=True)
        results.append(r)
    return results

def slip_metrics(poses):
    from scipy.spatial.transform import Rotation
    assert poses.shape==(267,4,4,4) and np.isfinite(poses).all()
    relative=np.linalg.solve(poses[209:,0],poses[209:,1])
    delta=relative[:,:3,3]-relative[0,:3,3]
    angle=Rotation.from_matrix(relative[:,:3,:3]@relative[0,:3,:3].T).magnitude()
    rear=poses[:,2:,:3,3]-poses[0,2:,:3,3]
    return dict(slip_mm=float(np.linalg.norm(delta,axis=1).max()*1000),
                rotation_deg=float(np.rad2deg(angle.max())),
                rear_mm=(np.linalg.norm(rear,axis=2).max(axis=0)*1000).tolist())

if __name__=='__main__':
    mode='probe86'
    if sys.argv[-1]=='--slip':
        sys.argv.pop()
        mode='dev_slip01'
        out=data/mode
        worker=here/'demo88.py'
        compile(worker.read_bytes(),str(worker),'exec')
        poses=np.tile(np.eye(4),(267,4,1,1))
        poses[210,1,0,3]=.002
        poses[100,3,1,3]=.003
        assert slip_metrics(poses)==dict(slip_mm=2.,rotation_deg=0.,rear_mm=[0.,3.])
    if sys.argv[1:]==['--check']:
        print([plan_row['sku'] for i,plan_row in enumerate(plan()) if i in ids])
    else:
        assert sys.argv[1:]==['--run']
        lock=open(root/'collect.lock','a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=plan()
        out.mkdir()
        for sub in ('tmp','cache'):
            (out/sub).mkdir()
        (out/'protocol.json').write_text(json.dumps(dict(ids=ids,worker=sha(worker),split='val',stop_before=86 if mode=='probe86' else 266)))
        with cf.ThreadPoolExecutor(2) as pool:
            results=sum(pool.map(lane,[1,2],[ids[::2],ids[1::2]],[mode]*2),[])
        assert sorted(r['id'] for r in results)==ids
        (out/'summary.json').write_text(json.dumps(results,allow_nan=False))
        print('finished',flush=True)
