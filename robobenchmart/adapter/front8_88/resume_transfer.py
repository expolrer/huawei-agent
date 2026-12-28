"""Continue the locked transfer experiment with its frozen worker and original outputs."""
import concurrent.futures as cf
import fcntl, hashlib, json, os, shutil, subprocess as sp, sys, time
from paired_holdout import root,data,sha,transfer_plan,review,offset_review
import numpy as np

out=data/'transfer_dev01'
code=root/'code.fSViFJ9m'
conditions=['transfer_nominal','transfer_double']


def verify():
    assert sha(out/'protocol.json')=='d284830755b3c263ece413c392aa30ee8db699831ca622bc45e02c32b41099fa'
    p=json.loads((out/'protocol.json').read_bytes())
    assert p['rows']==transfer_plan(data) and p['conditions']==conditions
    assert p['worker']==sha(code/'dev_pair_worker.py') and p['driver']==sha(code/'paired_holdout.py')
    assert p['checkpoint']==sha(data/'train_dwell01/best.pt')
    assert p['frontend']==sha(data/'rgbd_front01/model.json')
    assert all(sha(out/c/'lift.npy')==p['lift'] for c in conditions)
    assert not (out/'results.json').exists()
    for c in conditions:
        assert sorted(d.name for d in (out/c/'lift8').iterdir())==['000','001','002']
    manifest=''.join(f'{f.relative_to(out)} {sha(f)}\n' for f in sorted(out.glob('*/lift8/*/*')) if f.is_file())
    assert hashlib.sha256(manifest.encode()).hexdigest()=='66ea519d0dc934148cdfa9144a99f5b098d22b362e7d7bc33d9ddd193cb5bc10'
    return p


def lane(scale,protocol,lock=None):
    dest=out/conditions[scale-1]
    env=dict(os.environ,DEV_TRAIN_DWELL_SHA=protocol['checkpoint'],DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
             TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),CUDA_CACHE_PATH=str(dest/'cache'),
             DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',DEV_SETTLE='1',DEV_WIDE=str(scale-1),
             CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1',DEV_LATCH='0',DEV_RETIME='0')
    records=[]
    for job in protocol['rows']:
        i=job['id']
        folder=dest/'lift8'/f'{i:03}'
        if i>=3:
            if lock is None:
                break
            assert not folder.exists() and shutil.disk_usage(out).free>55*2**30
            assert not sp.check_output(['nvidia-smi','-i',str(scale),'--query-compute-apps=pid','--format=csv,noheader']).strip()
            with (dest/f'{i:03}.log').open('xb') as log:
                sp.run([sys.executable,'-B',code/'dev_pair_worker.py',str(i),data,str(scale),'lift8',dest.name],
                       env=env,stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        r=review(folder,job)
        f=folder/'mask_audit.jsonl'
        masks=[json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
        assert masks or not r['handoff']
        r.update(mask_steps=len(masks),mask_misses=sum(m['hit']==0 for m in masks))
        offset_review(folder,job,scale,r)
        records.append(r)
        print(dest.name,i,r['handoff'],r['reason'],flush=True)
    return records


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        p=verify()
        for scale in (1,2):
            assert [r['handoff'] for r in lane(scale,p)]==[True,True,False]
        sys.exit()
    assert sys.argv[1:]==['--run']
    lock=open(root/'collect.lock','a')
    end=time.monotonic()+7200
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>=end:raise TimeoutError('collect.lock')
            time.sleep(3)
    p=verify()
    with cf.ThreadPoolExecutor(2) as pool:
        records=dict(zip(conditions,pool.map(lambda s:lane(s,p,lock),(1,2))))
    for a,b in zip(*records.values()):
        assert a['seed']==b['seed']
        np.testing.assert_array_equal(np.asarray(a['offset_m'])*2,b['offset_m'])
        if 'station_error' in a and 'station_error' in b:
            assert a['station_error']==b['station_error']
        files=[out/c/'lift8'/f"{a['id']:03}"/'post_step.npz' for c in conditions]
        if all(f.exists() for f in files):
            with np.load(files[0]) as x,np.load(files[1]) as y:
                n=min(86,len(x['after']),len(y['after']))
                np.testing.assert_allclose(x['before'],y['before'],rtol=0,atol=1e-5)
                np.testing.assert_allclose(x['after'][:n],y['after'][:n],rtol=0,atol=1e-5)
    with (out/'results.json').open('x') as stream:
        json.dump(records,stream,allow_nan=False)
    print('finished',sha(out/'results.json'))
