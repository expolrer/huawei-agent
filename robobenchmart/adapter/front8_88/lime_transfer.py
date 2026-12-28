"""Isolate deck placement on the same two rejected development jobs."""
import concurrent.futures as cf
from pathlib import Path
import fcntl,json,os,shutil,subprocess as sp,sys,time
from paired_holdout import data,root,here,sha,transfer_plan,worker,review,offset_review

src=data/'transfer_dev01'
retreat='--retreat' in sys.argv
if retreat:
    sys.argv[sys.argv.index('--retreat')]='--extend'
extend='--extend' in sys.argv
if extend:
    sys.argv[sys.argv.index('--extend')]='--full'
full='--full' in sys.argv
if full:
    sys.argv[sys.argv.index('--full')]='--lateral'
lateral='--lateral' in sys.argv
prefix='--fanta' in sys.argv or lateral
if prefix:
    sys.argv.remove('--lateral' if lateral else '--fanta')
eid=10 if prefix else 2
out=data/('fanta_prefix02' if prefix else 'lime_transfer01')
if lateral:
    out=data/('fanta_full01' if full else 'fanta_lateral01')
if extend:
    out=data/'fanta_extend01'
if retreat:
    out=data/'fanta_retreat02'
stations={'transfer_nominal':'8b6b22eb78a7da00cce303386838bd07b3bf395617eb6a6e9822e4097337b0d8',
          'transfer_double':'1721fcdfa001ee6d2e2b2b11c50570fea016eb3390930243cb95045a0a4218cb'}


if prefix:
    stations={'transfer_nominal':'8f9fa36ea64d4b92c8dc74270eeed345ebf4bd8c4484b6ef355416800d7d8dd0',
              'transfer_double':'7f7f3e9e471cec5fb85b617b64980786324ba79f8e8da79777f655f2e97fe7ac'}


def retreat_profile():
    import csv,numpy as np
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    manifest=json.loads((data/'gate.json').read_bytes())['manifest']
    profiles=[]
    for i in range(0,400,50):
        path=data/'accepted'/f'{i:03}'/'ep.npz'
        assert rows[i]['split']=='train' and sha(path)==manifest[str(path.relative_to(data))]
        with np.load(path) as z:
            a=z['action'][122:171]
            assert (a[:,7]<0).all()
            profiles.append(a[1:,:7]-a[0,:7])
    profile=np.median(profiles,axis=0)
    np.testing.assert_array_equal(profile[:12],np.load(src/'transfer_double/lift.npy'))
    return profile


def plan():
    if retreat:
        import hashlib
        assert sha(data/"fanta_retreat01/results.json")=="eac39cd458ac388ca0b5e0152244346a043a8a38d9ce2f60faea897b8d5819d3"
        assert sha(data/'fanta_extend01/results.json')=='26b5f0b59f6f5048f9fbf75ec38b4f29c971a1e3d83e5f840341bf7f7d12bbc5'
        assert hashlib.sha256(retreat_profile().tobytes()).hexdigest()=='f286f837cde505920f3656e4989914338268573884e244659afd80939e29b3b8'
    if extend:
        previous=data/'fanta_full01/results.json'
        assert sha(previous)=='5c871373957da055e14b5244dca2e6cc21b8e43fc3d1c614fecd79ef34371b31'
        assert all(r['held6'] and not r['handoff'] for r in json.loads(previous.read_bytes()).values())
    if full:
        before=data/'fanta_lateral01'
        assert sha(before/'results.json')=='5369b92795ac3b46a33f059f9c74837571a55ae939dd249875849f073b5c3130'
        assert sha(here/'lateral_rgbd.py')=='4c5d80be779a223188559feecc6687851fa8b8406145fa857aed4a082ba32a16'
        for c,r in json.loads((before/'results.json').read_bytes()).items():
            assert r['reason']=='model stopped before closure'
            for k,h in r['hashes'].items():
                assert sha(before/c/'lift8/010'/k)==h
    assert sha(src/'protocol.json')=='d284830755b3c263ece413c392aa30ee8db699831ca622bc45e02c32b41099fa'
    p=json.loads((src/'protocol.json').read_bytes())
    assert p['rows']==transfer_plan(data) and p['conditions']==list(stations)
    assert p['rows'][2]['sku']=='SparklingLime'
    assert p['checkpoint']==sha(data/'train_dwell01/best.pt')
    assert p['frontend']==sha(data/'rgbd_front01/model.json')
    assert sha(root/'limeReplay.qU5R9WKR/03/pass.json')=='530a30fb45d879d5d45ed1debd7983dcdc375c559f51292342f9c039ab63e0ae'
    for c,digest in stations.items():
        folder=src/c/'lift8'/f'{eid:03}'
        assert sha(folder/'station.json')==digest and sha(src/c/'lift.npy')==p['lift']
        if prefix:
            assert p['rows'][eid]['sku']=='FantaSaborNaranja2L'
            assert sha(folder/'result.json')=='9f9260340093c79d6c61233f8a82457161e44c4b88c1e64060f81a388a8210e5'
        else:
            assert sha(folder/'result.json')=='1fd9433bf4ea3985ccaa59fb247f02c3c6306d19b2b595781a15c0d1f4f53880'
        assert not review(folder,p['rows'][eid])['handoff']
    return dict(p,worker=sha(worker),driver=sha(here/'paired_holdout.py'),stations=stations,
                lateral=sha(here/'lateral_rgbd.py') if lateral else None,lift_steps=48 if retreat else 12 if extend else 8,
                seat=sha(here/'seat88.py'),only_ids=[eid],diagnostic=True,launcher=sha(Path(__file__)))


def lane(gpu):
    c=p['conditions'][gpu-1]
    dest=out/c
    dest.mkdir()
    for name in ('tmp','cache','lift8'):
        (dest/name).mkdir()
    shutil.copyfile(src/c/'lift.npy',dest/'lift.npy')
    if retreat:
        import numpy as np
        np.save(dest/'retreat.npy',retreat_profile())
    env=dict(os.environ,DEV_TRAIN_DWELL_SHA=p['checkpoint'],DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
             TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),CUDA_CACHE_PATH=str(dest/'cache'),
             DEV_RGBD='1',DEV_EARLY='1',DEV_POST_STATE='1',DEV_SETTLE='1',DEV_WIDE=str(gpu-1),
             CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_BRAKE='1',DEV_TERMINAL='1',DEV_COMBINED='1',
             DEV_LATCH='0',DEV_RETIME='0',DEV_LIME_SEAT=str(int(not prefix)),DEV_FANTA_PREFIX=str(int(prefix)),
             DEV_LATERAL=str(int(lateral)),DEV_LAT_FULL=str(int(full)),DEV_LAT_EXTEND=str(int(extend)),DEV_RETREAT=str(int(retreat)))
    assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
    with (dest/f'{eid:03}.log').open('xb') as log:
        sp.run([sys.executable,'-B',worker,str(eid),data,str(gpu),'lift8',c],env=env,stdout=log,
               stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
    folder=dest/'lift8'/f'{eid:03}'
    assert sha(folder/'station.json')==stations[c]
    r=review(folder,p['rows'][eid])
    if prefix and not full:
        assert not r['handoff']
        return r
    f=folder/'mask_audit.jsonl'
    samples=[json.loads(s) for s in f.read_text().splitlines()] if f.exists() else []
    assert samples or not r['handoff']
    r.update(mask_steps=len(samples),mask_misses=sum(s['hit']==0 for s in samples))
    offset_review(folder,p['rows'][eid],gpu,r)
    print(c,r['handoff'],r['reason'],flush=True)
    return r


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        print(plan()['stations'])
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
            time.sleep(4)
    p=plan()
    assert shutil.disk_usage(data).free>55*2**30
    out.mkdir()
    (out/'protocol.json').write_text(json.dumps(p))
    with cf.ThreadPoolExecutor(2) as pool:
        records=dict(zip(stations,pool.map(lane,(1,2))))
    (out/'results.json').write_text(json.dumps(records,allow_nan=False))
    print('finished',sha(out/'results.json'))
