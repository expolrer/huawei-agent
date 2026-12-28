"""Compare a predicted head mask against the frozen development controller."""
import concurrent.futures as cf
import csv, fcntl, json, os, shutil, subprocess as sp, sys
import time
import numpy as np
from dev_terminal import best, data, here, root, sha

front=data/'rgbd_front01'
prior=data/'dev_combined01'
out=data/'dev_rgbd01'
worker=here/'dev_pair_worker.py'
early='--early' in sys.argv
if early:
    prior=out
    out=data/'dev_early01'
post='--post' in sys.argv
if post:
    assert early
    prior=out
    out=data/'dev_post01'
settle='--settle' in sys.argv
if settle:
    assert post
    out=data/'dev_settle01'
wide='--wide' in sys.argv
if wide:
    assert settle
    out=data/'dev_wide01'


def plan():
    assert not out.exists()
    assert sha(front/'model.json')=='4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1'
    assert sha(front/'validation.json')=='39acc3a33b257d567da83b4a3cfd3a7702187c4ed97d105eebbf341cbc3b64bc'
    meta=json.loads((front/'model.json').read_bytes())
    assert sha(front/'trees.xml')==meta['sha'] and sha(here/'rgbd_segment.py')==meta['source']
    assert sha(prior/'validation.json')==('b6c974cdeb5a768aa5ddd2b0e265cd3c4ce9caf00656fd7af4ab8446993f2db7' if post else
        '711db836c6ad1cc04ad4c095d9a1eac73cc00e5b64895f14a4a1881a7345f87f'
        if early else '12592d1e9d5708d8a44df3fc14580fe295ae69c2184c7e8f5bdbbbc5598b854c')
    assert sha(prior/'lift.npy')=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    assert sha(data/'train_dwell01/best.pt')==best
    assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,r in enumerate(rows) if r['split']=='val']
    assert ids==meta['val'] and len(ids)==40 and all(rows[i]['split']=='train' for i in meta['train'])
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    gate=json.loads((data/'gate.json').read_bytes())
    assert gate['passed'] and gate['accepted']==400 and gate['replayed']==40
    if wide:
        baseline=data/'dev_settle01'
        assert sha(baseline/'validation.json')=='feaa6a617b4dc8859f2d0cb5abd1d3ccea0d0b57b41632962a4ac9c0923d21e2'
        report=json.loads((baseline/'validation.json').read_bytes())
        assert sorted(map(int,report['post']))==ids
        for i in ids:
            for key,digest in report['post'][str(i)].items():
                assert sha(baseline/'lift8'/f'{i:03}'/key)==digest
    return rows,ids,gate


def lane(gpu,ids):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_BRAKE='1',DEV_TERMINAL='1',
             DEV_COMBINED='1',DEV_RGBD='1',DEV_LATCH='0',DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
             DEV_TRAIN_DWELL_SHA=best,TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),
             CUDA_CACHE_PATH=str(out/'cache'))
    env.pop('DEV_RETIME',None)
    env['DEV_EARLY']=str(int(early))
    env['DEV_POST_STATE']=str(int(post))
    env['DEV_SETTLE']=str(int(settle))
    env['DEV_WIDE']=str(int(wide))
    for i in ids:
        assert shutil.disk_usage(out).free>55*2**30
        assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        with (out/f'{i:03}.log').open('xb') as log:
            sp.run([sys.executable,'-B',worker,str(i),data,str(gpu),'lift8'],env=env,stdout=log,
                   stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
        sub=out/'lift8'/f'{i:03}'
        if wide:
            from audit_wide import review
            item=review(root,i)
            (sub/'wide_metrics.json').write_text(json.dumps(item,allow_nan=False))
            print(i,item['passed'],item.get('reason'),flush=True)
            continue
        old=prior/'lift8'/sub.name
        assert sha(sub/'station.json')==sha(old/'station.json')
        result=json.loads((sub/'result.json').read_bytes())
        with np.load(sub/'movie.npz') as a,np.load(old/'movie.npz') as b:
            for k in ('state','action','held','clearance'):
                np.testing.assert_array_equal(a[k][:86],b[k][:86])
                if settle:
                    n=min(len(a[k]),len(b[k]))
                    np.testing.assert_array_equal(a[k][:n],b[k][:n])
                    if result['passed']:
                        assert n==len(b[k])
                elif post:
                    np.testing.assert_array_equal(a[k],b[k])
            if post:
                with np.load(sub/'post_step.npz') as saved:
                    metrics=verify_post(a,saved,result,i)
                (sub/'post_metrics.json').write_text(json.dumps(metrics,allow_nan=False))
            if result['passed']:
                assert a['held'][-6:].all() and a['clearance'][-6:].min()>=.017
                masks=[json.loads(s) for s in (sub/'mask_audit.jsonl').read_text().splitlines()]
                assert masks and all(m['pred']>0 and m['hit']>0 for m in masks)
        print(i,result,flush=True)


def verify_post(movie,saved,result,i):
    from audit_post_station import reference
    row,profile,_,_,_=reference(root,i,out)
    standby=np.asarray(profile['measured_arm_rad'])
    assert standby.shape==(7,) and np.isfinite(standby).all()
    with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
        start,end=z['state'][[86,265],:7]
        np.testing.assert_array_equal(movie['action'][:86],z['action'][:86])
    after=saved['after']
    body=np.vstack([saved['before'],after[:,8:]])
    assert len(after)==len(movie['state']) and np.isfinite(after).all() and np.isfinite(body).all()
    np.testing.assert_allclose(after[:-1,:8],movie['state'][1:],atol=1e-6,rtol=0)
    deviations=np.rad2deg(np.abs(np.stack([movie['state'][0,:7]-standby,after[85,:7]-start,after[-1,:7]-end])))
    assert deviations[:2].max()<=.5
    if result['passed']:
        assert deviations[2].max()<=.5
        if settle:
            with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
                cap=abs(np.diff(z['state'][264:266,:7].astype(float),axis=0)).max()
            assert abs(np.diff(after[-3:,:7].astype(float),axis=0)).max()<=cap
            assert np.rad2deg(abs(after[-2:,:7]-end)).max()<=.5
    return dict(standby_start_end_deg=deviations.tolist(),sku=row['sku'],standby_trace=profile['trace_sha256'],
                base_xyz_wxyz=body[0,-7:].tolist(),
                lift_m=float(body[0,2]),base_drift_m=float(np.linalg.norm(body[:,-7:-5]-body[0,-7:-5],axis=1).max()),
                lift_drift_m=float(abs(body[:,2]-body[0,2]).max()),last_frame=len(after))


if __name__=='__main__':
    flags=['--early'] if early else []
    if post:flags.append('--post')
    if settle:flags.append('--settle')
    if wide:flags.append('--wide')
    if sys.argv[1:]==['--check']+flags:
        print(plan()[1])
        sys.exit()
    assert sys.argv[1:]==['--run']+flags
    lock=open(root/'collect.lock','a')
    deadline=time.monotonic()+7200
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic()>=deadline:
                raise TimeoutError('collect.lock')
            time.sleep(2)
    rows,ids,gate=plan()
    assert (root/'controller_holdout02.log').read_text().splitlines()[-1]=='finished '+sha(data/'controller_holdout02/results.json')
    for key,digest in gate['manifest'].items():
        assert sha(data/key)==digest
    out.mkdir()
    for name in ('lift8','tmp','cache'):
        (out/name).mkdir()
    shutil.copyfile(prior/'lift.npy',out/'lift.npy')
    protocol=dict(worker=sha(worker),windows={i:86 for i in ids},mask='RGB-D',checkpoint=best,early=early,
                  frontend=sha(front/'model.json'),split='val',driver=sha(here/'dev_rgbd.py'))
    if post:
        protocol.update(post_state=True,prior=sha(prior/'validation.json'))
    if settle:
        protocol.update(settle_intervals=2,velocity_reference=[264,265])
    if wide:
        protocol.update(variation_scale=2,baseline=sha(data/'dev_settle01/validation.json'),
                        audit=sha(here/'audit_wide.py'))
    (out/'protocol.json').write_text(json.dumps(protocol))
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(lane,[1,2],[ids[::2],ids[1::2]]))
    if wide:
        from audit_wide import review
        trials=[review(root,i) for i in ids]
        assert trials==[json.loads((out/'lift8'/f'{i:03}'/'wide_metrics.json').read_bytes()) for i in ids]
        (out/'validation.json').write_text(json.dumps(dict(protocol=protocol,trials=trials),allow_nan=False))
        print('finished',sha(out/'validation.json'),flush=True)
        sys.exit()
    from validation_summary import summarize
    report=summarize(out,rows,ids,modes=('lift8',))
    report.update(checkpoint_sha256=best,mask='RGB-D')
    if post:
        report['post']={i:{name:sha(out/'lift8'/f'{i:03}'/name) for name in
                          ('post_step.npz','post_metrics.json')} for i in ids}
    (out/'validation.json').write_text(json.dumps(report,allow_nan=False))
    print('finished',sha(out/'validation.json'),flush=True)
