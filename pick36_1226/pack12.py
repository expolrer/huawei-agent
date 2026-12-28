"""Fresh collection under pack12, with the pinned original trial list and QA."""
import fcntl
from pathlib import Path
import sys
import time
from types import FunctionType

import numpy as np

import level12 as dev

c, base = dev.c, dev.base
out = Path('pack12')
watch = Path('../watch88_1227')
design_sha = 'c0cadefc7a00ea2aefbf738b531df49d32efaa5681805d561e36a941e228a9ee'


def guard():
    base.guard()
    assert c.sha(dev.__file__) == 'ffb93d935583073aece2cd67df8c52031b52c690c56268b0986723fb6cfd3a16'
    assert c.sha(dev.worker) == dev.digest
    assert c.sha(base.lease.__file__) == '3ec643969ef8f3bd6e633ed921b46d8e7076d4195c7ade4fca1545b4e677824e'
    assert c.sha(watch/'design.json') == design_sha
    assert not any((d/p).exists() for d in (out, Path('../watch12')) for p in ('BUILDING','MIGRATING','PAUSE'))
    assert not any(out.glob('*/stop')) and not any(out.glob('*/job.json'))
    assert not (watch/'qualified.json').exists()


def freeze(path, value):
    if not path.exists():
        c.publish(path, value)
    assert c.read(path) == value, path


def plan():
    guard()
    ref = c.read(base.plan)
    assert ref['sha']==c.sha(c.__file__) and ref['pins']==c.pins
    assert ref['wide']==c.sha('wide04/attempts.json') and ref['replay_groups']==list(range(5))
    rows = c.read('wide04/attempts.json')
    assert len(rows)==360 and all(r['ok'] for r in rows)
    assert sorted((r['scale'],r['id']) for r in rows)==[(s,k) for s in (1,2) for k in range(180)]
    for i in range(2):
        assert c.read(f'd04_{i}/done_wide04.json')==c.wide.plan(i)
    assert ref['jobs']==c.jobs(c.dataset(),False)
    design = c.read(watch/'design.json')
    assert design['plan']==c.sha(base.plan) and design['holdout']==[3,10,15,21,26,34]
    changed = []
    for job in ref['jobs']:
        job.update(file=dev.worker.name, sha=dev.digest)
        for group in job['groups']:
            for row in group:
                if row['sku']==33:
                    assert row['adj']['pinch']==.034
                    row['adj']['pinch']=.033
                    changed.append(row['id'])
    assert sorted(changed)==list(range(3633,4000,36))
    return dict(ref,original=c.sha(base.plan),design=design_sha,driver=c.sha(__file__),
                pins={**c.pins,dev.worker.name:dev.digest},changed=sorted(changed))


def development(require):
    design=dev.preflight()
    assert design==c.read(dev.out/'design.json')
    assert c.sha(dev.out/'design.json')=='c6866f1390e05c2b6d01d27abe39843958b821230b905cd6bb5ad9c3090d5f45'
    rows=[]
    for key, task in design['tasks'].items():
        folder=dev.out/('regress'+key)
        if not require and not (folder/'dev_only.json').exists():
            continue
        rec=dev.audit(folder,task)
        assert rec==c.read(folder/'dev_only.json')
        rows.extend(rec['rows'])
    print('DEVELOPMENT',len(rows),sum(r['ok'] for r in rows),flush=True)
    assert all(r['ok'] for r in rows)
    if require:
        assert len({r['id'] for r in rows})==len(rows)==72
        assert Path('level12.log').read_text().strip().endswith('REGRESSION_DONE 72 72')


def replays(design):
    replay=[]
    for i,job in enumerate(design['jobs']):
        sources=[]
        for n in range(3-i):
            folder=out/f'c05_{i}/corpus05_{n:03}'
            h=c.sha(folder/'motion.npz')
            assert h==c.read(folder/'results.json')['sha']
            sources.append(dict(folder=str(folder),sha=h))
        replay.append(dict(job,groups=job['groups'][:3-i],tag='replay05',sources=sources))
    return replay


def verify(path,job,group):
    doc=c.read(path)
    fn=base.reject_start05.verify if any(r['frames']==0 for r in doc['rows']) else c.verify
    original=FunctionType(fn.__code__,dict(fn.__globals__,file=dev.worker.name))
    rows=original(path,job,group)
    for r,g in zip(rows,group):
        r['split']=g['split']
    if any(r['ok'] for r in rows):
        with np.load(path.parent/'motion.npz') as m, np.load(path.parent/'stations.npz') as a:
            np.testing.assert_array_equal(m['start_stock'],a['settled'])
            np.testing.assert_array_equal(a['standby'],a['requested'])
            np.testing.assert_array_equal(a['original'][:,:,:2],a['reset'][:,:,:2])
            assert a['approach_frame']==np.flatnonzero(m['labels']=='approach')[0]==41
            assert np.ptp(m['state'][0],axis=0).max()==0
            ready=np.array([0,1.52,-1.57,.21,0,0,0,.00082,0,1.52,1.57,.21,0,0,0,0])
            np.testing.assert_array_equal(m['state'][0,0],ready.astype('f'))
            for k in ('standby_links','approach_links'):
                assert a[k].shape==(8,20,7) and np.isfinite(a[k]).all()
            for r in rows:
                assert not r['ok'] or r['count']==len(m['labels']) and r['first_loss'] is None
                r['stations_sha']=c.sha(path.parent/'stations.npz')
    return rows


def audit(jobs,prefix,locks=None):
    rows, exact = [], []
    for i,job in enumerate(jobs):
        guard()
        name=f'{prefix}_{i}'
        folder=out/name
        tag=job['tag']
        if locks and not folder.exists():
            base.cases[name]=(i,)
            base.simulate(name,job,locks)
        assert c.read(folder/f'done_{tag}.json')==job
        pose=c.read(folder/'pose2.json')
        assert pose['card']==2 and pose['N']==8 and '4090' in pose['gpu']
        assert pose['stage']==c.stage and pose['drift_mm']<3
        log=(folder/'kit.log').read_text(errors='replace')
        assert 'IDLE '+tag in log and not any(k in log for k in (
            '[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback'))
        for n,g in enumerate(job['groups']):
            guard()
            d=folder/f'{tag}_{n:03}'
            assert c.read(d/'results.json')['worker']==i
            batch=verify(d/'results.json',job,g)
            if locks:
                freeze(d/'checked.json',batch)
            assert c.read(d/'checked.json')==batch
            rows.extend(batch)
            if prefix=='r05':
                source=job['sources'][n]
                src=Path(source['folder'])
                assert src==out/f'c05_{i}/corpus05_{n:03}' and source['sha']==c.sha(src/'motion.npz')
                differences=[]
                for filename in ('motion.npz','stations.npz'):
                    with np.load(src/filename) as x,np.load(d/filename) as y:
                        assert set(x.files)==set(y.files)
                        differences.extend(filename+':'+k for k in x.files if not np.array_equal(x[k],y[k]))
                exact.append(dict(source=source,replay=str(d),sha=c.sha(d/'motion.npz'),different=differences))
            print('QA',d,sum(r['ok'] for r in batch),[(r['id'],r['reason']) for r in batch if not r['ok']],flush=True)
    n=400 if prefix=='c05' else 40
    assert len({r['seed'] for r in rows})==len(rows)==n
    assert sorted(r['id'] for r in rows)==list(range(3600,3600+n))
    if locks:
        freeze(out/(prefix+'_attempts.json'),rows)
        if exact:
            freeze(out/'exact.json',exact)
    assert rows==c.read(out/(prefix+'_attempts.json'))
    if prefix=='r05':
        assert len(exact)==5 and exact==c.read(out/'exact.json')
    return all(r['ok'] for r in rows) and all(not e['different'] for e in exact)


def qualify(locks=None):
    design=plan()
    development(True)
    if locks:
        out.mkdir(exist_ok=True)
        freeze(out/'plan.json',design)
        freeze(out/'migration4090.json',dict(worker=c.sha(base.sim),gpu=base.lease.env()['CUDA_VISIBLE_DEVICES'],
                    original=design['original'],plan=c.sha(out/'plan.json'),development=c.sha('level12.log')))
    assert design==c.read(out/'plan.json')
    meta=c.read(out/'migration4090.json')
    assert meta['worker']==c.sha(base.sim) and meta['development']==c.sha('level12.log')
    assert meta['plan']==c.sha(out/'plan.json') and meta['original']==design['original']
    base.out=out
    if not audit(design['jobs'],'c05',locks):
        raise ValueError('BLOCKED_COLLECTION')
    replay=replays(design)
    if locks:
        freeze(out/'replay.json',replay)
    assert replay==c.read(out/'replay.json')
    if not audit(replay,'r05',locks):
        raise ValueError('BLOCKED_REPLAY')
    names=('plan.json','migration4090.json','replay.json','c05_attempts.json','r05_attempts.json','exact.json')
    review=dict(exact=True,hashes={k:c.sha(out/k) for k in names})
    if locks:
        freeze(out/'review.json',review)
    assert review==c.read(out/'review.json')
    print('PACK12_VERIFIED',400,40,c.sha(out/'review.json'),flush=True)


def main():
    if not __debug__ or sys.argv[1:] not in (['--check'],['--run'],['--qualify']):
        raise SystemExit('assertions and explicit mode required')
    if sys.argv[1]=='--check':
        des=plan()
        development(False)
        print('PLAN',des['original'],des['changed'])
        return
    if sys.argv[1]=='--qualify':
        return qualify()
    with open('pack12.lock','a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(540):
            guard()
            log=Path('level12.log').read_text()
            if 'REGRESSION_DONE' in log:
                assert log.strip().endswith('REGRESSION_DONE 72 72')
                break
            assert 'Traceback' not in log
            time.sleep(5)
        else:
            raise TimeoutError('level12')
        time.sleep(2)
        locks=[]
        for k in ('corpus05','plan','audit','collector_0','collector_1'):
            f=open(k+'.lock','r+')
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(f)
        qualify(locks)


if __name__=='__main__':
    main()
