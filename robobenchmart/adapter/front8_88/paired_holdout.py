"""Frozen paired simulation test. Never select a controller using these outcomes."""
import concurrent.futures as cf
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import numpy as np
from validation_summary import six

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
out=data/'paired_holdout01'
worker=here/'dev_pair_worker.py'
conditions=('matched','centered')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(dataset):
    src=dataset/'planned.csv'
    assert sha(src)=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
    rows=list(csv.DictReader(src.open()))
    fresh=[]
    for base in range(0,400,50):
        row=rows[base]
        assert len({r['actor'] for r in rows[base:base+50]})==1
        for _ in range(5):
            i=len(fresh)
            fresh.append(dict(row,id=i,seed=2026122200+i,row=1,split='fresh'))
    assert len({r['sku'] for r in fresh})==8
    assert len({int(r['seed']) for r in rows+fresh})==440
    return fresh


def select(summary):
    expected={i for i in range(400) if 40<=i%50<45}
    scores={}
    assert summary['split']=='val' and len(summary['trials'])==80
    for mode in ('c16','lift8'):
        rows=[r for r in summary['trials'] if r['mode']==mode]
        assert {r['id'] for r in rows}==expected and len(rows)==40
        for r in rows:
            path=data/'dev_retrained01'/mode/f"{r['id']:03}"/'result.json'
            assert sha(path)==r['sha256'] and json.loads(path.read_bytes())['passed'] is r['handoff']
        scores[mode]=sum(r['handoff'] for r in rows)
    return 'lift8' if scores['lift8']>scores['c16'] else 'c16'


def review(folder,job):
    result=json.loads((folder/'result.json').read_bytes())
    assert type(result['passed']) is bool
    evidence=dict(id=job['id'],sku=job['sku'],seed=job['seed'],handoff=result['passed'],
                  reason=result.get('reason'),held6=False,clear17mm6=False)
    if (folder/'station.json').exists():
        station=json.loads((folder/'station.json').read_bytes())
        assert station['job']==job
        evidence['station_error']=station['errors']
    if (folder/'movie.npz').exists():
        with np.load(folder/'movie.npz') as z:
            held=z['held'][86:]
            gap=z['clearance'][86:]
            assert held.shape==gap.shape and np.isfinite(gap).all()
            if not len(z['held']):
                assert not result['passed'] and result['reason'].startswith('unexpected physical contact ')
                assert len(z['state'])==len(z['action'])==1 and not (folder/'start.json').exists()
            else:
                assert held.dtype==bool
                evidence.update(held6=six(held),clear17mm6=six(held & (gap>=.017)))
    if result['passed']:
        assert evidence['clear17mm6'] and 'station_error' in evidence
        assert json.loads((folder/'start.json').read_bytes())['actor']==job['actor']
    else:
        assert result['id']==job['id'] and result['reason']
    evidence['hashes']={p.name:sha(p) for p in folder.iterdir() if p.is_file()}
    return evidence


def controller_plan(dataset):
    original=plan(dataset)
    prior=dataset/'paired_holdout01/protocol.json'
    assert sha(prior)=='90bf832049eb58a9438cde48b156c5ab610f08861430013072c5abb2175a9fa5'
    assert json.loads(prior.read_bytes())['rows']==original
    rows=list(csv.DictReader((dataset/'planned.csv').open()))
    fresh=[dict(r,seed=2026122300+r['id']) for r in original]
    assert len({int(r['seed']) for r in rows+original+fresh})==480
    return fresh


def visual_plan(dataset):
    old=controller_plan(dataset)
    protocol=dataset/'controller_holdout02/protocol.json'
    assert sha(protocol)=='44d41b7556b611a6cb36e16f515ed046b8153001b86850df03959edfd65380ee'
    assert json.loads(protocol.read_bytes())['rows']==old
    fresh=[dict(r,seed=2026122400+r['id']) for r in old]
    rows=list(csv.DictReader((dataset/'planned.csv').open()))
    assert len({int(r['seed']) for r in rows+plan(dataset)+old+fresh})==520
    return fresh


def early_plan(dataset):
    previous=visual_plan(dataset)
    p=dataset/'visual_holdout03/protocol.json'
    assert sha(p)=='3904e40752671f7a33ea1b4f3eafb99db53c802c2cd8be136acc5eafb56e788f'
    assert json.loads(p.read_bytes())['rows']==previous
    fresh=[dict(r,seed=2026122500+r['id']) for r in previous]
    rows=list(csv.DictReader((dataset/'planned.csv').open()))
    assert len({int(r['seed']) for r in rows+plan(dataset)+controller_plan(dataset)+previous+fresh})==560
    return fresh


def offset_plan(dataset):
    previous=early_plan(dataset)
    p=dataset/'early_holdout04/protocol.json'
    assert sha(p)=='c6cfe370f3efb67719726c1f8ad55bda815d3ca8f300a8dd0b21b066757a46f8'
    assert json.loads(p.read_bytes())['rows']==previous
    fresh=[dict(r,seed=2026122600+r['id']) for r in previous]
    rows=list(csv.DictReader((dataset/'planned.csv').open()))
    groups=rows+plan(dataset)+controller_plan(dataset)+visual_plan(dataset)+previous+fresh
    assert len({int(r['seed']) for r in groups})==600
    return fresh


def transfer_plan(dataset):
    previous=offset_plan(dataset)
    assert sha(dataset/'offset_holdout05/protocol.json')=='b79db7f82db2f999c978cbe88d9566714479afe5dac1c5c5d35946e7a45b3b52'
    assert json.loads((dataset/'offset_holdout05/protocol.json').read_bytes())['rows']==previous
    stations=dataset.parent/'aligned_stations.json'
    gap=dataset.parent/'row_gap3.json'
    assert sha(stations)=='f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878'
    assert sha(gap)=='81013ba454b828178908f490c802683499d3ca5c262b33497a2cc243cdf40691'
    actors=json.loads(gap.read_bytes())['rows']
    known={r['actor'] for r in previous}
    jobs=[]
    for idx,r in enumerate(json.loads(stations.read_bytes())['poses']):
        level,column=r['level'],r['column']
        assert idx==(level-2)*12+column-1
        actor,=[a for a in actors if a.endswith(f':0:{level-1}:{column-1}:0')]
        if actor in known:
            continue
        jobs.append(dict(actor=actor,sku=actor.split(':')[0].split('.')[-1],level=level,
                         column=column,row=1,id=len(jobs),seed=2026122700+idx,split='transfer_dev'))
    assert len(jobs)==28 and len({r['sku'] for r in jobs+previous})==36
    assert not {j['seed'] for j in jobs}.intersection(int(r['seed']) for r in csv.DictReader((dataset/'planned.csv').open()))
    return jobs


def jaw_dev_plan(dataset):
    source=dataset/'repair_fresh01'
    assert sha(source/'protocol.json')=='29298b49a50d0e6c8acd3e8737fff2075966914e0ed609ee33ecc3a8aca671f3'
    assert sha(source/'results.json')=='9a253bf627ffa6061284c1d5681438263e3e1a4c0d5a0945cd33d006fff6d694'
    rows=json.loads((source/'protocol.json').read_bytes())['rows']
    assert rows==[dict(transfer_plan(dataset)[k],id=i,seed=2026130100+i)
                  for i,k in enumerate([10,2]*5)]
    return rows


def repair_plan(dataset):
    known={r['actor']:r for r in offset_plan(dataset)}
    source=transfer_plan(dataset)+list(known.values())
    source.sort(key=lambda r:(int(r['level']),int(r['column'])))
    assert len(source)==len({r['actor'] for r in source})==36
    jobs=[]
    for i in range(180):
        r=source[i%36]
        level,column=map(int,(r['level'],r['column']))
        assert (level-2)*12+column-1==i%36 and r['row']==1
        jobs.append(dict(id=i,seed=2026140000+i,actor=r['actor'],sku=r['sku'],row=1,
                         level=level,column=column,split='transfer_dev',
                         training_sku=r['actor'] in known))
    used={int(r['seed']) for r in csv.DictReader((dataset/'planned.csv').open())}
    for f in dataset.glob('*/protocol.json'):
        if f.parent.name=='fleet36_v01':
            continue
        for row in json.loads(f.read_bytes()).get('rows',[]):
            if isinstance(row,dict) and 'seed' in row:
                used.add(int(row['seed']))
    assert not used.intersection(j['seed'] for j in jobs)
    return jobs


def offset_gate():
    from audit_wide_station import audit
    folder=data/'dev_wide01'
    digest=sha(folder/'validation.json')
    assert (root/'dev_wide01.log').read_text().splitlines()[-1]=='finished '+digest
    report=json.loads((folder/'validation.json').read_bytes())
    meta=report['protocol']
    assert meta==json.loads((folder/'protocol.json').read_bytes())
    assert meta['worker']==sha(root/'code.brWSw6uF/dev_pair_worker.py')=='f42c61c43d21396c923d0bac96ce6c61a74c972680ea1788be0aed1eb741f75d'
    assert meta['baseline']==sha(data/'dev_settle01/validation.json')=='feaa6a617b4dc8859f2d0cb5abd1d3ccea0d0b57b41632962a4ac9c0923d21e2'
    assert meta['audit']==sha(here/'audit_wide.py') and meta['variation_scale']==2
    assert meta['frontend']==verify_frontend()[0] and meta['checkpoint']==sha(data/'train_dwell01/best.pt')
    ids=[i for i in range(400) if 40<=i%50<45]
    assert [r['id'] for r in report['trials']]==ids
    for i,r in zip(ids,report['trials']):
        record=audit(root,folder/'lift8'/f'{i:03}'/'wide_metrics.json')
        assert all(record[k]==v for k,v in r.items())
    return digest


def offset_review(folder,job,scale,record):
    delta=np.random.default_rng(job['seed']).uniform(-1,1,2)*[.006,.002]*scale
    record['offset_m']=delta.tolist()
    if scale==2:
        assert json.loads((folder/'variation.json').read_bytes())==dict(seed=job['seed'],offset_m=delta.tolist())
    if (folder/'alignment.json').exists():
        a=json.loads((folder/'alignment.json').read_bytes())
        assert a['variation_m']==delta.tolist()
        record['alignment_mm']=float(np.linalg.norm(a['delta_m'])*1000)
        assert (record['alignment_mm']>=14)==(record['reason']=='relative station outside 14 mm')
    if not record['handoff']:
        return
    assert record['alignment_mm']<14 and not record['mask_misses']
    with np.load(root/'episode-000-agl3qvy9/ep_000.npz') as z:
        ref=z['state'][264:266,:7].astype(float)
    with np.load(folder/'post_step.npz') as z,np.load(folder/'movie.npz') as m:
        after=z['after']
        assert np.isfinite(after).all() and len(after)==len(m['state'])
        np.testing.assert_allclose(after[:-1,:8],m['state'][1:],rtol=0,atol=1e-6)
        assert m['held'][-6:].all() and m['clearance'][-6:].min()>=.017
        q=after[-3:,:7].astype(float)
        assert np.max(abs(np.diff(q,axis=0)))<=np.max(abs(np.diff(ref,axis=0)))
        assert np.rad2deg(abs(q[-2:]-ref[-1])).max()<=.5
        record.update(end_deg=float(np.rad2deg(abs(q[-1]-ref[-1])).max()),
                      end_deg_s=float(np.rad2deg(abs(q[-1]-q[-2])).max()*20))


def early_gate():
    from validation_summary import summarize
    folder=data/'dev_early01'
    digest=sha(folder/'validation.json')
    assert (root/'dev_early01.log').read_text().splitlines()[-1]=='finished '+digest
    meta=json.loads((folder/'protocol.json').read_bytes())
    assert meta['early'] and meta['worker']==sha(root/'code.KVlW3Ida/dev_pair_worker.py')=='9c970df8b3b2089e51bad064553f7eb23b4ec351be1d5d70c78225fb49b6094e'
    assert meta['driver']==sha(root/'code.KVlW3Ida/dev_rgbd.py')
    assert meta['frontend']==verify_frontend()[0] and meta['checkpoint']==sha(data/'train_dwell01/best.pt')
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,r in enumerate(rows) if r['split']=='val']
    report=summarize(folder,rows,ids,modes=('lift8',))
    report.update(checkpoint_sha256=meta['checkpoint'],mask='RGB-D')
    assert report==json.loads((folder/'validation.json').read_bytes())
    assert len(ids)==len(report['trials'])==40 and all(t['handoff'] for t in report['trials'])
    assert sha(folder/'lift.npy')==sha(data/'dev_retrained01/lift.npy')
    for i in ids:
        compare_prefix(data/'dev_rgbd01/lift8'/f'{i:03}',folder/'lift8'/f'{i:03}')
    return digest


def compare_prefix(old,new):
    assert sha(old/'station.json')==sha(new/'station.json')
    a,b=([json.loads(line) for line in (d/'trace.jsonl').read_text().splitlines()] for d in (old,new))
    t=next((i for i,r in enumerate(a) if r['attached']),len(a))
    assert a[:t]==b[:t]
    if t==len(a):
        assert a==b
        return
    assert t and b[t]['attached']
    lift=np.load(new.parents[1]/'lift.npy')
    for trace,idx in ((a,0),(b,1)):
        delta=np.subtract(trace[t]['limited'],trace[t-1]['limited'])
        np.testing.assert_allclose(delta,lift[idx],atol=1e-6,rtol=0)


def verify_frontend():
    front=data/'rgbd_front01'
    digest=sha(front/'model.json')
    assert digest=='4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1'
    model=json.loads((front/'model.json').read_bytes())
    assert model['sha']==sha(front/'trees.xml') and model['source']==sha(here/'rgbd_segment.py')
    return digest,model


def visual_gate():
    from validation_summary import summarize
    folder=data/'dev_rgbd01'
    digest=sha(folder/'validation.json')
    assert (root/'dev_rgbd01.log').read_text().splitlines()[-1]=='finished '+digest
    p=json.loads((folder/'protocol.json').read_bytes())
    assert p['worker']==sha(root/'code.MS60j449/dev_pair_worker.py')=='50add1146128d8da46db78774d60a1257ec04a753e5ec2e30f3d6511b3f4800f'
    assert p['checkpoint']==sha(data/'train_dwell01/best.pt')
    digest_model,model=verify_frontend()
    assert p['frontend']==digest_model
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,r in enumerate(rows) if r['split']=='val']
    assert ids==model['val'] and len(ids)==40 and all(rows[i]['split']=='train' for i in model['train'])
    report=summarize(folder,rows,ids,modes=('lift8',))
    report.update(checkpoint_sha256=p['checkpoint'],mask='RGB-D')
    assert report==json.loads((folder/'validation.json').read_bytes())
    return digest


def validate_combined():
    from validation_summary import summarize
    folder=data/'dev_combined01'
    assert (root/'dev_combined01.log').read_text().strip().endswith('finished')
    meta=json.loads((folder/'protocol.json').read_bytes())
    assert meta['worker']==sha(root/'code.qQINf1jQ/dev_pair_worker.py')=='4c0791c2838b4c633a43983da6ded2ced213f4102920a569dfdc76f494ec1828'
    assert meta['combined'] and meta['checkpoint']==sha(data/'train_dwell01/best.pt')
    rows=list(csv.DictReader((data/'planned.csv').open()))
    ids=[i for i,r in enumerate(rows) if r['split']=='val']
    assert len(ids)==40 and set(meta['windows'])==set(map(str,ids))
    report=summarize(folder,rows,ids,modes=('lift8',))
    report['checkpoint_sha256']=meta['checkpoint']
    assert report==json.loads((folder/'validation.json').read_bytes())
    for i in ids:
        sub=folder/'lift8'/f'{i:03}'
        assert sha(sub/'station.json')==sha(data/'accepted'/sub.name/'station.json')
    assert sum(t['handoff'] for t in report['trials'])>35, 'no development gain'
    return sha(folder/'validation.json')


def run(comparison=False,visual=False,early=False,offset=False,transfer=False):
    assert not transfer or offset
    out=data/('controller_holdout02' if comparison else 'paired_holdout01')
    conditions=('baseline','combined') if comparison else ('matched','centered')
    lock=open(root/'collect.lock','a')
    if visual:
        import time
        assert comparison
        out=data/'visual_holdout03'
        conditions=('truth','predicted')
        if early:
            out=data/'early_holdout04'
            conditions=('standard','accelerated')
        if offset:
            assert early
            out=data/'offset_holdout05'
            conditions=('nominal_offset','double_offset')
            if transfer:
                out=data/'transfer_dev01'
                conditions=('transfer_nominal','transfer_double')
        end=time.monotonic()+7200
        while True:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=end:raise TimeoutError('collect.lock')
                time.sleep(2)
        visual_digest=visual_gate()
        if early:
            early_digest=early_gate()
        if offset:
            wide_digest=offset_gate()
    else:
        fcntl.flock(lock,fcntl.LOCK_EX)
    assert (root/'dev_remaining01.log').read_text().strip().endswith('finished')
    assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
    dev=data/'dev_retrained01'
    summary=json.loads((dev/'validation.json').read_bytes())
    mode=select(summary)
    ckpt=sha(data/'train_dwell01/best.pt')
    assert ckpt==summary['checkpoint_sha256']
    assert (root/'train_dwell01.log').read_text().splitlines()[-1].split()==[
        'finished',ckpt,sha(data/'train_dwell01/last.pt')]
    lift=sha(dev/'lift.npy')
    assert lift=='316b403be7fc94e19aafe240fc3ca72b1b83beca75672997b040e228f4ea1d77'
    jobs=controller_plan(data) if comparison else plan(data)
    if visual:
        jobs=early_plan(data) if early else visual_plan(data)
    if offset:
        jobs=transfer_plan(data) if transfer else offset_plan(data)
    if comparison:
        assert mode=='lift8'
        validated=validate_combined()
        gate=json.loads((data/'gate.json').read_bytes())
        assert gate['accepted']==400 and gate['replayed']==40 and gate['passed']
        for key,digest in gate['manifest'].items():
            assert sha(data/key)==digest,key
    out.mkdir()
    protocol=dict(rows=jobs,mode=mode,checkpoint=ckpt,lift=lift,worker=sha(worker),
                  validation=sha(dev/'validation.json'),mask='simulation_GT',conditions=conditions)
    if comparison:
        protocol.update(combined_validation=validated,driver=sha(Path(__file__)))
    if visual:
        protocol.update(mask={'truth':'simulation_GT','predicted':'RGB-D'},visual_validation=visual_digest,
                        frontend=sha(data/'rgbd_front01/model.json'))
    if early:
        protocol.update(mask={k:'RGB-D' for k in conditions},early_validation=early_digest)
    if offset:
        protocol.update(wide_validation=wide_digest,scales=[1,2],settle_intervals=2,post_state=True)
    (out/'protocol.json').write_text(json.dumps(protocol))
    print(mode,ckpt,sha(out/'protocol.json'),flush=True)
    def lane(condition,gpu):
        dest=out/condition
        dest.mkdir()
        shutil.copyfile(dev/'lift.npy',dest/'lift.npy')
        for name in ('cache','tmp',mode):
            (dest/name).mkdir()
        env=dict(os.environ,DEV_TRAIN_DWELL_SHA=ckpt,DEV_DWELL='8',DEV_RESUME_CHUNKS='1',
                 TMPDIR=str(dest/'tmp'),XDG_CACHE_HOME=str(dest/'cache'),CUDA_CACHE_PATH=str(dest/'cache'))
        switch=str(int(visual or condition=='combined'))
        env['DEV_RGBD']=str(int(early or condition=='predicted'))
        env['DEV_EARLY']=str(int(condition=='accelerated'))
        if offset:
            env.update(DEV_EARLY='1',DEV_POST_STATE='1',DEV_SETTLE='1',
                       DEV_WIDE=str(int(condition in ('double_offset','transfer_double'))))
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',DEV_BRAKE=switch,DEV_TERMINAL=switch,
                   DEV_COMBINED=switch,DEV_LATCH='0',DEV_RETIME='0')
        records=[]
        for job in jobs:
            i=job['id']
            assert shutil.disk_usage(out).free>55*2**30
            assert not sp.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader']).strip()
            with (dest/f'{i:03}.log').open('xb') as log:
                sp.run([sys.executable,'-B',worker,str(i),data,str(gpu),mode,condition],
                       env=env,stdout=log,stderr=sp.STDOUT,check=True,timeout=900,pass_fds=(lock.fileno(),))
            record=review(dest/mode/f'{i:03}',job)
            if early or condition=='predicted':
                path=dest/mode/f'{i:03}'/'mask_audit.jsonl'
                masks=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
                record['mask_steps']=len(masks)
                record['mask_misses']=sum(m['hit']==0 for m in masks)
                if record['handoff']:
                    assert masks
            if offset:
                offset_review(dest/mode/f'{i:03}',job,protocol['scales'][conditions.index(condition)],record)
            records.append(record)
            print(condition,i,record['handoff'],record['reason'],flush=True)
        return records
    with cf.ThreadPoolExecutor(2) as pool:
        records=dict(zip(conditions,pool.map(lane,conditions,[1,2])))
    bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    for a,b in zip(*records.values()):
        assert a['seed']==b['seed']
        if offset:
            np.testing.assert_array_equal(np.asarray(a['offset_m'])*2,b['offset_m'])
            if 'station_error' in a and 'station_error' in b:
                assert a['station_error']==b['station_error']
            folders=[out/c/mode/f"{a['id']:03}" for c in conditions]
            if all((f/'post_step.npz').exists() for f in folders):
                with np.load(folders[0]/'post_step.npz') as x,np.load(folders[1]/'post_step.npz') as y:
                    n=min(86,len(x['after']),len(y['after']))
                    np.testing.assert_allclose(x['before'],y['before'],rtol=0,atol=1e-5)
                    np.testing.assert_allclose(x['after'][:n],y['after'][:n],rtol=0,atol=1e-5)
            continue
        if comparison:
            assert a['station_error']==b['station_error']
            folders=[out/c/mode/f"{a['id']:03}" for c in conditions]
            if early and all((f/'trace.jsonl').exists() for f in folders):
                compare_prefix(*folders)
            for name in ('station.json','alignment.json'):
                assert sha(folders[0]/name)==sha(folders[1]/name)
            with np.load(folders[0]/'movie.npz') as x,np.load(folders[1]/'movie.npz') as y:
                holds=np.flatnonzero(x['held'][86:])
                t=87+int(holds[0]) if len(holds) else len(x['held'])
                if visual:
                    t=86
                assert t>=86
                for key in ('action','state','held','clearance'):
                    np.testing.assert_array_equal(x[key][:t],y[key][:t])
            continue
        if 'station_error' in a and 'station_error' in b:
            np.testing.assert_allclose(np.subtract(a['station_error'],b['station_error']),bias,atol=1e-12,rtol=0)
    (out/'results.json').write_text(json.dumps(records,allow_nan=False))
    print('finished',sha(out/'results.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--transfer']:
        run(True,True,True,True,True)
    elif sys.argv[1:]==['--transfer-plan']:
        print([r['sku'] for r in transfer_plan(data)],verify_frontend()[0],sha(worker))
    elif sys.argv[1:]==['--offset-plan']:
        print(len(offset_plan(data)),verify_frontend()[0],early_gate(),sha(worker))
    elif sys.argv[1:]==['--offset']:
        run(True,True,True,True)
    elif sys.argv[1:]==['--visual-plan']:
        print(verify_frontend()[0])
        print(validate_combined(),sha(worker),hashlib.sha256(json.dumps(visual_plan(data)).encode()).hexdigest())
    elif sys.argv[1:]==['--early-plan']:
        print(visual_gate(),len(early_plan(data)),sha(worker))
    elif sys.argv[1:]==['--early']:
        run(True,True,True)
    elif sys.argv[1:]==['--visual']:
        run(True,True)
    elif sys.argv[1:]==['--compare']:
        run(True)
    elif sys.argv[1:]==['--compare-plan']:
        print(hashlib.sha256(json.dumps(controller_plan(data)).encode()).hexdigest())
    elif sys.argv[1:]==['--run']:
        run()
    elif sys.argv[1:]==['--plan']:
        print(hashlib.sha256(json.dumps(plan(data)).encode()).hexdigest())
    else:
        raise SystemExit('choose --plan or --run')
