"""Read-only verification of frozen lift8 paired trial receipts."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def mask_metrics(folder,reason):
    def read(name):
        path=folder/name
        return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    masks=read('mask_audit.jsonl')
    chunks=read('chunks.jsonl')
    steps=[m['step'] for m in masks]
    assert steps==sorted(set(steps))
    if reason=='RGB-D target lost':
        assert masks and not masks[-1]['pred']
        steps=steps[:-1]
    assert steps==[c['step'] for c in chunks]
    assert steps or reason
    scores=[]
    for m in masks:
        assert 0<=m['hit']<=min(m['gt'],m['pred']) and len(bytes.fromhex(m['digest']))==32
        scores.append(m['hit']/max(1,m['gt']+m['pred']-m['hit']))
    return scores


def witness(d,condition):
    tr=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()]
    i=next(j for j,r in enumerate(tr) if r['attached'])
    assert [r['step'] for r in tr]==list(range(len(tr))) and i>=6
    assert all(r['attached'] for r in tr[i:])
    limited=np.asarray([r['limited']+[r['jaw']] for r in tr],dtype=float)
    # Eight physical hold steps are not counted in the policy trace.
    expected=np.concatenate((limited[:i],np.repeat(limited[i-1:i],8,axis=0),limited[i:]))
    shift=np.load(d.parents[1]/'lift.npy')[:8].copy()
    if condition=='accelerated':
        shift[0]=shift[1]
    np.testing.assert_allclose(limited[i:i+8,:7]-limited[i-1,:7],shift,atol=1e-6,rtol=0)
    with np.load(d/'movie.npz') as z:
        actual=z['action']
        np.testing.assert_array_equal(actual[86:],expected.astype(np.float32))
        assert z['held'][86+i-6:].all() and np.all(actual[86+i-6:,7]<0)
        commands=np.vstack((actual[:86,:7],expected[:,:7]))
        assert np.isfinite(commands).all()
        vmax=abs(np.diff(commands,axis=0)).max()*20
        amax=abs(np.diff(commands,n=2,axis=0)).max()*400
        sent=abs(np.diff(actual[:,:7].astype(float),n=2,axis=0)).max()*400
        return [vmax,amax,sent,z['clearance'][-6:].min()*1000,86+i+8]


def audit(root, comparison=False,visual=False,early=False):
    visual=visual or early
    data=root/'front400_v2'
    out=data/('controller_holdout02' if comparison else 'paired_holdout01')
    if visual:
        comparison=True
        out=data/('early_holdout04' if early else 'visual_holdout03')
    log=(root/(out.name+'.log')).read_text().splitlines()
    if comparison:
        receipt,=[line for line in log if line.startswith('lift8 ')]
        assert receipt.split()==['lift8',sha(data/'train_dwell01/best.pt'),sha(out/'protocol.json')]
    else:
        assert sha(out/'protocol.json')=='90bf832049eb58a9438cde48b156c5ab610f08861430013072c5abb2175a9fa5'
    meta=json.loads((out/'protocol.json').read_bytes())
    assert meta['checkpoint']==sha(data/'train_dwell01/best.pt')
    code=root/('code.RfHZUi4h' if comparison else 'code.hQJJmMbS')
    if visual:
        code=root/('code.ZzefNCZ5' if early else 'code.C2sj0zaT')
        assert meta['visual_validation']==sha(data/'dev_rgbd01/validation.json')
        assert meta['frontend']==sha(data/'rgbd_front01/model.json')
        model=json.loads((data/'rgbd_front01/model.json').read_bytes())
        assert model['sha']==sha(data/'rgbd_front01/trees.xml') and model['source']==sha(code/'rgbd_segment.py')
        if early:
            assert meta['early_validation']==sha(data/'dev_early01/validation.json')
            assert meta['worker']=='deda82fa710a251426c37da7352407b5242c0fff39e92a2e28e5786b797e19b7'
            previous=json.loads((data/'visual_holdout03/protocol.json').read_bytes())
            assert len({int(r['seed']) for r in previous['rows']+meta['rows']})==80
        expected='57a003a1168bbfef990d42012dd68aa38d70258801a828982acba21a5b5e7799' if early else 'b7f8726f338e5824d80258921ab3a459ad5c1eeeaf6d1351e42523031939b3bc'
        assert hashlib.sha256(json.dumps(meta['rows']).encode()).hexdigest()==expected
        old=json.loads((data/'controller_holdout02/protocol.json').read_bytes())
        assert len({int(r['seed']) for r in old['rows']+meta['rows']})==80
    assert meta['worker']==sha(code/'dev_pair_worker.py')
    if comparison:
        assert meta['driver']==sha(code/'paired_holdout.py')
        assert meta['combined_validation']==sha(data/'dev_combined01/validation.json')
        assert meta['validation']==sha(data/'dev_retrained01/validation.json')
        prior=data/'paired_holdout01/protocol.json'
        assert sha(prior)=='90bf832049eb58a9438cde48b156c5ab610f08861430013072c5abb2175a9fa5'
        assert not {int(r['seed']) for r in meta['rows']}.intersection(
            int(r['seed']) for r in json.loads(prior.read_bytes())['rows'])
    masks={'standard':'RGB-D','accelerated':'RGB-D'} if early else {'truth':'simulation_GT','predicted':'RGB-D'}
    assert meta['mask']==(masks if visual else 'simulation_GT') and meta['mode']=='lift8'
    rows=meta['rows']
    assert len(rows)==40 and len(set(r['seed'] for r in rows))==40
    planned=list(csv.DictReader((data/'planned.csv').open()))
    assert len({int(r['seed']) for r in rows+planned})==440
    assert Counter(r['sku'] for r in rows)==Counter({r['sku']:5 for r in planned})
    assert log[-1].split()==['finished',sha(out/'results.json')]
    results=json.loads((out/'results.json').read_bytes())
    conditions=['baseline','combined'] if comparison else ['matched','centered']
    if visual:conditions=['truth','predicted']
    if early:conditions=['standard','accelerated']
    assert set(results)==set(conditions)==set(meta['conditions'])
    for condition,records in results.items():
        assert len(records)==40 and sha(out/condition/'lift.npy')==meta['lift']
        counts={}
        failed=Counter()
        scores=[]
        motion=[]
        for i,(job,r) in enumerate(zip(rows,records)):
            d=out/condition/'lift8'/f'{i:03}'
            assert job['id']==r['id']==i and job['seed']==r['seed'] and job['sku']==r['sku']
            assert r['hashes']=={p.name:sha(p) for p in d.iterdir() if p.is_file()}
            station=json.loads((d/'station.json').read_bytes())
            assert station['job']==job and station['errors']==r['station_error']
            result=json.loads((d/'result.json').read_bytes())
            if early or condition=='predicted':
                values=mask_metrics(d,result.get('reason'))
                assert len(values)==r['mask_steps'] and values.count(0)==r['mask_misses']
                scores.extend(values)
            elif condition=='truth':
                assert not (d/'mask_audit.jsonl').exists()
            assert result['passed'] is r['handoff'] and result.get('reason')==r['reason']
            aligned=np.linalg.norm(json.loads((d/'alignment.json').read_bytes())['delta_m'])<.014
            with np.load(d/'movie.npz') as z:
                h=z['held'][86:]
                clear=h & (z['clearance'][86:]>=.017)
                for signal,k in ((h,'held6'),(clear,'clear17mm6')):
                    six=any(signal[j:j+6].all() for j in range(len(signal)-5))
                    assert six is r[k]
                if not aligned:
                    assert len(h)==0 and r['reason']=='relative station outside 14 mm'
                if r['handoff']:
                    assert len(clear)>=6 and clear[-6:].all()
                    assert json.loads((d/'start.json').read_bytes())['actor']==job['actor']
            if not r['handoff']:
                failed[r['reason']]+=1
            elif early:
                motion.append(witness(d,condition))
            counts.setdefault(job['sku'],np.zeros(5,dtype=int))[:] += [1,aligned,r['held6'],r['clear17mm6'],r['handoff']]
        print(condition,sum(counts.values()),failed)
        if motion:
            print('speed, acceleration, sent acceleration, final clearance mm, lift frame',
                  np.min(motion,axis=0),np.max(motion,axis=0))
        if scores:print('mask queries, misses, mean, min',len(scores),scores.count(0),np.mean(scores),min(scores))
        for sku,nums in counts.items():
            print(sku,*nums)
    if comparison:
        transitions=Counter()
        for a,b in zip(*(results[k] for k in conditions),strict=True):
            assert a['station_error']==b['station_error']
            x,y=[out/c/'lift8'/f"{a['id']:03}" for c in conditions]
            for name in ('station.json','alignment.json'):
                assert sha(x/name)==sha(y/name)
            with np.load(x/'movie.npz') as first,np.load(y/'movie.npz') as second:
                h=np.flatnonzero(first['held'][86:])
                end=87+int(h[0]) if len(h) else len(first['held'])
                if visual:
                    end=86
                    assert min(len(first['held']),len(second['held']))>=end
                if early and a['held6'] and b['held6']:
                    traces=[[json.loads(line) for line in (d/'trace.jsonl').read_text().splitlines()] for d in (x,y)]
                    indices=[next((i for i,r in enumerate(tr) if r['attached']),None) for tr in traces]
                    assert indices[0]==indices[1]
                    i=indices[0]
                    assert traces[0][:i]==traces[1][:i]
                    if i is not None:
                        assert i>0
                        for k,tr in enumerate(traces):
                            lift=np.load(out/conditions[k]/'lift.npy')
                            np.testing.assert_allclose(np.subtract(tr[i]['limited'],tr[i-1]['limited']),lift[k],rtol=0,atol=1e-6)
                assert end>=86
                for key in ('state','action','held','clearance'):
                    np.testing.assert_array_equal(first[key][:end],second[key][:end])
            transitions[a['handoff'],b['handoff']]+=1
        print(' -> '.join(conditions),transitions)
        return
    bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
    for a,b in zip(results['matched'],results['centered']):
        np.testing.assert_allclose(np.subtract(a['station_error'],b['station_error']),bias,atol=1e-12,rtol=0)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--visual',action='store_true')
    parser.add_argument('--early',action='store_true')
    args=parser.parse_args()
    audit(Path.cwd(),args.compare,args.visual,args.early)
