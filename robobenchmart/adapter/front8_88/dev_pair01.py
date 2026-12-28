import concurrent.futures as cf
import csv, fcntl, hashlib, json, os, shutil, subprocess as sp, sys
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parent
data=root/'front400_v2'
out=data/'dev_pair01'
probe=sys.argv[1:]==['--probe']
resume=sys.argv[1:]==['--resume-chunks']
expand=sys.argv[1:]==['--remaining-val']
retrained=expand or sys.argv[1:]==['--retrained']
lift=retrained or sys.argv[1:]==['--lift']
if lift:
    out=data/('dev_retrained01' if retrained else 'dev_lift01')
    os.environ.update(DEV_DWELL='8',DEV_RESUME_CHUNKS='1')
chunks=resume or sys.argv[1:]==['--chunks']
if chunks:
    out=data/'dev_chunks01'
    os.environ['DEV_DWELL']='8'
if sys.argv[1:]==['--dwell']:
    assert (root/'probe_pair01.log').read_text().strip().endswith('finished')
    out=data/'dev_dwell01'
    os.environ['DEV_DWELL']='8'
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX if probe or chunks or lift else fcntl.LOCK_EX|fcntl.LOCK_NB)
if chunks:
    assert (root/'dev_dwell01.log').read_text().strip().endswith('finished')
if resume:
    prior=out
    out=data/'dev_chunks02'
    os.environ['DEV_RESUME_CHUNKS']='1'
    assert hashlib.sha256((root/'code.FNWfRbHb/dev_pair_worker.py').read_bytes()).hexdigest()=='e6c1ccefb59387613968df2d8ed0039ec4cb987fed69d84d5d5d08a1ff8c1753'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if retrained:
    line=(root/'train_dwell01.log').read_text().strip().splitlines()[-1]
    assert line.split()==['finished',sha(data/'train_dwell01/best.pt'),sha(data/'train_dwell01/last.pt')]
    os.environ['DEV_TRAIN_DWELL_SHA']=line.split()[1]
    if expand:
        assert (root/'dev_retrained01.log').read_text().strip().endswith('finished')
        assert sha(here/'dev_pair_worker.py')==sha(root/'code.ULUy69WT/dev_pair_worker.py')=='aed95d02833752c22d982694dcac69f4b8899c53b7daaa7b017fc2edafce5ce8'
        assert not (out/'validation.json').exists()
else:
    os.environ.pop('DEV_TRAIN_DWELL_SHA',None)
assert sha(data/'train/best.pt')=='b3fbf7f593989bd2e4292422c7b2c105d96ee07f4de5f6639ef66c610851fee7'
assert sha(data/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
assert sha(data/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
rows=list(csv.DictReader((data/'planned.csv').open()))
ids=list(range(40,400,50))
assert len({rows[i]['sku'] for i in ids if rows[i]['split']=='val'})==8
if expand:
    all_val=[i for i,r in enumerate(rows) if r['split']=='val']
    assert all_val==[base+j for base in ids for j in range(5)]
    assert len({rows[i]['seed'] for i in all_val})==40
    for mode in ('c16','lift8'):
        assert {p.name for p in (out/mode).iterdir()}=={f'{i:03}' for i in ids}
        for i in ids:
            folder=out/mode/f'{i:03}'
            assert isinstance(json.loads((folder/'result.json').read_bytes())['passed'],bool)
            assert json.loads((folder/'start.json').read_bytes())['actor']==rows[i]['actor']
            assert (folder/'movie.npz').stat().st_size>0
    ids=[i for i in all_val if i not in ids]
if probe:
    assert (root/'dev_pair01.log').read_text().strip().endswith('finished')
    modes=['probe115','probe123']
else:
    if lift:
        assert (root/'dev_chunks02.log').read_text().strip().endswith('finished')
    if not expand:out.mkdir()
    modes=['c12','c16'] if chunks else ['expert','policy']
    if lift:
        import numpy as np
        manifest=json.loads((data/'gate.json').read_bytes())['manifest']
        profiles=[]
        for i in range(0,400,50):
            assert rows[i]['split']=='train'
            path=data/'accepted'/f'{i:03}'/'ep.npz'
            assert sha(path)==manifest[str(path.relative_to(data))]
            with np.load(path) as z:
                a=z['action'][122:135]
                assert a.shape==(13,8) and (a[:,7]<0).all()
                profiles.append(a[1:,:7]-a[0,:7])
        delta=np.median(profiles,axis=0)
        assert np.isfinite(delta).all() and np.max(abs(delta))<.1
        if expand:
            np.testing.assert_array_equal(np.load(out/'lift.npy'),delta)
        else:
            np.save(out/'lift.npy',delta)
        print('train lift',sha(out/'lift.npy'),flush=True)
        modes=['c16','lift8'] if retrained else ['lift8','lift12']
    if not expand:
        for sub in ('cache','tmp'):(out/sub).mkdir()
if not expand:
    for sub in modes:(out/sub).mkdir()
os.environ.update(TMPDIR=str(out/'tmp'),XDG_CACHE_HOME=str(out/'cache'),CUDA_CACHE_PATH=str(out/'cache'))
def lane(g,mode):
    for i in ids:
        if resume:
            old=prior/mode/f'{i:03}'
            if old.exists():
                result=json.loads((old/'result.json').read_bytes())
                assert isinstance(result['passed'],bool)
                assert (old/'movie.npz').stat().st_size>0 and (old/'trace.jsonl').stat().st_size>0
                print('retained',mode,i,sha(old/'result.json'),sha(old/'movie.npz'),flush=True)
                continue
        assert not sp.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid','--format=csv,noheader']).strip()
        assert shutil.disk_usage(out).free>55*2**30
        with (out/f'{mode}-{i}.log').open('xb') as log:
            p=sp.Popen([sys.executable,'-B',here/'dev_pair_worker.py',str(i),data,str(g),mode],stdout=log,stderr=sp.STDOUT,pass_fds=(lock.fileno(),))
            print(mode,i,g,p.pid,flush=True)
            try:rc=p.wait(timeout=900)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
                raise
        assert rc==0
        print(mode,i,json.loads((out/mode/f'{i:03}'/'result.json').read_bytes()),flush=True)
with cf.ThreadPoolExecutor(2) as pool:
    list(pool.map(lane,[1,2],modes))
if expand:
    from validation_summary import summarize
    summary=summarize(out,rows,all_val)
    summary['checkpoint_sha256']=os.environ['DEV_TRAIN_DWELL_SHA']
    with (out/'validation.json').open('x') as stream:
        json.dump(summary,stream,allow_nan=False)
print('finished',flush=True)
