import fcntl,sys,os,shutil,json,subprocess as sp,concurrent.futures as cf,time,hashlib
from pathlib import Path
import audit88
here=Path(__file__).resolve().parent
root=here.parent
os.chdir(root)
source=root/'front400_v2'
previous=source/'phase_fix01'
out=source/'phase_fix02'
out.mkdir(exist_ok=True)
queue=open(out/'queue.lock','a')
fcntl.flock(queue,fcntl.LOCK_EX|fcntl.LOCK_NB)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,info):
    path=out/name
    path.with_suffix('.tmp').write_text(json.dumps(info,indent=2))
    path.with_suffix('.tmp').replace(path)
def state(stage):
    write('status.json',dict(stage=stage,code=str(here),pid=os.getpid(),time=time.time()))
    print(stage,flush=True)
state('waiting for original deployment')
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
prior=open(source/'queue.lock','a')
fcntl.flock(prior,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert json.loads((source/'status.json').read_bytes())['stage']=='finished'
assert len(list((source/'deployment').glob('*/result.json')))==40
prev_lock=open(previous/'queue.lock','r')
fcntl.flock(prev_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=root/'code.wT2lMffP'
for line in (old/'code.sha256').read_text().splitlines():
    expected,name=line.split()
    assert digest(old/name)==expected
    raw=(here/name).read_bytes()
    if name=='deploy88.py':
        raw=raw.replace(b"assert t['case']==key and t['info']['passed'] is True",b"assert t['info']['case']==key")
    assert raw==(old/name).read_bytes(),name
assert digest(source/'gate.json')=='61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033'
gate=json.loads((source/'gate.json').read_bytes())
assert gate['passed'] and gate['accepted']==400 and gate['replayed']==40
assert digest(source/'train/best.pt')=='b3fbf7f593989bd2e4292422c7b2c105d96ee07f4de5f6639ef66c610851fee7'
assert digest(source/'train/last.pt')=='4ef496ca28f842680b5998266b2017fe6315a0a295e63ebff7c90d2a9ad2ec01'
assert 'epoch=125/125' in (source/'train.log').read_text()
for path,h in gate['manifest'].items():
    assert digest(source/path)==h,path
for path in ('planned.csv','train/best.pt'):
    dest=out/path
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():shutil.copyfile(source/path,dest)
    assert digest(dest)==digest(source/path)
rows,_,_=audit88.plan((out/'planned.csv').read_bytes())
for stage in ('deployment','logs','cache','tmp'):
    (out/stage).mkdir(exist_ok=True)
os.environ.update(TMPDIR=str(out/'tmp'),TORCH_HOME=str(out/'cache'),CUDA_CACHE_PATH=str(out/'cache'))
def available(g):
    for _ in range(120):
        if not sp.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid','--format=csv,noheader']).strip():return
        time.sleep(15)
    raise RuntimeError('GPU busy '+str(g))
def one(g,i,mode):
    d=out/mode/f'{i:03}'
    result=d/'result.json'
    if result.exists():
        assert mode=='deployment' or json.loads(result.read_bytes())['passed']
        return
    assert not d.exists(),('incomplete; preserve for review',d)
    assert shutil.disk_usage(out).free>55*2**30
    available(g)
    script='deploy88.py' if mode=='deployment' else 'demo88.py'
    for attempt in range(2):
        log=out/'logs'/f'{mode}-{i:03}-{time.time_ns()}.log'
        print('start',mode,i,g,log.name,flush=True)
        with log.open('xb') as f:
            rc=sp.run([sys.executable,'-B',here/script,str(i),out,str(g),mode],stdout=f,stderr=sp.STDOUT,pass_fds=(lock.fileno(),queue.fileno()),timeout=900).returncode
        if rc==0 and result.exists():break
        err=log.read_text(errors='replace')[-3000:]
        if attempt or not any(k in err for k in ('InterruptedError','Temporary failure','Resource temporarily unavailable')):raise RuntimeError((i,err[-700:]))
        if d.exists():d.rename(out/'logs'/f'archived-{mode}-{i}-{time.time_ns()}')
        time.sleep(5)
    rec=json.loads(result.read_bytes())
    if mode=='accepted':
        audit88.episode(d/'ep.npz',rec['sha256'])
    if mode!='deployment':assert rec['passed'] and rec['id']==i
    print('done',mode,i,g,rec['passed'],flush=True)
def run(mode,seq):
    state(mode+' '+str(len(seq)))
    def worker(g):
        for i in seq:
            if 1+(i+i//50)%2==g:one(g,i,mode)
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(worker,[1,2]))
state('deployment')
tests=[i for i,r in enumerate(rows) if r['split']=='test']
def recover(d):
    import numpy as np
    i=int(d.name)
    assert i in tests
    job=json.loads((d/'station.json').read_bytes())['job']
    assert job['id']==i and job['seed']==int(rows[i]['seed']) and job['actor']==rows[i]['actor']
    if (d/'result.json').exists():
        rec=json.loads((d/'result.json').read_bytes())
        assert rec['passed'] is False and rec['id']==i and rec['reason']
        return rec
    log,=list((previous/'logs').glob(f'deployment-{i:03}-*.log'))
    assert log.read_text().strip().endswith("KeyError: 'case'")
    t,=json.loads((d/'vision/full_shelf_visual_readback.json').read_bytes())['trials']
    start=json.loads((d/'start.json').read_bytes())
    assert start['actor']==job['actor'] and t['case']==start['case'] and t['info']['passed'] is True
    with np.load(d/'movie.npz') as z:
        assert len(z['held'])==86+t['info']['steps'] and z['held'][-6:].all()
        assert (z['clearance'][-6:]>=.017).all()
    return t['info']
assert digest(previous/'train/best.pt')==digest(out/'train/best.pt')
assert digest(previous/'planned.csv')==digest(out/'planned.csv')
saved={}
for d in sorted((previous/'deployment').iterdir()):
    rec=recover(d)
    dst=out/'deployment'/d.name
    if not dst.exists():
        shutil.copytree(d,dst)
    if not (dst/'result.json').exists():
        (dst/'result.json').write_text(json.dumps(rec))
    assert json.loads((dst/'result.json').read_bytes())==rec
    saved[d.name]={str(p.relative_to(d)):digest(p) for p in d.rglob('*') if p.is_file()}
    assert all(digest(dst/p)==h for p,h in saved[d.name].items())
write('recovered.json',saved)
print('recovered',list(saved),flush=True)
run('deployment',tests)
results=[json.loads((out/'deployment'/f'{i:03}'/'result.json').read_bytes()) for i in tests]
write('deployment_summary.json',dict(ids=tests,results=results,passed=sum(r['passed'] for r in results),mask='simulation oracle',checkpoint=digest(out/'train/best.pt')))
state('finished')
