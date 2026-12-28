import fcntl,sys,os,shutil,json,subprocess as sp,concurrent.futures as cf,time,hashlib
from pathlib import Path
import audit88
here=Path(__file__).resolve().parent
root=here.parent
os.chdir(root)
source=root/'front400_v2'
out=source/'phase_fix01'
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
old=root/'code.OIO2oDj8'
for line in (old/'code.sha256').read_text().splitlines():
    expected,name=line.split()
    assert digest(old/name)==expected
    raw=(here/name).read_bytes()
    if name=='deploy88.py':
        raw=raw.replace(b'        # Match demo88.play at frame 86, after the guarded preparation.\n        cap.strict_preparation=False\n',b'')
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
run('deployment',tests)
results=[json.loads((out/'deployment'/f'{i:03}'/'result.json').read_bytes()) for i in tests]
write('deployment_summary.json',dict(ids=tests,results=results,passed=sum(r['passed'] for r in results),mask='simulation oracle',checkpoint=digest(out/'train/best.pt')))
state('finished')
