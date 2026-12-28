import fcntl,sys,os,shutil,json,subprocess as sp,concurrent.futures as cf,time,hashlib
from pathlib import Path
import audit88
here=Path(__file__).resolve().parent
root=here.parent
os.chdir(root)
out=root/'front400_v2'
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
state('wait for liftD')
lock=open(root/'collect.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
assert (root/'liftD/finished').exists() and len(json.loads((root/'liftD/grid.json').read_bytes()))==36
assert digest(root/'planned.csv')=='6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68'
plan=out/'planned.csv'
if not plan.exists():shutil.copyfile(root/'planned.csv',plan)
assert digest(plan)==digest(root/'planned.csv')
rows,skus,splits=audit88.plan(plan.read_bytes())
assert len(set(r['seed'] for r in rows))==400 and splits==dict(train=320,val=40,test=40)
ids=audit88.sample(rows)
pilots=ids[::5]
assert len({rows[i]['sku'] for i in pilots})==8 and len(set(ids))==40
for i in pilots:
    r=rows[i]
    j=(int(r['level'])-2)*12+int(r['column'])-1
    case=root/'liftD'/f'{j:02d}'
    assert (case/'pass.json').exists(),r
    assert json.loads((case/'pass.json').read_bytes())['actor']==r['actor']
write('selection.json',dict(pilots=pilots,replays=ids))
for stage in ('accepted','replay','deployment','logs','train','cache','tmp'):
    (out/stage).mkdir(exist_ok=True)
trainpy=Path.home()/'miniconda3/envs/env_lerobot/bin/python'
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
def import_unaffected():
    old=root/'front400_v1'
    assert digest(old/'planned.csv')==digest(plan)
    assert all(json.loads((root/f'seat_probe01_{i}/accepted/{i}/result.json').read_bytes())['passed'] for i in (254,259,287))
    prior=root/'code.oKehsEpM'
    for line in (prior/'code.sha256').read_text().splitlines():
        expected,name=line.split()
        if name in ('pipeline88.py','deploy88.py'):continue
        raw=(here/name).read_bytes().replace(b'\r\n',b'\n')
        if name=='demo88.py':
            raw=raw.replace(b'    from seat88 import seat\n    seat(job,root,shelf,rot,products,refs,bottom,pilot.row_actor_name,sapien.Pose)\n',b'')
        assert digest(prior/name)==expected and raw==(prior/name).read_bytes().replace(b'\r\n',b'\n'),name
    manifest={}
    for i,row in enumerate(rows):
        if row['sku']=='BlackCoffeeCan':continue
        src=old/'accepted'/f'{i:03}'
        dst=out/'accepted'/src.name
        rec=json.loads((src/'result.json').read_bytes())
        assert rec['passed'] and rec['id']==i and rec['seed']==int(row['seed']) and rec['actor']==row['actor']
        if not dst.exists():
            temp=Path(tempfile.mkdtemp(dir=out/'tmp'))
            for name in ('ep.npz','result.json','station.json','start.json'):
                shutil.copyfile(src/name,temp/name)
            temp.rename(dst)
        assert digest(dst/'ep.npz')==rec['sha256'] and digest(dst/'result.json')==digest(src/'result.json')
        manifest[i]=rec['sha256']
    assert len(manifest)==350
    write('unchanged_v1.json',manifest)

import tempfile
state('verify unchanged seven SKUs')
import_unaffected()
run('accepted',pilots)
run('replay',pilots)
order=sorted(range(400),key=lambda i:(i%50,i//50))
run('accepted',order)
run('replay',ids)
state('auditing')
report=audit88.audit(out)
assert report['passed'] and report['accepted']==400 and report['replayed']==40
state('training')
env=os.environ.copy()
env.pop('PYTHONPATH',None)
env.update(CUDA_VISIBLE_DEVICES='1,2',PYTHONNOUSERSITE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID')
for g in (1,2):available(g)
cmd=[trainpy,'-B','-m','torch.distributed.run','--standalone','--nproc_per_node=2',here/'train88.py',out,out/'train']
if (out/'train/last.pt').exists():cmd.append('--resume')
with (out/'train.log').open('ab') as f:
    sp.run(cmd,env=env,check=True,pass_fds=(lock.fileno(),queue.fileno()),stdout=f,stderr=sp.STDOUT)
assert (out/'train/best.pt').exists()
state('deployment')
tests=[i for i,r in enumerate(rows) if r['split']=='test']
run('deployment',tests)
results=[json.loads((out/'deployment'/f'{i:03}'/'result.json').read_bytes()) for i in tests]
write('deployment_summary.json',dict(ids=tests,results=results,passed=sum(r['passed'] for r in results),mask='simulation oracle',checkpoint=digest(out/'train/best.pt')))
state('finished')
