"""Evaluate one round across all 36 first. Failures are retained, not resampled."""
from protocol import BASE,ROOT,SPLIT,P,sha,read,save,now,Counter
import sys,os,fcntl,shutil,subprocess,time
sys.path.insert(0,str(SPLIT))
import lease
src=(SPLIT/'lease.py').read_text()
body=src[src.index('@contextlib.contextmanager'):src.index('def ready(')]
old=body[body.index(" with open(base/'gpu2.lock'"):]
updated=body[:-len(old)]+''' while True:
  guard()
  with open(base/'gpu2.lock','a') as f:
   fcntl.flock(f,fcntl.LOCK_EX if busy() else fcntl.LOCK_SH)
   with open(base/'gpu2_start.lock','a') as a:
    fcntl.flock(a,fcntl.LOCK_EX)
    guard()
    if int(query('memory.free'))>=minimum:
     print('START',role,time.ctime(),query('name,memory.free'),flush=True)
     yield f,a
     print('RELEASE',role,time.ctime(),flush=True)
     return
  time.sleep(10)
'''
exec(compile(updated,'fair_gpu2_queue','exec'),vars(lease))
from lease import lease,env,ready,guard
from angles import dist,initial_seeds
def safe():
 guard()
 if any(p.exists() for p in [BASE/'PAUSE',BASE/'PAUSE_FALL',SPLIT/'dual/stop']):raise InterruptedError('paused')
def evaluate(n,allrounds=False):
 safe()
 sims=ROOT/'fall88_1227x9';sims.mkdir(exist_ok=True)
 ref=ROOT/'eval4090_1226'
 for fn in list(ref.glob('*.py'))+[ref/'timing.json']:
  if fn.name=='support.py':fn=BASE/fn.name
  if not (sims/fn.name).exists():shutil.copy2(fn,sims/fn.name)
  assert sha(fn)==sha(sims/fn.name)
 assert (sims/'support.py').exists()
 weight=SPLIT/'dual'/f'u{n:06}.pt';digest=sha(weight)
 assert read(SPLIT/'dual'/f'report{n:06}.json')['sha']==digest
 design=BASE/'falls.json'
 if not design.exists():save(design,initial_seeds())
 poses=read(design);assert len(poses)==5 and all(len(g)==36 for g in poses)
 dest=BASE/f'falls_{n:06}';dest.mkdir(exist_ok=True)
 rows=[]
 for j,g in enumerate(poses):
  safe()
  job=dict(sha=digest,step=n,round=j,trials=g,design=sha(design),script=sha(BASE/'support.py'),scenario='preplaced')
  complete=dest/f'batch{j}.json'
  if not complete.exists():
   log=lambda phase:save(BASE/'fall_status.json',dict(when=now(),phase=phase,update=n,round=j+1,prior=len(rows),folder=str(dest)))
   log('waiting_gpu2')
   with lease(f'fall{n}_{j}',9400) as (lock,a):
    safe();assert sha(weight)==digest
    run=dest/f'run{j}_{time.time_ns()}';run.mkdir();save(run/'job.json',job)
    path=run/'kit.log';log('simulating')
    with open(path,'wb') as out:
     proc=subprocess.Popen(['nice','-n','8',sys.executable,'-Bu','sim88.py','9','support',str(run)],cwd=sims,env=env(),stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),mutex.fileno()))
     while proc.poll() is None:
      if 'POSE_PASS' in path.read_text(errors='replace'):ready(a);break
      time.sleep(3)
     code=proc.wait()
    txt=path.read_text(errors='replace')
    assert code==0 and 'MULTI_FALL_DONE' in txt and not any(s in txt for s in ['[Error]','buffer overflow','will miss interactions','out of memory','CUDA error','Traceback (most recent call last)']),txt[-500:]
    rr=read(run/'trials.json')
    assert [r['seed'] for r in rr]==[v['seed'] for v in g] and [r['sku'] for r in rr]==list(range(36))
    save(complete,dict(job=job,run=str(run),rows=rr))
  rec=read(complete);assert rec['job']==job
  rows+=rec['rows']
  per={}
  for k in range(36):
   r=[v for v in rows if v['sku']==k];angles=[v['angle_after'] for v in r]
   gap=min([dist(x,y) for l,x in enumerate(angles) for y in angles[l+1:]] or [360])
   per[str(k)]=dict(success=sum(x['success'] for x in r),n=len(r),headings=angles,passed=len(r)==5 and all(x['success'] for x in r) and gap>=5)
  stat=dict(update=n,sha=digest,scenario='preplaced',tested=len(rows),success=sum(r['success'] for r in rows),
    stable_skus=sum(r['passed'] for r in per.values()),failures=dict(Counter(x['failure'] for x in rows if x['failure'])),per_sku=per,
    by_kind={str(k):[sum(x['success'] for x in rows if x['kind']==k),sum(x['kind']==k for x in rows)] for k in range(5)})
  save(dest/'score.json',stat)
  print('SCORE',n,stat['success'],len(rows),stat['failures'],flush=True)
  if not allrounds and stat['success']<len(rows):break
 save(BASE/'fall_status.json',dict(when=now(),phase='diagnosed' if len(rows)<180 else 'finished',folder=str(dest),**stat))
if __name__=='__main__':
 mutex=open(BASE/'fall.lock','a');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
 evaluate(int(sys.argv[1]),'--all' in sys.argv)
