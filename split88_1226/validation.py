from pathlib import Path as P
from lease import base,lease,guard,env,ready
import os,fcntl,json,sys,time,subprocess,shutil,hashlib,traceback
os.chdir(base);old=base.parent/'depth88_v3';dst=base.parent/'eval4090_1226'
dst.mkdir(exist_ok=True)
out=dst/'evidence';out.mkdir(exist_ok=True)
def read(p):return json.loads(P(p).read_bytes())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def put(p,data):
 q=p.with_suffix('.writing')
 q.write_text(json.dumps(data,indent=1,allow_nan=False));q.replace(p)
mutex=open('validation.lock','a');fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
def copyto(folder,script):
 folder.mkdir(exist_ok=True)
 for f in 'sim88.py main88.py entry.py physics.py policy.py geometry.py timing.json camera.py broad_side96.py side_v02.py skill96_ref.py skill_path96_ref.py visual_shift.py'.split():
  if not (folder/f).exists():shutil.copy2(old/f,folder/f)
  assert sha(folder/f)==sha(old/f)
 if not (folder/'support.py').exists():shutil.copy2(script,folder/'support.py')
 assert sha(folder/'support.py')==sha(script)
def sim(folder,name,log,needle):
 with lease(name,11600) as (lock,start):
  guard()
  with open(log,'wb') as fh:
   p=subprocess.Popen(['nice','-n','8',sys.executable,'-Bu','sim88.py','18','support',name],cwd=folder,env=env(),stdout=fh,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
   print('PHYSICAL',p.pid,name,flush=True)
   while p.poll() is None:
    if 'POSE_PASS' in log.read_text(errors='replace'):
     ready(start);break
    time.sleep(3)
   code=p.wait()
  t=log.read_text(errors='replace')
  assert code==0 and needle in t and not any(e in t for e in ['[Error]','buffer overflow','will miss interactions','out of memory','CUDA error','Traceback (most recent call last)']),(name,code,t[-250:])
def probe(k):
 key,name,token=[('settle14e','settle_dev','STABILITY_DONE'),('seatexit01','seatexit_dev','SEATEXIT_DONE')][k]
 d=old.parent/('depth88_v3_'+key)
 if d.exists() and (d/'probe.log').exists() and token in (d/'probe.log').read_text(errors='ignore'):return
 with open(old/(key+'.lock'),'a') as lock:
  fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
  if d.exists():d=d.with_name(d.name+'_'+str(time.time_ns()))
  copyto(d,old/(key+'.py'))
  sim(d,name,d/'probe.log',token)
  print('PROBE_DONE',d,flush=True)
def pending():
 s=read('dual/state.json')
 first=32 if read(old/'dual/state.json')['eval_at']<32 else 36
 return [k for k in range(first,s['updates']+1,4) if not (out/f'eval{k:06}.json').exists()]
def evaluate(k):
 digest=read('inherited.json')['sha'] if k==32 else read(f'dual/report{k:06}.json')['sha']
 assert sha(f'dual/u{k:06}.pt')==digest
 folder=dst/f'run_{k:06}_{time.time_ns()}';folder.mkdir()
 put(folder/'job.json',dict(step=k,sha=digest,physical_gpu=2))
 sim(dst,folder.name,folder/'kit.log','FROZEN_FINISHED')
 score=read(folder/'score.json')
 assert score['from_sha']==digest and score['samples'] in [36,72,108,144,180]
 put(out/f'eval{k:06}.json',dict(score,folder=str(folder)))
 print('EVAL_DONE',k,score['success'],score['samples'],flush=True)
copyto(dst,base/'frozen4090.py')
while not P('dual/pid1').exists():
 guard();time.sleep(4)
for i in range(2):
 try:
  if i and pending():evaluate(pending()[0])
  probe(i)
 except Exception:traceback.print_exc()
while not P('pause4090').exists():
 q=pending()
 if q:evaluate(q[0])
 else:
  if P('dual/stop').exists() or P('dual/pause_after_batch').exists():break
  time.sleep(15)
