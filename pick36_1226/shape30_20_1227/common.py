from pathlib import Path
import json,sys,time,fcntl,hashlib,inspect,csv,os
from contextlib import ExitStack,contextmanager
D=Path(__file__).resolve().parent
P=D.parent; T=P/'terminal14'; WB=P.parent/'watch12'
sys.path.insert(0,str(T))
from terminal14 import guard,read,sha,publish,dev13,WORKER
SEEN=[2,8,10,14,15,24,33,34,35]
UNSEEN=sorted(set(range(36))-set(SEEN))
scene=read(P/'generalize36_1227_1322/plan.json')['contract']['scene']
def pause():
 for root in (D,P,WB):
  for k in ('PAUSE','stop','MIGRATING','BUILDING'):
   if (root/k).exists(): raise InterruptedError(str(root/k))
 dev13.lease.guard()
def put(path,obj):
 temp=path.with_suffix('.tmp'+str(os.getpid()))
 temp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False))
 temp.replace(path)
@contextmanager
def guarded():
 with ExitStack() as stack:
  locks=[]
  for f in [D/'process.lock',WB/'supervise.lock']+[P/(k+'.lock') for k in ('pack12','corpus05','plan','audit','collector_0','collector_1')]:
   lock=stack.enter_context(f.open('a+' if f.parent==D else 'r+'))
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
  pause()
  assert guard()['scene']==scene
  yield locks
def launch(d,job,locks):
 width=len(job['groups'][0])
 assert all(len(g)==width for g in job['groups']) and job['scene']==scene
 src=inspect.getsource(dev13.simulate).replace("'8','pick'","str(WIDTH),'pick'").replace("pose['N']==8","pose['N']==WIDTH").replace("8400","19000")
 ns=dict(vars(dev13),WIDTH=width)
 exec(src,ns)
 pause()
 d.mkdir()
 put(d/'request.json',job)
 ns['simulate'](d,job,locks)
 assert read(d/('done_'+job['tag']+'.json'))==job
 log=(d/'kit.log').read_text(errors='replace')
 assert 'POSE_PASS' in log and not any(s in log for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'))
def archive():
 m=read(WB/'qualified.json')['motion']
 out=[]
 for k,v in sorted(m.items()):
  p=P/'pack12'/k
  data=read(p/'results.json')
  assert data['sha']==v and data['stage']==scene
  for r in data['rows']:
   assert r['ok']
   if r['split']!='test':out.append(dict(r,origin=str(p),digest=v))
 assert all(sum(r['sku']==k for r in out)==10 for k in range(36))
 return out
