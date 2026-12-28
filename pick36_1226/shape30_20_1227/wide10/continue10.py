from pathlib import Path
Path('/proc/self/oom_score_adj').write_text('850')
from restore10 import *
from verify30 import verify
import traceback,shutil
handle=open(X/'queue10.lock','a')
fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
tasks=[]
for i in range(30):
 tasks.extend([(v+'%02d'%i,i,m) for v,m in ([('b','base'),('t','tune')] if i%2==0 else [('t','tune'),('b','base')])])
 if i<3:tasks.append(('zero%d'%i,i,'base'))
cases=sum([scenes(i) for i in range(30)],[])
assert len(set(r['seed'] for r in cases))==1080 and set(Counter(r['id'] for r in cases).values())=={10}
for i in range(108):
 assert sum(j['id']==i and j['fault']!='normal' for j in cases)==2
for p,v in [('schedule.json',tasks),('cases.json',cases)]:
 if (X/p).exists():assert read(X/p)==json.loads(json.dumps(v))
 else:put(X/p,v)
for q,(tag,i,m) in enumerate(tasks):
 proceed()
 if (X/(tag+'_delivery.json')).exists():continue
 for attempt in range(3):
  proceed()
  print(time.ctime(),'RUN',q,tag,m,'try',attempt,flush=True)
  path=X/(tag+'_R')
  if path.exists() and not (path/('done_'+tag+'_R.json')).exists():
   if (path/'stop').exists():raise InterruptedError('stop')
   path.rename(X/(tag+'_partial_'+str(time.time_ns())))
  if shutil.disk_usage(X).free<38*1024**3:raise RuntimeError('low disk')
  try:
   run(tag,i,'R',m)
   verify(tag)
   break
  except InterruptedError:raise
  except AssertionError:
   log=path/'kit.log'
   msg=log.read_text(errors='replace')if log.exists()else ''
   if (path/'job.json').exists() or 'POSE_PASS' in msg or 'PhysX error: PxgCudaDeviceMemoryAllocator failed to allocate memory' not in msg or attempt>=2:raise
   print("GPU preflight failed before any order, saving previous start and reinitializing",tag,flush=True)
   time.sleep(65)
  except Exception:
   traceback.print_exc()
   if attempt>=2:raise
   time.sleep(45)
 print(time.ctime(),'FINISH',tag,flush=True)
put(X/'DONE',dict(n=len(tasks),t=time.time()))