"""Resume the precommitted c05 collection on the 4090, validating with the original implementation."""
from pathlib import Path as P
import os,sys,time,json,subprocess,fcntl,shutil
from lease import lease,env,guard,ready,base,busy
where=base.parent/'pick36_1226'
os.chdir(where);sys.path.insert(0,str(where))
import corpus05 as c
import reject_start05 as rejection
from corpus05 import read,sha,publish
assert __debug__
locks=[]
for name in ['corpus05','plan','audit','collector_0','collector_1']:
 f=open(name+'.lock','a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
c.guard()
assert sha('corpus05/plan.json')=='e8f0bebc89216c549897cc9924d416e1830060142c7868d306685865aff321c4'
assert sha('corpus05.py')=='b024b90789e99ecc1102919250c4bb9ebd0d7a61defd1203253d6c2fbf3dea1a'
assert sha(base/'dex4090.py')=='13a9f953a9f239faf80a012eab70ff41c9b2ba38aed6155a3cb8ff21f057c9ac'
assert not (base.parent/'PAUSE').exists() and not P('PAUSE').exists()
guard()
plan=read('corpus05/plan.json')
assert plan['sha']==sha('corpus05.py') and plan['pins']==c.pins
assert plan['wide']==sha('wide04/attempts.json') and 'WIDE_FINISHED' in P('wide04.log').read_text()
rows=read('wide04/attempts.json')
assert len(rows)==360 and all(r['ok'] for r in rows)
assert sorted((r['scale'],r['id']) for r in rows)==[(s,k) for s in (1,2) for k in range(180)]
groups=c.dataset()
assert plan['jobs']==c.jobs(groups,False)
for i in [0,1]:assert read(f'd04_{i}/done_wide04.json')==c.wide.plan(i)
sim=P('sim_4090.py')
content=P('sim88.py').read_text().replace('assert card==1','assert card==2').replace("'5080' in torch.cuda.get_device_name(0)","'4090' in torch.cuda.get_device_name(0)")
compile(content,str(sim),'exec')
if not sim.exists():sim.write_text(content)
assert sim.read_text()==content
meta=P('corpus05/migration4090.json')
if not meta.exists():publish(meta,dict(plan=sha('corpus05/plan.json'),origin=sha('sim88.py'),worker=sha(sim),scheduler=sha(__file__),gpu=env()['CUDA_VISIBLE_DEVICES']))
assert read(meta)['worker']==sha(sim)
original_verify=c.verify
def verify(path,job,group):
 if any(row['frames']==0 for row in read(path)['rows']):
  rows=rejection.verify(path,job,group)
  assert any(not row['ok'] and row['count']==0 for row in rows)
  return rows
 return original_verify(path,job,group)
c.verify=verify
print('QA_RECOVERY',sha(__file__),sha(rejection.__file__),flush=True)
# Validate a saved prefix before requesting GPU2. Never redo a completed group.
for i,job in enumerate(plan['jobs']):
 w=P(f'c05_{i}')
 done=w/'done_corpus05.json'
 if not done.exists():continue
 prior=read(done)
 assert prior==dict(job,groups=job['groups'][:len(prior['groups'])])
 for n,g in enumerate(prior['groups']):
  report=w/('corpus05_%03d'%n)/'results.json'
  mark=report.parent/'checked.json'
  rows=verify(report,prior,g)
  if mark.exists():assert read(mark)==rows
  else:publish(mark,rows)
 print('PREFIX_VERIFIED',i,len(prior['groups']),flush=True)
def slice_run(prefix,i,job,limit):
 w=P(f'{prefix}_{i}');w.mkdir(exist_ok=True)
 done=w/('done_'+job['tag']+'.json')
 if done.exists():
  prior=read(done)
  if prior==job:raise RuntimeError('missing receipt for completed job')
  assert prior['groups']==job['groups'][:len(prior['groups'])]
  done.rename(w/('prefix_%d_%d.json'%(len(prior['groups']),time.time_ns())))
 if (w/'job.json').exists():
  prior=read(w/'job.json')
  assert prior['groups']==job['groups'][:len(prior['groups'])]
  (w/'job.json').rename(w/('incomplete_%d.json'%time.time_ns()))
 with lease(w.name,8400) as (mutex,a):
  c.guard();guard()
  for fn in ['pid','kit.log','pose2.json']:
   if (w/fn).exists():(w/fn).rename(w/(fn+'.'+str(time.time_ns())))
  with open(w/'kit.log','wb') as log:
   p=subprocess.Popen(['nice','-n','7',sys.executable,'-Bu',str(sim), '8','pick',str(w),str(i)],stdout=log,stderr=subprocess.STDOUT,env=env(),pass_fds=(mutex.fileno(),locks[3+i].fileno()))
   (w/'pid').write_text(str(p.pid))
   for _ in range(320):
    assert p.poll() is None,(w,p.returncode)
    if 'PICK_READY' in (w/'kit.log').read_text(errors='ignore'):break
    time.sleep(2)
   else:
    (w/'stop').touch();raise RuntimeError('timeout starting '+str(w))
   pose=read(w/'pose2.json')
   assert pose['card']==2 and pose['N']==8 and pose['stage']==c.stage and '4090' in pose['gpu']
   ready(a);c.guard()
   task=dict(job,groups=job['groups'][:limit])
   publish(w/'job.json',task)
   print('DISPATCH',w,p.pid,limit,flush=True)
   assert p.wait()==0 and read(done)==task
  text=(w/'kit.log').read_text(errors='ignore')
  assert not any(x in text for x in ['[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'])
  for n,g in enumerate(task['groups']):
   report=w/(task['tag']+'_%03d'%n)/'results.json'
   mark=report.parent/'checked.json'
   if not mark.exists():publish(mark,c.verify(report,task,g))
  print('SAVED',w,limit,flush=True)
def run(tasks,prefix):
 # First 3 and 2 groups are the exact replay prefixes.
 limits=[3,8,14,20,25] if prefix=='c05' else [3]
 for limit in limits:
  for i,job in enumerate(tasks):
   n=min(limit,len(job['groups']))
   if not busy():n=len(job['groups'])
   w=P(f'{prefix}_{i}')
   if all((w/(job['tag']+'_%03d'%k)/'checked.json').exists() for k in range(n)) and (w/('done_'+job['tag']+'.json')).exists():continue
   slice_run(prefix,i,job,n)
 if (c.out/(prefix+'_attempts.json')).exists():
  return all(r['ok'] for r in read(c.out/(prefix+'_attempts.json'))) and (prefix!='r05' or not any(v['different'] for v in read(c.out/'exact.json')))
 return c.audit(tasks,prefix)
print('MIGRATED',len(groups)*8,sha('corpus05/plan.json'),flush=True)
if run(plan['jobs'],'c05'):
 replay=c.jobs(groups,True)
 if not (c.out/'replay.json').exists():publish(c.out/'replay.json',replay)
 assert replay==read(c.out/'replay.json')
 ok=run(replay,'r05')
 publish(c.out/'review.json',dict(exact=ok,training_authorized=False,hashes={k:sha(c.out/k) for k in ('plan.json','replay.json','c05_attempts.json','r05_attempts.json','exact.json','migration4090.json')}))
 print('REVIEW',ok,flush=True)
else:print('BLOCKED_COLLECTION',flush=True)
