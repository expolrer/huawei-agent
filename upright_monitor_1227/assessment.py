"""Validation worker for the PPO trainer. No feedback from set-aside cases to PPO."""
from panel import *
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
def dispatch(model,step,cases):
 def work(part):
  for kind in cases:
   check(model)
   evaluate(model,step,kind,part)
   print('VAL_PART',step,kind,part,time.ctime(),flush=True)
 with ThreadPoolExecutor(max_workers=2) as ex:
  tasks=[ex.submit(work,i) for i in (0,1)]
  for t in tasks:t.result()
def full(model,step):
 bucket=[]
 for kind in (5,6,7,8,9):
  for i in range(2):
   f=D/f'{model}_u{step:06}_k{kind}_p{i}'/'done.json'
   if not f.exists():return None
   obj=read(f)
   assert obj['job']['sha']==sha(root/model/'dual'/f'u{step:06}.pt')
   bucket.extend(obj['rows'])
 assert len(bucket)==len(set(r['seed'] for r in bucket))==180
 assert len(set((r['sku'],r['kind']) for r in bucket))==180
 for row in bucket:assert row['mode']=='holdout'
 per={k:sum(r['success'] for r in bucket if r['sku']==k) for k in range(36)}
 rates={k:sum(r['success'] for r in bucket if r['kind']==k) for k in range(5)}
 info=dict(model=model,step=step,time=time.ctime(),success=sum(per.values()),by_kind=rates,by_sku=per,all5=[k for k in per if per[k]==5],n=180,sha=sha(root/model/'dual'/f'u{step:06}.pt'),failures=dict(collections.Counter(x['failure'] for x in bucket if not x['success'])))
 save(D/f'panel{step:06}.json',info);save(D/'last_panel.json',info)
 print('FINAL180',step,info['success'],len(info['all5']),time.ctime(),flush=True)
 return info
def train_and_validate():
 model='turn88_ppo2';train=root/model/'dual'
 while not (root/model/'parent.json').exists():
  check(model);time.sleep(8)
 initial=read(root/model/'parent.json')['updates']
 if (D/'last_panel.json').exists():step=read(D/'last_panel.json')['step']+32
 else:step=initial+1
 while True:
  check(model)
  if any((train/a).exists() for a in ('pause_after_batch','stop')):return
  available=read(train/'state.json')['updates']
  if step>available:
   save(D/'validation_status.json',dict(state='await_checkpoint',target=step,updated=available,at=time.ctime()))
   if time.time()-(train/'state.json').stat().st_mtime>1800:raise RuntimeError('checkpoint has not advanced in 30 minutes')
   time.sleep(12);continue
  if (root/model/'parent.json').exists() and step>initial+1 and step+32<=available:step=available
  kinds=[3,5,6,7,8,9] if step==initial+1 else [5,6,7,8,9]
  save(D/'validation_status.json',dict(state='validating',target=step,at=time.ctime()))
  for kind in kinds:
   check(model)
   dispatch(model,step,[kind])
  results=full(model,step)
  assert results
  step+=32
if __name__=='__main__':
 with (D/'val.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  train_and_validate()
