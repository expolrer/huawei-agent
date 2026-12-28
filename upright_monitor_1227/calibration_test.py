"""One additional paired reverse validation of the first update after calibration."""
from assessment import dispatch,read,check,D,root,save,sha,fcntl,time,collections
def run_once():
 model='turn88_ppo2'
 dual=root/model/'dual'
 parent=read(dual.parent/'parent.json')['updates']
 step=parent+9
 while True:
  check(model)
  if (dual/'state.json').stat().st_mtime<time.time()-1800:raise RuntimeError('trainer stalled')
  if (D/f'panel{parent+1:06}.json').is_file() and read(dual/'state.json')['updates']>=step:break
  if time.monotonic()-START>10800:raise RuntimeError('initial panel incomplete')
  time.sleep(15)
 dispatch(model,step,[3])
 def rows(n):
  entries=[read(D/f'{model}_u{n:06}_k3_p{i}'/'done.json') for i in range(2)]
  for rec in entries:assert rec['job']['sha']==sha(dual/f'u{n:06}.pt')
  values=sum([q['rows'] for q in entries],[])
  assert len({x['sku'] for x in values})==36
  return values
 a=rows(parent+1);b=rows(step)
 assert all((x['seed'],x['sku'],x['angle_before'])==(y['seed'],y['sku'],y['angle_before']) for x,y in zip(a,b))
 score=dict(step=step,reference=parent+1,ok=sum(x['success'] for x in b),grip=sum(x['grip'] for x in b),n=len(b),
        gain=[x['sku'] for x,y in zip(a,b) if y['success'] and not x['success']],loss=[x['sku'] for x,y in zip(a,b) if x['success'] and not y['success']],
        fail=dict(collections.Counter(x['failure'] for x in b if not x['success']).most_common()))
 save(D/'calibration_panel.json',score)
 print('PAIRED_REVERSE',score,flush=True)
if __name__=='__main__':
 START=time.monotonic()
 with (D/'calcheck.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  run_once()