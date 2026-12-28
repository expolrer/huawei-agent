"""Independent, read-only paired validation of frozen PPO checkpoints on the 4090."""
from policy import Actor,Value,tinput,spec,K
assert card==2 and N==18 and mode=='support'
job=json.loads((run/'job.json').read_text())
step=job['step']
parent=home/'split88_1226'
p=parent/'dual'/f'u{step:06}.pt'
st=json.loads((parent/'dual/state.json').read_text())
assert sha(p)==job['sha'] and step<=st['updates']
for fn,d in st['sources'].items():
 if fn=='scene':assert sha(source)==d
 elif fn not in ('train.py','sim88.py','ppo.py'):assert sha(here/fn)==d
assert sha(here/'sim88.py')==json.loads((parent/'inherited.json').read_text())['sources']['sim88.py']
abort=run/'abort'
def check_log():
 txt=(run/'kit.log').read_text(errors='ignore')
 if (parent/'pause4090').exists() or (run/'stop').exists():raise RuntimeError('stopped')
 for k in ['[Error]','will miss interactions','buffer overflow','out of memory','CUDA error']:
  if k in txt:raise RuntimeError(k)
for fn in ('geometry.py','physics.py'):
 exec(compile((here/fn).read_text(),str(here/fn),'exec'),globals())
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
ck=torch.load(p,map_location='cpu',weights_only=True)
assert ck['stage']==sha(source) and ck['updates']==step
actor=Actor().cuda().eval();critic=Value().cuda().eval()
actor.load_state_dict(ck['actor']);critic.load_state_dict(ck['critic'])
begin=time.monotonic()
rows=[];folders=[];check_log()
for b in range(5):
 for part in range(2):
  ks=list(range(18*part,18*(part+1)))
  seeds=[9913040+100*b+k for k in ks]
  torch.manual_seed(6872000+step*17+part*6+b)
  folder=f'eval_{step:06}_{b}_2_half{part}'
  rr,_=rollout(ks,seeds,actor,critic,run/folder,test=True,keep=True)
  assert len(rr)==18 and [r['seed'] for r in rr]==seeds
  check_log();rows.extend(rr);folders.append(folder)
  dump(run/'trials.json',rows)
 if step%20 and any(not r['success'] for r in rows):break
assert sorted(r['sku'] for r in rows)==sorted(list(range(36))*(b+1))
score=dict(updates=step,from_sha=job['sha'],samples=len(rows),decisions=sum(r['decisions'] for r in rows),success=sum(r['success'] for r in rows),gripped=sum(r['grip'] for r in rows),passed=[r['sku'] for r in rows if r['success']],failures=dict(collections.Counter(r['failure'] for r in rows if r['failure'])),elapsed=time.monotonic()-begin,folders=folders,trials_per_sku=b+1,full_five=[k for k in range(36) if sum(r['success'] for r in rows if r['sku']==k)==5])
dump(run/'failures.json',[r for r in rows if not r['success']])
dump(run/'score.json',score)
print('FROZEN_FINISHED',step,score['success'],score['samples'],flush=True)
