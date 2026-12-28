from policy import Actor,Value,tinput,spec,K
from ppo import optimizer,improve
import datetime,torch.distributed as dist
stamp=extra[0]
import shutil
rank=card
assert N==18 and rank in (0,1)
abort=run/f'abort_{stamp}'
def check_log():
 if abort.exists() or (run/'stop').exists():raise RuntimeError("Stop requested")
 q=(here/(run/f'log{card}').read_text().strip()).read_text(errors='ignore')
 for tok in ['[Error]','will miss interactions','buffer overflow','out of memory','CUDA error']:
  if tok in q:raise RuntimeError('invalid simulation: '+tok)
for fn in ('geometry.py','physics.py'):
 exec(compile((here/fn).read_text(),str(here/fn),'exec'),globals())
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(122688)
actor=Actor().cuda()
critic=Value().cuda()
opt=optimizer(actor,critic)
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
statefile=run/'state.json'
keys=['policy.py','timing.json','physics.py','geometry.py','side_v02.py','camera.py','ppo.py','train.py','entry.py','main88.py','sim88.py','broad_side96.py']
config_sha={f:sha(here/f) for f in keys}
config_sha['scene']=sha(source)
dist.init_process_group('gloo',init_method=(run/('join_'+stamp)).as_uri(),rank=rank,world_size=2,timeout=datetime.timedelta(minutes=35))
if rank==0 and not statefile.exists():
 bc=load(here/'bc.pt')
 dump(statefile,dict(updates=0,episodes=0,decisions=0,eval_at=-1,sha=sha(here/'bc.pt'),sources=config_sha,examples=bc['examples']))
def restore():
 st=json.loads(statefile.read_text())
 assert st['sources']==config_sha
 p=(run/st['checkpoint']) if st['updates'] else here/'bc.pt'
 assert sha(p)==st['sha']
 ck=load(p);actor.load_state_dict(ck['actor'])
 if st['updates']:critic.load_state_dict(ck['critic']);opt.load_state_dict(ck['opt'])
 else:critic.load_state_dict(ck['critic'])
 return st
def pause():
 x=torch.tensor([int((run/'pause_after_batch').exists())],dtype=torch.int32)
 dist.all_reduce(x)
 return x.item()>0
dist.barrier()
stat=restore()
print('DUAL_PPO',stat['updates'],card,stat['examples'],N,K,'START',flush=True)
while not pause():
 check_log()
 step=stat['updates'];begin=time.monotonic();started_wall=time.time()
 print('BEGIN_UTC_EPOCH',step,started_wall,flush=True)
 if shutil.disk_usage(run).free<35*(2**30):raise RuntimeError('low disk')
 test=False  # frozen evaluation consumes immutable checkpoints on physical GPU 2
 order=list(range(36)) if test else np.random.default_rng(8899270+step).permutation(36).tolist()
 ks=order[rank*N:(rank+1)*N]
 rows=[];metrics={};folders=[]
 # Same frozen policy for all independent trials. Any failed product rules out this version.
 for b in range(5 if test else 1):
  seeds=[9913040+100*b+k if test else 476100000+36*step+k for k in ks]
  torch.manual_seed(6872000+step*17+rank*6+b)
  folder=('eval' if test else 'train')+f'_{step:06}_{b}_{card}_{stamp}'
  folders.append(folder)
  out,buf=rollout(ks,seeds,actor,critic,run/folder,test=test,keep=True)
  check_log()
  rows.extend(out)
  if not test:
   assert buf is not None
   sample_s=time.monotonic()-begin
   metrics=improve(actor,critic,opt,buf)
   metrics.update(physical_gpu=card,rollout_s=sample_s,optimizer_and_wait_s=time.monotonic()-begin-sample_s)
  print('BATCH_DONE',folder,metrics,flush=True)
  if test:
   failures=torch.tensor([sum(not r['success'] for r in out)],dtype=torch.int32)
   dist.all_reduce(failures)
   if failures.item()>0 and step%20!=0:break
 data=[None,None]
 dist.all_gather_object(data,(rows,metrics,folders))
 if rank==0:
  allrows=data[0][0]+data[1][0]
  assert sorted(r['sku'] for r in allrows)==sorted(list(range(36))*len(folders))
  dec=sum(r['decisions'] for r in allrows)
  score=dict(updates=step+int(not test),from_sha=stat['sha'],samples=len(allrows),decisions=dec,success=sum(r['success'] for r in allrows),gripped=sum(r['grip'] for r in allrows),passed=[r['sku'] for r in allrows if r['success']],failures=dict(collections.Counter(r['failure'] for r in allrows if r['failure'])),elapsed=time.monotonic()-begin,metrics=[x[1] for x in data],folders=data[0][2]+data[1][2])
  complete=[r for r in allrows if r['stand_s']==1]
  if complete:score['views_complete']=np.mean([r['view_mean'] for r in complete],0).tolist()
  if test:
   stat['eval_at']=step
   score['full_five']=[k for k in range(36) if sum(r['success'] for r in allrows if r['sku']==k)==5]
   score['trials_per_sku']=len(folders)
   log('eval.jsonl',score)
   dump(run/f'eval{step:06}.json',score)
  else:
   assert dec==sum(q[1]['decisions'] for q in data)
   stat['updates']+=1;stat['episodes']+=2*N;stat['decisions']+=dec
   p=run/f'u{step+1:06}.pt'
   temp=p.with_suffix('.writing')
   torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),updates=step+1,stage=sha(source)),temp)
   temp.replace(p)
   stat.update(sha=sha(p),checkpoint=p.name)
   score.update(sha=stat['sha'],started_wall=started_wall,ended_wall=time.time())
   dump(run/f'report{step+1:06}.json',score)
   log('train.jsonl',score)
  dump(statefile,stat)
  print('COMMIT',score,flush=True)
 dist.barrier()
 stat=restore()
 print('LOADED',stat['updates'],stat['sha'],flush=True)
dist.destroy_process_group()
print('PAUSED',flush=True)
