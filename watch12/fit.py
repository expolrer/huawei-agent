"""One 4090 training process, resumable at each epoch. No samples until original QA is verified."""
from protocol import BASE,PICK,QA,P,check,plan,read,save,sha,now
from dex_net import DepthDiT,atomic_save,cosine_schedule,pack,encode,make_policy,ACTION_HORIZON as H
import math,os,sys,time,numpy as np,torch,fcntl
from collections import defaultdict
def chunks(y,q):
 ix=np.arange(len(y))[:,None]+np.arange(H)
 valid=ix<len(y)
 a=y[ix.clip(max=len(y)-1)].copy();a[:,:,:7]-=q[:,None,:7]
 return a,valid
def dataset(rows,auth):
 by=defaultdict(list)
 for r in rows:by[r['folder']].append(r)
 # One contiguous allocation. Load each original archive once and retain the selected target lanes.
 counts={v['id']:v['count'] for v in read(QA/'c05_attempts.json')}
 total=sum(counts[r['id']] for r in rows)
 vision=torch.empty(total,4,72,96,dtype=torch.int16)
 pos=0;qs=[];ys=[];ms=[]
 for key,entries in by.items():
  check()
  p=QA/key/'motion.npz';assert sha(p)==auth['motion'][key]
  with np.load(p,allow_pickle=False) as inp:
   ix=[r['env'] for r in entries]
   q=inp['state'][:,ix,:8].astype('f');y=inp['action'][:,ix].astype('f')
   assert all(inp['seed'][r['env']]==r['seed'] and inp['sku'][r['env']]==r['sku'] and counts[r['id']]==len(q) for r in entries)
   imgs=inp['obs']
   for n,env in enumerate(ix):
    vision[pos:pos+len(q)].copy_(torch.from_numpy(pack(imgs[:,env])))
    a,m=chunks(y[:,n],q[:,n]);qs.append(q[:,n]);ys.append(a);ms.append(m);pos+=len(q)
   del imgs
 assert pos==total
 return (vision,)+tuple(torch.from_numpy(np.concatenate(l)) for l in (qs,ys,ms))
def stats_from(data):
 _,q,a,m=data
 act=a[m]
 return [q.mean(0),q.std(0).clamp_min(.001),act.mean(0),act.std(0).clamp_min(.0005)]
def epoch(net,data,stats,alpha,epoch_no,opt=None,batch=128):
 train=opt is not None;net.train(train)
 dev=alpha.device;sm,ss,am,sd=stats
 gen=torch.Generator(device=dev).manual_seed(88000+epoch_no)
 n=len(data[0]);idx=torch.randperm(n,generator=torch.Generator().manual_seed(88000+epoch_no)) if train else torch.arange(n)
 tot=torch.zeros(2,dtype=torch.float64,device=dev)
 with torch.set_grad_enabled(train):
  for it,k in enumerate(idx.split(batch)):
   if it%80==0:check()
   vis,q,a,m=[torch.index_select(v,0,k).to(dev,non_blocking=True) for v in data]
   h,w=encode(vis)
   t=torch.randint(100,(len(k),),device=dev,generator=gen)
   eps=torch.randn(a.shape,device=dev,generator=gen)
   c=alpha[t,None,None]
   noisy=c.sqrt()*((a-am)/sd)+(1-c).sqrt()*eps
   z=torch.where(m[:,:,None],noisy,eps)
   with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
    pred=net(z,t,h,w,(q-sm)/ss)
   err=((pred.float()-eps).square().mean(-1)*m).sum();cnt=m.sum()
   tot+=torch.stack([err.detach(),cnt])
   if train:
    opt.zero_grad(set_to_none=True);(err/cnt).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
 score=(tot[0]/tot[1]).item()
 if not math.isfinite(score):raise FloatingPointError('Nonfinite score')
 return score
def smoke():
 torch.set_num_threads(1)
 with np.load(PICK/'d04_0/wide04_000/motion.npz',allow_pickle=False) as f:
  eye=f['obs'][:3,0];q=f['state'][:,0,:8].astype('f');a,m=chunks(f['action'][:,0].astype('f'),q)
 data=tuple(torch.from_numpy(x) for x in (pack(eye),q[:3],a[:3],m[:3]))
 st=stats_from(data);net=DepthDiT();alpha=cosine_schedule('cpu')
 loss=epoch(net,data,st,alpha,0)
 # Backward on synthetic input only. No optimizer step or output checkpoint.
 net(torch.randn(2,16,8),torch.tensor([1,2]),torch.rand(2,4,72,96),torch.rand(2,3,72,96),torch.randn(2,8)).square().mean().backward()
 fn=make_policy(dict(model=net.state_dict(),stats=st),'cpu')
 out=fn(eye,q[:3]);assert out.shape==(3,16,8)
 print('CPU_SMOKE_OK',out.shape,loss)
def run():
 check();des=plan();data_ref=BASE/'qualified.json';auth=read(data_ref)
 assert auth['design']==sha(BASE/'design.json') and auth['review']==sha(QA/'review.json') and auth['verified']==400 and auth['replayed']==40 and read(QA/'review.json')['exact']
 assert os.environ['CARD']=='2' and torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
 torch.set_num_threads(2);torch.manual_seed(88);dev=torch.device('cuda:0')
 dest=BASE/'model';dest.mkdir(exist_ok=True)
 train,val=(dataset(des[k],auth) for k in ('fit','val'))
 stats=stats_from(train);ss=[x.to(dev) for x in stats]
 contract=dict(qualified=sha(data_ref),design=auth['design'],fit=sha(BASE/'fit.py'),adapter=sha(BASE/'dex_net.py'),architecture=sha(BASE/'source_dit.py'))
 net=DepthDiT().to(dev);alpha=cosine_schedule(dev)
 opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01)
 last=dest/'last.pt';best=dest/'best.pt';start=1;minimum=float('inf')
 if last.exists():
  ck=torch.load(last,map_location='cpu',weights_only=True);assert ck['contract']==contract
  net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
  start=ck['epoch']+1;minimum=ck['best']
  if ck['val']==minimum:atomic_save({k:v for k,v in ck.items() if k!='optimizer'},best)
 print('FIT_READY',len(train[0]),len(val[0]),start,flush=True)
 for e in range(start,des['epochs']+1):
  check();t=time.monotonic()
  for g in opt.param_groups:g['lr']=2e-4*min(1.,e/4)*(.1+.9*(1+math.cos(math.pi*e/des['epochs']))/2)
  loss=epoch(net,train,ss,alpha,e,opt);score=epoch(net,val,ss,alpha,0)
  state=dict(contract=contract,epoch=e,train=loss,val=score,best=min(minimum,score),at=now(),seconds=time.monotonic()-t)
  ck=dict(**state,stats=stats,model=net.state_dict())
  atomic_save(dict(**ck,optimizer=opt.state_dict()),last)
  if score<=minimum:minimum=score;atomic_save(ck,best)
  save(dest/f'epoch{e:03}.json',state);save(dest/'progress.json',state)
  print('EPOCH',e,loss,score,minimum,state['seconds'],flush=True)
 chosen=torch.load(best,map_location='cpu',weights_only=True)
 assert chosen['contract']==contract and chosen['val']==minimum and sha(data_ref)==contract['qualified']
 save(dest/'finished.json',dict(contract=contract,epoch=chosen['epoch'],sha=sha(best),trained=des['epochs'],val=minimum,when=now()))
if __name__=='__main__':
 if '--smoke' in sys.argv:smoke()
 else:
  lock=open(BASE/'fit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  run()
