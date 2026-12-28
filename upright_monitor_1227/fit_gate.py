"""Use only the first measured head mask and depth. Labels are settled asset-axis headings from training, never evaluation."""
from pathlib import Path
import zipfile,json,sys,collections,time
import torch,numpy as np
D=Path(__file__).resolve().parent;src=D.parent/'turn88_ppo1'
sys.path.insert(0,str(src))
from branch import describe
torch.set_num_threads(2)
read=lambda p:json.loads(p.read_bytes())
def extract():
 data=[]
 h=[json.loads(s) for s in (src/'dual/train.jsonl').read_text().splitlines()]
 for rec in h:
  step=rec['updates']
  if step>276:break
  for rel in rec['folders']:
   f=src/'dual'/rel;rr=read(f/'trials.json')
   with zipfile.ZipFile(f/'policy_io.npz') as z,z.open('obs.npy') as fd:
    assert np.lib.format.read_magic(fd)==(1,0)
    shape,trans,dtype=np.lib.format.read_array_header_1_0(fd)
    assert tuple(shape[1:])==(len(rr),4,72,96) and not trans and dtype==np.uint16
    obs=np.frombuffer(fd.read(int(np.prod(shape[1:]))*2),dtype=dtype).reshape(shape[1:]).astype('f')
   desc=describe(torch.tensor(obs)).numpy()
   for e,r in enumerate(rr):
    assert e==r['env'] and r['mode']=='train' and r['seed']>=476100000
    if not r['decisions'] or abs(abs(r['heading'])-90)<35 or obs[e,1].sum()<32:continue
    data.append([step,r['sku'],r['seed'],abs(r['heading'])>90,r['mirrored'],r['p_reverse'],*desc[e]])
  if step%50==0:print('extracted',step,len(data),flush=True)
 data=np.asarray(data)
 assert len(np.unique(data[:,2]))==len(data)
 np.save(D/'descriptors.npy',data)
 return data
def rate(s,y):
 ispos=s>=.5
 return dict(n=len(y),reverse=int(y.sum()),true_pos=int((ispos&y).sum()),false_pos=int((ispos&~y).sum()),miss=int((~ispos&y).sum()))
def fit():
 data=np.load(D/'descriptors.npy') if (D/'descriptors.npy').exists() else extract()
 x=torch.tensor(data[:,6:],dtype=torch.float32);y=torch.tensor(data[:,3],dtype=torch.bool);up=data[:,0]
 tr=(up<=192);val=(up>192)&(up<=216);test=up>216
 mean=x[tr].mean(0);std=x[tr].std(0).clamp_min(.001)
 X=((x-mean)/std).clamp(-4.,4.)
 print('old',*[rate(torch.tensor(data[f,4]),y[f]) for f in [val,test]])
 torch.manual_seed(1798)
 ids=np.flatnonzero(tr)
 # Condense training set using only frozen training windows. Test window is never used to select settings.
 basis=X[ids[torch.randperm(len(ids))[:2048]]].double()
 dist=torch.cdist(X.double(),basis).square()
 opts=[]
 for s in [1.45,2.8,5.]:
  q=torch.exp(-dist*(.5/s**2))
  mat=q[tr];lhs=mat.T@mat
  rhs=mat.T@((y[tr].double()-.25))
  for lam in [.01,.1]:
   beta=torch.linalg.solve(lhs+torch.eye(len(lhs))*lam,rhs)
   pred=.25+q@beta
   for thresh in [.46,.58,.70,.82]:
    a=rate(pred[val]+.5-thresh,y[val])
    cost=a['miss']+4*a['false_pos']
    opts.append((cost,a['false_pos'],s,lam,thresh,beta,pred,a))
 best=min(opts,key=lambda t:t[:5])
 cost,_,s,lam,threshold,beta,pred,a=best
 stats=dict(rows=len(x),train=int(tr.sum()),valid=a,test=rate(pred[test]+.5-threshold,y[test]),oldtest=rate(torch.tensor(data[test,4]),y[test]),sigma=s,ridge=lam,cut=threshold,train_through=192,validate_through=216,test_through=276)
 print('selected',stats,flush=True)
 (D/'gate.json').write_text(json.dumps(stats,indent=1))
 ck=torch.load(src/'turn50.pt',map_location='cpu',weights_only=True)
 ck.update(gate_m=mean,gate_s=std,gate_basis=basis.float(),gate_beta=beta.float(),gate_exp=torch.tensor(-.5/s**2),gate_cut=torch.tensor(threshold))
 torch.save(ck,D/'turn50.pt')
if __name__=='__main__':fit()