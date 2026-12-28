from pairs import *
from branch import *
from path96 import solve,fk,rz,Rot
from policy import Actor
torch.set_num_threads(2)
torch.manual_seed(1558)
def getobs(a,b):
 waves=[];ix=[]
 for n in range(a,b+1):
  for p,ts in entries(n):
   x=np.load(p/'policy_io.npz')['obs'][0]
   for i,t in enumerate(ts):
    assert t['env']==i
    waves.append(x[i]);ix.append((t['sku'],t['init']=='reverse',n,t['heading']))
 return torch.tensor(np.stack(waves).astype(np.float32)),np.array(ix)
def fithead(X,y):
 mean=X.mean(0);std=X.std(0).clamp_min(.008)
 A=((X-mean)/std).clamp(-4,4)
 theta=torch.zeros(A.shape[-1],requires_grad=True);bias=torch.tensor(0.,requires_grad=True)
 opt=torch.optim.LBFGS([theta,bias],lr=1.,max_iter=100,line_search_fn='strong_wolfe')
 def fn():
  opt.zero_grad()
  loss=nn.functional.binary_cross_entropy_with_logits(A@theta+bias,y,pos_weight=torch.tensor(7.))+.012*theta.square().sum()
  loss.backward();return loss
 opt.step(fn)
 return dict(theta=theta.detach(),bias=bias.detach(),mean=mean,std=std,threshold=torch.tensor(.5))
def audit(obs,ix,b):
 p=score(obs,b).numpy()
 for yes in (0,1):
  s=ix[:,1]==yes
  print('is_reverse',yes,int(((p[s]>=.5)==yes).sum()),len(p[s]),'errors',ix[s & ((p>=.5)!=ix[:,1]),0].astype(int).tolist()[:50])
 print('SKU3',np.round(p[ix[:,0]==3],3),flush=True)
def teacher(ref):
 out=[];err=[];u=np.diag([1.,-1.,1.])
 for path in ref:
  q=path[13,:7].astype(float).copy()
  q[4]-=np.pi;q[5:]*=-1
  result=[];errs=[]
  for a in path[14:,:7]:
   t=fk(a.astype(float));r=u@t[:3,:3]@u
   q,e,da=solve(t[:3,3],r,q,reg=.0035,n=48)
   errs.append([e,np.degrees(da)]);result.append(q)
  err.append(errs);out.append(result)
 return np.array(out),np.array(err)
def train():
 obs,ix=getobs(47,50);hold=np.isin(ix[:,0],[3,8,14,20,26,33]);train=~hold
 print('fixed split 30+6',ix.shape,flush=True)
 b=fithead(describe(obs[train]),torch.tensor(ix[train,1],dtype=torch.float32))
 audit(obs[hold],ix[hold],b)
 net=Actor();ck=torch.load(d/'u000050.pt',map_location='cpu',weights_only=True);net.load_state_dict(ck['actor']);net.eval()
 with torch.no_grad():plan=net.plan(net.eye(obs)).view(-1,28,8)
 # One positive and one tilted sample per training object, no validation images.
 sel=[np.flatnonzero(train & (ix[:,0]==k))[i] for k in np.unique(ix[train,0]) for i in (0,1,3,5)]
 y,stats=teacher(plan[sel].numpy())
 ok=(stats[:,:,0].max(1)<.005)&(stats[:,:,1].max(1)<2.)
 print('ik',ok.sum(),len(ok),stats.max((0,1)),flush=True)
 x=plan[sel,14:,:7].flatten(1)[ok].double();y=torch.tensor(y[ok]).flatten(1)
 mx=x.mean(0);my=y.mean(0);a=x-mx
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[1])*.0001,a.T@(y-my))
 b.update(mx=mx.float(),my=my.float(),w=w.float())
 rev=revpath(plan[hold],b)
 assert torch.isfinite(rev).all()
 rev=net.limit(rev)
 errs=[]
 for r,v in zip(rev.numpy(),plan[hold].numpy()):
  for i in range(6,28):
   t=fk(v[i,:7]);goal=t[:3,:3]@rz(np.pi) if i<=13 else np.diag([1.,-1.,1.])@t[:3,:3]@np.diag([1.,-1.,1.])
   a=fk(r[i,:7])
   errs.append([np.linalg.norm(a[:3,3]-t[:3,3])*1000,np.degrees(Rot.from_matrix(goal@a[:3,:3].T).magnitude())])
 print('heldout FK mm deg',np.percentile(errs,[50,95,100],axis=0),flush=True)
 torch.save(b,base/'turn_split.pt')
 b.update(fithead(describe(obs),torch.tensor(ix[:,1],dtype=torch.float32)))
 torch.save(b,base/'turn50.pt')
 print('all fit');audit(obs,ix,b)
if __name__=='__main__':train()
