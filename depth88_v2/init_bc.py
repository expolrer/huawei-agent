from policy import *
import sys,os
torch.manual_seed(122628)
torch.set_num_threads(3)
root=Path(__file__).resolve().parent
os.chdir(root)
D=np.load('demonstrations.npz')
xs=[];ys=[];ids=[]
for file in sorted((root/'teach').glob('m*.npz')):
 a=np.load(file)
 for x,k,ok in zip(a['x'],a['ks'],a['valid']):
  if ok and D['valid'][k]:
   xs.append(x);ys.append(D['Y'][k]);ids.append(int(k))
print('GATHER',len(xs),len(set(ids)),sorted(set(range(36))-set(ids)),flush=True)
assert len(set(ids))>=30
X=tinput(xs,'cpu');Y=tinput(ys,'cpu').flatten(1)
assert X.shape[1:]==(4,72,96) and X[:,1].max()==1
mean=Y.mean(0);std=Y.std(0).clamp_min(torch.tensor([.008]*7+[.0015]).repeat(M))
goal=(Y-mean)/std
actor=Actor()
opt=torch.optim.AdamW([*actor.eye.parameters(),*actor.plan.parameters()],lr=.002)
torch.set_float32_matmul_precision('highest')
for j in range(470):
 i=torch.randint(len(X),(48,))
 pred=actor.plan(actor.eye(X[i]))
 l=(pred-goal[i]).square().mean()
 opt.zero_grad();l.backward();opt.step()
 if j%100==0:print('BC',j,l.item(),flush=True)
 if j==355:opt.param_groups[0]['lr']=.00045
with torch.no_grad():
 # Fit the final affine readout in absolute radians / metres, then discard demonstration data.
 F1=actor.eye(X).double()
 M=torch.cat([F1,torch.ones(len(F1),1)],1)
 a=torch.linalg.solve(M.T@M+torch.eye(M.shape[1])*.0025,M.T@goal.double()).float()
 actor.plan.weight.copy_(a[:-1].T*std[:,None])
 actor.plan.bias.copy_(a[-1]*std+mean)
 err=(actor.plan(actor.eye(X))-Y).view(-1,8)
 print('FIT_RMS',err.square().mean(0).sqrt().tolist(),'MAX',err.abs().max(0).values.tolist())
 assert torch.isfinite(err).all()
 actor.live.load_state_dict(actor.eye.state_dict())
 torch.save(dict(actor=actor.state_dict(),seed=122628,examples=len(xs),n_skus=len(set(ids))),root/'bc.tmp')
 (root/'bc.tmp').replace(root/'bc.pt')
print('READY',flush=True)
