from policy import *
def update(base):
 # Only on pretraining frames and training rollouts. Never use eval or test for this fit.
 folder=Path('../depth88_v2wide')
 replay=folder/'can_comparison/physical/trials.json'
 if not replay.exists() or 'AUDIT_DONE' not in (folder/'teacher.log').read_text(errors='ignore'):return
 successful=[r for r in json.loads(replay.read_bytes()) if r['success'] and r['shift_mm']>0]
 if not successful:return
 model=Actor()
 model.load_state_dict(base['actor'])
 torch.set_num_threads(2)
 selected={}
 for k in (20,21,22):
  choices=[r for r in successful if r['sku']==k]
  if choices:
   selected[k]=min(choices,key=lambda r:r['err_m']+.00018*abs(r['shift_mm']-12))['shift_mm']
 print('TEACHERS',selected,flush=True)
 X=[];sku=[]
 for f in sorted(Path('../depth88_v2/teach').glob('m*.npz')):
  a=np.load(f)
  X.extend(a['x'][a['valid']]);sku.extend(a['ks'][a['valid']])
 for d in (Path('../depth88_v2/dual'),folder/'dual'):
  for path in sorted(d.glob('report*.json')):
   for b in json.load(path.open())['folders']:
    r=json.load((d/b/'trials.json').open())
    X.extend(np.load(d/b/'policy_io.npz')['obs'][0]);sku.extend([item['sku'] for item in r])
 with torch.no_grad():
  f=model.eye(tinput(X,'cpu'))
  design=torch.cat([f,torch.ones(len(f),1)],1).double()
  goal=torch.zeros((len(f),M*8),dtype=torch.float64)
  for k,mm in selected.items():
   d=np.load(folder/f'proposals/can{k}_{mm}.npz')
   goal[np.array(sku)==k]=torch.tensor((d['candidate']-d['reference']).reshape(-1))
  # Require small changes off target. Keep the actor unchanged if we cannot isolate the correction.
  corr=torch.linalg.solve(design.T@design+.0005*torch.eye(design.shape[1]),design.T@goal)
  actual=design@corr
  match=np.isin(sku,list(selected))
  spill=actual[~match].abs().max().item()
  frac=((actual[match]-goal[match]).norm()/goal[match].norm()).item()
  stats=dict(selected=selected,examples=len(f),off_target_rad=spill,in_target_fractional_error=frac,applied=bool(spill<.0025 and frac<.12))
  print('REFIT',stats,flush=True)
  if stats['applied']:
   model.plan.weight.add_(corr[:-1].T.float());model.plan.bias.add_(corr[-1].float())
   base['actor']=model.state_dict()
  Path('refit.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 update(torch.load('../depth88_v2wide/bc.pt',weights_only=True,map_location='cpu'))
