"""Derive test harness from the pinned simulator. Remove the path generator and saved-command branch entirely."""
from protocol import PICK,sha,BASE
import ast
def build():
 original=PICK/'pick_level12.py'
 assert sha(original)=='e180e23d6a428b295134be4442101225dadaf6afc4be984c1a24627392fcc3df'
 s=original.read_text()
 s=s[:s.index('def path_for')]+s[s.index('def collect('):s.index('\nimport shutil')]
 s=s[:s.index(' actions,labels,hand=path_for')]+'''
 # Fixed scoring window from the independent wide04 development trial; no phase or goal input to the network.
 q1=invgoal([.182,.037,.18],READY_Q16[:7])
 q2=invgoal([.302,0,.303],q1)
 hand=invgoal([.301,.074,.456],q2)
 labels=np.repeat(['prepare','approach','align','reach','settle','close','grip','lift','extract','clear','handoff','hold'],
                  [41,25,23,22,3,8,8,11,20,17,22,10]).tolist()
 actions=np.broadcast_to(READY_Q16[:8],(len(labels),N,8)).astype(np.float64).copy()
 last=actions[0].copy();vel=np.zeros_like(last[:,:7])
 grasped=np.zeros(N,bool);extracted=grasped.copy()
''' +s[s.index(' # Shift the full lane'):]
 def edit(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 edit('  prev=cmds[t-1] if t else tgt','''  if t%6==0:
   if (wb/'PAUSE').exists() or (wb.parent/'split88_1226/pause4090').exists():raise InterruptedError('paused')
   chunk=policy88(eye,hist['state'][-1][:,:8])
   assert chunk.shape==(N,16,8)
  pred=chunk[:,t%6].astype(np.float64)
  hist['raw_policy'].append(pred.copy())
  delta=pred[:,:7]-last[:,:7]
  acc=2.5/400
  speed=np.sign(delta)*np.minimum(np.abs(delta),np.sqrt(2*acc*np.abs(delta)))
  vel=np.clip(np.clip(speed,vel-acc,vel+acc),-.9/20,.9/20)
  last[:,:7]+=vel
  last[:,7]=pred[:,7].clip(0,.1)
  actions[t]=last
  drive88=arr(cmds[t])
  for lane in np.where(active)[0]:
   q88=READY_Q16.copy();q88[:8]=last[lane]
   drive88[lane]=target(q88,lvs[lane])
  cmds[t].copy_(cuda(drive88))
  prev=cmds[t-1] if t else tgt''')
 edit("  prev=cmds[t-1] if t else tgt", "  hist['issued_dofs'].append(arr(cmds[t]))\n  prev=cmds[t-1] if t else tgt")
 edit('  if t+1<len(labels):','''  grasped|=active & (both>=6)
  extracted|=active & (both>=6) & (gap>=.017) & (dz>=.009)
  if t+1<len(labels):''')
 edit(' records=[]','''  valid_px=np.asarray([((im[e,1::2]>0)&(im[e,::2]>0)).sum((1,2)) for im in image])
  if valid_px[0,0]<32 or valid_px[-6:].min()<1:reject(e,'invalid_depth_or_mask')
  if (out['delta'][np.isin(labels,['extract','clear','handoff','hold']),e]<.009).any():reject(e,'lift9mm')
  if not extracted[e]:reject(e,'not_extracted')
  if abs(out['post'][-6:,e,:7]-hand).max()>np.deg2rad(.5):reject(e,'handoff_pose')
  if abs(out['lift'][:,e]-out['lift'][0,e]).max()>=.002:reject(e,'lift_column')
 executed=actions[:len(hist['post']),:,:7]
 if len(executed)>1:assert abs(np.diff(executed,axis=0)).max()*20<=.901
 if len(executed)>2:assert abs(np.diff(executed,axis=0,n=2)).max()*400<=2.51
 records=[]''')
 edit('  records.append(r)',"""  def first_hit(mask):
   seen=np.flatnonzero(mask[:n])
   return int(seen[0]) if len(seen) else None
  if n:
   r.update(first_grip=first_hit(out['both'][:,e]>=6),
            first_clear=first_hit((out['both'][:,e]>=6)&(out['clearance'][:,e]>=.017)&(out['delta'][:,e]>=.009)),
            first_tracking_error=first_hit(np.max(abs(out['post'][:,e,:7]-executed[:,e]),axis=1)>np.deg2rad(.5)))
  r.update(grasped=bool(grasped[e]),extracted=bool(extracted[e]))
  records.append(r)""")
 edit("dict(tag=batch['tag'],physics_hz=", "dict(tag=batch['tag'],policy_sha=batch['weights'],physics_hz=")
 s+="""
wb=home/'watch12'
sys.path.insert(0,str(wb))
from dex_net import make_policy
assert N==8 and card==2 and sha(source)==batch['scene']
assert sha(wb/'dex_net.py')==batch['adapter']
weights88=wb/'model/best.pt';assert sha(weights88)==batch['weights']
ck88=torch.load(weights88,map_location='cpu',weights_only=True)
assert ck88['contract']['adapter']==batch['adapter']
policy88=make_policy(ck88,'cuda')
for bn88,jobs88 in enumerate(batch['groups']):
 if (run/'stop').exists() or (wb/'PAUSE').exists():raise InterruptedError('paused')
 dest88=run/f'trial_{bn88:03}'
 dest88.mkdir()
 collect(jobs88,dest88,stream=True)
print('CLOSED_LOOP_DONE',len(batch['groups']),flush=True)
"""
 assert all(t not in s for t in ['path_for','replay05','saved[','np.load(','adj='])
 tree=ast.parse(s)
 args=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and getattr(n.func,'id',None)=='policy88']
 assert args==["policy88(eye, hist['state'][-1][:, :8])"],args
 compile(s,'closed_loop.py','exec')
 return s
if __name__=='__main__':
 s=build();path=BASE/'closed_loop.py'
 if path.exists():assert s==path.read_text()
 else:path.write_text(s)
 print('CLOSED_LOOP_COMPILED',sha(path))
