from pathlib import Path
import sys,json
import torch,numpy as np
D=Path(__file__).resolve().parent;src=D.parent/'turn88_ppo1/dual';dst=D.parent/'turn88_ppo2'
sys.path.insert(0,str(dst))
from turn_actor import TurnActor
from policy import spec,K,Value
from ppo import optimizer
from reward_live import PhaseReward,DEFAULT,adapt
from branch import score
torch.set_num_threads(2)
net=TurnActor()
v=Value()
opt=optimizer(net,v)
st=json.loads((src/'state.json').read_text())
ck=torch.load(src/st['checkpoint'],map_location='cpu',weights_only=True)
net.load_state_dict(ck['actor']);v.load_state_dict(ck['critic']);opt.load_state_dict(ck['opt'])
srcfile=next(src.glob('train_000275_0_0_*/policy_io.npz'))
with np.load(srcfile) as f:eye=torch.from_numpy(f['obs'][:2].astype('f'))
step=torch.ones(18,dtype=torch.long)
y=net(eye[0],eye[1],step)
loss=y.square().sum();loss.backward()
assert y.shape==(18,8) and torch.isfinite(y).all()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
print('CPU_RESTORE_ACTOR_BACKWARD',ck['updates'],net.probability(eye[0]).round(decimals=3))
labels=np.repeat(spec['phases'],spec['lengths']).tolist()
r=PhaseReward(4,spec['lengths'],labels,DEFAULT)
q=np.zeros((4,3));q[2,0]=.03
for t in range(len(labels)+30):
 r.update(t,np.ones(4,bool),np.array([3,3,3,3]),np.ones(4,bool),q,np.zeros_like(q),np.array([0.,180,0.,0.]),np.zeros(4),np.array([41.,41.,41.,51.]),np.zeros(4),np.zeros(4),np.array([1.,-1.,1.,1.]),np.zeros(4),np.full(4,1.),np.full(4,.11))
rewards=[r.terminal(i,f,f=='',True,q[i,0],180. if i==1 else 0.,0.,1.,.7) for i,f in enumerate(['','release_angle','pose','force'])]
assert rewards[0]>rewards[2]>max(rewards[1],rewards[3]) and np.isfinite(rewards).all()
print('OK UPSIDE POSE FORCE',rewards)
state={'updates':0}
h=[json.loads(x) for x in (src/'train.jsonl').read_text().splitlines()]
for record in h[-8:]:
 rows=[r for a in record['folders'] for r in json.loads((src/a/'trials.json').read_text())]
 state['updates']=record['updates'];change=adapt(state,rows)
assert change and not state['reward_window']
print('8_UPDATE_TEST',change)
source=(dst/'physics.py').read_text()
assert (src.parent/'physics.py').read_text().split('  if not failed[e]:\n   assert done[e]')[1].split('  ok=')[0]==source.split('  if not failed[e]:\n   assert done[e]')[1].split('  ok=')[0]
print('ACCEPTANCE_SAME',len(labels),K)
