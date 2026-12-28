import torch,json,hashlib,sys
from pathlib import Path
old=Path('../depth88_v2/dual')
state=json.loads((old/'state.json').read_bytes())
assert state['updates']>=2 and not Path('bc.pt').exists()
p=old/state['checkpoint']
assert hashlib.sha256(p.read_bytes()).hexdigest()==state['sha']
base=torch.load(p,map_location='cpu',weights_only=True)
# Boost bounded live corrections, keeping the nominal first-frame planning readout.
base['actor']['gain']*=3
base['examples']=state['examples']
base['parent_sha']=state['sha']
base.pop('opt',None)
torch.save(base,'bc.pt')
Path('parent.json').write_text(json.dumps(dict(folder=str(old.resolve()),sha=state['sha'],updates=state['updates'],episodes=state['episodes'],new_seeds_start=475100072),indent=2))
print('INHERITED',p,state['sha'],flush=True)
