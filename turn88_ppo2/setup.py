from pathlib import Path as P
import json,hashlib,sys,shutil
stamp,width=sys.argv[1:]
root=P('../split88_1226')
run=P('dual')
state=json.loads((run/'state.json').read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(run/state['checkpoint'])==state['sha']==json.loads((run/('report%06d.json'%state['updates'])).read_bytes())['sha']
cfg={k:sha(P(k)) if k!='scene' else sha(P('../work/portable/hybrid/yam108.usda')) for k in state['sources']}
assert (root/'sim88.py').read_bytes().replace(b'app=SimulationApp(dict(headless=True,',b'app=SimulationApp(dict(limit_cpu_threads=4,headless=True,',1)==P('sim88.py').read_bytes()
for k,v in state['sources'].items():
 if k=='scene':assert cfg[k]==v
 else:
  assert sha(root/k)==v
  if k not in ('main88.py','sim88.py','physics.py','camera.py','ppo.py','train.py'):assert v==cfg[k]
  compile(P(k).read_bytes(),k,'exec') if k.endswith('.py') else None
for k in ['reward_live.py','turn_actor.py','branch.py','turn50.pt']:cfg[k]=sha(P(k))
record=dict(sha=cfg,stamp=stamp,workers=4,limit_cpu_threads=4,N=int(width),parent=state['sha'],step=state['updates'],completed=state['episodes'])
f=run/('runtime_'+stamp+'.json')
with f.open('x') as fd:json.dump(record,fd,indent=2)
save=P('records')/stamp;save.mkdir(parents=True)
for k in ('pose0.json','pose1.json','pose2.json','pose3.json','log2','log3','pid2','pid3','state.json','log0','log1','pid0','pid1','stamp'):
 if (run/k).exists():shutil.copy2(run/k,save/k)
for k in list(cfg)+['device.sh','dispatch.sh']:
 if k!='scene':shutil.copy2(k,save/k)
print('FAST_START',stamp,width,state['updates'],state['sha'],flush=True)
