from pathlib import Path
import sys,hashlib,json,collections
P=Path
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def read(f):return json.loads(P(f).read_bytes())
def audit(t):
 a=P(t); spec=read(t+'.json')
 des=read(a/'design.json')
 assert des['plan']==sha(t+'.json') and des['scene']==spec['scene'] and des['code']==spec['code']
 worker=des['worker']
 key=hashlib.sha256(json.dumps([worker,spec['scene'],spec['code'],spec['mode'],spec['recipe']],sort_keys=True).encode()).hexdigest()
 rows=[json.loads(x)for x in (a/'trials.jsonl').read_text().splitlines() if x.endswith('}')]
 assert len({r['idx']for r in rows})==len(rows)
 ids={r['idx']for r in spec['rows']}
 recipes=spec["recipe"]
 def sub(sku):
  keys=[str(sku),str(sku)+'/1',str(sku)+'/-1','default']
  subset={k:recipes.get(k)for k in keys}
  for field in ("servo","nudge"):
   subset[field]={k:recipes.get(field,{}).get(k)for k in keys}
  return hashlib.sha256(json.dumps([worker,spec['scene'],spec['code'],spec['mode'],subset],sort_keys=True).encode()).hexdigest()
 for r in rows:
  r['skill_key']=sub(r['sku'])
  i=r['idx'];assert i in ids and r['sku']==i%36 and r['variant']==t
  cfg=read(a/'checks'/f's{i:03}.json')
  assert cfg['view']==sha(a/'views'/f'v{i:03}.npz')
  if r["success"]:
   assert r["mouth_peak"]<=8 and r["wrist_peak"]<=5
   assert r["grip"] and r["match"] and not r["failure"] and r["phase"]=="withdraw"
   assert 68<r["tilt0"]<112 and r["tilt"]<=5 and r["err_m"]<=.015 and r["peak_force_N"]<=50 and r["wrist"]<=5 and r["base_m"]<=.005
   assert r["drift_m"]<=.003 and r["neighbour_deg"]<=1 and r["start_error_m"]<=.002
   if 'motion_m' in r:assert r["motion_m"]<=.002 and r["wrist_peak"]<=5
   assert cfg["status"]=="ok" and (a/f'roll_{i:07}.npz').stat().st_size>512
  assert bool(r["success"])==bool(not r["failure"])
 group={k:[r for r in rows if r["sku"]==k]for k in range(36)}
 both=[i for i,v in group.items()if set(r["side"] for r in v if r["success"])=={-1,1}]
 if len(rows)==len(ids)==72:assert all(set(r['side'] for r in v)=={-1,1} for v in group.values())
 if len(rows)==72:print(t,sum(r['success']for r in rows),len(both),key[:8],flush=True)
 return dict(worker=worker,skill_keys=[sub(k)for k in range(36)],tag=t,seed=spec["seed"],key=key,scene=spec["scene"],expected=len(ids),rows=rows,both=both)
names=[k for k in sys.argv[1:]if P(k+'/trials.jsonl').is_file()]
allruns=[audit(k) for k in names]
assert len({r['scene'] for r in allruns})==1
P('strict_snapshot.json').write_text(json.dumps(allruns,allow_nan=False))