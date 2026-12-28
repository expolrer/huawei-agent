import numpy as np,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[2]/'dexgraspvla_front8_v01'/'fixed_route03'
d=[]
for c in ['transfer_nominal','transfer_double']:
 for p in sorted((root/c/'lift8').glob('*/result.json')):
  f=p.parent
  r=json.loads(p.read_bytes())
  j=json.loads((f/'station.json').read_bytes())['job']
  t=json.loads((f/'terminal.json').read_bytes())
  with np.load(f/'movie.npz') as m,np.load(f/'post_step.npz') as q:
   h,g,s,a=m['held'],m['clearance'],m['state'],m['action']
   assert j['id']==int(f.name) and r['passed'] and len(a)==len(h)==len(s)==len(g)==len(q['after'])
   assert np.array_equal(q['after'][:-1,:8],s[1:]) and h[-6:].all() and g[-6:].min()>=.017
   assert np.isfinite(s).all() and np.isfinite(a).all()
   d.append([c,j['id'],j['sku'],j['seed'],len(a),float(g[-6:].min()),t['frame'],str(p)])
print(len(d),len(set((a,b) for a,b,*_ in d)),min(v[5] for v in d),flush=True)
pathlib.Path('legacy_accepted.json').write_text(json.dumps(d,ensure_ascii=False,indent=1))
