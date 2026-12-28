"""CPU-only progress audit for the locked GPU1 development run; prints one JSON per row."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation

def checked(p, digest):
 raw=p.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=digest:
  raise ValueError(p)
 return raw

if not __debug__:
 raise RuntimeError("enable assertions")
code=Path('route03.PMKFMhp2')
manifest=checked(code/'duff.sha256','5501f53a5a5d36b776eb1ff5d6e826276d5c43985e1ef8f74cd6128f6d1b9382')
for line in manifest.decode().splitlines():
 digest,name=line.split()
 assert Path(name).name==name
 checked(code/name,digest)
archive=json.loads(checked(Path('reference96/recovery_v01/shelf_calibration.json'),
 '2d798aa609a21668c2d468d859be68ecc6621f3a0fbd58f8dc73fe0784d10971'))['profiles']
rt=Path("fixed_route03")
cfg=json.loads(checked(rt/'protocol.json','d853afb6083ee2b17449ab9961732d583b3d4ab0782e44e58a9d314533940f45'))
checked(Path('episode-000-agl3qvy9/ep_000.npz'),'62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070')
with np.load("episode-000-agl3qvy9/ep_000.npz") as demo:
 ref=demo["state"]
 prep=demo["action"][:86]
jobs=cfg['rows']
assert cfg['development_only'] and len(jobs)==180 and not set(cfg['reserved_seeds']).intersection(j['seed'] for j in jobs)
rows=[l.split() for l in Path('route03.PMKFMhp2/queue.log').read_text().splitlines(keepends=True) if l.startswith(tuple(x+" " for x in cfg["conditions"])) and l.endswith("\n")]
assert len(rows)==len(set((row[0],row[1]) for row in rows))
R=json.loads(checked(Path('uniform36a/00/pose86.json'),'2745014a11cdc6850cdbdeb8e37d01754b88829a002522e4b1e5c8d9b46e0e35'))
refmount=np.asarray(R['mount'])
reflinks=np.asarray(R['links'])

def err(a,b):
 v=np.linalg.solve(a,b)
 return [np.linalg.norm(v[:,:3,3],axis=1).max()*1000,np.degrees(Rotation.from_matrix(v[:,:3,:3]).magnitude()).max()]

for name,num,ok,*rest in rows:
 p=rt/name/'lift8'/f'{int(num):03}'
 if ok!='True':
  print(json.dumps(dict(scale=name,idx=int(num),sku=jobs[int(num)]['sku'],passed=False,reason=" ".join(rest))))
  continue
 station=json.loads((p/'station.json').read_bytes());start=json.loads((p/'start.json').read_bytes())
 j=station['job']
 assert j==jobs[int(num)] and j['split']=='transfer_dev' and len(start['links'])==8
 with np.load(p/'movie.npz') as x,np.load(p/'post_step.npz') as y:
  a=x['action'];s=x['state'];actual=y['after'];h=x['held'];clr=x['clearance']
  assert len(actual)==len(a)==len(h)==len(clr)==len(s) and np.array_equal(s[1:],actual[:-1,:8])
  np.testing.assert_array_equal(a[:86],prep)
  assert all(np.isfinite(v).all() for v in (s,a,actual,clr))
  assert h[-6:].all() and clr[-6:].min()>=.017
  np.testing.assert_allclose(s[86,:7],start['start_q'],atol=1.e-6,rtol=0)
  log=[json.loads(l) for l in (p/'trace.jsonl').read_text().splitlines()]
  attach=next(i for i,r in enumerate(log) if r["attached"])
  q0=float(np.degrees(np.max(abs(s[0,:7]-ref[0,:7]))))
  g0=float(abs(s[0,7]-ref[0,7])*1000)
  q86=float(np.degrees(np.max(abs(s[86,:7]-ref[86,:7]))))
  g86=float(abs(s[86,7]-ref[86,7])*1000)
  assert len(log)+94==len(s) and [row['step'] for row in log]==list(range(len(log)))
  ii=np.arange(len(log))+86+8*(np.arange(len(log))>=attach)
  np.testing.assert_allclose(a[ii,:7],[r['limited'] for r in log],atol=2e-7,rtol=0)
  res=json.loads((p/'result.json').read_bytes())
  term=json.loads((p/'terminal.json').read_bytes())
  assert res['passed'] and res['steps']==len(log) and term['frame']==term['step']+94
  assert attach>=6 and h[ii[attach]-14:].all()
  np.testing.assert_array_equal(a[ii[attach]-8:ii[attach],:7],np.tile(a[ii[attach]-9,:7],(8,1)))
  assert np.all(np.array([r['attached'] for r in log])==(np.arange(len(log))>=attach))
  np.testing.assert_allclose(a[ii,7],[r['jaw'] for r in log],atol=2e-7,rtol=0)
  mount=np.array(start['mount'])
  measured=np.array([start['links'][n] for n in R['names']])
  delta=err(reflinks,measured)
  compensated=err(mount@np.linalg.inv(refmount)@reflinks,measured)
  raw=np.array([r['raw'] for r in log])
  limited=np.linalg.norm(raw[:,:7]-a[ii,:7],axis=1)>1e-6
  first=np.flatnonzero(limited)
  release=np.flatnonzero((clr>=.017)&h)
  tail=np.degrees(np.max(abs(actual[-1,:7]-ref[265,:7])))
  assert len(release)>=6 and tail<=.5
  old=archive[start['case']]
  err0=float(np.degrees(abs(s[0,:7]-old['measured_arm_rad']).max()))
  assert err0<.5
  body=y['before']
  assert len(body)==10
  stats=dict(scale=name,idx=int(num),sku=j['sku'],seed=j['seed'],passed=True,frames=len(s),
    idle_rad_jaw=s[0].tolist(),approach_rad_jaw=s[86].tolist(),
    archive0_deg=err0,archive0_jaw_mm=1000*abs(float(s[0,7])-old['measured_jaw_m']),
    demo0_deg=q0,demo0_jaw_mm=g0,demo86_deg=q86,demo86_jaw_mm=g86,
    mount_compensated_mm_deg=compensated,relative86_mm_deg=delta,
    errors=station['errors'],object_offset_m=json.loads((p/'alignment.json').read_bytes())['variation_m'],
    base_xyz_wxyz=body[3:].tolist(),lift_m=float(body[2]),
    approach_base_xyz_wxyz=actual[85,11:].tolist(),approach_lift_m=float(actual[85,10]),
    first_held=int(np.flatnonzero(h)[0]),
    first_attached_command=int(ii[attach]),first_held_clear=int(release[0]),exit6_min_mm=float(clr[-6:].min()*1000),
    end_error_deg=float(tail),arm_changed=int(sum(limited)),
    first_arm_change=int(ii[first[0]]) if len(first) else None)
  print(json.dumps(stats,allow_nan=False))
