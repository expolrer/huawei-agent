"""Run from the 88 project root against completed pairs, read-only."""
from pathlib import Path
import numpy as np,json,sys
fixed=sys.argv[1:] in (['--fixed-base'],['--fixed-route'])
routed=sys.argv[1:] in (['--matched-route'],['--fixed-route'])
matched=fixed or routed or sys.argv[1:]==['--matched-base']
fleet=matched or sys.argv[1:]==['--fleet']
fresh=fleet or sys.argv[1:]==['--fresh']
transfer=fresh or sys.argv[1:]==['--transfer']
assert transfer or not sys.argv[1:]
code=Path('code.pYLPT2lE' if fleet else 'code.FWkYHSwf' if fresh else 'code.fSViFJ9m' if transfer else 'code.Qnu1qjBW')
if matched:
 import os
 os.environ['DEV_MATCHED_BASE']='1'
 os.environ['DEV_MATCHED_ROUTE']=str(int(routed))
 os.environ['DEV_FIXED_STATION']=str(int(fixed))
 code=Path.cwd()/'resume26.MgMcLl1E' if fixed else Path('code.b4FNQRad')
 if fixed:
  import hashlib
  assert code.parent==Path.cwd() and __debug__
  for name,digest in {
   'repair_fresh.py':'c6cddc7991dd279bf91d333866a26f3af2eb91fa75ca24581d1fba7e630bf148',
   'dev_pair_worker.py':'609b483a664ba63b710a6d7671a4c596436b895bddba3c93a9f50651e1d39814',
   'paired_station.py':'a4f6d57bfaa059352794e0ce581a0eabe34a384abe29d945f32a5f3d930e48dc',
   'paired_holdout.py':'3d18c34255ec2115452e1d33bca5f64ba99af51390a5e93d6c31544bf19e8d37'
  }.items():
   assert hashlib.sha256((code/name).read_bytes()).hexdigest()==digest,name
sys.path.insert(0,str(code))
from paired_holdout import data,offset_plan,sha,review,offset_review
if transfer:
 import importlib.util
 spec=importlib.util.spec_from_file_location('resume_driver','code.btHLrM9l/paired_holdout.py')
 driver=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(driver)
 review=driver.review
from audit_post_station import reference,Rotation
sys.path.insert(0,'code.fSViFJ9m')
from audit_paired_holdout import mask_metrics,witness
sys.path.pop(0)
out=data/('fleet36_v01' if fleet else 'repair_fresh01' if fresh else 'transfer_dev01' if transfer else 'offset_holdout05')
if matched:
 out=data/'dev_controls'/('fixed_base01' if fixed else 'matched_base03')
 if routed:
  base=out
  out=base.parent/('fixed_route02' if fixed else 'matched_route01')
  from compare_stop26 import route,compare
  assert sha(code/'matched_route.py')=='b5df63d8d1899b6d6da1492aef5ae80cbfa9eed495c46cbd62f7f6bebddb3b00'
  prior=json.loads((base/'results.json').read_bytes())
if fresh:
 from repair_fresh import plan
 if fixed:
  from audit_fixed_reference import check_reference
 elif matched:
  assert sha(code/'repair_fresh.py')=='3b22c95a71204817a8f082425ecd36a36663be53ca90658c4eef4cb6be437ef5'
  assert sha(code/'dev_pair_worker.py')=='029b3d2ed93261bf7f06708c65497b701db81eb73c276cdd51cfa8e58374b8fc'
 elif fleet:
  assert sha(code/'repair_fresh.py')=='0956d3b468e1abb9c3038a6ae3d517a2fe4378577cc2c0762a44beafdaf78636'
  assert sha(code/'dev_pair_worker.py')=='897b941b7d4a164c7e74012c47d333b1025ae510acca7f0a3e1c1e420b6949d1'
 else:
  assert sha(out/'protocol.json')=='29298b49a50d0e6c8acd3e8737fff2075966914e0ed609ee33ecc3a8aca671f3'
 expected=plan()
 if routed:
  expected['baseline_results']=sha(base/'results.json')
  assert json.loads((base/'protocol.json').read_bytes())['rows']==expected['rows']
 assert expected==json.loads((out/'protocol.json').read_bytes())
 jobs=expected['rows']
 conditions=expected['conditions']
elif transfer:
 from paired_holdout import transfer_plan
 assert sha(out/'protocol.json')=='d284830755b3c263ece413c392aa30ee8db699831ca622bc45e02c32b41099fa'
 jobs=transfer_plan(data)
 conditions=['transfer_nominal','transfer_double']
else:
 assert sha(out/'protocol.json')=='b79db7f82db2f999c978cbe88d9566714479afe5dac1c5c5d35946e7a45b3b52'
 jobs=offset_plan(data)
 conditions=['nominal_offset','double_offset']
protocol=json.load(open(out/'protocol.json'))
assert jobs==protocol['rows'] and conditions==protocol['conditions']
assert protocol['worker']==sha(code/'dev_pair_worker.py') and protocol['driver']==sha(code/'paired_holdout.py')
assert protocol['checkpoint']==sha(data/'train_dwell01/best.pt')=='dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060'
assert protocol['frontend']==sha(data/'rgbd_front01/model.json') and protocol['mask']==dict.fromkeys(conditions,'RGB-D')
assert sha(Path('aligned_stations.json'))=='f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878'
profiles=json.load(open('aligned_stations.json'))['poses']
src=Path('episode-000-agl3qvy9/ep_000.npz')
assert sha(src)=='62713d093e0bbe029395e841931554f64291c7ecd5ade8bda4c58772ab61e070'
with np.load(src) as ref:
 prep=ref['action'][:86]
 shared=ref['state'][86]
stats=[]
starts=[]
idle=[]
counts={}
paired={}
pair_errors=[]
metrics={k:[] for k in (1,2)}
ious={k:[] for k in metrics}
summary=json.load(open(out/'results.json')) if (out/'results.json').exists() else None
if summary is not None:
 assert set(summary)==set(conditions) and all(len(rows)==len(jobs) for rows in summary.values())
def measured_witness(d,lower):
 from lift_path import kinematics
 from outward_lift import outward,deeper
 fk=kinematics(Path.cwd())[0]
 tr=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
 assert [r['step'] for r in tr]==list(range(len(tr)))
 t=next(r['step'] for r in tr if r['attached'])
 assert t>=6 and all(r['attached'] for r in tr[t:])
 limited=np.array([r['limited']+[r['jaw']] for r in tr])
 if lower:
  q=limited[95,:7]
  vel=(q-limited[94,:7])*20
  for k in range(96,112):
   if tr[k]['held'] or tr[k]['attached']:break
   raw=np.array(tr[k]['raw'][:7])
   goal=deeper(fk,raw,k,lower=True)
   u=min(1.,(k-95)/9)
   np.testing.assert_allclose(fk(goal)[0]-fk(raw)[0],[0,0,-.008*u*u*(3-2*u)],atol=1e-6,rtol=0)
   vel=np.clip(np.clip((goal-q)*20,-.9,.9),vel-.125,vel+.125)
   q=q+vel/20
   np.testing.assert_allclose(limited[k,:7],q,atol=1e-6,rtol=0)
 frame=94+t
 with np.load(d/'post_step.npz') as z:
  origin=z['after'][frame-1,:7].astype(float)
 assert abs(origin-limited[t-1,:7]).max()<.01
 path=outward(fk,origin,diagonal=True,wide=11)
 np.testing.assert_array_equal(path,np.load(d/'outward.npy'))
 u=np.arange(1,9)/8
 xyz=np.stack([fk(origin+s)[0]-fk(origin)[0] for s in path])
 np.testing.assert_allclose(xyz,(u*u*(3-2*u))[:,None]*[-.011,0,.010],atol=1e-6,rtol=0)
 np.testing.assert_allclose(limited[t:t+8,:7],origin+path,rtol=0,atol=1e-6)
 expected=np.vstack((limited[:t],np.repeat(limited[t-1:t],8,axis=0),limited[t:]))
 with np.load(d/'movie.npz') as m:
  actual=m['action']
  np.testing.assert_array_equal(actual[86:],expected.astype(np.float32))
  assert m['held'][86+t-6:].all() and (actual[86+t-6:,7]<0).all()
  commands=np.vstack((actual[:86,:7],expected[:,:7]))
  return (abs(np.diff(commands,axis=0)).max()*20,abs(np.diff(commands,n=2,axis=0)).max()*400,
          abs(np.diff(actual[:,:7].astype(float),n=2,axis=0)).max()*400,m['clearance'][-6:].min()*1000,frame)

gate=json.load(open(data/'gate.json'))['manifest']
for j in jobs:
 i=j['id']
 ds=[out/c/'lift8'/f'{i:03}' for c in conditions]
 if summary is not None:assert all((d/'result.json').exists() for d in ds)
 if not all((d/'result.json').exists() for d in ds):continue
 station=profiles[(int(j['level'])-2)*12+int(j['column'])-1]
 prof=station['profile']
 if transfer:
  bias=np.random.default_rng(881000).uniform(-1,1,4)*[.015,.012,np.deg2rad(1),.008]
  approach=shared
 else:
  row,profile,_,bias,_=reference(Path.cwd(),i//5*50+40,data/'dev_settle01')
  assert profile==prof and row['actor']==j['actor']
  demo=f'accepted/{i//5*50+40:03}/ep.npz'
  assert sha(data/demo)==gate[demo]
  with np.load(data/demo) as original:
   approach=original['state'][0]
 rng=np.random.default_rng(j['seed'])
 var=rng.uniform(-1,1,2)*[.006,.002]
 err=bias+rng.uniform(-1,1,4)*[.001,.001,np.deg2rad(.05),.001]
 pair=[]
 for scale,d in enumerate(ds,1):
  r=review(d,j)
  if routed:
   kind=route(j['sku'])
   assert kind==protocol['routes'][i]
   r['identical_steps']=compare(base/d.relative_to(out),d,j,prior[conditions[scale-1]][i])
  masks=d/'mask_audit.jsonl'
  samples=[json.loads(line) for line in masks.read_text().splitlines()] if masks.exists() else []
  r.update(mask_steps=len(samples),mask_misses=sum(s['hit']==0 for s in samples))
  if r['handoff']:assert samples
  offset_review(d,j,scale,r)
  if r['handoff']:
   ious[scale].extend(mask_metrics(d,None))
   if routed and kind in ('lower','wide'):
    v,a,sent,clear,attach=measured_witness(d,kind=='lower')
   else:
    v,a,sent,clear,attach=witness(d,'accelerated')
   if fresh and protocol['steps_by_id'][i]==48:
    from lime_transfer import retreat_profile
    delta=retreat_profile()
    np.testing.assert_array_equal(delta,np.load(d.parents[1]/'retreat.npy'))
    delta[0]=delta[1]
    with np.load(d/'movie.npz') as trial:
     cmd=trial['action'][:,:7]
     terminal=json.loads((d/'terminal.json').read_bytes())
     end=terminal['step']+86+8
     assert end==terminal['frame'] and attach<end<len(cmd)
     n=min(48,end-attach)
     np.testing.assert_allclose(cmd[attach:attach+n]-cmd[attach-1],delta[:n],rtol=0,atol=1e-6)
     tr=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
     target=np.array(terminal['target'])
     with np.load(src) as ref:
      np.testing.assert_array_equal(target,ref['action'][264,:7])
     for k in range(terminal['step'],len(tr)):
      prev=np.array(tr[k-1]['limited'])
      np.testing.assert_allclose(tr[k]['raw'][:7],prev+.25*(target-prev),rtol=0,atol=1e-6)
     print('assisted steps',i,scale,n)
   assert v<=.900001 and a<=2.500001 and clear>=17
   metrics[scale].append([v,a,sent,clear,attach,r['alignment_mm'],r['end_deg'],r['end_deg_s']])
  if summary is not None:assert summary[conditions[scale-1]][i]==r
  counts.setdefault((j['sku'],scale),np.zeros(4,int))[:]+=[1,r['held6'],r['clear17mm6'],r['handoff']]
  paired.setdefault((j['sku'],j['seed']),[]).append(r['handoff'])
  if not r['handoff']:print(j['sku'],scale,r['reason'])
  if not (d/'start.json').exists():
   assert not r['handoff']
   if (d/'movie.npz').exists():
    with np.load(d/'movie.npz') as m:
     n=len(m['action'])
     assert n<=86
     np.testing.assert_array_equal(m['action'],prep[:n])
     print('pre-start',i,scale,n,'recorded preparation frames')
   continue
  np.testing.assert_array_equal(json.load(open(d/'alignment.json'))['variation_m'],var*scale)
  st=json.load(open(d/'station.json'))
  assert st['job']==j and st['lock']['trace_sha256']==prof['trace_sha256']
  np.testing.assert_allclose(st['errors'],err,rtol=0,atol=1e-12)
  line,=[s for s in (d.parents[1]/f'{i:03}.log').read_text().splitlines() if s.startswith('foot correction [')]
  c=np.fromstring(line.split('[')[1].split(']')[0],sep=' ')
  xy=prof['base_world_xyz'][:2]+c[:2]+err[:2]
  lift=prof['lift_m']+c[2]+err[3]
  if fixed:
   lift=check_reference(data,j,prof,err,scale,st,protocol['station_refs'][str(i)],lift)
  rot=Rotation.from_rotvec([0,0,err[2]])*Rotation.from_quat(np.roll(prof['base_world_quaternion_wxyz'],-1))
  with np.load(d/'post_step.npz') as z,np.load(d/'movie.npz') as m:
   start=json.load(open(d/'start.json'))
   assert start['case']==station['case'] and start['actor']==j['actor'] and (start['start'],start['end'])==(86,265)
   standby=m['state'][0]
   idle.append([np.rad2deg(abs(standby[:7]-prof['measured_arm_rad']).max()),1000*abs(float(standby[7])-prof['measured_jaw_m'])])
   body=np.vstack([z['before'],z['after'][:,8:]])
   a=m['action'][:86]
   np.testing.assert_array_equal(a,prep)
   pair.append((body[:87],z['after'][:86,:7],a))
   assert a.shape==(86,8)
   q=z['after'][85,:8]
   np.testing.assert_array_equal(q[:7],json.load(open(d/'start.json'))['start_q'])
   np.testing.assert_allclose(q,approach,atol=1e-5,rtol=0)
   starts.append([np.rad2deg(abs(q[:7]-approach[:7]).max()),1000*abs(q[7]-approach[7])])
   angles=(rot.inv()*Rotation.from_quat(np.roll(body[:,-4:],-1,axis=1))).magnitude()
   stats.append([np.linalg.norm(body[:,-7:-5]-xy,axis=1).max()*1000,np.rad2deg(angles.max()),abs(body[:,2]-lift).max()*1000])
 if len(pair)==2:
  np.testing.assert_array_equal(pair[0][2],pair[1][2])
  for k in [0,1]:
   x,y=pair[0][k],pair[1][k]
   assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
   diff=abs(x-y)
   if diff.max()>1e-5:
    at=np.unravel_index(diff.argmax(),diff.shape)
    issue=dict(id=i,sku=j['sku'],seed=j['seed'],field=('body','arm')[k],
               after_commands=int(at[0])+k,column=int(at[1]),nominal=float(x[at]),
               double=float(y[at]),maximum=float(diff[at]),start_max=float(diff[-1].max()))
    print('PAIR REJECT',json.dumps(issue),flush=True)
    pair_errors.append(issue)
if pair_errors:
 raise AssertionError(f'{len(pair_errors)} preparation mismatches; no paired acceptance')
if fresh:
 assert all(len(x)==2 for x in paired.values())
 if summary is not None:
  assert len(paired)==len(jobs) and len({j['seed'] for j in jobs})==len(jobs)
 for group in ([True,False] if fleet else [False]):
  skus={j['sku'] for j in jobs if j.get('training_sku',False)==group}
  pairs=[x for (sku,seed),x in paired.items() if sku in skus]
  print('training_sku',group,'paired seeds',len(pairs),'both handoffs',sum(map(all,pairs)))
  for sku in sorted(skus):
   done=[x for (s,seed),x in paired.items() if s==sku]
   if summary is not None:assert len(done)==5
   if done:print(sku,'both',sum(map(all,done)),len(done))
print(len(stats),np.max(stats,axis=0) if stats else None)
print('idle, approach max deg/mm',np.max(idle,axis=0) if idle else None,np.max(starts,axis=0) if starts else None)
if summary is not None:
 print('verified',sha(out/'results.json'))
 for sku in sorted({j['sku'] for j in jobs}):
  print(sku,counts[sku,1],counts[sku,2])
for scale in (1,2):
 print(scale,'total held clear handoff',sum(v for (sku,k),v in counts.items() if k==scale))
 if metrics[scale]:
  x=np.array(metrics[scale])
  print('v a sent min_clear_mm attach_range max_alignment_mm max_deg max_deg_s',
        *x[:,:3].max(axis=0),x[:,3].min(),x[:,4].min(),x[:,4].max(),*x[:,5:].max(axis=0))
  print('handoff mask samples/mean IoU',len(ious[scale]),np.mean(ious[scale]))
