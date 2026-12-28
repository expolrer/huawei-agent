"""Summarise completed trials only. Check all denominator and success claims against recorded states."""
import json,sys,collections,hashlib,time,csv
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
names=read(X.parent/'plan.json')['products']
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while chunk:=f.read(1024*1024):h.update(chunk)
 return h.hexdigest()
def put(p,x):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False));t.replace(p)
V=X
def verify(tag):
 spec=read(V/(tag+'.json'));m=digest(V/(tag+'.json'));rows={};match={};peak=0
 for name,h in spec['hashes'].items():assert digest(V/name)==h
 for v,(model,assist) in spec['arms'].items():
  base=V/(tag+'_'+v)
  if not (V/(base.name+'.verified')).is_file():continue
  signed=read(V/(base.name+'.verified'));pre=read(base/'request.json')
  assert signed['config']==m and pre['groups']==spec['groups'] and pre['recover']==assist
  assert pre['sha']==spec['hashes']['live.py'] and pre['weights']==spec['models'][model]
  for k,h in pre['components'].items():assert digest(V/k)==h
  dst=base/'trial_000';result=read(dst/'results.json');raw=result['rows']
  assert len(raw)==len(spec['groups'][0])==len({r['sku'] for r in raw})==(18 if tag=='cart04' else 36)
  assert digest(dst/'results.json')==signed['metrics'] and digest(dst/'motion.npz')==result['sha']
  assert result['stage']==spec['scene'] and result['physics_hz']==240 and result['control_hz']==20
  assert digest(X.parent/model/'final.pt')==result['policy_sha']==pre['weights']
  with np.load(dst/'motion.npz') as z:
   f={k:z[k] for k in 'post count mode force clearance both wrist_deg other_disp other_deg receiver finger_feedback object_pose pixel_counts hand_deg delta tilt_deg release_age actuator action start_stock'.split()}
  rows[v]=[]
  for e,(j,r) in enumerate(zip(spec['groups'][0],raw)):
   assert e==r['env'] and all(r[k]==vv for k,vv in j.items())
   n=r['frames'];ix=r['id'];assert f['count'][e]==n
   start=f['start_stock'][e,:,:3]
   if ix in match:peak=max(peak,float(np.linalg.norm(start-match[ix],axis=-1).max())*1000)
   else:match[ix]=start
   def lane(k):return f[k][:n,e]
   def end(k):return lane(k)[-10:]
   def val(k,sl):return lane(k)[sl]
   on=r['injection'];hit=0<=on<n
   seq=[t[1] for t in r['trace'] if t[0]<n]
   assert r['retry']==seq.count('retry') and 0<=r['retry']<=2
   assert r['attempts']==1+r['retry'] and r['outcome']==(('first','second','third')[r['retry']] if r['ok'] else 'failed')
   if r['retry']:assert seq.count('released')>=r['retry'] and seq.count('cancel_chunk')>=r['retry']
   fault=j['fault']
   if hit and fault in ['slip','empty']:
    assert lane('actuator')[on,7]>.099
    if fault=='slip':
     assert on>0 and lane('both')[on-1]>=6
     assert lane('both')[on:min(on+6,n)].min()<6
   sensed=hit and (fault in seq or fault=='ood' and 'ood_replan' in seq)
   recovered=sensed and r['ok'] and (fault=='ood' or all(x in seq for x in ('cancel_chunk','released','retry','extract')))
   if r['presented']:
    ix0=np.flatnonzero(lane('mode')==6)
    assert len(ix0)>=6
    g=ix0[-6:];assert np.diff(g).max()==1 and val('both',g).min()>=6 and val('hand_deg',g).max()<=.5 and val('wrist_deg',g).max()<=5 and val('tilt_deg',g).max()<=8 and val('clearance',g).min()>=.017 and val('delta',g).min()>=.009 and val('pixel_counts',g).min()>0
   if r['ok']:
    assert r['presented'] and r['delivered'] and r['grasped'] and r['extracted'] and 'unloaded' in seq and not r['events']
    assert lane('other_disp').max()<=.003 and lane('other_deg').max()<=1 and lane('force').max()<=50
    assert end('post')[:,7].min()>.092 and end('finger_feedback').max()<.05 and end('both').max()==0
    assert end('tilt_deg').max()<8 and end('pixel_counts').max(1).min()>=5 and end('release_age').min()>=53
    disp=end('object_pose')[:,:3]-end('receiver')
    assert abs(disp[:,0]).max()<.068 and abs(disp[:,1]).max()<.086 and abs(disp[:,2]-.007).max()<.005
    assert np.linalg.norm(np.diff(lane('object_pose')[-11:,:3],axis=0),axis=1).max()<.0008
    assert abs(np.diff(lane('action')[:,:7],axis=0)).max()<=.045051
   rows[v].append(dict(**r,actual=hit,detected=sensed,rescued=recovered,folder=str(dst),name=names[j['sku']],arm=v))
  x=rows[v]
  print('outcomes',collections.Counter(r['outcome'] for r in x))
  print(v,[sum(r[k] for r in x) for k in ['grasped','extracted','presented','ok','actual','detected','rescued']],collections.Counter(r['reason'] for r in x))
 assert rows
 print('max start mm',round(peak,4))
 put(X/(tag+'_delivery.json'),dict(tag=tag,hash=m,peak_mm=peak,models=spec['models'],rows=rows))
if __name__=='__main__':verify(sys.argv[1])
