"""Cross-check PPO buffer increments, the direction switch, and optimizer continuity."""
import pathlib,json,numpy as np,collections,sys,hashlib
D=pathlib.Path(__file__).resolve().parent
run=D.parent/'turn88_ppo2'/'dual'
def read(p):return json.loads(p.read_bytes())
parent=read(run.parent/'parent.json')['updates']
def audit(first,last,save):
 out=[];worst=0;params=[];steps=0;parent_sha=read(run/f'report{first-1:06}.json')['sha']
 for i in range(first,last+1):
  rec=read(run/f'report{i:06}.json')
  assert rec['from_sha']==parent_sha and rec['sha']==hashlib.sha256((run/f'u{i:06}.pt').read_bytes()).hexdigest()
  parent_sha=rec['sha']
  assert all(x['feedback_delta']>0 and x['motion_delta']>0 and np.isfinite(x['kl']) for x in rec['metrics'])
  if params:assert params[-1]['next']==rec['reward_weights']
  params.append(dict(u=i,now=rec['reward_weights'],next=rec['next_reward'],adapt=rec['adaptation']))
  sampled=0
  for p in rec['folders']:
   rows=read(run/p/'trials.json')
   with np.load(run/p/'policy_io.npz') as b:
    used=b['used'];reward=b['reward']
    assert reward.shape==used.shape and used.shape[1]==len(rows)==18 and np.isfinite(reward).all()
    assert (reward[~used]==0).all()
    assert (used.sum(0)==np.array([r['decisions'] for r in rows])).all()
    valid=used.any(0)
    if valid.any():worst=max(worst,float(abs(reward.sum(0)-[r['reward'] for r in rows])[valid].max()))
    assert worst<1e-4
    sampled+=int(used.sum())
   for r in rows:
    assert r['mode']=='train' and r['mirrored']==(r['p_reverse']>=.88)
    assert 0<=r['held_ticks']<=r['carry_ticks']
    if r['success']:assert r['grip'] and r['stand_s']==1 and r['mouth_release_deg']<=8 and r['tilt']<=5 and r['wrist_end_deg']<=5 and r['wrist_max_deg']<=8 and r['motion_m']<=.002 and r['err_m']<=.015 and r['peak_force_N']<=50 and r['drift_m']<=.003 and r['neighbour_deg']<=1
    out.append(r)
  assert sampled==rec['decisions']
  steps+=sampled
 assert len(set(a['seed'] for a in out))==len(out)==72*(last-first+1)
 def group(rows):
  moving=[r for r in rows if r['decisions']]
  return dict(n=len(rows),valid=len(moving),mirror=sum(r['mirrored'] for r in moving),grip=sum(r['grip'] for r in rows),ok=sum(r['success'] for r in rows),
    inverted=sum(r['grip'] and r['cap_align']<-.4 for r in moving),
    force_warn=sum(r['soft_force']>0 for r in moving),nearby_warn=sum(r['soft_neighbour']>0 for r in moving),
    failed=dict(collections.Counter(r['failure'] for r in rows if not r['success']).most_common()))
 def sub(rows):
  return dict(n=len(rows),reward=round(float(np.mean([a['reward'] for a in rows])),3) if rows else None,held=round(sum(a['held_ticks'] for a in rows)/max(1,sum(a['carry_ticks'] for a in rows)),4))
 obj=dict(start=first,end=last,sha=parent_sha,actions=steps,max_reward_error=worst,params=params,groups={name:group([a for a in out if a['init']==name]) for name in ('control','diagonal','reverse')},
  passed=sub([a for a in out if a['success']]),contact_failure=sub([a for a in out if a['failure'] in ('force','nonfinger','neighbour','post_contact','other_contact')]),pose_failure=sub([a for a in out if a['failure'] in ('pose','wrist_up','release_angle')]))
 if save:(D/f'audit{first:06}_{last:06}.json').write_text(json.dumps(obj,indent=1,allow_nan=False))
 return obj
if __name__=='__main__':
 f=int(sys.argv[1]) if len(sys.argv)>1 else parent+1
 l=int(sys.argv[2]) if len(sys.argv)>2 else read(run/'state.json')['updates']
 assert l>=f>parent
 o=audit(f,l,True);o['params']=o['params'][-1];print(json.dumps(o))