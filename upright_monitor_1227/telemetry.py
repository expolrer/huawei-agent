"""Read-only training telemetry for the two dedicated 5080s and independent validation evidence."""
from pathlib import Path
import json,os,time,statistics,shutil,hashlib,subprocess,fcntl,collections
D=Path(__file__).resolve().parent;root=D.parent
before=root/'turn88_ppo1';after=root/'turn88_ppo2'
def get(p):
 return json.loads(p.read_bytes()) if p.is_file() else {}
def write(file,x):
 q=file.with_suffix('.tmp')
 q.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False));q.replace(file)
def tail(path):
 if not path.is_file():return ''
 with path.open('rb') as f:f.seek(max(0,path.stat().st_size-12000));return f.read().decode(errors='replace')
def rate(rows):
 return dict(n=len(rows),grip=sum(r['grip'] for r in rows),ok=sum(r['success'] for r in rows),
             fail=dict(collections.Counter(r['failure'] for r in rows if not r['success']).most_common()),
             stages=dict(collections.Counter(r['phase'] for r in rows if not r['success']).most_common()))
def stats(rows,field='init'):
 index=['control','diagonal','reverse'] if field=='init' else sorted({r[field] for r in rows})
 return {str(k):rate([r for r in rows if r[field]==k]) for k in index}
def history(parent,end,minimum):
 run=parent/'dual'
 refs=[];rows=[];dig=None
 for j in range(max(minimum,end-19),end+1):
  rec=get(run/f'report{j:06}.json')
  if not rec:continue
  if dig:assert rec['from_sha']==dig
  dig=rec['sha']
  refs.append(rec)
  group=[x for d in rec['folders'] for x in get(run/d/'trials.json')]
  assert len(group)==72 and len({x['seed'] for x in group})==72 and sum(x['success'] for x in group)==rec['success']
  rows+=group
 if not refs:return {}
 assert dig==hashlib.sha256((run/f'u{end:06}.pt').read_bytes()).hexdigest()
 assert len(rows)==len(set(x['seed'] for x in rows))
 latest=refs[-1]
 return dict(first=refs[0]['updates'],last=end,sha=dig,seconds_per_batch=round(statistics.mean(x['elapsed'] for x in refs),2),
   independent_training=rate(rows),by_direction=stats(rows),by_product=stats(rows,'sku'),
   reverse_not_mirrored=sum(x['init']=='reverse' and not x['mirrored'] and x['decisions']>0 for x in rows),
   latest=stats(rows[-72:]),max_kl=max(q['kl'] for q in latest['metrics']),
   reward_weights=latest.get('reward_weights'),next_reward=latest.get('next_reward'),adaptations=[r['adaptation'] for r in refs if r.get('adaptation')])
def panels():
 out={}
 for file in sorted(D.glob('turn88_ppo*_u*_k*_p*/done.json')):
  model,u,k,part=file.parent.name.rsplit('_',3)
  if k not in ['k3','k5']:continue
  rec=get(file);idx=model+'_'+u+'_'+k
  out.setdefault(idx,[]).extend(rec['rows'])
 return {idx:dict(**rate(r),by_kind=stats(r,'kind'),p_rev=sum((x['p_rev']>=.88) for x in r)) for idx,r in list(out.items())[-6:]}
def tick(last):
 meta=get(after/'parent.json')
 active=after if (after/'dual/stamp').exists() else before
 run=active/'dual';st=get(run/'state.json');step=st['updates']
 switch=tail(D/'switch.log')
 if meta and 'NO_COMMIT_RESUME_PARENT' in switch:active=before;run=active/'dual';st=get(run/'state.json');step=st['updates']
 if last.get('snapshot')!=st['sha'] or not last.get('baseline'):
  end=meta.get('updates',get(before/'dual/state.json')['updates'])
  base=history(before,end,53)
  fresh=history(after,step,end+1) if active==after and step>end else {}
 else:base=last['baseline'];fresh=last['fresh']
 batch=[];alerts=[]
 signals=tuple((D/'STOP',root/'watch88_1227/PAUSE',root/'turn88_1227/STOP',run/'stop',root/'split88_1226/dual/stop'))
 for i in range(4):
  link=run/f'log{i}'
  if not link.exists():continue
  path=active/link.read_text().strip()
  data=tail(path)
  pid=run/f'pid{i}'
  alive=pid.exists() and Path('/proc',pid.read_text().strip()).exists()
  marker=next((l[:98] for l in reversed(data.splitlines()) if l.startswith(('BEGIN_','MOTION ','BATCH_DONE ','LOADED','PAUSED','POSE_PASS','COMPLETE','DUAL_PPO','START_MOTION'))),'boot')
  if 'Traceback (most recent call last)' in data or 'CUDA error' in data or 'will miss interactions' in data:alerts.append('worker_error_'+str(i))
  if not alive and 'PAUSED' not in data:alerts.append('worker_offline_'+str(i))
  batch.append(dict(worker=i,pid=pid.read_text().strip() if pid.exists() else '',gpu=i%2,alive=alive,last=marker))
 stale=int(time.time()-(run/'state.json').stat().st_mtime)
 if stale>1200:alerts.append('no_checkpoint_20min')
 disk=round(shutil.disk_usage(D).free/2**30,2)
 if disk<55:alerts.append('low_disk')
 if 'Traceback' in tail(D/'assessment.log'):alerts.append('validation_interrupted')
 if 'Traceback' in switch:alerts.append('switch_exception')
 if (run/'pause_after_batch').exists():state='draining'
 elif any(p.exists() for p in signals):state='paused'
 elif all(x['alive'] for x in batch) and len(batch)==4:state='running'
 else:state='starting_or_stopped'
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=8)
 info=dict(updated=time.strftime('%F %T'),epoch=time.time(),model=active.name,state=state,update=step,episodes=st['episodes'],decisions=st['decisions'],snapshot=st['sha'],checkpoint_age=stale,disk_GiB=disk,gpu=gpu.splitlines(),workers=batch,alerts=alerts,baseline=base,fresh=fresh,probe=panels(),assessment=get(D/'validation_status.json'),heldout=get(D/'last_panel.json'))
 write(D/'live.json',info)
 fp=[st['sha'],alerts,state,[(k,v['n']) for k,v in info['probe'].items()]]
 if fp!=last.get('fp'):
  with (D/'telemetry.jsonl').open('a') as out:out.write(json.dumps({k:v for k,v in info.items() if k not in ['fresh','baseline','workers']}|{'recent':(fresh or base).get('latest',{}),'reward_weights':fresh.get('next_reward')})+'\n')
  print(info['updated'],step,state,alerts,fp[-1],flush=True)
 info['fp']=fp
 return info
if __name__=='__main__':
 with (D/'live.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);last={}
  while True:
   try:last=tick(last)
   except Exception:
    import traceback
    traceback.print_exc()
   if (D/'STOP').exists() or last.get('state')=='paused':break
   time.sleep(12)
