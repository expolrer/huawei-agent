"""Simulation pipeline: original QA -> fit -> independent rollouts. One instance with durable batch receipts."""
from protocol import BASE,PICK,SPLIT,QA,P,sha,read,save,now,check,plan,Counter
from build_eval import build
import sys,subprocess,os,fcntl,time,traceback
sys.path.insert(0,str(SPLIT))
from lease import env,lease,guard,ready
LOG=BASE/'status.json'
MODEL=BASE/'model'
EVAL=BASE/'closed_eval'
def report(state,**extra):
 data=dict(state=state,time=now(),pid=os.getpid(),**extra)
 save(LOG,data);print(data,flush=True)
def progress(prefix,tag):
 paths=list(QA.glob(f'{prefix}_?/{tag}_???/results.json'))
 valid=[];rows=[]
 for f in paths:
  d=read(f);rows+=d['rows']
  mark=f.parent/'checked.json'
  if mark.exists():valid+=read(mark)
 return dict(saved=len(rows),raw_success=sum(t['ok'] for t in rows),verified=sum(t['ok'] for t in valid),rejected=sum(not t['ok'] for t in valid),sku=len(set(t['sku'] for t in rows)))
def wait_gate():
 while not (QA/'review.json').exists():
  check();data=progress('c05','corpus05');replay=progress('r05','replay05')
  failed=any(v['rejected'] or v['raw_success']!=v['saved'] for v in (data,replay))
  report('qa_issue' if failed else 'collecting' if data['saved']<400 else 'reviewing',collection=data,replay=replay)
  time.sleep(40)
 check()
 if not read(QA/'review.json')['exact']:raise ValueError('Replay mismatch: see corpus05/exact.json')
 report('qualifying')
 subprocess.run([sys.executable,'-Bu',str(BASE/'protocol.py'),'--qualify'],cwd=BASE,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
def run_fit():
 if not (MODEL/'finished.json').exists():
  report('waiting_to_train',verified=400,replayed=40)
  with lease('dex_fit',5500) as (lock,a):
   check();guard()
   with open(BASE/'fit.log','ab') as output:
    p=subprocess.Popen(['nice','-n','6',sys.executable,'-Bu','fit.py'],cwd=BASE,stdout=output,stderr=subprocess.STDOUT,env=env(),pass_fds=(lock.fileno(),mutex.fileno()))
    started=False
    while p.poll() is None:
     info=read(MODEL/'progress.json') if (MODEL/'progress.json').exists() else {}
     if not started and info:ready(a);started=True
     report('training',child=p.pid,epoch=info.get('epoch',0),best=info.get('best'))
     try:p.wait(timeout=35)
     except subprocess.TimeoutExpired:pass
    assert p.returncode==0,'fit.log'
 meta=read(MODEL/'finished.json');contract=meta['contract']
 assert meta['sha']==sha(MODEL/'best.pt') and meta['trained']==plan()['epochs']
 assert contract['qualified']==sha(BASE/'qualified.json') and contract['design']==sha(BASE/'design.json') and contract['adapter']==sha(BASE/'dex_net.py')
 assert contract['fit']==sha(BASE/'fit.py') and contract['architecture']==sha(BASE/'source_dit.py')
 return meta
def summary(rs):
 def outcome(values):
  counts={k:sum(r[k] for r in values) for k in ['grasped','extracted','ok']}
  return dict(n=len(values),**counts,rates={k:round(v/len(values),6) if values else None for k,v in counts.items()},
              failures=dict(Counter(t['reason'] for t in values if not t['ok'])))
 return dict(**outcome(rs),per_sku={str(k):outcome([r for r in rs if r['sku']==k]) for k in sorted(set(t['sku'] for t in rs))})
def aggregate(des,contract):
 groups={name:[] for name in des['counts']};ids=set()
 for i,g in enumerate(des['eval']):
  path=EVAL/f'batch{i:03}.json'
  if not path.exists():continue
  rec=read(path);assert rec['contract']==contract and rec['name']==g['name'] and len(rec['rows'])==len(g['rows'])
  for r,expected in zip(rec['rows'],g['rows']):
   assert all(r[k]==v for k,v in expected.items()) and r['id'] not in ids
   assert not r['ok'] or (r['grasped'] and r['extracted'] and r['frames']==210)
   ids.add(r['id']);groups[g['name']].append(r)
 result={k:dict(planned=des['counts'][k],**summary(v)) for k,v in groups.items()}
 save(EVAL/'rates.json',dict(at=now(),contract=contract,groups=result,complete=len(ids)==sum(des['counts'].values())))
 return len(ids)
def padded(g):
 seq=g['rows']
 return seq+[dict(seq[i%len(seq)],padding=True) for i in range(8-len(seq))]
def compare_starts(trial,rows,label):
 if label not in ('fit_start','test40'):return
 import numpy as np
 with np.load(trial/'motion.npz') as run:
  for e,row in enumerate(rows):
   ind,env_ix=divmod(row['id']-3600,8)
   ref=QA/f'c05_{ind%2}/corpus05_{ind//2:03}/motion.npz'
   with np.load(ref) as expert:
    assert row['id']==int(expert['seed'][env_ix])-2026150000
    np.testing.assert_array_equal(run['offsets'][e],expert['offsets'][env_ix])
    np.testing.assert_array_equal(run['state'][0,e],expert['state'][0,env_ix])
    a=run['start_stock'][e].astype(float)
    b=expert['start_stock'][env_ix].astype(float)
    delta=np.linalg.norm(a[:,:3]-b[:,:3],axis=1)*1000
    q=a[:,3:];v=b[:,3:]
    angle=2*np.rad2deg(np.arccos(np.clip(abs((q*v).sum(1))/(np.linalg.norm(q,axis=1)*np.linalg.norm(v,axis=1)),0,1)))
    k=3*row['sku']
    row.update(ref_slot=env_ix,ref_path=str(ref),start_mm=float(delta[k]),start_deg=float(angle[k]),
               stock_mm=float(delta.max()),stock_deg=float(angle.max()))
    if not (delta.max()<1 and angle.max()<.5):
     row.update(ok=False,grasped=False,extracted=False,reason='start_mismatch')
def test_batch(des,common,indexes):
 runner=PICK/'sim_4090.py'
 job=dict(**common,tag='model_eval',groups=[padded(des['eval'][n]) for n in indexes],finish=True)
 check();guard()
 d=EVAL/('run_'+str(time.time_ns()));d.mkdir()
 report('waiting_to_evaluate',batches=indexes)
 with lease('dex_closed_'+str(indexes[0]),8400) as (lock,a):
  guard();check()
  assert sha(runner)==read(QA/'migration4090.json')['worker']
  for k,h in read(QA/'plan.json')['pins'].items():assert sha(PICK/k)==h
  logfile=d/'kit.log'
  with open(logfile,'wb') as f:
   p=subprocess.Popen(['nice','-n','7',sys.executable,'-Bu',str(runner),'8','pick',str(d),'0'],cwd=PICK,env=env(),stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),mutex.fileno()))
   report('evaluating',child=p.pid,folder=str(d),batches=indexes)
   try:
    for k in range(330):
     assert p.poll() is None,'startup failed'
     if 'PICK_READY' in logfile.read_text(errors='ignore'):break
     time.sleep(2)
    else:raise TimeoutError('Isaac startup')
    pose=read(d/'pose2.json')
    assert pose['card']==2 and '4090' in pose['gpu'] and pose['stage']==job['scene'] and pose['N']==8
    check();ready(a);save(d/'job.json',job)
    assert p.wait()==0 and read(d/'done_model_eval.json')==job
   except BaseException:
    (d/'stop').touch();raise
  text=logfile.read_text(errors='ignore')
  assert 'CLOSED_LOOP_DONE' in text and not any(s in text for s in ['[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)']),str(logfile)
 for j,i in enumerate(indexes):
  trial=d/f'trial_{j:03}';doc=read(trial/'results.json')
  assert doc['sha']==sha(trial/'motion.npz') and doc['policy_sha']==job['weights'] and doc['stage']==job['scene'] and doc['collector']==job['sha']
  assert doc['physics_hz']==240 and doc['control_hz']==20 and doc['stream'] and len(doc['rows'])==8
  for r,v in zip(doc['rows'],job['groups'][j]):assert all(r[k]==a for k,a in v.items())
  rows=[r for r in doc['rows'] if not r.get('padding')]
  compare_starts(trial,rows,des['eval'][i]['name'])
  save(EVAL/f'batch{i:03}.json',dict(name=des['eval'][i]['name'],contract=common,source=str(trial),motion_sha=doc['sha'],rows=rows))
def execute():
 check();des=plan();assert build()==(BASE/'closed_loop.py').read_text()
 wait_gate()
 m=run_fit()
 EVAL.mkdir(exist_ok=True);s=BASE/'closed_loop.py'
 common=dict(weights=m['sha'],scene=des['scene'],file=str(s),sha=sha(s),adapter=sha(BASE/'dex_net.py'),design=sha(BASE/'design.json'))
 planned=sum(des['counts'].values())
 while True:
  n=aggregate(des,common);assert n<=planned
  if n==planned:break
  report('evaluated_partial',n=n,total=planned)
  ids=[i for i in range(len(des['eval'])) if not (EVAL/f'batch{i:03}.json').exists()]
  test_batch(des,common,ids[:4])
 report('complete',policy=m['sha'],rates=str(EVAL/'rates.json'),n=n)
if __name__=='__main__':
 os.chdir(BASE)
 mutex=open(BASE/'supervise.lock','a');fcntl.flock(mutex,fcntl.LOCK_NB|fcntl.LOCK_EX)
 tries=0
 while True:
  try:execute();break
  except InterruptedError:
   report('paused');time.sleep(60)
  except Exception as err:
   traceback.print_exc();tries+=1
   report('needs_repair',error=repr(err),attempt=tries)
   time.sleep(min(1200,60*2**min(tries,4)))
