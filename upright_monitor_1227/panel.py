"""Paired deterministic 4090 evaluation; the 5080 trainer never reads this evidence."""
from pathlib import Path
import time,subprocess,os,shutil,json,sys,fcntl,hashlib,collections
D=Path(__file__).resolve().parent;root=D.parent
sys.path.insert(0,str(root/'watch88_1227'))
from fall import lease,env,safe,ready,read,sha,save
def prepare(model):
 assert model in ['turn88_ppo1','turn88_ppo2']
 ref=root/'turn88_eval1'
 dst=root/('panel1227_'+model)
 dst.mkdir(exist_ok=True)
 for f in [*ref.glob('*.py'),ref/'timing.json',ref/'turn50.pt']:
  if f.name=='support.py':continue
  if f.name in ('turn_actor.py','branch.py','turn50.pt'):f=root/model/f.name
  if not (dst/f.name).exists():shutil.copy2(f,dst/f.name)
  assert sha(f)==sha(dst/f.name)
 txt=(ref/'support.py').read_text()
 txt=txt.replace('turn88_ppo1',model).replace('N==9','N==18').replace('for part88 in range(4):','for part88 in job["parts"]:').replace("d88=run/('part'+str(part88))","d88=run/('part'+str(part88))")
 compile(txt,'support.py','exec')
 if not (dst/'support.py').exists():(dst/'support.py').write_text(txt)
 assert (dst/'support.py').read_text()==txt
 return dst
def check(model):
 safe()
 for p in (D/'STOP',root/model/'dual/stop',root/'turn88_1227/STOP',D/'PAUSE_EVAL'):
  if p.exists():raise InterruptedError(p)
def evaluate(model,step,kind,part):
 check(model)
 dst=prepare(model)
 dual=root/model/'dual'
 w=dual/f'u{step:06}.pt'
 assert sha(w)==read(dual/f'report{step:06}.json')['sha']
 gates=read(root/'watch88_1227/falls.json')
 jobs=[next(g[k] for g in gates if g[k]['kind']==kind) for k in range(36)] if kind<5 else gates[kind-5]
 assert len(jobs)==36 and all(g['sku']==k for k,g in enumerate(jobs))
 key=f'{model}_u{step:06}_k{kind}_p{part}'
 tag=D/key
 tag.mkdir(exist_ok=True)
 job=dict(step=step,sha=sha(w),trials=jobs,parts=[part],script=sha(dst/'support.py'),gate_sha=sha(root/'watch88_1227/falls.json'))
 with open(tag/'lock','a') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX)
  if (tag/'done.json').exists():
   prev=read(tag/'done.json')
   assert prev['job']==job
   return prev['rows']
  with lease(key,16000) as (lock,a):
   check(model)
   run=tag/str(time.time_ns());run.mkdir()
   save(run/'job.json',job)
   path=run/'kit.log'
   with path.open('wb') as out:
    p=subprocess.Popen(['nice','-n','8',sys.executable,'-Bu','sim88.py','18','support',str(run)],cwd=dst,env=env(),stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),fd.fileno()))
    print('SIM',key,p.pid,run,time.ctime(),flush=True)
    released=False
    while p.poll() is None:
     if not released and 'POSE_PASS' in path.read_text(errors='ignore'):ready(a);released=True
     if (D/'STOP').exists() or (D/'PAUSE_EVAL').exists():(run/'stop').touch()
     time.sleep(3)
    txt=path.read_text(errors='ignore')
    assert p.returncode==0 and 'MULTI_FALL_DONE' in txt and 'POSE_PASS' in txt and not any(s in txt for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)')),str(path)
   rows=read(run/'trials.json')
   assert len(rows)==18 and [r['seed'] for r in rows]==[j['seed'] for j in jobs[part*18:part*18+18]]
   for r in rows:
    assert r['mode']=='holdout'
    if r['success']:assert r['stand_s']==1 and r['tilt']<=5 and r['err_m']<=.015 and r['motion_m']<=.002 and r['peak_force_N']<=50 and r['wrist_max_deg']<=8 and r['wrist_end_deg']<=5 and r['mouth_release_deg']<=8
   save(tag/'done.json',dict(job=job,run=str(run),rows=rows))
   print('OK',key,sum(r['success'] for r in rows),len(rows),flush=True)
   return rows
if __name__=='__main__':
 model=sys.argv[1];step=int(sys.argv[2]);part=int(sys.argv[3])
 for n in sys.argv[4:]:evaluate(model,step,int(n),part)