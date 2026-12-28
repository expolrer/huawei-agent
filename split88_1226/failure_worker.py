"""Re-check policy commands and failures for each completed holdout batch on GPU 2."""
from pathlib import Path as P
import os,sys,subprocess,fcntl,time,json,hashlib
from lease import base,guard,query,env
os.chdir(base)
lock=open('failure_worker.lock','a')
fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
ev=base.parent/'eval4090_1226'/'evidence'
parent=int(P('validation.pid').read_text())
def active():
 try:return b'validation.py' in P(f'/proc/{parent}/cmdline').read_bytes()
 except FileNotFoundError:return False
def read(path):return json.loads(path.read_bytes())
def valid(step):
 p=ev/f'analysis{step:06}.json'
 if not p.is_file():return False
 r=read(p)
 assert r['step']==step and r['gpu']==2 and r['sha']==hashlib.sha256(P(f'dual/u{step:06}.pt').read_bytes()).hexdigest()
 assert max(r['max_action_error'],r['max_error'])<1e-5
 return True
assert active() and valid(32)
print('READY',parent,query('name'),flush=True)
while True:
 if P('pause4090').exists():break
 work=[int(f.stem[4:]) for f in sorted(ev.glob('eval[0-9]*.json')) if not valid(int(f.stem[4:]))]
 if not work:
  if not active():break
  time.sleep(20);continue
 n=work[0]
 guard()
 with open('gpu2_start.lock','a') as mutex:
  fcntl.flock(mutex,fcntl.LOCK_EX)
  if int(query('memory.free'))>=5400:
   guard()
   subprocess.run([sys.executable,'-Bu','analyze4090.py',str(n)],check=True,env=env())
   assert valid(n)
   continue
 time.sleep(10)
