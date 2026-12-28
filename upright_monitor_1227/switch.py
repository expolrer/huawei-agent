from pathlib import Path
import os,sys,time,shutil,fcntl,json,hashlib,subprocess,traceback
D=Path(__file__).resolve().parent;root=D.parent
split=root/'split88_1226';prev=root/'turn88_ppo1';parent=prev/'dual';new=root/'turn88_ppo2';run=new/'dual'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 if any(p.exists() for p in [root/'watch88_1227/PAUSE',split/'dual/stop',root/'turn88_1227/STOP',parent/'stop',run/'stop',run/'pause_after_batch',D/'STOP']):raise InterruptedError('pause flag')
def dispatch(path):
 for i in range(180):
  check()
  if all(int(subprocess.check_output(['nvidia-smi','-i',str(n),'--query-gpu=memory.free','--format=csv,noheader,nounits']))>13500 for n in range(2)):break
  time.sleep(2)
 else:raise RuntimeError('5080 unavailable')
 print('LAUNCH',path,time.ctime(),flush=True)
 return subprocess.call(['bash','dispatch.sh','18'],cwd=path)
def main():
 guard=open(D/'switch.lock','a');fcntl.flock(guard,fcntl.LOCK_NB|fcntl.LOCK_EX)
 pause=parent/'pause_after_batch'
 stamp=(parent/'stamp').read_text().strip()
 assert stamp=='1798303620211581690' and not run.exists() and not pause.exists()
 check()
 for i in range(4):
  pid=(parent/f'pid{i}').read_text().strip()
  assert stamp in Path('/proc',pid,'cmdline').read_text()
 assert read(D/'gate.json')['test']['miss']<read(D/'gate.json')['oldtest']['miss']
 assert sha(new/'turn50.pt')==sha(D/'turn50.pt')
 print(time.ctime(),'DRAIN',stamp,flush=True)
 token='turn88_ppo2 '+stamp
 with pause.open('x') as f:f.write(token)
 subprocess.run(['flock','-w','950',str(split/'dispatch.lock'),'true'],check=True)
 assert token==pause.read_text() and stamp==(parent/'stamp').read_text().strip()
 check()
 assert all('PAUSED' in (prev/(parent/f'log{i}').read_text().strip()).read_text(errors='ignore') for i in range(4))
 st=read(parent/'state.json');u=st['updates']
 assert sha(parent/st['checkpoint'])==st['sha']==read(parent/f'report{u:06}.json')['sha']
 pause.unlink()
 try:
  run.mkdir()
  for n in ['state.json',st['checkpoint'],f'report{u:06}.json']:shutil.copy2(parent/n,run/n)
  shutil.copy2(parent/'state.json',new/'parent.json')
  print(time.ctime(),'PARENT',u,st['sha'],flush=True)
  if dispatch(new)!=0:raise RuntimeError('dispatch failed')
 except Exception:
  traceback.print_exc()
  check()
  state=read(run/'state.json') if (run/'state.json').exists() else st
  if state['updates']==u and read(parent/'state.json')==st and not pause.exists():
   print('NO_COMMIT_RESUME_PARENT',flush=True)
   sys.exit(dispatch(prev))
  raise
if __name__=='__main__':main()