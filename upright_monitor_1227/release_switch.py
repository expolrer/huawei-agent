from pathlib import Path
import os,sys,time,shutil,fcntl,json,hashlib,subprocess,traceback
D=Path(__file__).resolve().parent;root=D.parent
split=root/'split88_1226';prev=root/'turn88_ppo1';parent=prev/'dual';new=root/'turn88_ppo2';run=new/'dual'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 if any(p.exists() for p in [root/'watch88_1227/PAUSE',split/'dual/stop',root/'turn88_1227/STOP',parent/'stop',run/'stop',D/'STOP']):raise InterruptedError('pause flag')
def dispatch(path):
 for i in range(180):
  check()
  if all(int(subprocess.check_output(['nvidia-smi','-i',str(n),'--query-gpu=memory.free','--format=csv,noheader,nounits']))>13500 for n in range(2)):break
  time.sleep(2)
 else:raise RuntimeError('5080 unavailable')
 print('LAUNCH',path,time.ctime(),flush=True)
 return subprocess.call(['bash','dispatch.sh','18'],cwd=path)
def patch():
 guard=open(D/'release.lock','a');fcntl.flock(guard,fcntl.LOCK_NB|fcntl.LOCK_EX)
 check()
 stamp=(run/'stamp').read_text().strip()
 assert stamp=='1798361978946525607'
 pause=run/'pause_after_batch';token='reward-release-'+stamp
 for i in range(4):
  pid=(run/f'pid{i}').read_text().strip()
  assert stamp in Path('/proc',pid,'cmdline').read_text()
 old=new/'records'/stamp
 assert all(sha(new/k)==sha(old/k) for k in ['reward_live.py','physics.py','turn50.pt','train.py','policy.py','ppo.py'])
 assert sha(new/'reward_live.py')==sha(D/'reward_live.py')
 assert sha(D/'reward_release.py')==read(D/'release_check.json')['sha']
 reward=(D/'reward_release.py').read_text()
 original=(new/'physics.py').read_text()
 start='rows.append(dict(held_ticks='
 assert original.count(start)==1
 phys=original.replace(start,'rows.append(dict(slide_mm=float(shape88.slide_mm[e]),escape=float(shape88.escape[e]),brush=float(shape88.brush[e]),held_ticks=')
 files={'reward_live.py':reward,'physics.py':phys}
 for key,contents in files.items():compile(contents,key,'exec')
 def install(key,content):
  tmp=new/(key+'.release.tmp')
  tmp.write_text(content);tmp.replace(new/key)
 print(time.ctime(),'DRAIN',stamp,flush=True)
 with pause.open('x') as f:f.write(token)
 subprocess.run(['flock','-w','950',str(split/'dispatch.lock'),'true'],check=True)
 assert token==pause.read_text() and stamp==(run/'stamp').read_text().strip()
 check()
 assert all('PAUSED' in (new/(run/f'log{i}').read_text().strip()).read_text(errors='ignore') for i in range(4))
 st=read(run/'state.json');u=st['updates']
 assert sha(run/st['checkpoint'])==st['sha']==read(run/f'report{u:06}.json')['sha']
 assert all(sha(new/k)==sha(old/k) for k in files)
 print(time.ctime(),'REWARD_PARENT',u,st['sha'],flush=True)
 try:
  for k,v in files.items():install(k,v)
  (D/'release_parent.json').write_text(json.dumps(dict(step=u,parent=st['sha'],old_stamp=stamp,new={k:sha(new/k) for k in files}),indent=2))
  assert token==pause.read_text()
  pause.unlink()
  if dispatch(new)!=0:raise RuntimeError('dispatch returned nonzero')
 except Exception:
  traceback.print_exc()
  check()
  if read(run/'state.json')['sha']==st['sha']:
   if pause.exists() and pause.read_text()==token:pause.unlink()
   if not pause.exists():
    print('NO_COMMIT_ROLLBACK',flush=True)
    for k in files:install(k,(old/k).read_text())
    sys.exit(dispatch(new))
  raise
if __name__=='__main__':patch()