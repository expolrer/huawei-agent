from pathlib import Path
import sys,os,fcntl,time,subprocess,json
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parent))
from common import *
from tray_safe import safe_launch
def proceed():
 pause()
 if any((X/f).exists() for f in ['stop','PAUSE']):raise InterruptedError('manual stop')
def runjob(tag,file,groups,**kw):
 proceed()
 key=X/tag
 job=dict(tag=tag,file=str(X/file),sha=sha(X/file),scene=scene,groups=groups,finish=True,**kw)
 if key.exists() and (key/f'done_{tag}.json').exists():
  assert read(key/f'done_{tag}.json')==job
 else:
  with (X/(tag+'.lock')).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
   assert guard()['scene']==scene
   safe_launch(key,job,[lock])
 return key
if __name__=='__main__':
 if sys.argv[1]=='catalog':
  g=[[dict(sku=k,depth=j) for k in range(i,i+18)] for j in range(3) for i in (0,18)]
  runjob(sys.argv[2],'catalog.py',g,eyes=sha(X/'eyes.py'))
