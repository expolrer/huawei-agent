import os,fcntl,sys,time,json,subprocess,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent/'split88_1226'
sys.path.insert(0,str(base));import lease
Path('/proc/self/oom_score_adj').write_text("850")
os.chdir(here)
def checks():
 lease.guard()
 assert not any(s.exists() for s in [here/'STOP',here.parent/'PAUSE',here.parent/'pick36_1226/shape30_20_1227/wide10/stop'])
 assert shutil.disk_usage(here).free>40*2**30
def test(t):
 assert t.isalnum() and (here/(t+'.json')).is_file() and not (here/t).exists()
 while True:
  checks()
  with (base/'gpu2.lock').open('a') as card:
   fcntl.flock(card,fcntl.LOCK_EX)
   with (base/'gpu2_start.lock').open('a') as start:
    fcntl.flock(start,fcntl.LOCK_EX)
    checks()
    ram=int(Path('/proc/meminfo').read_text().split("MemAvailable:")[1].split()[0])/1048576
    if ram>=37 and int(lease.query('memory.free'))>=19500:
     env=lease.env()
     env.update(TEST_ID=t,PATH=str(Path(sys.executable).parent)+':'+env['PATH'])
     print('START',t,ram,time.ctime(),flush=True)
     with open(t+'.log','x') as log:
      subprocess.run([sys.executable,'-Bu','stand33.py','r88a'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(card.fileno(),start.fileno()))
     assert 'COMPLETE ' in (here/(t+'.log')).read_text(errors='ignore')
     print('FINISH',t,time.ctime(),flush=True)
     return
  time.sleep(11)
with open('standby.lock','a') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 for name in sys.argv[1:]:test(name)