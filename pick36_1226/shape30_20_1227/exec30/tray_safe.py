"""Bound retries for the rare Kit initialization deadlock before the first log event."""
from common import *
def safe_launch(d,job,locks):
 width=len(job['groups'][0])
 assert all(len(g)==width for g in job['groups']) and job['scene']==scene
 src=inspect.getsource(dev13.simulate).replace("'8','pick'","str(WIDTH),'pick'").replace("pose['N']==8","pose['N']==WIDTH").replace("8400","19000")
 src=src.replace('for _ in range(330):','for iteration in range(330):').replace("                    time.sleep(2)", """                    if iteration>=40 and (d/'kit.log').read_text(errors='replace').count('\\n')<=2 and not (d/'job.json').exists():
                        p.terminate()
                        p.wait(timeout=20)
                        raise TimeoutError('Kit initialization stalled before the first log event')
                    time.sleep(2)""")
 assert 'p.terminate()' in src
 ns=dict(vars(dev13),WIDTH=width,WORKER=Path(__file__).resolve().parent/'tray_worker.py')
 exec(src,ns)
 for attempt in range(3):
  pause()
  d.mkdir()
  put(d/'request.json',job)
  try:
   ns['simulate'](d,job,locks)
   break
  except TimeoutError:
   if (d/'job.json').exists() or (d/'stop').exists() or (d/'kit.log').read_text(errors='replace').count('\n')>2 or attempt==2:raise
   d.rename(d.with_name(d.name+'.unstarted_'+str(time.time_ns())))
   time.sleep(4)
 assert read(d/('done_'+job['tag']+'.json'))==job
 log=(d/'kit.log').read_text(errors='replace')
 assert 'POSE_PASS' in log and not any(s in log for s in ('[Error]','will miss interactions','buffer overflow','out of memory','CUDA error','Traceback (most recent call last)'))
