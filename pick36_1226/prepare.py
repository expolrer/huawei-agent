from pathlib import Path
root=Path(__file__).resolve().parent
base=root.parent/'depth88_v3'
for f in ('main88.py','skill96_ref.py','skill_path96_ref.py','broad_side96.py'):
 (root/f).write_bytes((base/f).read_bytes())
def read(f):return (base/f).read_text()
s=read('sim88.py').replace("('5080' if card==0 else '4090')","'5080'").replace("card=int(os.environ['CARD'])","card=int(os.environ['CARD']);assert card==1")
s=s.replace('app=SimulationApp(dict(', 'app=SimulationApp(dict(extra_args=["--/app/fastShutdown=true","--/plugins/carb.tasking.plugin/threadCount=3","--/plugins/omni.tbb.globalcontrol/maxThreadCount=3","--/persistent/isaac/asset_root/timeout=10"],')
(root/'sim88.py').write_text(s)
s=read('camera.py')
# Use the same wide wrist lens throughout the new collection.
s=s.replace('wviews,wprod,wdepth,wids=make_views(True)','').replace('25.68 if e<N else 22.185','25.68 if e<N else float(wide_focal)').replace('cam_mats=camera_pose(not first)','cam_mats=camera_pose(True)').replace('wrist_focal=22.185 if first else wide_focal','wrist_focal=wide_focal')
s=s[:s.index(' wide_mats=')]+s[s.index(' for _ in range(2 if first'):]
s=s[:s.index(' if not first:')]+s[s.index(' result=[]'):]
s=s.replace('mm[1::2,1::2],target[1::2,1::2].astype','mm,target.astype')
(root/'camera.py').write_text(s)
s=read('entry.py').split('def initial(')[0]
s+="""
print('PICK_READY',os.getpid(),N,flush=True)
idx=int(extra[0])
for tick in range(1200):
 if (run/'stop').exists():break
 job=run/'job.json'
 if job.exists():
  batch=json.loads(job.read_text())
  fn=here/batch['file']
  assert sha(fn)==batch['sha']
  exec(compile(fn.read_text(),str(fn),'exec'),globals())
  if not (run/'job.json').exists():raise RuntimeError('Lost request')
  job.rename(run/('done_'+batch['tag']+'.json'))
  print('IDLE',batch['tag'],flush=True)
  if batch.get('finish'):break
  continue
 time.sleep(1)
"""
(root/'entry.py').write_text(s)
