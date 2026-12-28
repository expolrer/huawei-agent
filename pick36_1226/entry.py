from broad_side96 import broad_side
# Kinematic links are looked up by name, the sensor order is checked, never assumed.
sensors=[p+'/dual_nero/'+n for p in paths for n in links if n.startswith(('left_','right_'))]
cv=sv.create_rigid_contact_view(sensors,max_contact_data_count=N*512)
sids=list(cv.sensor_paths)
assert set(sensors)==set(sids),(len(sensors),len(sids),set(sensors)-set(sids))
se=np.array([int(p.split('/')[2][1:]) for p in sids]);sn=[p.split('/')[-1] for p in sids]
def tilt(x):return np.rad2deg(np.arccos(np.clip(1-2*(x[...,3]**2+x[...,4]**2),-1,1)))
def check_report():
 assert arm.get_dof_positions().device.type=='cuda'
 f,pt,normal,sep,counts,inds,ids=cv.get_raw_contact_data(1/240)
 assert counts.is_cuda and ids.is_cuda
 print('CONTACT_STREAM',len(sids),counts.shape,ids.dtype)
check_report()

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
