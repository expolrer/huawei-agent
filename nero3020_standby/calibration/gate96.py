"""Check this run's outputs, and invalidate verification after any change of scene."""
from pathlib import Path
import sys, json, os, socket, time, hashlib, re
import numpy as np,cv2
home=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gate(run):
 assert __debug__ and re.fullmatch('[a-z0-9_]+',run)
 c=home/'checks'/run
 data=json.loads((c/'model.json').read_text())
 assert data['host']==socket.gethostname() and len(data['products'])==108 and data['sku']==36
 idx=home/'yam_index.json'
 assert sha(idx)==data['index']=='7a8bf3f99db99cc98d64da7372ff06e815537205c6649a3c68e0a0059cb59760'
 for path,digest in json.loads(idx.read_text()).items():
  if path.startswith(('portable/','open_nero/','teleop/','sim/')) or path.endswith('.py') or path=='stock36.csv':
   assert sha(home/'work'/path)==digest,path
 for stage in ('verify','push','station','live'):
  log=c/(stage+'.log')
  assert log.stat().st_mtime>=data['time']
  txt=log.read_text(errors='replace')
  assert ('FINISHED' if stage!='live' else 'PASS 180 57 ') in txt,stage
  assert not re.search('CUDA error|out of memory|Failed to create any GPU device|invalid rigid body',txt,re.I)
 v=home/'work/out'/('verify_'+run)
 p=home/'work/out'/('push_'+run)
 for out in [v/'stability.json',v/'monitor.npz',p/'test.json',p/'impulse.npz']:
  assert out.stat().st_mtime>=data['time']
 stations=json.loads((home/'work/out'/('station_'+run)/'stations.json').read_text())['positions']
 assert [r['k'] for r in stations]==list(range(36)) and all(r['link_m']<.003 and r['link_deg']<1 and r['stock_m']<.003 and r['base_m']<.003 and r['lift_error']<.003 and r['q_error']<.015 for r in stations)
 stats=json.loads((v/'stability.json').read_text())
 assert abs(stats['mass_kg']-data['kg'])<.0001 and stats['monitor_s']>=10 and stats['hz']==240
 assert stats['all']['count']==108 and stats['all']['outliers']==[] and len(stats['per_item'])==108
 series=np.load(v/'monitor.npz')['poses']
 assert series.shape==(101,108,7) and np.isfinite(series).all()
 push=json.loads((p/'test.json').read_text())
 assert push['count']==36 and max(push['linear_rel_max'],push['angular_rel_max'])<.01
 assert push['max_tilt_deg']>10 and push['surface_changes']>5
 for k in ['full','aisle','lineup']+['%02d'%i for i in range(36)]:
  img=cv2.imread(str(v/(k+'.jpg')))
  assert img is not None and img.std()>4 and 3<img.mean()<252,k
 return dict(host=data['host'],run=run,version=data['stage'],rigids=108,assets=36,station_count=len(stations),max_link_error_mm=max(r['link_m'] for r in stations)*1000,kg=data['kg'],static=stats['all'],dynamic=push,images=39)
if __name__=='__main__':
 record=gate(sys.argv[1]);print(record)
 (home/'checks'/sys.argv[1]/'passed.json').write_text(json.dumps(record,indent=2))
