"""Read archived development traces; never send a brake command."""
import sys
sys.path.insert(0,'fixed02.XzOKnR59')
from rgbd_segment import Segment,sha
from lateral_rgbd import estimate
import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET


def measured_torso(d):
  urdf=d/'vision/fetch_basket_lift800.urdf'
  if sha(urdf)!='8396afba403db2c24ba17fdb866b7cb04a05340801e9429b5071af7994c4317b':
    raise ValueError('unexpected robot geometry')
  joint=ET.parse(urdf).find(".//joint[@name='torso_lift_joint']")
  origin=np.fromstring(joint.find('origin').get('xyz'),sep=' ')
  axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
  rotation=Rotation.from_euler('xyz',np.fromstring(joint.find('origin').get('rpy'),sep=' '))
  with np.load(d/'post_step.npz') as z:
    body=z['after'][85,8:].astype(float)
  if body.shape!=(10,) or not np.isfinite(body).all() or abs(np.linalg.norm(body[6:])-1)>1e-5:
    raise ValueError('invalid measured base pose')
  base=Rotation.from_quat(np.roll(body[6:],-1))
  torso=np.eye(4)
  torso[:3,:3]=(base*rotation).as_matrix()
  torso[:3,3]=body[3:6]+base.apply(origin+rotation.apply(axis*body[2]))
  return torso


def check_frames(base):
  # Audit only: the archived object origin must never enter the stop estimator.
  direct=[]
  frames=[]
  differences=[]
  for p in sorted(base.glob('*/lift8/*/result.json')):
    d=p.parent
    t=measured_torso(d)
    if (d/'lateral.json').exists():
      recorded=np.array(json.loads((d/'lateral.json').read_bytes())['torso'])
      direct.append([1000*np.linalg.norm(t[:3,3]-recorded[:3,3]),
                     np.degrees(Rotation.from_matrix(t[:3,:3].T@recorded[:3,:3]).magnitude())])
    start=json.loads((d/'start.json').read_bytes())
    mount=np.array(start['mount'])
    foot=np.array(start['foot'])
    rot=t[:3,:3]@mount[:3,:3].T
    frames.append([1000*np.linalg.norm(t[:3,3]-rot@mount[:3,3]-foot),
                   Rotation.from_matrix(rot).as_euler('ZYX',degrees=True)[0]])
    if start['case'] not in ('CherrySodaCan','MilkCoffeeCan'):
      continue
    with np.load(d/'initial.npz') as x:
      center,_,_=estimate(*(x[k] for k in ('head_rgb','head_depth_raw_mm','head_intrinsic_cv','head_cam2world_gl')),seg)
    old=mount[:2,0]@(center/1000-foot[:2]-mount[:2,3])
    corrected=t[:2,0]@(center/1000-t[:2,3])
    differences.append(1000*(old-corrected))
  print('direct poses: count, peak mm/deg',len(direct),np.max(direct,axis=0))
  print('frame reconstruction: count, min/max mm/yaw',len(frames),np.min(frames,axis=0),np.max(frames,axis=0))
  print('old minus corrected mm',len(differences),min(differences),max(differences))

f=Path('front400_v2/rgbd_front01')
assert sha(f/'model.json')=='4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1'
assert sha(Path('fixed02.XzOKnR59/rgbd_segment.py'))==json.loads((f/'model.json').read_bytes())['source']
from lift_path import kinematics
from depth_brake import stop_gap
fk,_=kinematics(Path.cwd())
assert __debug__
seg=Segment(f)
run=sys.argv[1] if len(sys.argv)>1 else 'matched_base03'
assert run in ('matched_base03','fixed_base01')
base=f.parent/'dev_controls'/run
if '--check-frames' in sys.argv:
 check_frames(base)
 sys.exit(0)
for i in range(180):
 if i%36 not in (8,19):continue
 for c in ('transfer_nominal','transfer_double'):
  d=base/c/'lift8'/f'{i:03}'
  if run=='fixed_base01' and not (d/'result.json').exists():continue
  with np.load(d/'initial.npz') as x:
   fit=estimate(*(x[k] for k in ('head_rgb','head_depth_raw_mm','head_intrinsic_cv','head_cam2world_gl')),seg)
  if fit is None:print(i,'no fit');continue
  center,ratio,radius=fit
  torso=measured_torso(d)
  depth=torso[:2,0]@(center/1000-torso[:2,3])
  assert json.loads((d/'station.json').read_bytes())['job']['split']=='transfer_dev'
  tr=list(map(json.loads,(d/'trace.jsonl').read_text().splitlines()))
  first=next(r['step'] for r in tr if r['attached'])-6
  q=np.array([r['limited'] for r in tr[:first+1]])
  gap=np.array([stop_gap(fk,q[k],20*(q[k]-q[k-1]),depth)*1000 for k in range(1,len(q))])
  if run=='fixed_base01':
   # Same approach ticks only. Post-step samples cease to be a counterfactual
   # once a candidate brake would change any command.
   with np.load(d/'post_step.npz') as z,np.load(d/'movie.npz') as m:
    actual=z['after'][86:87+first,:7].astype(float)
    np.testing.assert_allclose(q,m['action'][86:87+first,:7],rtol=0,atol=1e-6)
    assert len(actual)==len(q) and m['held'][86+first:92+first].all()
   physical=np.array([1000*(depth-fk(v)[0][0]) for v in actual])
   ready=.96<depth<1.04 and ratio>=.75 and 32<=radius<=39 and abs(torso[2,0])<1e-4
   k=int(np.argmin(gap))+1
   print(i,c,int(json.loads((d/'result.json').read_bytes())['passed']),bool(ready),
         k,round(min(gap),3),round(physical[k],3),round(min(physical),3),
         round(physical[first],3),round(float(ratio),3),round(float(radius),3))
   continue
  print(i,c,int(json.loads((d/'result.json').read_bytes())['passed']),first,round(min(gap),2),next((k+1 for k,g in enumerate(gap) if g<19),None))
