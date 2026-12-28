"""Reproduce saved wrist spans; hypothetical projections only, not motion clearance."""
import sys,numpy as np
import hashlib,json
from pathlib import Path
sys.path.insert(0,'berryReverse29.LXbiul55')
from audit_multi_pose import checked,sources
sources(Path('berryReverse29.LXbiul55'),'6900a5c56ee0849389a360615df491a4b47d56608e8594b6bc7ffe64368706fa')
if not __debug__:raise RuntimeError('assertions required')
from can_visual_closure import Meridian,load_mesh,package_asset,read_views,FRAMES,exclude_shelf,track
from full_shelf_temporal_track import radial_depth,visual_matrix
case='BerryEnergyCan'
assets=Path.cwd().parents[1]/'shelf_recovery_assets_v01'
model=Meridian.from_rings(load_mesh(package_asset(assets,case)))
for name in ['berryReverse29.LXbiul55','berrySlowOpen29.iw1JW6AV']:
 folder=Path(name)/'vision'/(case+'_tip')
 digest=('1e9b04af0bb5e489568373fef34adaa4a62eaf3d06d345148360c1f2e72a5c7a' if 'Reverse' in name else
         '1d85d220d284cfbdb4f5f73c8ccc1f4d844d5ff534f3ff49cedc69f1a49c4d19')
 doc=json.loads(checked(folder.parent/'full_shelf_visual_readback.json',digest))
 t,=[trial for trial in doc['trials'] if trial['case']==case]
 assert t==json.loads((folder/'visual_trial.json').read_bytes())
 assert t['active_view']['reason']=='open approach visual ambiguity'
 frame=np.array(t['shelf_from_world'])
 before=read_views(folder/'upright.npz',frame)
 frames={k:read_views(folder/(k+'.npz'),frame) for k in FRAMES}
 region=np.array(t['search_box_shelf_m'],float)
 region[:,0]+=np.array([-1,1])*model.z[-1]
 shelf=load_mesh(folder.parent/'scene/shelf_metal_lateral_gap2.glb')
 for views in frames.values():exclude_shelf(views,shelf,region)
 fit,_=track(before,frames,np.array(t['nominal_box_shelf_m']),np.array(t['search_box_shelf_m']),model,frontal=True,bridge=True)
 for obs in t['active_view']['observations']:
  path=folder/('open_%s.npz'%obs['step'])
  depth,rgb,k,pose=read_views(path,frame)['wrist']
  expected=radial_depth(model,visual_matrix(fit),depth.shape,k,pose)
  y,x=np.where(np.isfinite(expected)&np.isfinite(depth)&(depth>.08)&(abs(depth-expected)<=.003))
  assert len(x)==obs['wrist']['nominal']['matching']
  print(name,obs['step'],len(x),obs['wrist']['nominal']['matching'],depth.shape,x.min(),x.max(),y.min(),y.max(),np.ptp(x),np.ptp(y))
  if obs['step']!=t['active_view']['scheduled'][1]:continue
  for axis in (0,2):
   spans=[]
   for mm in range(-6,13):
    v=pose.copy()
    v[:3,3]+=pose[:3,axis]*mm/1000
    e=radial_depth(model,visual_matrix(fit),depth.shape,k,v)
    yy,xx=np.where(np.isfinite(e))
    spans.append(int(np.ptp(xx)))
   print(axis,spans)
