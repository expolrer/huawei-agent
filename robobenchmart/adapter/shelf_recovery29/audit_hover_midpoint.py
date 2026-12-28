"""Offline paired depth quantization diagnostic on archived hover captures only."""
import sys
from pathlib import Path
import numpy as np

from audit_hover_sampling import check_pair, phases
d=Path(sys.argv[1])
from short_bottle_upright_audit import read_views
from radial_pose import RadialProfile
from full_shelf_temporal_track import refine_held_profile,confirm_wrist_against_offsets,axial_witness
z=np.load(d/'hover_visual_inputs.npz')
m=RadialProfile(z['z'],z['radius'])
pose=z['pose'];colors=z['colors']
v=read_views(d/'unresolved_detail.npz',z['shelf_from_world'],match_sensor=True)
fine=read_views(d/'hover_native512.npz',z['shelf_from_world'],match_sensor=True)
check_pair(v,fine)

from full_shelf_temporal_track import prior_head_views
p=read_views(d/'aisle_stereo_detail.npz',z['shelf_from_world'],match_sensor=True)
print('baseline mm',1000*np.linalg.norm(v['wrist'][3][:3,3]-p['wrist'][3][:3,3]),flush=True)
from full_shelf_temporal_track import radial_depth
def crop(view):
 depth,rgb,k,cam=view
 y,x=np.where(np.isfinite(radial_depth(m,pose,depth.shape,k,cam)))
 a,b=max(0,y.min()-50)//2*2,max(0,x.min()-50)//2*2
 s=np.s_[a:y.max()+51,b:x.max()+51]
 k=k.copy();k[:2,2]-=[b,a]
 return depth[s],rgb[s],k,cam
w={key:crop(value) for key,value in v.items()}
prior={'wrist':p['wrist']}
for key,cam in zip(('head','right_head'),prior_head_views(v['wrist'][3],p)):
 prior[key]=(*crop(cam)[:3],p[key][3])
def midpoint(view):
 z=view[0]
 ok=np.isfinite(z)&(z>0)
 if not ok.any() or np.max(abs(z[ok]*1000-np.rint(z[ok]*1000)))>.002:
  raise ValueError("expected integer millimetre bins")
 return (np.where(ok,z+.0005,z),*view[1:])
raw=w['wrist']
mid=midpoint(raw)
r=refine_held_profile(mid,pose,m,colors,fixed=w,pooled=True,prior=prior)
print(r['status'],r['view_counts'],r.get('position_spread_mm'),r.get('angle_spread_deg'),r.get('wrist',{}).get('score_margin'),r['fits'])
if 'pose' in r:
 a=np.array(r['pose'])
 fit=dict(origin_m=a[:3,3].tolist(),upright=a[:3,2].tolist())
 print("original depth margin",confirm_wrist_against_offsets(raw,fit,m,colors,exact_profile=True)['score_margin'])
 b=refine_held_profile(mid,a,m,colors)
 print('recheck',b['status'],b.get('wrist',{}).get('score_margin'),b.get('position_spread_mm'))
 for key,cam in [('native',fine['wrist']),*phases(fine['wrist'])]:
  x=crop(cam)
  y=midpoint(x)
  print(key,[confirm_wrist_against_offsets(t,fit,m,colors,exact_profile=True)['score_margin'] for t in (x,y)])
