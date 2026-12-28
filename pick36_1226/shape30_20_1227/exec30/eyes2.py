"""Camera streams. Instance IDs are used for reference annotation and offline measurement only."""
rgbann88=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=True)
rgbann88.attach([prod.path])
def stream88(indices,first,measure=True):
 sim.get_physics_simulation_view().update_articulations_kinematic()
 omni.physxfabric.get_physx_fabric_interface().update(sim.get_simulation_time(),1/240)
 global cam_mats,wrist_focal
 cam_mats=camera_pose(True)
 wrist_focal=wide_focal
 for op,T in zip(views,cam_mats):op.Set(Gf.Matrix4d(*T.T.flatten().tolist()))
 for _ in range(3 if first else 1):rep.orchestrator.step(rt_subframes=1,pause_timeline=False,delta_time=0.,wait_for_render=True)
 if not tl.is_playing():tl.play();tl.commit()
 def tile88(x):
  x=np.asarray(x);x=x.reshape(x.shape[0]//144,144,x.shape[1]//192,192,*x.shape[2:]).swapaxes(1,2).reshape(-1,144,192,*x.shape[2:])[:2*N]
  return np.stack((x[:N],x[N:]),axis=1)
 z=tile88(depthann.get_data())
 rgb=tile88(rgbann88.get_data())[...,:3].copy()
 if first:print('CAM88',z.shape,rgb.shape,rgb.dtype,float(rgb.std()),flush=True)
 assert z.shape==(N,2,144,192) and rgb.shape==z.shape+(3,) and rgb.dtype==np.uint8 and rgb.max()>0
 mm=np.rint(np.where(np.isfinite(z)&(z>.02)&(z<3.5),z,0)*1000).astype(np.uint16)
 mask=np.zeros_like(mm,dtype=np.uint8)
 if measure:
  ins=idann.get_data();lab=ins['info']['idToLabels'];seg=tile88(ins['data'])
  for e,j in enumerate(indices):
   key=paths[e]+'/Stock/sku_%03d'%int(j)
   codes=[v for v in np.unique(seg[e]) if key in str(lab.get(str(v),lab.get(int(v),'')))]
   mask[e]=np.isin(seg[e],codes)
 mat=cam_mats.reshape(2,N,4,4).transpose(1,0,2,3).copy()
 mat[:,:,:3,3]-=offsets[:,None]
 return rgb,mm,mat,mask
def stock88(orders):
 before=arr(start)
 canonical=np.asarray([o['q'] for o in items],dtype=np.float32)[:,[1,2,3,0]]
 before[:,:,3:]=canonical
 before[:,:,:3]=np.array([o['xyz'] for o in items])
 before[:,:,2]=np.array([.18+.4*o['level'] for o in items])
 for e,j in enumerate(orders):
  k=j['sku'];a=3*k
  # Previously sold copies are parked out of view on the physical floor behind the unit.
  for l in range(j['depth']):before[e,a+l,:3]=[2.45,.34*l,-.605]
  if 'swaps' in j:
   for w,v in j['swaps']:
    assert w!=v and k not in (w,v)
    for q,r in ((w,v),(v,w)):
     sel=slice(q*3,q*3+3)
     before[e,sel,1]+=items[3*r]['xyz'][1]-items[3*q]['xyz'][1]
     before[e,sel,2]=.18+.4*items[3*r]['level']
  before[e,a+j['depth']:a+3,0]+=j.get('dx',0.)
  before[e,a+j['depth'],1]+=j.get('dy',0.)
 return before

def station88(gs,ys,lvs):
 sx=np.array([[0.,.055,.076][j['depth']] for j in gs])
 sy=np.array([.135 if (j['sku']%12==11 and j['depth']>=1) else 0. for j in gs])
 sx+=np.array([g.get('station_x',0.) for g in gs])
 sy+=np.array([g.get("lateral_station",0.) for g in gs])
 t=cuda(np.stack([target(READY_Q16,lv) for lv in lvs]))
 root=cuda([[BASE_X+x,y+dy-DY,-.605,0.,0.,0.,1.] for x,dy,y in zip(sx,sy,ys)]);root[:,:3]+=offs
 arm.set_root_transforms(root,ai);arm.set_root_velocities(torch.zeros_like(root[:,:6]).contiguous(),ai)
 arm.set_dof_positions(t,ai);arm.set_dof_velocities(torch.zeros_like(t),ai);arm.set_dof_position_targets(t,ai)
 return root,t,np.c_[sx,sy]
