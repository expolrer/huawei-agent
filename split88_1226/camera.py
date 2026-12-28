from sim.asset_spec import CAMERAS
head=CAMERAS['top'];wrist=CAMERAS['left_wrist']
# Fixed optical centre, 150 deg virtual wrist lens for active control; canonical first frame.
wide_focal=18./np.tan(np.deg2rad(75.))
def camera_pose(wide):
 t=arr(arm.get_link_transforms())
 # Head is mounted at the CAD position. A constant yaw/pitch aims at the left working volume.
 p=np.array(head.xyz_m)
 orient=np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p.tolist()),Gf.Vec3d(.453,DY,.256),Gf.Vec3d(0,0,1)).GetInverse()).T.copy()
 static=np.eye(4);static[:3,:3]=R.from_quat(np.roll(wrist.quat_wxyz,-1)).as_matrix();static[:3,3]=wrist.xyz_m
 if wide:static[:3,:3]=static[:3,:3]@rx(np.deg2rad(14.))@rz(np.pi/2)
 mats=[]
 for spec_cam,local in ((head,orient),(wrist,static)):
  parent=t[:,links.index(spec_cam.parent_link)]
  T=np.tile(np.eye(4),(N,1,1))
  T[:,:3,:3]=R.from_quat(parent[:,3:]).as_matrix()
  T[:,:3,3]=parent[:,:3]
  mats.extend(T@local)
 return np.array(mats)
def hand_up():
 q=arr(arm.get_link_transforms()[:,links.index(wrist.parent_link),3:])
 return -R.from_quat(q).as_matrix()[:,:,0]
def make_views(extra=False):
 cams=[];views=[]
 for e in range(N if extra else 2*N):
  path=f'/World/Wide{e:02}' if extra else f'/World/Depth{e:02}'
  cam=G.Camera.Define(s,path);views.append(cam.AddTransformOp())
  cam.CreateFocalLengthAttr(float(wide_focal) if extra else (25.68 if e<N else 22.185));cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(27.);cam.CreateClippingRangeAttr(Gf.Vec2f(.008,3.5))
  cams.append(path)
 prod=rep.create.render_product_tiled(cameras=cams,tile_resolution=(192,144),name='WristFixed' if extra else 'DualUpright88')
 depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane',device='cpu',do_array_copy=True)
 ids=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast',init_params={'colorize':False},device='cpu',do_array_copy=True)
 for a in [depth,ids]:a.attach([prod.path])
 return views,prod,depth,ids
views,prod,depthann,idann=make_views()
wviews,wprod,wdepth,wids=make_views(True)
import omni.physxfabric
def observe(ks,first=False):
 sim.get_physics_simulation_view().update_articulations_kinematic()
 omni.physxfabric.get_physx_fabric_interface().update(sim.get_simulation_time(),1/240)
 global cam_mats,wrist_focal
 cam_mats=camera_pose(not first)
 wrist_focal=22.185 if first else wide_focal
 for op,T in zip(views,cam_mats):op.Set(Gf.Matrix4d(*T.T.flatten().tolist()))
 wide_mats=camera_pose(True) if first else cam_mats
 for op,T in zip(wviews,wide_mats[N:]):op.Set(Gf.Matrix4d(*T.T.flatten().tolist()))
 for _ in range(2 if first else 1):rep.orchestrator.step(rt_subframes=1,pause_timeline=False,delta_time=0.,wait_for_render=True)
 if not tl.is_playing():tl.play();tl.commit()
 z=np.asarray(depthann.get_data()).copy();ins=idann.get_data()

 labels=ins['info']['idToLabels'];ids=np.asarray(ins['data']).copy()

 def tiles(x):
  return x.reshape(x.shape[0]//144,144,x.shape[1]//192,192).transpose(0,2,1,3).reshape(-1,144,192)[:2*N]
 z=tiles(z);ids=tiles(ids)
 w_label=labels
 if not first:
  depth2=tiles(np.asarray(wdepth.get_data()).copy())[:N]
  inst2=wids.get_data()
  id2=tiles(np.asarray(inst2['data']).copy())[:N]
  w_label=inst2['info']['idToLabels']
  z=np.concatenate([z[:N],depth2]);ids=np.concatenate([ids[:N],id2])
 result=[]
 for e,k in enumerate(list(ks)*2):
  if e==N:labels=w_label
  values,cnts=np.unique(ids[e],return_counts=True)
  key=paths[e%N]+'/Stock/sku_%03d'%(int(k)*3)
  vis=[int(v) for v in values if key in str(labels.get(str(v),labels.get(int(v),'')))]
  target=np.isin(ids[e],vis)
  valid=np.isfinite(z[e])&(z[e]>.02)&(z[e]<3.5)
  mm=np.rint(np.where(valid,z[e],0)*1000).astype(np.uint16)
  result.append(np.stack((mm[1::2,1::2],target[1::2,1::2].astype(np.uint16))))
 result=np.concatenate([np.stack(result[:N]),np.stack(result[N:])],1)
 if first:print('PIXELS',list(zip(map(int,ks),result[:,1::2].sum((2,3)).astype(int).tolist())),flush=True)
 return result
exec(compile((here/'entry.py').read_text(),str(here/'entry.py'),'exec'),globals())
