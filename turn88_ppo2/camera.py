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
 depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane',device='cuda',do_array_copy=False)
 ids=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast',init_params={'colorize':False},device='cuda',do_array_copy=False)
 for a in [depth,ids]:a.attach([prod.path])
 return views,prod,depth,ids
views,prod,depthann,idann=make_views()
import omni.physxfabric, warp as wp
from time import perf_counter as tic88
testing=mode=='support' and os.getenv('CHECK_SENSORS')=='1'
wviews,wprod,wdepth,wids=make_views(True)
headprod=rep.create.render_product_tiled(cameras=[f'/World/Depth{j:02}' for j in range(N)],tile_resolution=(192,144),name='LiveHead')
headd=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane',device='cuda',do_array_copy=False)
headi=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation_fast',init_params={'colorize':False},device='cuda',do_array_copy=False)
for ann in [headd,headi]:ann.attach([headprod.path])
cam_stats=collections.Counter()
target_re=re.compile(r'^/World/E(\d+)/Stock/sku_(\d+)(?:/|$)')
table_cache={}
def tiles88(data,n):
 z=wp.to_torch(data)
 assert z.is_cuda and z.numel()==z.shape[0]*z.shape[1] and z.shape[0]%144==0 and z.shape[1]%192==0
 if z.dtype==torch.uint32:z=z.view(torch.int32)
 return z[1::2,1::2].reshape(z.shape[0]//144,72,z.shape[1]//192,96).transpose(1,2).reshape(-1,72,96)[:n]
def pack88(depth,inst,ks,slot):
 n=len(ks)
 z=tiles88(depth,n)
 ids=tiles88(inst['data'],n).long()
 labels=inst['info']['idToLabels']
 if slot not in table_cache or labels!=table_cache[slot][0]:
  mapping={}
  for i,path in labels.items():
   m=target_re.match(str(path))
   if m:mapping[int(i)]=int(m[1])*108+int(m[2])
  assert mapping and min(mapping)>=0 and max(mapping)<1<<24
  lut=np.full(max(mapping)+2,-1,dtype=np.int32)
  lut[list(mapping)]=list(mapping.values())
  table_cache[slot]=(dict(labels),torch.as_tensor(lut,device='cuda'))
  cam_stats['rebuilds']+=1
 lut=table_cache[slot][1]
 keys88=torch.as_tensor([e%N*108+int(k)*3 for e,k in enumerate(ks)],device='cuda',dtype=torch.int32)[:,None,None]
 mask=lut[torch.where((ids>=0)&(ids<len(lut)),ids,len(lut)-1)]==keys88
 mm=torch.round(torch.where((z>.02)&(z<3.5),z,0.)*1000.)
 return torch.stack([mm,mask],1).to(torch.int16)
def cpu_ref88(depth,inst,ks):
 def blocks(z):
  z=z.numpy().copy()
  return z.reshape(z.shape[0]//144,144,z.shape[1]//192,192).transpose(0,2,1,3).reshape(-1,144,192)[:len(ks)]
 z=blocks(depth);ids=blocks(inst['data']);labels=inst['info']['idToLabels'];result=[]
 for e,k in enumerate(ks):
  key=paths[e%N]+'/Stock/sku_%03d'%(int(k)*3)
  vis=[int(v) for v in np.unique(ids[e]) if key in str(labels.get(str(v),labels.get(int(v),'')))]
  valid=np.isfinite(z[e])&(z[e]>.02)&(z[e]<3.5)
  mm=np.rint(np.where(valid,z[e],0)*1000).astype(np.int16)
  result.append(np.stack((mm[1::2,1::2],np.isin(ids[e],vis)[1::2,1::2].astype(np.int16))))
 return np.stack(result)
last_wide=None
def observe(ks,first=False):
 global cam_mats,wrist_focal,last_wide,live_cuda88
 t=tic88()
 sim.get_physics_simulation_view().update_articulations_kinematic()
 omni.physxfabric.get_physx_fabric_interface().update(sim.get_simulation_time(),1/240)
 cam_mats=camera_pose(not first)
 wrist_focal=22.185 if first else wide_focal
 if last_wide!=(not first):
  prod.hydra_texture.set_updates_enabled(first or (testing and cam_stats['views']<5))
  last_wide=not first
 for op,T in zip(views if first or testing else views[:N],cam_mats):op.Set(Gf.Matrix4d(*T.T.flatten().tolist()))
 wide_mats=camera_pose(True) if first else cam_mats
 for op,T in zip(wviews,wide_mats[N:]):op.Set(Gf.Matrix4d(*T.T.flatten().tolist()))
 a=tic88()
 for _ in range(2 if first else 1):rep.orchestrator.step(rt_subframes=1,pause_timeline=False,delta_time=0.,wait_for_render=True)
 if not tl.is_playing():tl.play();tl.commit()
 b=tic88()
 if first:
  depth88=depthann.get_data();inst88=idann.get_data()
 else:
  depth88=headd.get_data();inst88=headi.get_data()
  wd88=wdepth.get_data();wi88=wids.get_data()
 c=tic88()
 if first:packed=pack88(depth88,inst88,list(ks)*2,0)
 else:packed=torch.cat([pack88(depth88,inst88,ks,1),pack88(wd88,wi88,ks,2)])
 mmask=packed.reshape(2,N,2,72,96).transpose(0,1).reshape(N,4,72,96)
 live_cuda88=mmask.float()
 result=mmask.cpu().numpy().view(np.uint16)
 d=tic88()
 cam_stats.update(views=1,pose_s=a-t,render_s=b-a,fetch_s=c-b,pack_s=d-c,bytes_out=result.nbytes)
 if testing or cam_stats['views']==1:
  check=cpu_ref88(depth88,inst88,list(ks)*2) if first else np.concatenate([cpu_ref88(depth88,inst88,ks),cpu_ref88(wd88,wi88,ks)])
  err=np.abs(packed.cpu().numpy()-check)
  print('PAIR',int(first),'mask',int(err[:,1].sum()),'depth',int(err[:,0].max()),'ndiff',int(np.count_nonzero(err[:,0])),flush=True)
  assert not err.any()
 if testing and not first and cam_stats['views']<=5:
  ref=cpu_ref88(depthann.get_data(),idann.get_data(),list(ks)*2)[:N]
  dif=np.abs(result[:,:2].astype(np.int16)-ref)
  print('HEAD',int(dif[:,1].sum()),int(dif[:,0].max()),float(dif[:,0].mean()),int(np.count_nonzero(dif[:,0])),flush=True)
 if first:print('PIXELS',list(zip(map(int,ks),result[:,1::2].sum((2,3)).astype(int).tolist())),flush=True)
 return result
exec(compile((here/'entry.py').read_text(),str(here/'entry.py'),'exec'),globals())
