import copy, csv, fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

P=Path('/work/robot/robobenchmart-dexgraspvla')
R=Path('/work/robot/RoboBenchMart')
lock=(P/'data/after_contact_collection.lock').open('rb')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert shutil.disk_usage(P).free>=8*1024**3
assert not subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
signal.alarm(210)
sys.path[:0]=[str(P),str(R)]
os.chdir(R)
import cv2, numpy as np, sapien, yaml
from transforms3d.quaternions import mat2quat
import collect_fixed_arm as c
from dsynth.robots.ds_fetch import DSFetchBasket

from contextlib import contextmanager

@contextmanager
def lift800_robot(urdf):
 # Isolate both overrides to this environment, without editing the registered robot on disk.
 old_path=DSFetchBasket.urdf_path
 old_init=DSFetchBasket._after_init
 old_configs=DSFetchBasket._controller_configs

 def after_init(self):
  old_init(self)
  pair={'bellows_link2','torso_fixed_link'}
  links={link.name:link for link in self.robot.get_links()}
  bit=1<<24
  assert pair<=links.keys()
  assert all(not (shape.get_collision_groups()[2]&bit)
      for link in links.values() for obj in link._objs for shape in obj.collision_shapes)
  for name in pair:links[name].set_collision_group_bit(group=2,bit_idx=24,bit=1)

 def controller_configs(self):
  configs=old_configs.fget(self)
  body=configs['pd_joint_pos']['body']
  assert list(body.joint_names)==['head_pan_joint','head_tilt_joint','torso_lift_joint']
  # Apply greater authority only to the longer-travel vertical axis; retain the URDF effort limit.
  body.stiffness=[body.stiffness,body.stiffness,60000.]
  body.damping=[body.damping,body.damping,1000.]
  body.force_limit=[body.force_limit,body.force_limit,450.]
  return configs

 DSFetchBasket.urdf_path=str(urdf)
 DSFetchBasket._after_init=after_init
 DSFetchBasket._controller_configs=property(controller_configs)
 try:yield
 finally:
  DSFetchBasket.urdf_path=old_path
  DSFetchBasket._after_init=old_init
  DSFetchBasket._controller_configs=old_configs

def jread(path): return json.loads(path.read_text())
def jwrite(path,value): path.write_text(json.dumps(value,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mat(x):return np.asarray(x.sp.to_transformation_matrix(),dtype=float)
def pose(t):return sapien.Pose(p=t[:3,3],q=mat2quat(t[:3,:3]))
def shelf_of(base): return base.actors['fixtures']['shelves'][base.active_shelves[0][0]]
def env_for(kind, scene):
 return c.gym.make(kind,robot_uids='ds_fetch_basket',config_dir_path=str(scene),num_envs=1,
     control_mode='pd_joint_pos',sim_backend='cpu',render_backend='cuda:0',render_mode='rgb_array',
     obs_mode='rgb+segmentation',parallel_in_single_scene=False)
def mesh_bounds(actor,shelf_t):
 v=np.asarray(actor.get_collision_meshes(first_only=True).vertices)
 v=(v-shelf_t[:3,3])@shelf_t[:3,:3]
 return v.min(axis=0),v.max(axis=0)
def normalized_rgb(rgb):
 return (np.clip(rgb,0,1)*255).astype(np.uint8) if np.issubdtype(rgb.dtype,np.floating) else rgb.astype(np.uint8)
def rgb_pair(obs):
 s=obs['sensor_data']
 return np.concatenate([cv2.resize(normalized_rgb(c.as_numpy(s[key]['rgb'])[0]),(320,320),interpolation=cv2.INTER_LINEAR)
                        for key in (c.HEAD_CAMERA,c.WRIST_CAMERA)],axis=1)
def reset(env,seed):
 return env.reset(seed=seed,options={'reconfigure':True})[0]
def initial_capture():
 with np.load(start_npz,allow_pickle=False) as d:
  d={k:d[k] for k in ['seed','env_id','scene_dir','target_actor','instance_id','setup_actions','robot_state','arm_joint_names']}
 env=env_for(str(d['env_id']),str(d['scene_dir']))
 try:
  reset(env,int(d['seed']))
  b=env.unwrapped
  arm_names=c.arm_joint_names(b)
  assert list(d['arm_joint_names'])==list(arm_names)
  a=b.actors['products'][str(d['target_actor'])]
  assert int(c.as_numpy(a.per_scene_id).reshape(-1)[0])==int(d['instance_id'])
  for cmd in d['setup_actions']:env.step(cmd)
  assert float(np.max(np.abs(c.arm_state(b,arm_names)-d['robot_state'][0])))<.01
  robot=b.agent.robot
  q=c.as_numpy(robot.get_qpos()).copy()
  v=c.as_numpy(robot.get_qvel()).copy()
  lift=[j.name for j in robot.get_active_joints()].index('torso_lift_joint')
  jnames=[j.name for j in robot.get_active_joints()]
  root=mat(robot.pose)
  root[:2,3]+=np.asarray(trace['robot_adjustment_xyz_world_m'][:2])
  q[0,lift]=trace['lift_after_m']
  with np.load(ref_npz,allow_pickle=False) as d:
   q[0,[jnames.index(k) for k in arm_names]]=d['robot_state'][0,:7]
  robot.set_pose(pose(root));robot.set_qpos(q);robot.set_qvel(v)
  old_shelf=shelf_of(b)
  ts=mat(old_shelf.pose)
  # Reconstruct the old flush placements using actual collision bounds.
  inward=np.asarray(b.directions_to_shelf[0],dtype=float).copy()
  inward[2]=0;inward/=np.linalg.norm(inward)
  front=float(np.min(old_shelf.get_collision_meshes(first_only=True).vertices@inward))
  stem=trace['actor'].rsplit(':',1)[0]
  lane=[b.actors['products'][stem+':'+str(i)] for i in range(3)]
  e=front
  for obj in lane:
   bounds=np.asarray(obj.get_collision_meshes(first_only=True).vertices)@inward
   delta=e-float(bounds.min())
   p=obj.pose.sp
   obj.set_pose(sapien.Pose(p=np.asarray(p.p)+delta*inward,q=p.q))
   e=float(bounds.max())+delta
  target=lane[2]
  rel=np.linalg.solve(mat(b.agent.torso_lift_link.pose),mat(target.pose))
  assert np.max(np.abs(rel[:3,3]-np.asarray(trace['relative_at_start_m'])))<1e-4,(rel[:3,3],trace['relative_at_start_m'])
  return dict(q=q,v=v,lift=lift,shelf_root=np.linalg.solve(ts,mat(robot.pose)),
      target=np.linalg.solve(ts,mat(target.pose)),relative=rel,jnames=jnames)
 finally:env.close()

def assemble_scene():
 prior=P/'data/beverage_shelf_v1_65phekug/scene'
 old_urn=Path(DSFetchBasket.urdf_path)
 urdf_original_hash=sha(old_urn)
 tree=ET.parse(old_urn)
 j=tree.find(".//joint[@name='torso_lift_joint']")
 assert j.attrib['type']=='prismatic' and j.find('axis').attrib['xyz']=='0 0 1'
 lim=j.find('limit'); old=dict(lim.attrib)
 assert float(old['lower'])==0. and float(old['upper'])==.38615
 lim.set('upper','0.80000')
 robot_dir=out/'robot';robot_dir.mkdir()
 new=robot_dir/'fetch_basket_lift800.urdf'
 for node in tree.findall('.//mesh'):
  orig=node.attrib['filename']; path=(old_urn.parent/orig).resolve()
  assert path.is_file(),path
  node.set('filename',str(path))
 tree.write(new,encoding='utf-8',xml_declaration=True)
 assert sha(old_urn)==urdf_original_hash
 sc=out/'scene';shutil.copytree(prior,sc)
 cfg=yaml.safe_load((sc/'input_config.yaml').read_text())
 for key,v in cfg['assets']['products_hierarchy']['food']['DRINKS_SODA'].items():
  if key in ('BlueCylinder2L','GreenCylinder2L','RedCylinder2L','VioletCylinder2L'):
   asset=sc/'bottles'/Path(v['asset_file_path']).name
   assert asset.is_file()
   v['asset_file_path']=str(asset)
 (sc/'input_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 g=sc/'pick_to_basket_1_c018431d_5_mixed_shelf.json'
 gr=jread(g)
 assert len(gr['graph'])==54
 layout=sc/'layout_data_pick_to_basket_1_c018431d_5.json'
 assert sha(layout)==sha(prior/layout.name)
 manifest0=jread(prior.parent/'shelf_manifest.json')
 data=manifest0['entries']
 levels={k:sorted(set(e['collision_bounds_min_m'][2] for e in data if e['level']==k)) for k in (2,3)}
 pitch=float(np.median(levels[3])-np.median(levels[2]))
 assert abs(pitch-.4)<.001
 for par,name,props in list(gr['graph']):
  sku_,s,b,col,depth=name.split(':')
  if b=='2':
   props=copy.deepcopy(props);props['matrix'][2][3]+=pitch
   gr['graph'].append([par,':'.join((sku_,s,'3',col,depth)),props])
 assert len(gr['graph'])==81
 jwrite(g,gr)
 report={'previous_upper_m':float(old['upper']),'new_limit_m':[0.,.8],'unchanged_joint_effort':old['effort'],
   'unchanged_joint_velocity':old['velocity'],'level3_to_level4_m':pitch,'old_robot_urdf':str(old_urn),
   'old_robot_urdf_sha256':urdf_original_hash,'extended_robot_urdf':str(new),'extended_robot_sha256':sha(new),
   'scene':str(sc),'same_layout_sha256':sha(layout),'source_scene':str(prior),
   'internal_sliding_pair_collision_filter':['bellows_link2','torso_fixed_link'],
   'torso_position_drive':{'stiffness':60000.,'damping':1000.,'force_limit_N':450.},
   'sku_variants':sorted({n[1].split(':')[0].split('.')[-1] for n in gr['graph']})}
 jwrite(out/'variant.json',report)
 return sc,new,pitch,report

def viewpoint(base,ts):
 cam=base.scene.sub_scenes[0].add_camera('extended_beverage_rack',1280,900,.66,.01,15)
 eye=np.asarray([1.16,-2.48,1.78]); focus=np.array([0.,0.,1.05])
 f=focus-eye;f/=np.linalg.norm(f)
 left=np.cross([0,0,1],f);left/=np.linalg.norm(left)
 up=np.cross(f,left)
 t=np.eye(4);t[:3,:3]=np.stack([f,left,up],axis=1);t[:3,3]=eye
 cam.set_pose(pose(ts@t))
 base.scene.update_render();cam.take_picture()
 im=normalized_rgb(np.asarray(cam.get_picture('Color'))[...,:3])
 assert im.std()>10
 assert cv2.imwrite(str(out/'beverage_shelf_layers_2_3_4.jpg'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))

def sim(sc,ref,level,pitch,ramp=False):
 env=env_for('PickToBasketContFantaEnv',sc)
 try:
  obs=reset(env,1);b=env.unwrapped;r=b.agent.robot
  ts=mat(shelf_of(b).pose)
  assert [j.name for j in r.get_active_joints()]==ref['jnames']
  q=ref['q'].copy();lift=ref['lift']; q[0,lift]+=(level-3)*pitch
  limits=c.as_numpy(r.qlimits)[0,lift]
  assert np.allclose(limits,[0.,.8],atol=1e-6) and q[0,lift]<limits[1]
  r.set_pose(pose(ts@ref['shelf_root']));r.set_qpos(q);r.set_qvel(ref['v'])
  products=b.actors['products'];assert len(products)==81
  key='[ENV#0]_food.DRINKS_SODA.FantaSaborNaranja2L:0:'+str(level-1)+':2:'
  lane=[products[key+str(i)] for i in range(3)]
  target=lane[2];shelf=shelf_of(b)
  lo_s,_=mesh_bounds(shelf,ts)
  def all_bounds():
   return {tuple(map(int,name.rsplit(':',3)[1:])):mesh_bounds(actor,ts) for name,actor in products.items()}
  bounds=all_bounds()
  front_error=max(abs(v[0][1]-lo_s[1]) for k,v in bounds.items() if k[2]==0)
  row_gap=max(abs(bounds[l,col,i][0][1]-bounds[l,col,i-1][1][1]) for l in (1,2,3) for col in range(9) for i in (1,2))
  support_gaps=[abs(bounds[l,col,i][0][2]-bounds[l-1,col,i][0][2]-pitch) for l in (2,3) for col in range(9) for i in range(3)]
  assert max(front_error,row_gap,max(support_gaps))<1e-4,(front_error,row_gap,max(support_gaps))
  if level==3:viewpoint(b,ts)
  st=np.linalg.solve(ts,mat(target.pose))
  relative=np.linalg.solve(mat(b.agent.torso_lift_link.pose),mat(target.pose))
  print('SETUP',level,'local_target',st[:3,3].tolist(),'reference',ref['target'][:3,3].tolist(),
        'relative',relative[:3,3].tolist(),'lift',float(q[0,lift]),'limits',limits.tolist(),flush=True)
  min_vertices=np.unique(np.round(((np.asarray(shelf.get_collision_meshes(first_only=True).vertices)-ts[:3,3])@ts[:3,:3])[:,2],6))
  support_z=float(bounds[level-1,2,2][0][2])
  nearest=float(min(min_vertices,key=lambda z:abs(z-support_z)))
  assert abs(nearest-support_z)<.01,(nearest,support_z,min_vertices.tolist())
  for i,obj in enumerate(lane[:2]):
   obj.set_pose(sapien.Pose(p=[18.+i,18.,1.],q=obj.pose.sp.q))
  others={n:a for n,a in products.items() if n not in {key+str(i) for i in range(3)}}
  others_pos=np.array([a.pose.sp.p for a in others.values()])
  origin=c.get_base_pose(b).p.copy()
  root_local=np.linalg.solve(ts,mat(r.pose))
  def label(obj): return getattr(obj,'entity',obj).name
  def names_set(obj):return {label(x) for x in obj._objs}
  rn=set().union(*(names_set(x) for x in r.get_links()))
  sn=names_set(shelf)
  tn=names_set(target)
  on=set().union(*(names_set(a) for a in others.values()))
  events=defaultdict(lambda:[0,0.,None,None])
  orig_fn=b._after_simulation_step
  idx=-1
  def monitor_contacts():
   orig_fn()
   for con in b.scene.get_contacts():
    x,y=[label(x) for x in con.bodies]
    if x in rn or y in rn:
     x,y=(x,y) if x in rn else (y,x)
     cat='robot_shelf' if y in sn else 'robot_neighbor' if y in on else 'robot_target' if y in tn else ''
    elif x in tn or y in tn:
     x,y=(x,y) if x in tn else (y,x)
     cat='target_shelf' if y in sn else 'target_neighbor' if y in on else ''
    else: continue
    if not cat:continue
    impulse=max([float(np.linalg.norm(pt.impulse)) for pt in con.points],default=0.)
    if impulse<1e-5:continue
    e=events[(cat,x,y)]
    e[0]+=1;e[1]=max(e[1],impulse);e[2]=idx if e[2] is None else e[2];e[3]=idx
  b._after_simulation_step=monitor_contacts
  actions=recorded.copy(); actions[:,10]=recorded[:,10]+np.float32((level-3)*pitch)
  assert np.array_equal(actions[:,[i for i in range(13) if i!=10]],recorded[:,[i for i in range(13) if i!=10]])
  clips=[];measure=[];traverse=None
  if ramp:
   assert level==4
   # Drive from level 3 with a retracted arm; never set qpos directly at level 4.
   q[0,lift]-=pitch
   r.set_qpos(q);r.set_qvel(np.zeros_like(ref['v']))
   hz=int(b.control_freq)
   cmd=actions[0].copy()
   n=int(np.ceil(pitch/.06*hz))
   track=[]
   try:
    for h in np.r_[np.full(hz,q[0,lift]),np.linspace(q[0,lift],actions[0,10],n+1)[1:],np.full(2*hz,actions[0,10])]:
     cmd[10]=h
     obs,*_=env.step(cmd)
     track.append([float(h),float(c.as_numpy(r.get_qpos())[0,lift]),float(np.linalg.norm(c.get_base_pose(b).p-origin))])
     fr=rgb_pair(obs)
     cv2.putText(fr,f'LIFT: {track[-1][1]*1000:.1f} mm', (9,20),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1,cv2.LINE_AA)
     clips.append(fr)
   except BaseException:
    b._after_simulation_step=orig_fn
    raise
   state_after_lift=np.linalg.solve(mat(b.agent.torso_lift_link.pose),mat(target.pose))
   final_error=abs(track[-1][1]-track[-1][0])
   bad=sorted({k[0] for k in events if k[0] in ('robot_shelf','robot_neighbor','robot_target','target_neighbor')})
   drift=max(t[2] for t in track)
   traverse=dict(success=final_error<.005 and drift<.02 and not bad,actual_final_m=track[-1][1],target_final_m=track[-1][0],
     final_error_m=final_error,max_base_drift_m=drift,forbidden_contact_categories=bad,trajectory=track,
     arm_and_gripper_held_at_first_command=True,relative_target_position_error_m=float(np.linalg.norm(state_after_lift[:3,3]-relative[:3,3])))
   jwrite(out/'column_traverse.json',traverse)
   print('TRAVERSE',json.dumps({k:v for k,v in traverse.items() if k!='trajectory'}),flush=True)
   assert traverse['success'], 'lift failed before level-4 replay'
  try:
   for idx,(act,src) in enumerate(zip(actions,trace['trace']),1):
    obs,*_=env.step(act)
    held=bool(c.as_numpy(b.agent.is_grasping(target)).reshape(-1)[0])
    _,hi=mesh_bounds(target,ts)
    moved=float(np.linalg.norm(np.array([a.pose.sp.p for a in others.values()])-others_pos,axis=1).max())
    h=float(c.as_numpy(r.get_qpos())[0,lift])
    fr=rgb_pair(obs)
    cv2.putText(fr,f'LEVEL {level} - FANTA ROW 3', (9,20),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(fr,f'{src["phase"]} | held: {int(held)}', (9,310),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),1,cv2.LINE_AA)
    clips.append(fr)
    measure.append(dict(step=idx,phase=src['phase'],held=held,clearance_m=float(lo_s[1]-hi[1]),
       lift_m=h,base_drift_m=float(np.linalg.norm(c.get_base_pose(b).p-origin)),max_other_shift_m=moved))
  finally:b._after_simulation_step=orig_fn
  exits=[v for v in measure if v['phase'] in ('separate_before_lift','lift_clearance','withdraw')]
  close=[v for v in measure if v['phase']=='close']
  bad=[k[0] for k in events if k[0] in ('robot_shelf','robot_neighbor','target_neighbor')]
  success=bool(exits and all(v['held'] for v in exits) and measure[-1]['clearance_m']>0
        and max(v['base_drift_m'] for v in measure)<=.02 and max(v['max_other_shift_m'] for v in measure)<=.005 and not bad)
  video=out/f'Fanta_level{level}_row3_same_trajectory.mp4'
  file=out/f'level{level}_replay.json'
  d=dict(level=level,level_support_z_shelf_m=nearest,target_actor=key+'2',after_removing_target_lane_rows=[1,2],
     success=success,steps=len(measure),held_at_grasp_end=close[-1]['held'],held_exit_steps=sum(v['held'] for v in exits),
     exit_steps=len(exits),final_bottle_clearance_m=measure[-1]['clearance_m'],
     max_base_drift_m=max(v['base_drift_m'] for v in measure),
     max_neighbor_shift_m=max(v['max_other_shift_m'] for v in measure),
     start_lift_m=float(q[0,lift]),actual_lift_range_m=[min(v['lift_m'] for v in measure),max(v['lift_m'] for v in measure)],
     lift_joint_limits_m=limits.tolist(),start_root_in_shelf=root_local.tolist(),
     target_in_torso=relative.tolist(),target_in_shelf=st.tolist(),
     angle_and_gripper_sha256=hashlib.sha256(np.ascontiguousarray(actions[:,:8]).tobytes()).hexdigest(),
     shelf_front_error_m=front_error,row_zero_gap_error_m=row_gap,
     forbidden_contact_categories=sorted(set(bad)),
     contacts=[dict(category=k[0],a=k[1],b=k[2],samples=v[0],max_impulse_Ns=v[1],first_step=v[2],last_step=v[3]) for k,v in sorted(events.items())],
     video=str(video),control_hz=int(b.control_freq),driven_from_level3=ramp)
  jwrite(file,dict(d,trace=measure))
  clips.extend([clips[-1]]*int(b.control_freq))
  subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','640x320','-r',str(b.control_freq),'-i','-','-an','-threads','2',
       '-vf','fps=30','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],
       input=np.asarray(clips,dtype=np.uint8).tobytes(),check=True)
  d['video_sha256']=sha(video)
  jwrite(file,dict(d,trace=measure))
  print('RESULT',json.dumps({k:v for k,v in d.items() if k not in ('contacts','target_in_torso','target_in_shelf','start_root_in_shelf')}),flush=True)
  return d
 finally:env.close()

trace_file=P/'data/fanta_flush_row3_longretreat_2v27aeeb/seed100_row3.json'
trace=jread(trace_file)
assert trace['success'] and trace['steps']==265
recorded=np.asarray([v['action'] for v in trace['trace']],dtype=np.float32)
assert hashlib.sha256(recorded.tobytes()).hexdigest()==trace['executed_command_sha256']
start_npz=P/'data/unified_transport_v2/unified_v17/train/fanta_000100/recording.npz'
ref_npz=P/'data/unified_transport_v2/unified_v17/pilot/fanta_000001/recording.npz'
out=Path(tempfile.mkdtemp(prefix='beverage_shelf_lift800_v2_',dir=P/'data'))
print('OUTPUT',out,flush=True)
sc,new,pitch,meta=assemble_scene()
ref=initial_capture()
old=DSFetchBasket.urdf_path
with lift800_robot(new):
 reports=[sim(sc,ref,k,pitch,ramp=(k==4)) for k in (3,4)]
q0,q1=reports
rel_delta=np.asarray(q0['target_in_torso'])-np.asarray(q1['target_in_torso'])
root_delta=np.asarray(q0['start_root_in_shelf'])-np.asarray(q1['start_root_in_shelf'])
assert q0['angle_and_gripper_sha256']==q1['angle_and_gripper_sha256'] and np.max(np.abs(root_delta))<1e-6
assert np.max(np.abs(rel_delta))<1e-5,rel_delta
meta.update(replays=reports,same_arm_gripper_trace=True,arm_gripper_steps=265,source_trace=str(trace_file),
    source_trace_sha256=sha(trace_file),relative_transform_max_abs_difference=float(np.max(np.abs(rel_delta))),
    robot_root_transform_max_abs_difference=float(np.max(np.abs(root_delta))),
    source_urdf_unchanged=sha(Path(old))==meta['old_robot_urdf_sha256'])
jwrite(out/'verification.json',meta)
print('COMPLETE',out,'PHYSICAL',q0['success'],q1['success'],flush=True)
