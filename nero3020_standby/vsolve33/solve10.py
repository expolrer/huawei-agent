import numpy as np,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ground,flank
from helpers import lower,extend,probe
from skill_path96 import fk,lo,hi
from skill_path96 import rz,Rot,solve,BASE_X,DY
def resample(steps,correction):
 # Translate in the shelf frame. Tilt while turning then approach the seat plane vertically.
 dx,dy,dz,yaw,pitch,roll,span,tempo=correction[:8]
 out=[]
 prev=None
 for j,(stage,q,g,d,err) in enumerate(steps):
  if j<18:
   out.append([stage,q,g,d,err]);prev=np.array(q);continue
  T=fk(q);p=T[:3,3].copy()
  mix=np.interp(j,[17,20,22,23,25,27],[0,.65,1,1,1,.25])
  xgain=np.interp(j,[21,22,23,25,27],[0,.48,1,1,.5])
  zgain=np.interp(j,[21,22,23,24,27],[0,.3,.75,1,1])
  if len(correction)>10:
   lead,fade,zlow,extra_yaw=correction[10:14]
   p[0]+=lead*.001*np.interp(j,[19,21,22,23,24],[0,.48,.85,1,0])
   p[1]+=fade*.001*np.interp(j,[18,20,22,23,24],[0,.66,1,1,0])
   p[2]+=zlow*.001*np.interp(j,[20,21,22,23,24],[0,.6,.66,1,0])
   mix*=np.interp(j,[17,20,22,24],[.2,.58,.86,1.])
   if j>=21:mix+=extra_yaw/max(abs(yaw),.01)*np.interp(j,[20,22,23,24],[0,.55,.93,1])
  R=rz(np.radians(yaw)*mix)@Rot.from_euler('yx',[pitch*mix,roll*mix],degrees=True).as_matrix()@T[:3,:3]
  p+=np.array([dx*xgain,dy*xgain,dz*zgain])*.001
  if j>=26:
   tip=fk(out[25][1]);p=tip[:3,3]-tip[:3,2]*(.043 if j==26 else .069)
   R=tip[:3,:3] if j==26 else rz(np.radians(yaw)*.72)@T[:3,:3]
   if len(correction)>8 and correction[8]:
    # Once the fingers are open, clear the adjacent stock along the shelf normal.
    dyaw=np.deg2rad(correction[8])*(.57 if j==26 else .75)
    dist=(.038 if j==26 else .063)
    p=tip[:3,3].copy()-dist*(rz(.5*dyaw)@tip[:3,2])
    R=rz(dyaw)@tip[:3,:3]
   if len(correction)>9:
    normal=correction[9]
    p[1]+=normal*.001*(.72 if j==26 else 1)
  if j>=25:g=min(g,span*.001)
  ok=[]
  for guess in (prev,np.asarray(q)):
   q1,de,an=solve(p,R,guess,.001,90)
   if an<.006 and de<.0005 and np.max(abs(q1-prev))<1.3:
    ok.append((np.linalg.norm(q1-prev),q1,de))
    if ok[0][0]<.47:break
  if not ok:raise ValueError('pose_ik_'+str(j))
  _,q1,de=min(ok,key=lambda x:x[0]);d=max(d*tempo,.98*np.max(abs(q1-prev)))
  out.append([stage,q1.tolist(),g,float(d),float(de)]);prev=q1
 return out
def infer(i,view,recipe):
 digest=hashlib.sha256(view.read_bytes()).hexdigest()
 with np.load(view) as m:
  assert str(m['scene'])==ground.scene
  k=int(m['sku']);row=dict(idx=i,sku=k,view=digest,status='ok')
  model=dict(np.load(f'profiles/m{k:02}.npz'))
  source=flank if k in (33,34,35) else ground
  try:
   fit,c,R=source.register(m,model)
   row['fit']=fit;fit['rot']=R.tolist()
   config=recipe.get(str(k)+'/'+str(fit['side']),recipe.get(str(k),{}))
   calibration=config.get('delta',[0,0,0,1,1,0,0,0])
   row['steps']=source.paths(fit,c,R,model,k,calibration)
   if config.get('lower') and k<33:
    result=lower(row,config['lower']*.001)
    if result['status']=='probe':row['steps'][19:24]=result['patch'];fit['cap_mm']=config['lower']
    else:fit['lower_diag']=result['status']
   if config.get('pinch') and k<33 and not (k==1 and c[0]>.507):
    result=extend(row,probe(row,ground.pads))
    if result['status']=='probe':row['steps'][7:]=result['patch'];fit['pinch']=True
    else:fit['pinch_diag']=result['status']
   if 'seat' in config:
    for candidate in [config['seat']]+config.get('fallback',[]):
     try:
      altered=resample(row['steps'],candidate)
      row['steps']=altered;fit['seat']=candidate;break
     except ValueError as err:
      fit.setdefault("ik_errors",[]).append(str(err))
    if 'seat' not in fit:raise ValueError(fit['ik_errors'][0])
   if 'clearance_way' in config:
    # Clear the corner post and the front shelf edge before rotating.
    for j,dp in enumerate(config["clearance_way"],9):
     step=row['steps'][j]
     T=fk(np.asarray(step[1]));dst=T[:3,3]+np.array(dp)*.001
     q1,de,an=solve(dst,T[:3,:3],np.array(step[1]),.001,84)
     if de>.0007 or an>.006:raise ValueError('clearance_ik')
     step[1]=q1.tolist();step[4]=float(de)
   if 'drift_guard' in config:
    factor,opening=config['drift_guard']
    for m in range(8,14):
     st=row['steps'][m];st[3]*=factor
     st[2]+=opening*.001*(1 if m<12 else .5)
   if config.get('ease',False):
    path=row['steps']
    # Rebalance the two lift segments; limit jerk while the grasp is taking the load.
    for j,dt in [(8,.59),(9,.63),(10,.54),(11,.77),(12,.79),(13,1.24),(14,.81)]:
     path[j][3]=max(path[j][3],dt)
    a=fk(path[8][1]);b=fk(path[10][1])
    f=path[9][3]**2/(path[9][3]**2+path[10][3]**2)
    mid=a[:3,3]+(b[:3,3]-a[:3,3])*f
    q,e,an=solve(mid,fk(path[9][1])[:3,:3],np.asarray(path[9][1]),.001,92)
    if e>.0007 or an>.005: raise ValueError('lift_ik')
    path[9][1]=q.tolist();path[9][4]=float(e)
   angles=np.array([r[1] for r in row['steps']])
   assert np.all(angles>=lo) and np.all(angles<=hi) and np.isfinite(angles).all()
   assert len(row['steps'])==28 and all(0<=v[2]<=.1 and v[3]>0 and v[4]<.003 for v in row['steps'])
  except (ground.Rejected,ValueError,AssertionError,IndexError) as e:row['status']=str(e) or 'constraint'
  return row
def local_pose(q):
 T=fk(np.asarray(q)[:7]).copy()
 T[:3,3]+=[BASE_X,-DY,-.18]
 return T

def held_estimate(cmd,z,extr,Q):
 # Only 2.5D views, catalog geometry and encoder state. Work relative to the shelf.
 from scipy.spatial import cKDTree
 a=cmd["fit"];v=cmd["steps"];k=cmd['sku']
 profile=np.load(f"profiles/m{k:02}.npz");xyz=profile["xyz"];sx,sy,h=np.ptp(profile["bounds"],axis=0)
 tip=local_pose(Q)
 closed=local_pose(v[8][1]);d=tip[:3,:3]@closed[:3,:3].T
 centre=tip[:3,3]+d@(np.array(a["center"])-closed[:3,3])
 A=d@np.array(a["rot"]);tree=cKDTree(xyz)
 clips=[]
 for img,T in zip(z,extr):
  j,i=np.where(img>0);depth=img[j,i]/1e4
  cloud=np.c_[(i-127.5)*depth/192,(95.5-j)*depth/192,-depth]@T[:3,:3].T+T[:3,3]
  p=cloud-tip[:3,3];ax,ay,az=(p@tip[:3,:3]).T
  visible=(np.abs(ax)>.023)|(az>.046)|((abs(ay)<Q[7]*.49)&(az>-.034))
  mask=visible&(cloud[:,2]>.018)&(cloud[:,2]<.38)&(cloud[:,0]<.492)&(np.abs(cloud[:,1])<.141)
  clips.append(cloud[mask])
 points=np.concatenate(clips);points=points[tree.query((points-centre)@A,distance_upper_bound=.042)[0]<.042]
 audit=dict(n=len(points),c0=centre.tolist(),start=A.tolist())
 if len(points)<400:return dict(audit,status="occluded")
 points=points[::max(1,len(points)//6400)]
 runs=[]
 for offset in ([0.,0.,0.],[.010,.009,-.006],[-.010,-.009,-.002]):
  c=centre+offset;R=A.copy()
  for t in range(28):
   ds,idx=tree.query((points-c)@R)
   keep=ds<np.interp(t,[0,8,19,27],[.033,.018,.008,.005])
   if keep.sum()<275:break
   R,c=ground.rigid(xyz[idx[keep]],points[keep])
  ds=tree.query((points-c)@R)[0]
  dev=np.linalg.norm(c-centre)
  loss=float(np.minimum(ds,.012).mean()+dev*.002)
  runs.append((loss,c,R,ds))
 loss,c,R,ds=min(runs,key=lambda q:q[0])
 axis=R[:,2];e=c-R@np.mean(profile['bounds'],axis=0)
 obs=dict(audit,loss=loss*1000,c=c.tolist(),A=R.tolist(),bottom=e.tolist(),good=float(np.mean(ds<.004)))
 if obs["good"]<.62 or np.linalg.norm(c-centre)>.047 or axis[2]<.67:return dict(obs,status="low_score")
 return dict(obs,status="measured")

def wrap_turn(src,ref,dst,b,ax,pred,target):
 # Correct the axis around the observed bottom centre. Unload the fingers before levelling the camera.
 up=np.array([0.,0.,1.])
 desired=Rot.from_rotvec(ax*1.01).as_matrix()@dst[:3,:3]
 wrist=-desired[:,0]
 # Saturate the wrist rotation about the measured grasp at 4.15 degrees.
 angle=np.arccos(np.clip(wrist[2],-1.,1.))
 if angle>np.deg2rad(4.15):
  v=np.cross(wrist,up);v/=max(np.linalg.norm(v),1e-6)
  desired=Rot.from_rotvec(v*(angle-np.deg2rad(4.15))).as_matrix()@desired
 phi=Rot.from_matrix(desired@dst[:3,:3].T).as_rotvec()
 delta=Rot.from_rotvec(phi).as_matrix()
 target=target.copy();target[2]=.0035
 shift=target-b+(np.eye(3)-delta)@(b-dst[:3,3])
 if np.max(abs(shift))>.041:return None
 prev=np.array(src[21][1]);new=[];opened=src[25][2]
 for j,a,t in [(22,.64,.64),(23,1.,1.),(24,1.,1.),(25,1.,1.),(25,0.,1.),(25,0.,1.),(26,0.,.76),(27,0.,.46)]:
  label,q,g,dur,_=src[j];T=fk(q)
  D=Rot.from_rotvec(a*phi).as_matrix()
  tr=T[:3,3]+t*shift
  if j==22:tr[0]-=.013
  if j==23:tr[0]-=.004
  if j==25:
   if a:g=min(opened,.5*(opened+src[24][2])+.007)
   else:tr[0]-=.003
   dur=.39 if len(new)!=5 else .25
  sol,dist,angle=solve(tr,D@T[:3,:3],prev,.001,110)
  if j==22 and (dist>.0007 or angle>.005):
   for yaw,dy in ((.072,0.),(.13,.004),(-.085,.002),(.18,.006),(-.15,.006)):
    sol,dist,angle=solve(tr+[0,dy,0],rz(yaw)@D@T[:3,:3],prev,.001,110)
    if dist<.0007 and angle<.005:break
  if dist>.0007 or angle>.005 or np.max(abs(sol-prev))>1.32:return None
  new.append([label,sol.tolist(),g,max(float(dur),1.41*float(np.max(abs(sol-prev)))),float(dist)])
  prev=sol
 return dict(status="updated",kind="level",pred=pred.tolist(),correction=shift.tolist(),rotation=phi.tolist(),gain=1,patch=new)

def aim(cmd,obs,Q,params):
 # Use the object seen at the last free-space waypoint, then propagate to the set-down frame.
 src=cmd["steps"];ref=local_pose(Q);dst=local_pose(src[24][1])
 if obs["status"]!="measured":return {"status":obs["status"]}
 R=dst[:3,:3]@ref[:3,:3].T
 b=dst[:3,3]+R@(obs["bottom"]-ref[:3,3])
 axis=R@np.asarray(obs["A"])[:,2]
 pred=np.r_[b-[.491,0,0],axis]
 ax=np.cross(axis,[0,0,1]);theta=np.linalg.norm(ax)
 target=np.array(params[:3])*1e-3+[.491,0.,0.]
 if theta>.53 or abs(b[0]-.491)>.068 or abs(b[1])>.051 or b[2]<-.022 or b[2]>.052:
  return dict(status="out_of_envelope",pred=pred.tolist())
 if .125<theta<.53 and cmd["sku"]<33:
  leveled=wrap_turn(src,ref,dst,b,ax,pred,target)
  if leveled is not None:return leveled
 for gain in (1.,.65,.35):
  weight=gain*float(params[3]);scale=float(params[4])*gain
  phi=ax*min(scale,np.deg2rad(4.)/max(theta,1e-8))
  delta=Rot.from_rotvec(phi).as_matrix()
  # Orientation correction is bounded by the specified camera-side-up tolerance at release.
  if -(delta@dst[:3,0])[2]<np.cos(np.deg2rad(4.4)):
   phi*=0.;delta=np.eye(3)
  adjust=(target-b)*weight
  adjust[2]*=.6
  shift=adjust+(np.eye(3)-delta)@(b-dst[:3,3])
  shift=np.clip(shift,[-.018,-.014,-.009],[.015,.014,.006])
  new=[];prior=np.array(src[21][1])
  for j in range(22,28):
   stage,q,g,dur,_=src[j]
   a=[.30,.97,1.,1.,.80,.5][j-22]
   T=fk(q);Qnext=Rot.from_rotvec(phi*a).as_matrix()@T[:3,:3]
   p=T[:3,3]+a*shift
   q1,dev,angle=solve(p,Qnext,np.array(q),.001,96)
   if dev>.0006 or angle>.005 or np.max(abs(q1-prior))>1.2 or np.any(q1<lo) or np.any(q1>hi):break
   new.append([stage,q1.tolist(),g,max(dur,float(1.35*np.max(abs(q1-prior)))),float(dev)])
   prior=q1
  if len(new)==6:
   return dict(status="updated",pred=pred.tolist(),correction=shift.tolist(),rotation=phi.tolist(),gain=gain,patch=new)
 return dict(status="ik",pred=pred.tolist())

def seat_push(orig,params):
 # Finish by sliding against the front footprint with the two fingertips.
 # No object transforms, contact override, or changes to the physics.
 xend,yend,zend,gap,yaw,tempo=params
 upward=len(orig)==26
 diff=np.asarray(orig[-1][1]);initial=local_pose(diff);dest=initial[:3,3]
 opening=orig[-1][2];Q=initial[:3,:3]
 forward=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
 angle=np.degrees(np.arctan2(Q[1,2],Q[0,2]))
 work=rz(np.radians(yaw))@forward
 positive=angle>0
 A=initial[:3,3]-.069*Q[:,2];A[1]=np.clip(A[1],-.079,.081)
 B=np.array([.315,np.clip(A[1],-.063,.063),.098])
 C=np.array([.310,yend*.001,zend*.001])
 D=C.copy();D[0]=.347
 E=C.copy();E[0]=xend*.001
 way=[(A,Q,opening,.57),(B,rz(np.deg2rad(.50*angle+.50*yaw))@forward,opening,.69),(C,work,gap*.001,.72),
      (D,work,gap*.001,.46),(E,work,gap*.001,tempo),(E,work,gap*.001,.22),(D,work,gap*.001,.8)]
 if positive:
  A=np.array([.355,.009,.114])
  B=np.array([.340,.024,.109])
  C[0]=.345
  D[0]=.363
  way[0]=(A,rz(np.deg2rad(43))@forward,opening,.66)
  way[1]=(B,rz(np.deg2rad(45))@forward,opening,.82)
  way[2]=(C,rz(np.deg2rad(47))@forward,gap*.001,.74)
 if upward:
  assert positive
  pre=[]
  for z in (.164,.226,.295,.327):
   p=dest.copy();p[2]=z
   pre.append((p,Q,.100,.54))
  pre.append((np.array([.366,.037,.309]),rz(np.deg2rad(52))@forward,.100,.84))
  pre.append((np.array([.336,.042,.224]),rz(np.deg2rad(49))@forward,.094,.7))
  way=pre+way[1:]
 if not upward and abs(yaw)<.001:
  # Keep the exit normal to the pushed face near contact. Joint blending alone can move the fingers sideways.
  way=way[:-1]
  for dx,t in ((.004,.42),(.014,.47),(.030,.56),(E[0]-D[0],.53)):
   way.append((E-np.array([dx,0,0]),work,gap*.001,t))
 built=[]
 for j,(p,R,g,dur) in enumerate(way):
  q,e,a=solve(p-[BASE_X,-DY,-.18],R,diff,.001,134)
  if e>.0008 or a>.006 or np.max(abs(q-diff))>1.4:raise ValueError('push%d-%f-%f-%f'%(j,e,a,np.max(abs(q-diff))))
  built.append(['seat_push' if j<len(way)-1 else 'withdraw',q.tolist(),g,max(dur,1.38*float(np.max(abs(q-diff)))),float(e)])
  diff=q
 return built

def trial(i):
 v=Path('views' if i%36<33 else 'edgeviews')/f'v{i:03}.npz'
 return infer(i,v,json.load(open(sys.argv[1]+'.json')))
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=6) as pool:rows=list(pool.map(trial,range(72) if len(sys.argv)<3 or sys.argv[2]=='all' else list(map(int,sys.argv[2].split(',')))))
 Path(sys.argv[1]+'_preview.json').write_text(json.dumps(rows,allow_nan=False))
 print('rejected',[(r['idx'],r['status']) for r in rows if r['status']!='ok'],flush=True)