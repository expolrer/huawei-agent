from pathlib import Path
import time,sys,json,numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from collections import Counter
root=Path(__file__).resolve().parent
ref=dict(np.load(root/'reference.npz'))
actions=ref['action']
names=ref['sku']
phys=json.loads((root/'physics.json').read_text())
stock=list(phys['products'].values())
armnames=[n+'_link' for n in 'shoulder_pan shoulder_lift upperarm_roll elbow_flex forearm_roll wrist_flex wrist_roll gripper'.split()]
def setup():
    m=mj.MjModel.from_xml_path(str(root/'dynamic.xml'))
    assert m.nq==771 and m.nu==15
    for k,item in enumerate(stock):
        # PhysX angular damping is a rate. Map it to the free joint in body coordinates.
        inert=R.from_quat(np.roll(item['cm'][1],-1)).as_matrix()
        moment=inert@np.diag(item['inertia'])@inert.T
        m.dof_damping[15+6*k+3:15+6*k+6]=np.diag(moment)*item['damp'][1]
    d=mj.MjData(m)
    q=ref['state'][0]
    d.qpos[:15]=np.r_[0,-2.,1.57,.4,0,0,q,q[7]]
    d.ctrl[:]=d.qpos[:15]
    d.ctrl[:3]=0
    m.eq_data[:4,0]=d.qpos[:4]-m.qpos0[:4]
    mj.mj_forward(m,d)
    return m,d
def foot(m,d,i):
    b=m.body('sku_%02d_0'%i).id
    v=np.vstack([sh['v'] for sh in stock[3*i]['shapes']])@d.xmat[b].reshape(3,3).T
    z=v[:,2].min()
    yaw=np.pi-.0015924
    W=R.from_euler('z',yaw).as_matrix()
    xy=(v[v[:,2]<=z+.003]@W.T)[:,:2]
    return d.xpos[b]+W.T@np.r_[(xy.min(0)+xy.max(0))/2,z]
def place(m,d,i):
    t=ref['mount']
    goal=foot(m,d,i)
    yaw=np.arctan2(t[1,0],t[0,0])
    pos=goal+t[:3,3]-t[:3,:3]@np.array([-.086875,0,.37743])
    assert 0<=pos[2]<=.9
    d.qpos[:4]=np.r_[pos[:2],yaw,pos[2]]
    d.qvel[:4]=0
    d.ctrl[3]=pos[2]
    m.eq_data[:4,0]=d.qpos[:4]-m.qpos0[:4]
    mj.mj_forward(m,d)
    return goal
def report(m,d):
    print('t ncon awake',d.time,d.ncon,d.ntree_awake)
    print([(m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist,6)) for c in d.contact if 1 in m.geom_contype[c.geom]][:12])
    print('speed',np.max(abs(d.qvel)))
    print('stock drift',np.max(abs(d.qpos[15:].reshape(-1,7)[:,:3]-m.qpos0[15:].reshape(-1,7)[:,:3]),axis=0))
def run(i,path):
    start=time.time()
    m,d=setup()
    mj.mj_step(m,d,nstep=600)
    origin=place(m,d,i)
    links=np.array([m.body(n).id for n in armnames])
    init_err=np.linalg.norm(d.xpos[links]-origin-ref['refpos'][0],axis=1)*1000
    assert init_err.max()<.001
    ids=[m.body('sku_%02d_%d'%(j,k)).id for j in range(36) for k in range(3)]
    target=ids[3*i]
    finger=[m.body(x+'_gripper_finger_link').id for x in 'lr']
    others=[b for b in ids if b!=target]
    xyz0=d.xpos[others].copy()
    src=d.xpos[target].copy()
    v=np.vstack([sh['v'] for sh in stock[3*i]['shapes']])
    deck=-.25117233
    frames=[d.qpos.copy()]
    base0=d.qpos[:4].copy()
    traces=[];events={};forces=[];peak_drive=0.;peak_contact=0.
    kind=m.geom_contype.copy()
    body=m.geom_bodyid.copy()
    def mark(typ,frame,c):
        if typ not in events:
            events[typ]=[frame,m.geom(c.geom1).name,m.geom(c.geom2).name,float(c.dist)]
    for frame,u in enumerate(actions):
        d.ctrl[6:13]=u[:7];d.ctrl[13:]=.02+.03*float(u[7])
        for sub in range(25):
            mj.mj_step(m,d)
            peak_drive=max(peak_drive,abs(d.actuator_force[13]),abs(d.actuator_force[14]))
            if d.ncon:
                for c in d.contact:
                    g1,g2=c.geom1,c.geom2
                    t1,t2=kind[g1],kind[g2]
                    if t2<t1:g1,g2,t1,t2=g2,g1,t2,t1
                    b1,b2=body[g1],body[g2]
                    if t1==1:
                        if t2==2:mark('arm_rack',frame,c)
                        if t2==1:mark('finger_touch' if b1 in finger and b2 in finger else 'self',frame,c)
                        if t2==4 and b2!=target:mark('arm_neighbor',frame,c)
                        if t2==4 and b2==target and b1 not in finger:mark('palm' if b1==links[-1] else 'other_link_target',frame,c)
                    if t1==4 and t2==4 and target in [b1,b2]:mark('target_neighbor',frame,c)
                    if t1==4 and t2==8 and b1==target:mark('dropped_floor',frame,c)
        force=np.zeros(2)
        for ci,c in enumerate(d.contact):
            a,b=body[c.geom1],body[c.geom2]
            if a==target:a,b=b,a
            if b==target and a in finger:
                f=np.zeros(6);mj.mj_contactForce(m,d,ci,f)
                force[finger.index(a)]+=f[0]
        peak_contact=max(peak_contact,*force)
        forces.append(force)
        frames.append(d.qpos.copy())
        # Update body transforms for the post-step sample without changing the state.
        mj.mj_kinematics(m,d)
        pts=v@d.xmat[target].reshape(3,3).T+d.xpos[target]
        height=pts[:,2].min()-origin[2]
        clearance=deck-pts[:,1].max()
        drift=np.linalg.norm(d.xpos[others]-xyz0,axis=1).max()
        traces.append([height,clearance,drift,d.xmat[target,8],np.max(abs(d.qpos[:4]-base0)),np.max(abs(d.actuator_force[13:]))])
    assert np.isfinite(frames).all() and abs(d.time-17.05)<1e-6 and not any(d.warning.number)
    traces=np.asarray(traces);forces=np.asarray(forces)
    held=forces.min(axis=1)>.05
    exitok=bool(np.all(held[259:266]) and np.all(traces[259:266,1]>=.017))
    kept=bool(held[265:].all() and exitok)
    clean=not any(k in events for k in ['self','arm_rack','arm_neighbor','target_neighbor','other_link_target','dropped_floor'])
    result=dict(id=i,sku=str(names[i]),initial_error_mm=init_err.max(),origin=origin.tolist(),base=base0.tolist(),held208=bool(held[203:209].all()),exit=exitok,retained=kept,continuous=bool(exitok and held[203:].all()),bilateral_at_end=bool(held[-1] and traces[-1,1]>.017),clean=clean,
        end_hold=bool(held[-1]),end_clear_mm=traces[-1,1]*1000,max_lift_mm=1000*max(traces[:,0]),max_neighbor_mm=1000*max(traces[:,2]),max_base_metres_rad=max(traces[:,4]),max_finger_drive_N=peak_drive,peak_sampled_contact_N=peak_contact,events=events)
    np.savez_compressed(path/('%02d.npz'%i),qpos=frames,forces=forces,metrics=traces,goal=origin)
    (path/('%02d.json'%i)).write_text(json.dumps(result,indent=1))
    print(i,names[i],round(time.time()-start,2),result['held208'],exitok,kept,round(result['end_clear_mm'],1),list(events),flush=True)
    return result
if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(exist_ok=False)
    if len(sys.argv)>2:
        for i in sys.argv[2:]:run(int(i),path)
    else:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(6) as pool:res=list(pool.map(run,range(36),[path]*36))
        (path/'all.json').write_text(json.dumps(res,indent=1))
