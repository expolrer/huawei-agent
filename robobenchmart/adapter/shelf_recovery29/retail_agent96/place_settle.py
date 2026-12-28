"""Depth pick handoff: calculate the payload offset from the pre-close fit and joints."""
import numpy as np
import json
from outside_yaw import tool,interpolate
from full_shelf_recipe_close96 import (SharedExitCheck,check_lift_prefix,entity_names,scene_contacts,matrix)
from basket_regrasp import basket_floor_candidates
from carry_check import smooth_carry_timing
from probe_disturbance import StationHold
from recovery import Rejected

def offset_for(pick,slot,trace,base_from_shelf):
    vis=pick['result']['visual']
    last=vis['candidates'][-1]
    if last['status']!='candidate_only' or last['lock']!='observed':raise RuntimeError('lost visual instance')
    loc=np.array(slot['nominal_center_shelf_m'])
    size=np.array(slot['size_m'])
    loc[0]+=last['fit'][0]
    loc[1]+=last['fit'][1]-size[:2].mean()/2-.003
    loc[2]-=size[2]/2
    close=next(r for r in trace if r['phase']==1)
    tcp,r,_,_=tool(close['arm'],slot['station']['lift_m'])
    return r.T@((base_from_shelf@np.r_[loc,1])[:3]-tcp)

def preflight(env,actor,shelf,planner,slot,hold,offset,out):
    frame=matrix(shelf)
    checker=SharedExitCheck(env,actor,frame,planner)
    radius=max(slot['size_m'][:2])/2
    floor=basket_floor_candidates(checker,None,limit=42,footprint_radius_m=radius+.005)
    q=hold.joints_now()[4:11]
    lift=hold.joints_now()[3]
    base_in_slot=np.linalg.solve(frame,matrix(hold.base))
    if slot['row']==1:
        from dense_support import dense_floor
        floor=dense_floor(checker,floor,base_in_slot,radius+.005)
        (out/'dense_support.json').write_text(json.dumps(floor,indent=2))
    tcp,r,_,_=tool(q,lift)
    start=np.eye(4)
    start[:3,3]=tcp+r@offset
    start[:3,:3]=r
    start=base_in_slot@start
    wanted=[.318,.298] if slot['row']==2 else [.227,.282]
    candidates=[]
    for c in floor['candidates']:
        point=np.linalg.solve(base_in_slot,np.r_[c['xyz_slot_m'],1])[:3]
        if np.linalg.norm(point[:2]-[.374,.187])<.096:continue
        if slot['row']==1 and np.linalg.norm(point[:2]-[.318,.298])<.09:continue
        candidates.append(point)
    failures=[]
    for xyz in sorted(candidates,key=lambda p:np.linalg.norm(p[:2]-wanted)):
        for low in [.035,.075,.125,.165]:
            target=xyz.copy()
            target[2]=lift-low+.283
            try:
                nodes=interpolate(q,lift,offset,target,yaw=2.04 if slot['row']==1 else 1.91)
                arm=smooth_carry_timing(nodes,q,float(env.unwrapped.control_timestep),580)
                arm=np.stack([.5*(np.vstack((q,arm[:-1]))+arm),arm],axis=1).reshape(-1,7)
                if np.max(abs(arm[:,0]))>.96:raise Rejected('shoulder clearance')
                sweep=check_lift_prefix(checker,start,arm)
            except (Rejected,ValueError) as ex:
                failures.append(str(ex))
                continue
            audit=dict(offset=offset.tolist(),target=target.tolist(),low=low,arm=arm.tolist(),floor=floor,sweep=sweep)
            (out/'transfer.json').write_text(json.dumps(audit,indent=2))
            return arm,low
    (out/'transfer_rejected.json').write_text(json.dumps(failures))
    raise RuntimeError('no checked basket route')

def transfer(env,shelf,products,slot,out,planner,pick,drive,movie,delivered):
    actor=products[slot['actor']]
    hold=StationHold(env)
    b=hold.env
    trace=json.loads((out/'trace.json').read_bytes())
    offset=offset_for(pick,slot,trace,np.linalg.solve(matrix(hold.base),matrix(shelf)))
    arm,low=preflight(env,actor,shelf,planner,slot,hold,offset,out)
    names=entity_names(actor)
    prior={n for item in delivered for n in entity_names(item)}
    fingers={'l_gripper_finger_link','r_gripper_finger_link'}
    basket=drive.basket
    moving=drive.links
    previous=b._after_simulation_step
    initial=matrix(hold.base)
    recorded=[]
    home=np.array(slot['station']['arm_rad'])
    lift=slot['station']['lift_m']
    cmd=drive.cmd.copy()
    cmd[7]=trace[-1]['grip']
    cmd[10]=lift
    baseline=set(scene_contacts(b))
    still=[]
    def inspect():
        previous()
        for p,impulse in scene_contacts(b).items():
            pair=set(p)
            if pair&basket and pair&prior:continue
            if pair&names:
                if pair&fingers and movie.stage in ('carry','lower','open'):continue
                if pair&basket and movie.stage in ('open','settle','home'):continue
                raise RuntimeError('payload collision '+str(p))
            if pair&moving and (pair&drive.fixture or p not in baseline):
                raise RuntimeError('robot contact '+str(p))
        for link in [b.agent.finger1_link,b.agent.finger2_link]:
            force=b.scene.get_pairwise_contact_forces(link,actor)
            if float(force.norm().item())>50:raise RuntimeError('finger force')
    def tick():
        b.step(cmd)
        q=hold.joints_now()
        held=bool(b.agent.is_grasping(actor).item())
        contacts=[set(p) for p in scene_contacts(b)]
        pose=np.linalg.solve(initial,matrix(actor))
        support=any(p&basket and p&names for p in contacts)
        free=not any(p&names and p&fingers for p in contacts)
        recorded.append(dict(stage=movie.stage,q=q.tolist(),pose=pose.tolist(),held=held,support=support,free=free))
        if movie.stage in ('carry','lower') and not held:raise RuntimeError('lost payload')
        if (np.max(abs(matrix(hold.base)-initial))>.00025 or abs(q[3]-cmd[10])>.020 or
            np.max(abs(q[4:11]-cmd[:7]))>.025):raise RuntimeError('command tracking')
    def verify():
        tail=recorded[-30:]
        if sum(r['support'] for r in tail)<25 or any(r['held'] or not r['free'] for r in tail):
            raise RuntimeError('release not verified')
        poses=np.array([r['pose'] for r in tail])
        centers=poses[:,:3,3]+poses[:,:3,2]*slot['size_m'][2]/2
        if (np.max(np.linalg.norm(centers-centers[-1],axis=1))>.005 or np.min(poses[:,2,2])<.98
            or not np.all((centers[:,:2]>[.214,.147])&(centers[:,:2]<[.408,.345]))
            or np.max(abs(poses[:,2,3]-.121))>.008):raise RuntimeError('basket rest check')
        for obj in delivered:
            pos=np.linalg.solve(initial,matrix(obj))
            if pos[2,2]<.98 or abs(pos[2,3]-.121)>.008 or not (.21<pos[0,3]<.41 and .14<pos[1,3]<.35):
                raise RuntimeError('previous payload displaced')
    b._after_simulation_step=inspect
    try:
        movie.stage='carry'
        for x in arm:
            cmd[:7]=x
            tick()
        for _ in range(18):tick()
        drive.lock(['torso_lift_joint'],False)
        movie.stage='lower'
        n=int(480*(lift-low))
        for t in np.minimum(1,np.arange(1,n+31)/n):
            cmd[10]=lift+(low-lift)*t**3*(10-15*t+6*t*t)
            tick()
        last=np.array(recorded[-1]['pose'])
        if not .267<last[2,3]<.31 or last[2,2]<.99 or not (.214<last[0,3]<.408 and .147<last[1,3]<.345):
            raise RuntimeError('release height or alignment')
        movie.stage='open'
        for cmd[7] in np.linspace(cmd[7],drive.cmd[7],20):tick()
        movie.stage='settle'
        for _ in range(90):tick()
        if slot['row']==1:
            # Wait for tall-bottle rocking to decay before withdrawing the open gripper.
            for extra in range(811):
                tail=recorded[-30:]
                poses=np.array([r['pose'] for r in tail])
                centers=poses[:,:3,3]+poses[:,:3,2]*slot['size_m'][2]/2
                excursion=float(np.linalg.norm(centers[:,None]-centers[None,:],axis=2).max())
                if extra%60==0 or excursion<=.005:
                    print('bottle rest',90+extra,excursion,flush=True)
                if excursion<=.005:break
                if extra==810:raise RuntimeError('basket settling timeout')
                if (not all(r['free'] and not r['held'] for r in tail) or
                    sum(r['support'] for r in tail)<25 or np.min(poses[:,2,2])<.98 or
                    np.max(abs(poses[:,2,3]-.121))>.008 or
                    not np.all((centers[:,:2]>[.214,.147])&(centers[:,:2]<[.408,.345]))):
                    raise RuntimeError('unstable support while waiting')
                tick()
        verify()
        movie.stage='home'
        for t in np.minimum(1,np.arange(1,n+31)/n):
            cmd[10]=low+(lift-low)*t**3*(10-15*t+6*t*t)
            tick()
        drive.lock(['torso_lift_joint'],True)
        # Fold before swinging the wrist back, then approach the home pose from the aisle.
        folded=np.array([0.,-.52,0.,2.15,0.,.30,0.])
        path=[folded]
        if slot['row']==2:
            standby=home.copy()
            standby[1]-=.22
            standby[3]+=.38
            path.append(standby)
        path.append(home)
        start=arm[-1]
        for waypoint in path:
            n=max(90,int(np.ceil(180*np.max(abs(waypoint-start)))))
            for t in np.minimum(1,np.arange(1,n+36)/n):
                cmd[:7]=start+(waypoint-start)*t**3*(10-15*t+6*t*t)
                tick()
            start=waypoint
        verify()
        if max(abs(hold.joints_now()[4:11]-home))>.005:raise RuntimeError('home tolerance')
        drive.delivered.update(names)
        (out/'verified.json').write_text(json.dumps(recorded[-1]))
    finally:
        b._after_simulation_step=previous
        (out/'placement.json').write_text(json.dumps(recorded))
