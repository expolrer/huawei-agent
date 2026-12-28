"""Release a withdrawn coffee can into the fixed robot basket and verify it stays there."""
import numpy as np
from full_shelf_recipe_close96 import entity_names, matrix, scene_contacts, check_load_impulse

def release_home(g,frame,arm,grip,geometry,audit,save):
    hold=g.hold
    env=hold.env
    basket=entity_names(next(link for link in hold.robot.get_links() if link.name=='basket'))
    slot=np.linalg.inv(frame)
    floor=geometry['surfaces'][0]
    low,high=np.array(floor['xy_bounds_m'])
    height=floor['z_m']
    rim=geometry['rim_slot_z_m']
    result=audit['release']={'phase':'precheck','samples':[]}
    rows=result['samples']
    initial=hold.start.copy()
    cmd=hold.command.copy()
    cmd[:7]=arm
    cmd[10]=.015
    origin=matrix(hold.base)
    state=hold.joints_now()
    pose=slot@matrix(g.target)
    def over(x):
        return np.all((low+.032<x)&(x<high-.032))
    if not (g.held() and over(pose[:2,3]) and rim+.004<pose[2,3]<rim+.045 and
            pose[2,2]>.99 and abs(state[3]-.015)<.003):
        raise RuntimeError('not at controlled release height')
    previous=g.previous_pad_impulses.copy()
    baseline=set(scene_contacts(env))
    def inspect():
        g.previous()
        contacts=scene_contacts(env)
        for pair,impulse in contacts.items():
            names=set(pair)
            if names&g.target_names:
                if names&basket:continue
                if names&g.fingers and result['phase']=='open':
                    check_load_impulse(impulse,previous.get(pair,0.),env.sim_freq)
                    continue
                raise RuntimeError(f'unexpected can contact {pair}')
            if names&g.robot and (names&g.obstacles or pair not in baseline):
                raise RuntimeError(f'unexpected robot collision {pair}')
        previous.clear()
        previous.update(contacts)
        if not all(x['force_n']<=50 for x in g.finger_readback().values()):
            raise RuntimeError('finger force')
    def step():
        env.step(cmd)
        hold.samples+=1
        state=hold.joints_now()
        pose=slot@matrix(g.target)
        shift=max(np.linalg.norm(matrix(item)[:3,3]-start) for item,start in g.origins)
        pairs=[set(p) for p in scene_contacts(env) if g.target_names.intersection(p)]
        err=float(np.max(abs(state[4:11]-cmd[:7])))
        rows.append(dict(pose=pose.tolist(),joints=state.tolist(),arm_error=err,neighbor_m=float(shift),
                    held=bool(g.held()),supported=any(p&basket for p in pairs),finger=any(p&g.fingers for p in pairs)))
        if (not np.isfinite(state).all() or err>.025 or shift>.0015 or abs(state[3]-cmd[10])>.020
            or np.max(abs(origin-matrix(hold.base)))>.00025 or np.max(abs(state[:3]-initial[:3]))>.00025):
            raise RuntimeError('release tracking, neighbor or base error')
    def settled():
        tail=rows[-30:]
        poses=np.array([r['pose'] for r in tail])
        if len(tail)!=30 or any(r['held'] or r['finger'] for r in tail) or sum(r['supported'] for r in tail)<25:
            raise RuntimeError('basket support or release not confirmed')
        center=poses[:,:3,3]+.0525*poses[:,:3,2]
        if not (np.all(center[:,2]<rim) and np.all(center[:,2]>height) and all(over(c[:2]) for c in center)
            and np.max(np.linalg.norm(center-center[-1],axis=1))<.005 and np.max(abs(poses[:,:3,:3]-poses[-1,:3,:3]))<.04):
            raise RuntimeError('can not settled inside basket')
        return center[-1].tolist()
    old=env._after_simulation_step
    env._after_simulation_step=inspect
    try:
        result['phase']='open'
        for cmd[7] in np.linspace(grip,hold.command[7],13)[1:]:step()
        result['phase']='settle'
        for _ in range(90):step()
        result['basket_center_check']=settled()
        save()
        result['phase']='raise'
        for t in np.minimum(1,np.arange(1,222)/200):
            cmd[10]=.015+.435*t**3*(10-15*t+6*t*t)
            step()
        result['phase']='home'
        goal=initial[4:11]
        t=np.arange(1,201)/200
        path=arm+(goal-arm)*(t**3*(10-15*t+6*t*t))[:,None]
        lane=g.shelf_arm_frames.audit(arm,path)
        if lane['status']!='shelf_arm_frames_passed':raise RuntimeError('home arm lane')
        for q in path:
            cmd[:7]=q
            step()
        for _ in range(35):step()
        result['final_center']=settled()
        result['home_error']=float(np.max(abs(hold.joints_now()[4:11]-goal)))
        if result['home_error']>.005:raise RuntimeError('home tolerance')
        result['phase']='verified'
    finally:
        env._after_simulation_step=old
        save()
