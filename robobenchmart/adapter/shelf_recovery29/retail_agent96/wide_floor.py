"""Preflight the arm carry at fixed station, before lowering the torso."""
import numpy as np
from scipy.spatial.transform import Rotation
import json

def path(c,pose,folder):
    import mplib
    from basket_regrasp import basket_floor_candidates
    from full_shelf_recipe_close96 import check_lift_prefix
    from carry_check import smooth_carry_timing
    from recovery import Rejected
    floor=basket_floor_candidates(c,None,limit=40,footprint_radius_m=.036)
    pp=c.pp
    q=c.start.copy()
    idx=c.indices
    mask=np.ones(len(q),bool)
    mask[idx]=False
    pin=pp.pinocchio_model
    def fk(j):
        pin.compute_forward_kinematics(j)
        return np.linalg.solve(c.scene.plan_from_slot,pin.get_link_pose(pp.move_group_link_id).to_transformation_matrix())
    offset=np.linalg.solve(fk(q),pose)
    errors=[]
    from scipy.optimize import least_squares
    limits=np.array(pp.joint_limits)[idx].copy()
    limits[0]=[-.96,.96]
    limits[:,0]+=.01
    limits[:,1]-=.01
    def solve(seed,desired):
        def res(x):
            full=q.copy()
            full[idx]=x
            actual=fk(full)@offset
            return np.r_[actual[:3,3]-desired,.24*(actual[:3,2]-[0,0,1]),.008*(x-seed)]
        def jac(x):
            rows=res(x)
            return np.stack([(res(x+d)-rows)/.00005 for d in np.eye(7)*.00005],1)
        sol=least_squares(res,seed,bounds=limits.T,jac=jac,max_nfev=24)
        return sol.x,float(np.linalg.norm(sol.fun[:6]))
    for item in sorted(floor['candidates'],key=lambda r:-sum(r['xyz_slot_m'][:2])):
        goal=np.array(item['xyz_slot_m'])
        goal[2]=.715
        for via in [None,[.22,-.54,1.01],[.13,-.58,.89],[.25,-.65,.9]]:
            current=q.copy()
            points=[]
            try:
                for i in range(1,41):
                    t=i/40
                    xyz=(1-t)*pose[:3,3]+t*goal
                    if via is not None:
                        xyz+=2*t*(1-t)*(via-(pose[:3,3]+goal)/2)
                    j,err=solve(current[idx],xyz)
                    if err>.003 or np.max(abs(j-current[idx]))>.23:
                        raise Rejected(str((i,err,j.tolist())))
                    points.append(j)
                    current[idx]=j
                route=smooth_carry_timing(np.array(points),q[idx],float(c.b.control_timestep),400)
                states=[]
                for arm in route:
                    current[idx]=arm
                    states.append(fk(current)@offset)
                tilt=float(np.degrees(np.arccos(np.clip(np.min(np.array(states)[:,2,2]),-1,1))))
                if tilt>6 or np.linalg.norm(states[-1][:3,3]-goal)>.003:raise Rejected('pose')
                evidence=check_lift_prefix(c,pose,route)
                result=dict(arm=route.tolist(),tilt=tilt,hover=states[-1].tolist(),evidence=evidence,via=via)
                (folder/'path.json').write_text(json.dumps(result,indent=2))
                print('pass',len(route),tilt,states[-1],evidence)
                return
            except Rejected as exc:
                errors.append(str(exc))
    print('no path',errors)
    (folder/'rejected.json').write_text(json.dumps(errors))
