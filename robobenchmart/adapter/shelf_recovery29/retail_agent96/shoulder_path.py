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
    floor=basket_floor_candidates(c,None,footprint_radius_m=.03)
    pp=c.pp
    q=c.start.copy()
    idx=c.indices
    mask=np.ones(len(q),bool)
    mask[idx]=False
    mask[idx[0]]=True
    pin=pp.pinocchio_model
    def fk(j):
        pin.compute_forward_kinematics(j)
        return np.linalg.solve(c.scene.plan_from_slot,pin.get_link_pose(pp.move_group_link_id).to_transformation_matrix())
    offset=np.linalg.solve(fk(q),pose)
    errors=[]
    for item in json.loads((folder.parent/'low01/ik.json').read_bytes()):
        if item['xyz'][2]!=.28:continue
        goal=np.eye(4)
        goal[:3,3]=item['xyz']
        goal[2,3]+=.435
        goal[:3,:3]=Rotation.from_euler('z',item['yaw'],degrees=True).as_matrix()
        spin=Rotation.from_matrix(goal[:3,:3]@pose[:3,:3].T).as_rotvec()
        for via in [None,[.22,-.54,1.01],[.13,-.58,.89],[.25,-.65,.9]]:
            c.place(pose,q,attach=True)
            current=q.copy()
            points=[]
            try:
                for i in range(1,51):
                    t=i/50
                    m=pose.copy()
                    m[:3,:3]=Rotation.from_rotvec(t*spin).as_matrix()@pose[:3,:3]
                    m[:3,3]=(1-t)*pose[:3,3]+t*goal[:3,3]
                    if via is not None:
                        m[:3,3]+=2*t*(1-t)*(via-(pose[:3,3]+goal[:3,3])/2)
                    g=c.scene.plan_from_slot@m@np.linalg.inv(offset)
                    req=mplib.Pose(p=g[:3,3],q=np.roll(Rotation.from_matrix(g[:3,:3]).as_quat(),1))
                    seed=current.copy()
                    seed[idx[0]]=q[idx[0]]+(.88-q[idx[0]])*t
                    status,j=pp.IK(req,seed,mask,n_init_qpos=2,return_closest=True)
                    if status!='Success' or np.max(abs(j[idx]-current[idx]))>.23:
                        raise Rejected(str((i,status)))
                    points.append(j[idx])
                    current=j.copy()
                route=smooth_carry_timing(np.array(points),q[idx],float(c.b.control_timestep),400)
                states=[]
                for arm in route:
                    current[idx]=arm
                    states.append(fk(current)@offset)
                tilt=float(np.degrees(np.arccos(np.clip(np.min(np.array(states)[:,2,2]),-1,1))))
                if np.max(abs(route[:,0]))>.92 or tilt>6 or np.linalg.norm(states[-1][:3,3]-goal[:3,3])>.003:raise Rejected('pose')
                evidence=check_lift_prefix(c,pose,route)
                result=dict(arm=route.tolist(),tilt=tilt,hover=states[-1].tolist(),evidence=evidence,via=via)
                (folder/'path.json').write_text(json.dumps(result,indent=2))
                print('pass',len(route),tilt,states[-1],evidence)
                return
            except Rejected as exc:
                errors.append(str(exc))
    print('no path',errors)
    (folder/'rejected.json').write_text(json.dumps(errors))
