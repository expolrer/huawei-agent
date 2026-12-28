"""Non-executing workspace scan at the recorded coffee handoff."""
import numpy as np
import json
from scipy.spatial.transform import Rotation

def scan(c,pose,folder):
    import mplib
    from basket_regrasp import basket_floor_candidates
    floor=basket_floor_candidates(c,None,footprint_radius_m=.030)
    pp=c.pp
    q=c.start.copy()
    mask=np.ones(len(q),dtype=bool)
    mask[c.indices]=False
    pin=pp.pinocchio_model
    def fk(j):
        pin.compute_forward_kinematics(j)
        return pin.get_link_pose(pp.move_group_link_id).to_transformation_matrix()
    offset=np.linalg.solve(fk(q),c.scene.plan_from_slot@pose)
    c.place(pose,q,attach=True)
    print('start',q,offset,'hits',len(c.world.check_collision()),floor['surfaces'])
    results=[]
    for z in [.135,.18,.23,.28,.35,.45,.55,.65,.75]:
        good=[]
        for item in floor['candidates'][::2]:
            for yaw in range(-180,180,30):
                goal=np.eye(4)
                goal[:3,:3]=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
                goal[:3,3]=[*item['xyz_slot_m'][:2],z]
                t=c.scene.plan_from_slot@goal@np.linalg.inv(offset)
                g=mplib.Pose(p=t[:3,3],q=np.roll(Rotation.from_matrix(t[:3,:3]).as_quat(),1))
                status,j=pp.IK(g,q.copy(),mask,n_init_qpos=12,return_closest=True)
                if status!='Success': continue
                if np.max(abs(fk(j)-t))>.003:continue
                good.append(dict(xyz=goal[:3,3].tolist(),yaw=yaw,q=j.tolist(),delta=float(np.linalg.norm(j-q))))
        good.sort(key=lambda r:r['delta'])
        print(z,len(good),good[:1])
        results.extend(good)
        (folder/'ik.json').write_text(json.dumps(results))
