"""Offline kinematic screen. Never export commands or consume object pose labels."""
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from audit_pregrasp_shelf import origin as joint_origin, vec
from pregrasp_check import round_approaches


def reach(folder,trial,fit,cloud,model,angle,offset=0., *, reverse=False, tilt=0., score=None, setback=.022, lift=False, rise_mm=30, roll=0.):
    root=folder.parents[3] if folder.parents[1].name.startswith('fixture_') else folder.parents[2]
    ref=root/'full_shelf_aligned_36.ldGv2BjX/work/aligned_stations.json'
    profile,=[p['profile'] for p in json.loads(ref.read_bytes())['poses'] if p['case']==trial['case']]
    station=trial['station']
    assert station['trace_sha256']==profile['trace_sha256']
    assert abs(station['lift_reference_m']-profile['lift_m'])<1e-6
    q=np.array(station['arm_reference_rad'])
    np.testing.assert_allclose(q,profile['arm_rad'],atol=1e-6,rtol=0)
    tree=ET.parse(folder.parent/'fetch_basket_lift800.urdf')
    joints=[tree.find(f"joint[@name='{k}']") for k in ['torso_lift_joint',*station['arm_joints'],'gripper_axis']]
    base=np.eye(4)
    base[:3,:3]=Rot.from_quat(np.roll(profile['base_world_quaternion_wxyz'],-1)).as_matrix()
    base[:3,3]=profile['base_world_xyz']
    base=np.array(trial['shelf_from_world'])@base@joint_origin(joints[0])
    base[:3,3]+=base[:3,2]*profile['lift_m']
    matrices=[joint_origin(j) for j in joints[1:]]
    axes=[vec(j.find('axis'),'xyz') for j in joints[1:8]]
    bounds=np.array([[float(j.find('limit').get(k)) for k in ('lower','upper')]
                     if j.get('type')=='revolute' else [-np.inf,np.inf] for j in joints[1:8]]).T
    def fk(x,links=None):
        m=base
        for a,v,r in zip(matrices,axes,x):
            m=m@a
            m[:3,:3]=m[:3,:3]@Rot.from_rotvec(v*r).as_matrix()
            if links is not None:links.append(m)
        palm=m@matrices[-1]
        if links is not None:links.append(palm)
        return palm
    xyz,axis=np.array(fit['origin_m']),np.array(fit['upright'])
    h=model.z[-1]
    result=[]
    for site in round_approaches(xyz,axis,max(model.radius),h,cloud,offsets=(offset,),angles=(-angle,angle)):
        f,c,_=np.array(site['basis']).T
        if f[2]>=0:continue
        f=Rot.from_rotvec(c*np.deg2rad(tilt)*site['jaw_side']).apply(f)
        if roll:
            c=Rot.from_rotvec(f*np.deg2rad(roll)).apply(c)
        rotation=np.column_stack((np.cross(c,f),c,f))
        seed=q.copy()
        solved=[]
        distances=np.linspace(.115,0.,24)
        for i,d in enumerate(distances[::-1] if reverse else distances):
            target=xyz+axis*(h/2+offset)-f*(setback+d)
            # Wrist flex centre is fixed by the requested tool transform. Even
            # unrestricted shoulder yaw cannot bring it closer than this bound.
            shoulder=base@matrices[0]
            wrist=target-rotation@matrices[7][:3,:3].T[:,0]*(matrices[6][0,3]+matrices[7][0,3])
            rel=np.linalg.solve(shoulder,np.r_[wrist,1.])[:3]
            minimum=np.hypot(np.linalg.norm(rel[:2])-matrices[1][0,3],rel[2]-matrices[1][2,3])
            deficit=minimum-sum(np.linalg.norm(m[:3,3]) for m in matrices[2:6])
            if deficit>1e-5:
                result.append((site['jaw_side'],i,'short_mm',round(float(deficit*1000),3)))
                break
            def error(x):
                m=fk(x)
                return np.r_[m[:3,3]-target, Rot.from_matrix(rotation.T@m[:3,:3]).as_rotvec(),.0001*(x-seed)]
            sol=least_squares(error,seed,bounds=bounds,max_nfev=100,gtol=1e-10)
            err=np.linalg.norm(sol.fun[:6])
            if err>1e-5 or (i and max(abs(sol.x-seed))>.25):
                result.append((site['jaw_side'],i,round(float(err),6)))
                break
            seed=sol.x
            solved.append(seed)
        else:
            row=(site['jaw_side'],24,0)
            if score is not None:
                path=solved[::-1] if reverse else solved
                if lift:
                    seed=path[-1].copy()
                    start=fk(seed)[:3,3].copy()
                    raised=[seed]
                    shift=np.zeros(3)
                    if lift in ("inward","exit","center_exit"):
                        shift[:2]=-axis[:2]
                        if np.linalg.norm(shift)<.9:
                            raise ValueError("not a lateral fall")
                        shift*=.010/np.linalg.norm(shift)
                    distance=rise_mm+140 if lift in ("exit","center_exit","outward_exit") else rise_mm
                    for mm in range(1,distance+1):
                        up=min(mm,rise_mm)
                        target=start+np.array([0,(up-mm)*.001,up*.001])+shift*(min(up,30)/30)
                        if lift=="outward_exit":
                            # Allocate 10 mm of the same 140 mm withdrawal to the rise.
                            target[1]-=.010*(up/rise_mm-(mm-up)/140)
                        if lift=="center_exit":
                            # Clear the rear row before moving away from the end post.
                            target[0]-=np.sign(axis[0])*.050*np.clip((mm-rise_mm-15)/40,0,1)
                        sol=least_squares(error,seed,bounds=bounds,max_nfev=100,gtol=1e-10)
                        if not (np.linalg.norm(sol.fun[:6])<=1e-5 and max(abs(sol.x-seed))<=.025):
                            break
                        seed=sol.x
                        raised.append(seed)
                    if len(raised)!=distance+1:
                        result.append((site['jaw_side'],'lift IK rejected mm',len(raised)))
                        continue
                    row+=(score(fk,joints[1:],q,path,profile['measured_jaw_m'],raised),)
                else:
                    row+=(score(fk,joints[1:],q,path,profile['measured_jaw_m']),)
            result.append(row)
    return result
