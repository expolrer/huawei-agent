"""Offline only: compare predicted grasp sites against archived physical hulls."""
import json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from pregrasp_check import round_approaches


def onset(parts, pad, sign):
    # Work in mm in the gripper frame; travel is the single-jaw encoder value.
    faces=ConvexHull(pad*1000).equations
    found=[]
    for part in parts:
        hull=ConvexHull(part*1000).equations
        matrix=np.vstack((np.c_[hull[:,:3],np.zeros(len(hull))],
                          np.c_[faces[:,:3],-sign*faces[:,1]]))
        sol=linprog([0,0,0,-1],A_ub=matrix,b_ub=-np.r_[hull[:,3],faces[:,3]],
                    bounds=[(None,None)]*3+[(0,50)],method='highs')
        if sol.status==4:
            rhs=-np.r_[hull[:,3],faces[:,3]]
            # Exact coordinate bounds of this convex part avoid unbounded pivots.
            bounds=list(zip(part.min(0)*1000,part.max(0)*1000))+[(0,50)]
            sol=linprog([0,0,0,-1],A_ub=matrix,b_ub=rhs,bounds=bounds,
                        method='highs-ds',options={'presolve':False,
                            'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if sol.success and (not np.isfinite(sol.x).all() or not 0<=sol.x[3]<=50
                                or np.max(matrix@sol.x-rhs)>1e-7):
                raise ValueError('invalid jaw witness')
        if sol.success:
            ends=[]
            for direction in (-1,1):
                rhs=-np.r_[hull[:,3],faces[:,3]]
                edge=linprog([0,0,direction,0],A_ub=matrix,b_ub=rhs,
                             bounds=[(None,None)]*3+[(sol.x[3],sol.x[3])],method='highs')
                if not edge.success:
                    raise ValueError(edge.message)
                ends.append(edge.x[2])
            found.append((sol.x[3],min(ends),max(ends)))
        elif sol.status!=2:
            raise ValueError(sol.message)
    if not found or max(found)[0]>=50:
        raise ValueError('unreachable tangency')
    opening=max(found)[0]
    active=[p for p in found if opening-p[0]<1e-6]
    return opening,min(p[1] for p in active),max(p[2] for p in active)


def closure_screen(archive,center,rot,radius,margin=.002,*,dense=False):
    """Posthoc only: sample the coupled jaw sweep in palm coordinates."""
    import trimesh
    pose=np.asarray(archive['poses'][archive['target']])
    hand=trimesh.collision.CollisionManager()
    body=trimesh.collision.CollisionManager()
    for i,part in enumerate(archive['parts']):
        vertices=(np.asarray(part)@pose[:3,:3].T+pose[:3,3]-center)@rot
        body.add_object(str(i),trimesh.convex.convex_hull(vertices))
    fingers={'l_gripper_finger_link':-1,'r_gripper_finger_link':1}
    for k in (*fingers,'gripper_link'):
        vertices,=archive['hand'][k]
        hand.add_object(k,trimesh.convex.convex_hull(np.asarray(vertices)))
    openings=np.linspace(radius+margin,radius-.0025,31)
    if dense:
        if margin not in (.001,.0015,.002):
            raise ValueError('unregistered dense diagnostic')
        openings=radius+np.arange(round(margin*100000),-251,-1)/100000
    trials=[]
    for mm in (0,-1,1):
        for i in range(len(archive['parts'])):
            body.set_transform(str(i),trimesh.transformations.translation_matrix([0,mm*.001,0]))
        entry=dict(offset_mm=mm,status='missing bilateral pads',peak_mm=0.)
        trials.append(entry)
        for j,jaw in enumerate(openings):
            for k,s in fingers.items():
                hand.set_transform(k,trimesh.transformations.translation_matrix([0,s*(jaw+.015425),0]))
            hit,pairs,contacts=hand.in_collision_other(body,return_names=True,return_data=True)
            if not hit:
                continue
            if dense and 'first_mm' not in entry:
                entry.update(first_mm=round(1000*jaw,5),first_links=sorted({k for k,_ in pairs}))
            if not contacts or any(k not in fingers for k,_ in pairs):
                entry.update(status='unknown or palm contact')
                break
            tips=set()
            for c in contacts:
                if not np.isfinite(c.point).all() or not 0<=c.depth<=.003:
                    if dense:
                        entry.update(stop_mm=round(1000*jaw,5),depth_mm=round(1000*c.depth,5))
                    entry.update(status='depth rejection')
                    break
                entry['peak_mm']=max(entry['peak_mm'],round(float(c.depth)*1000,5))
                if -.024<=c.point[2]<=.026:
                    tips.update(c.names & fingers.keys())
            if entry['status']=='depth rejection':
                break
            if tips==set(fingers):
                entry.update(status='bilateral',step=j,jaw_mm=round(float(jaw)*1000,4))
                break
    return trials


def compare_pads(folder,fit,xyz,model, *, obstacles=None, angle=65, travel=.115, offset=0., tilt=0., setback=.022, closure=False,margin=.002,roll=0.):
    if not .001 <= margin <= .002:
        raise ValueError('unexpected jaw margin')
    origin=np.asarray(fit['origin_m'])
    axis=np.asarray(fit['upright'])
    height=model.z[-1]
    radius=np.interp(height/2+offset,model.z,model.radius)
    sites=list(round_approaches(origin,axis,radius,height,xyz,offsets=(offset,),
                                angles=(-angle,angle),jaw_sides=(1.,)))
    sites=[s for s in sites if s['basis'][2][0]<0]
    if len(sites)!=1:
        raise ValueError('no unique measured band')
    f,c,_=np.array(sites[0]['basis']).T
    if tilt:
        from scipy.spatial.transform import Rotation
        f=Rotation.from_rotvec(c*np.deg2rad(tilt)).apply(f)
    if roll:
        from scipy.spatial.transform import Rotation
        c=Rotation.from_rotvec(f*np.deg2rad(roll)).apply(c)
    rot=np.column_stack((np.cross(c,f),c,f))
    targets=[origin+axis*(height/2+offset)-depth*f for depth in (setback,.024,.81*radius)]
    archive=json.loads((folder/'posthoc_geometry.json').read_bytes())
    if closure:
        return closure_screen(archive,targets[0],rot,radius,margin)
    if obstacles is not None:
        return sweep(archive,obstacles,targets[0],rot,radius,travel,margin)
    pose=np.array(archive['poses'][archive['target']])
    rows=[]
    for center in targets:
        parts=[(np.asarray(p)@pose[:3,:3].T+pose[:3,3]-center)@rot for p in archive['parts']]
        pair=[]
        for side,sign in [('l',-1),('r',1)]:
            pad=np.array(archive['hand'][side+'_gripper_finger_link'][0])
            pair.append(onset(parts,pad+[0,sign*.015425,0],sign))
        rows.append([abs(pair[0][0]-pair[1][0]),*pair[0][1:],*pair[1][1:]])
    return np.round(rows,3).tolist()


def sweep(archive,obstacles,center,rot,radius,travel,margin=.002):
    import trimesh
    # Minkowski sum of a physical convex link and the straight insertion segment.
    results=[]
    for opening in (.05,radius+.005,radius+margin):
        if opening>.05:
            continue
        scores=[]
        for name,sign in [('gripper_link',0),('l_gripper_finger_link',-1),('r_gripper_finger_link',1)]:
            vertices,=archive['hand'][name]
            end=(np.array(vertices)+[0,sign*(opening+.015425),0])@rot.T+center
            hull=trimesh.convex.convex_hull(np.vstack([end,end-travel*rot[:,2]]))
            d,other=obstacles.min_distance_single(hull,return_name=True)
            if not np.isfinite(d):
                raise ValueError('invalid distance')
            scores.append((round(d*1000,3),name[0],other))
        results.append((round(opening*1000,3),*min(scores)))
    return results
