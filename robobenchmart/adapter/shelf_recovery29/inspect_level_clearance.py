"""Read-only projection of the held package and end effector against the next unit."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def mapped(pose, vertices):
    return vertices @ pose[:3,:3].T + pose[:3,3]


def convex_xy(points):
    from scipy.spatial import ConvexHull
    xy=points[:,:2]
    return xy[ConvexHull(xy).vertices]


def projected_distance(points, obstacle):
    # Convex sets intersect exactly when their Minkowski difference contains zero.
    from scipy.spatial import ConvexHull
    delta=(convex_xy(points)[:,None,:]-obstacle[None,:,:]).reshape(-1,2)
    hull=ConvexHull(delta)
    if np.max(hull.equations[:,-1])<=0:
        return 0.
    start=delta[hull.vertices]
    edge=np.roll(start,-1,axis=0)-start
    t=np.clip(-np.sum(start*edge,axis=1)/np.sum(edge**2,axis=1),0,1)
    return float(np.linalg.norm(start+edge*t[:,None],axis=1).min())


def separation(nodes, vertices, rear, deck):
    obstacle = convex_xy(rear)
    points = [mapped(m,vertices) for m in nodes]
    gaps = [projected_distance(v,obstacle) for v in points]
    # Bound horizontal motion between samples for linear translation and shortest rotation.
    radii = np.linalg.norm(vertices,axis=1)
    angles = Rotation.from_matrix(np.stack([a[:3,:3].T @ b[:3,:3]
                                            for a,b in zip(nodes,nodes[1:])])).magnitude()
    travel = np.linalg.norm(np.diff(np.array(nodes)[:,:2,3],axis=0),axis=1) + angles*radii.max()
    return dict(sample_min_mm=float(min(gaps)*1000), closest=int(np.argmin(gaps)),
                interpolated_lower_mm=float(max(0.,min(gaps)-travel.max()/2)*1000),
                lowest_sample_mm=float((min(v[:,2].min() for v in points)-deck)*1000))


def arm_review(fk, bounds, q, drive, jaws, nodes, split):
    """Use the production small-step solver with archived URDF forward kinematics only."""
    from full_shelf_recipe_close96 import solve_palm_translation, return_commands
    class ArchiveFK:
        def compute_forward_kinematics(self, arm):
            self.tip=fk(arm,jaws)["gripper_link"]
        def get_link_pose(self, index):
            if index!="gripper_link":
                raise ValueError("wrong tool link")
            return SimpleNamespace(to_transformation_matrix=lambda: self.tip)

    pp=SimpleNamespace(pinocchio_model=ArchiveFK(),move_group_link_id="gripper_link")
    checker=SimpleNamespace(start=q.copy(),indices=np.arange(7),pp=pp)
    tool=np.linalg.solve(nodes[0],fk(q,jaws)["gripper_link"])
    predicted=[q.copy()]
    errors=[]
    for pose in nodes[1:]:
        desired=pose@tool
        tip=fk(checker.start,jaws)["gripper_link"]
        rot=Rotation.from_matrix(desired[:3,:3]@tip[:3,:3].T).as_rotvec()
        checker.start+=solve_palm_translation(checker,desired[:3,3]-tip[:3,3],
                                             joint_step_max=.015,delta_rotation=rot)
        predicted.append(checker.start.copy())
        errors.append(np.linalg.norm(fk(checker.start,jaws)["gripper_link"][:3,3]-desired[:3,3]))
    bias=drive-q
    rows=[]
    for start,end in ((0,split),(split,len(nodes)-1)):
        if start==end:
            continue
        origin=predicted[start]+bias
        samples=return_commands(origin,np.asarray(predicted[start+1:end+1])+bias,.05)
        values=np.vstack([origin,origin,samples,samples[-1]])
        both=np.vstack([values,values-bias])
        margin=float(np.minimum(both-bounds[0],bounds[1]-both).min())
        if not margin>=0:
            raise ValueError("predicted joint limit violation")
        rows.append(dict(samples=len(samples),joint_margin_rad=margin,
                         peak_rad_s=float(np.abs(np.diff(values,axis=0)).max()/.05),
                         peak_rad_s2=float(np.abs(np.diff(values,n=2,axis=0)).max()/.05**2)))
    return dict(stages=rows,max_tip_error_mm=float(max(errors)*1000))


def axial_clearance(nodes, vertices, rear_pose):
    """Bound both units for arbitrary local yaw, using support in a horizontal direction."""
    poses = np.asarray(nodes)
    if (len(nodes)<2 or poses.shape!=(len(nodes),4,4) or not np.isfinite(poses).all()
            or not np.isfinite(rear_pose).all() or not np.isfinite(vertices).all()):
        raise ValueError("invalid axial geometry")
    axes = rear_pose[:2,3]-poses[:,:2,3]
    lengths = np.linalg.norm(axes,axis=1)
    if np.any(lengths<=0):
        raise ValueError("coincident horizontal centers")
    axes = axes/lengths[:,None]
    radius = np.linalg.norm(vertices[:,:2],axis=1)
    def support(rotations, directions):
        local = np.einsum("nij,ni->nj",rotations[:,:2,:3],directions)
        return (np.outer(local[:,2],vertices[:,2])+
                np.outer(np.linalg.norm(local[:,:2],axis=1),radius)).max(axis=1)
    gaps = lengths-support(poses,axes)-support(np.broadcast_to(rear_pose,poses.shape),-axes)
    rotations = poses[:,:3,:3]
    angles = Rotation.from_matrix(rotations[:-1].transpose(0,2,1)@rotations[1:]).magnitude()
    travel = np.linalg.norm(np.diff(poses[:,:2,3],axis=0),axis=1)+angles*np.linalg.norm(vertices,axis=1).max()
    bound = np.minimum(gaps[:-1],gaps[1:])-travel/2
    return dict(sample_bound_mm=float(gaps.min()*1000),interpolated_bound_mm=float(bound.min()*1000),
                closest_interval=int(bound.argmin()))


def opening_envelope(fk, q, jaws, held, level, body, rear, hand, deck, opening=.042):
    """Bound a vertical set-down and prismatic opening at fixed arm pose, not slip."""
    if not (np.shape(jaws)==(2,) and np.all(np.asarray(jaws)>0) and max(jaws)<opening<=.05):
        raise ValueError("invalid opening envelope")
    drop = float(mapped(level,body)[:,2].min()-deck)
    if not 0 <= drop <= .005:
        raise ValueError("unexpected descent")
    obstacle = convex_xy(rear)
    result = {}
    for link in ("gripper_link","l_gripper_finger_link","r_gripper_finger_link"):
        vertices = np.vstack(hand[link])
        def points(pair):
            return mapped(level @ np.linalg.solve(held,fk(q,pair)[link]),vertices)
        opened = points([opening]*2)
        envelope = [opened]
        for pair in (np.array(jaws),np.array(jaws)[::-1]):
            start = points(pair)
            if not np.allclose(points((pair+opening)/2),(start+opened)/2,atol=1e-8,rtol=0):
                raise ValueError("nonlinear jaw path")
            envelope.append(start)
        sweep = np.vstack(envelope)
        result[link] = dict(rear_mm=1000*projected_distance(sweep,obstacle),
                            deck_mm=float((sweep[:,2].min()-deck-drop)*1000))
    return dict(descent_mm=drop*1000,opening_mm=opening*1000,parts=result)


def review(folder, stations):
    from inspect_aisle_visibility import readback_kinematics
    from inspect_rest_hover import inspect_hover
    from full_shelf_recipe_close96 import half_level_targets, level_targets
    doc=json.loads((folder/"full_shelf_visual_readback.json").read_bytes())
    if inspect_hover(doc)["errors"]:
        raise ValueError("incomplete held return")
    trial,=doc["trials"]
    name=trial["case"]
    row,=[s for s in json.loads(stations.read_bytes())["poses"] if s["case"]==name]
    if [row["level"],row["column"],1]!=trial["slot"]:
        raise ValueError("unexpected station")
    g=json.loads((folder/(name+"_tip")/"posthoc_geometry.json").read_bytes())
    if g["target"]!=trial["neighbor_audit"]["target"] or not g["target"].endswith(":0"):
        raise ValueError("expected a first-row package")
    rear_name=g["target"][:-1]+"1"
    neighbor,=[p for p in trial["neighbor_audit"]["items"] if p["name"]==rear_name]
    if not neighbor["subsequent_displacement_m"]<=.0001:
        raise ValueError("rear unit moved")
    view=trial["active_view"]
    hover=view["return_preview"]["hover"]
    pose=np.array(hover["refinement"]["pose"])
    q=np.array(view["return_trace"][-1]["measured_rad"])
    jaws=hover["measured_jaws_m"]
    _,_,bounds,fk=readback_kinematics(folder/"fetch_basket_lift800.urdf",row["profile"],trial)
    body=np.vstack(g["parts"])
    deck=trial["nominal_box_shelf_m"][0][2]+.004
    rear=mapped(np.array(g["poses"][rear_name]),body)
    nodes=[pose]
    if pose[2,2]<np.cos(np.deg2rad(3)):
        nodes.extend(half_level_targets(pose))
    split=len(nodes)-1
    nodes.extend(level_targets(nodes[-1],deck,SimpleNamespace(vertices=body)))
    drive=np.asarray(view["return_trace"][-1]["commanded_rad"])
    arm=arm_review(fk,bounds,q,drive,jaws,nodes,split)
    parts={"body":body}
    for link in ("gripper_link","l_gripper_finger_link","r_gripper_finger_link"):
        # Bound both assignments of the stored jaw pair, not just the more favorable one.
        parts[link]=np.vstack([mapped(np.linalg.solve(pose,fk(q,pair)[link]),np.vstack(g["hand"][link]))
                               for pair in (jaws,jaws[::-1])])
    return dict(case=name, motion_authorized=False, steps=len(nodes)-1, arm=arm,
                release_preview=opening_envelope(fk,q,jaws,pose,nodes[-1],body,rear,g["hand"],deck),
                arbitrary_yaw=axial_clearance(nodes,body,np.array(g["poses"][rear_name])),
                projection={k:separation(nodes,v,rear,deck) for k,v in parts.items()})


if __name__=="__main__":
    import sys
    print(json.dumps(review(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False))
