"""CPU-only, hypothetical centered side poses. Not a joint or motion approval."""
import hashlib
from itertools import product
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import fcl
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from full_shelf_visual_probe import package_asset
from shelf_arm_frames import cell_from_verified_shelf
from shape_skill import library, proposals


def origin(node):
    t=np.eye(4)
    x=node.find("origin")
    if x is not None:
        t[:3,3]=np.fromstring(x.get("xyz","0 0 0"),sep=" ")
        t[:3,:3]=Rotation.from_euler("xyz",np.fromstring(x.get("rpy","0 0 0"),sep=" ")).as_matrix()
    return t


def obj(mesh,pose):
    m=fcl.BVHModel()
    m.beginModel(len(mesh.faces),len(mesh.vertices))
    m.addSubModel(np.asarray(mesh.vertices,float),np.asarray(mesh.faces,np.int32))
    m.endModel()
    return fcl.CollisionObject(m,tf(pose))


def tf(t):
    return fcl.Transform(t[:3,:3].copy(),t[:3,3].copy())


def world_bounds(bounds,pose):
    center=pose[:3,:3]@bounds.mean(axis=0)+pose[:3,3]
    half=np.abs(pose[:3,:3])@((bounds[1]-bounds[0])/2)
    return np.array([center-half,center+half])


def end_grip(pose, cant):
    # Fetch closes along local Y. Pivot about the pad center, not the wrist.
    out=pose.copy()
    out[:3,:3]=pose[:3,:3]@Rotation.from_euler("y",cant,degrees=True).as_matrix()
    out[:3,3]+=.024*(pose[:3,2]-out[:3,2])
    return out


def approach_pose(pose, remaining):
    out=pose.copy()
    out[:3,3]-=remaining*pose[:3,2]
    return out


def scan(vision,dry,assets,shelf,*,perturb=False,short_cans=False,clearance=False,fitted=False,ends=False):
    short_cans=short_cans or clearance or fitted or ends
    stock=library()
    source=next(s for s in stock if s["sku"]=="MonsterEnergyDrink")
    for p,k in [(dry,"trajectory_sha256"),(vision/"full_shelf_visual_readback.json","recovery_sha256")]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=source[k]:
            raise ValueError("unmatched donor")
    plan=json.loads(dry.read_bytes())
    row=plan["candidates"][plan["checked_recipe"]["candidate_index"]]
    old=np.array(plan["checked_recipe"]["visual_pose_shelf"])
    palm=np.array(row["shelf_arm_frames"]["entered_frames"]["gripper_link"]["shelf_from_frame"])
    relative=np.linalg.inv(old)@palm
    u=ET.parse(vision/"fetch_basket_lift800.urdf")
    parts=[]
    for link in ["gripper_link","r_gripper_finger_link","l_gripper_finger_link"]:
        joint=next(j for j in u.findall("joint") if j.find("child").get("link")==link)
        for element in u.findall(f"link[@name='{link}']/collision"):
            spec=element.find("geometry/mesh")
            mesh=trimesh.load(spec.get("filename"),force="mesh")
            mesh.vertices*=np.fromstring(spec.get("scale","1 1 1"),sep=" ")
            parts.append((link,obj(mesh,np.eye(4)),joint,origin(element),mesh.bounds.copy()))
    if len(set(p[0] for p in parts))!=3:
        raise ValueError("missing hand geometry")
    scene=vision/"scene"
    fixed={"shelf":obj(trimesh.load(scene/"shelf_metal_lateral_gap2.glb",force="mesh"),np.eye(4))}
    front={}
    boxes={}
    for parent,name,data in json.loads(next(scene.glob("pick*json")).read_bytes())["graph"]:
        sku,_,level,col,index=name.rsplit(":",4)
        sku=sku.split(".")[-1]
        path=scene/"bottles"/(sku+".glb")
        mesh=trimesh.load(path if path.exists() else package_asset(assets,sku),force="mesh")
        t=np.array(data["matrix"],float)
        t[1,3]+=.003*int(index)
        fixed[name]=obj(mesh,t)
        boxes[name]=world_bounds(mesh.bounds,t)
        if not int(index):
            front[sku]=(name,t,mesh)
    if len(front)!=36 or len(fixed)!=109:
        raise ValueError("incomplete scene")
    keys=list(boxes)
    bounds=np.stack(list(boxes.values()))
    for item in stock:
        _,options=proposals(item["height"],item["rad"],stock,-1.,transfer_only=True)
        if short_cans:
            if not options or item["height"]>125 or not item["sku"].endswith("Can"):
                continue
        elif not options or options[0]["template"]!=source["sku"]:
            continue
        opt=options[0]
        name,t,mesh=front[item["sku"]]
        box=mesh.bounds+t[:3,3]
        cell=cell_from_verified_shelf(shelf,box+np.array([[-.004]*3,[.004]*3]))
        target=np.eye(4)
        target[:3,:3]=Rotation.from_euler("y",-90,degrees=True).as_matrix()
        target[:3,3]=box.mean(axis=0)-target[:3,:3]@mesh.bounds.mean(axis=0)
        target[2,3]=cell.floor-(mesh.vertices@target[2,:3]).min()
        package=obj(mesh,target)
        grip=relative.copy()
        offset=row["offset_m"]*item["height"]/source["height"] if short_cans else opt["site"][0]
        grip[2,3]+=offset-row["offset_m"]+(item["height"]-source["height"])*.0005
        radius=opt["radius_mm"]*.001
        target_box=mesh.bounds.copy()
        samples=product((0,-10,-13,-15,-17,-20), (0,-35,35,-48,48), (0,), (0,))
        if short_cans:
            samples=product((-25,-15,-10,0,10,15,25), (0,.20*item["height"],-.20*item["height"]), (0,), (0,))
        if clearance:
            samples=product((-5,0,5,10,15), (0.,.20*item["height"]), (0,), range(0,-33,-4))
        if fitted:
            samples=product((-10,-5,0,5,10), (0.,.20*item["height"],-.20*item["height"]), (0,), (0,))
        if perturb:
            samples=((angle,axial*item["height"]/source["height"],x,y)
                     for angle,axial in ((0,48),(-10,35),(-10,48))
                     for x,y in product((-5,0,5),(-2,0,2)))
        if ends:
            samples=product((-10,0,10),(-.27*item["height"],.27*item["height"]),(0,),(0,))
        for (angle,axial,x,y),cant in product(samples,(-45,-25,25,45) if ends else (0,)):
            rot=np.eye(4)
            rot[2,3]=axial*.001
            rot[:3,:3]=Rotation.from_euler("z",angle,degrees=True).as_matrix()
            local_grip=end_grip(rot@grip,cant)
            hits={}
            touches={}
            closest={}
            opening=min(.040,radius+.003) if fitted else .040
            for stage,n in [("approach",31),("close",21),("raise",27)]:
                if (clearance or fitted or ends) and hits:
                    break
                for i,a in enumerate(np.linspace(0.,1.,n)):
                    if (clearance or fitted or ends) and hits:
                        break
                    now=target.copy()
                    now[:2,3]+=np.array([x,y])*.001
                    jaw=opening
                    if stage=="raise":
                        now[2,3]+=.026*a
                    if stage!="approach":
                        jaw+=(radius-opening)*(a if stage=="close" else 1.)
                    hand=now@local_grip
                    if stage=="approach":
                        hand=approach_pose(hand,.06*(1-a))
                    package.setTransform(tf(now))
                    moving=[("target",package,world_bounds(target_box,now))]
                    for link,body,joint,local,box_local in parts:
                        j=np.eye(4)
                        if link!="gripper_link":
                            j=origin(joint)
                            j[:3,3]+=j[:3,:3]@np.fromstring(joint.find("axis").get("xyz"),sep=" ")*jaw
                        transform=hand@j@local
                        body.setTransform(tf(transform))
                        moving.append((link,body,world_bounds(box_local,transform)))
                        if fcl.collide(body,package,fcl.CollisionRequest(),fcl.CollisionResult()):
                            touches.setdefault(link,[stage,i])
                    for label,mover,extent in moving:
                        # Separation along any axis is a lower bound on mesh distance.
                        gaps=np.maximum(bounds[:,0]-extent[1],extent[0]-bounds[:,1]).max(axis=1)
                        limit=0. if hits else closest.get("m",float("inf"))
                        near=[keys[i] for i in np.flatnonzero(gaps<=limit+1e-8)]
                        for key in ["shelf",*near]:
                            obstacle=fixed[key]
                            if key==name or (key=="shelf" and label=="target") or label+"/"+key in hits:
                                continue
                            if fcl.collide(mover,obstacle,fcl.CollisionRequest(),fcl.CollisionResult()):
                                hits.setdefault(label+"/"+key,[stage,i])
                            elif not hits:
                                d=fcl.distance(mover,obstacle,fcl.DistanceRequest(),fcl.DistanceResult())
                                if not np.isfinite(d) or d<0:
                                    raise ValueError("unresolved mesh separation")
                                if d<closest.get("m",float("inf")):
                                    closest=dict(m=d,link=label,other=key,stage=stage,sample=i)
            yield dict(sku=item["sku"],first_hits=hits,first_target_contacts=touches,
                       approach_axis="local_z",cant_deg=cant,
                       initial_opening_mm=2000*opening,
                       **(dict(placement_mm=[x,y]) if perturb else {}),
                       **(dict(forward_mm=-y,axis_to_front_mm=1000*(box[:,1].mean()-cell.front)+y,
                               support_verified=False) if clearance else {}),
                       closest=None if hits else closest,
                       roll_deg=angle,axial_mm=axial,motion_authorized=False,scope="centered_horizontal_hand_only")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("paths",type=Path,nargs=4)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--perturb",action="store_true")
    mode.add_argument("--short-cans",action="store_true")
    mode.add_argument("--clearance",action="store_true")
    mode.add_argument("--fitted",action="store_true")
    mode.add_argument("--ends",action="store_true")
    args=parser.parse_args()
    print(json.dumps(list(scan(*args.paths,perturb=args.perturb,short_cans=args.short_cans,
                               clearance=args.clearance,fitted=args.fitted,ends=args.ends)),allow_nan=False))
