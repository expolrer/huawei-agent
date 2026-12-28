"""Offline shelf/palm checks on measured and commanded return samples."""
import sys,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh,fcl
from scipy.spatial.transform import Rotation


def mesh_object(mesh):
    model=fcl.BVHModel()
    model.beginModel(len(mesh.faces),len(mesh.vertices))
    model.addSubModel(np.asarray(mesh.vertices,float),np.asarray(mesh.faces,np.int32))
    model.endModel()
    return fcl.CollisionObject(model)


def origin(j):
    t=np.eye(4)
    o=j.find("origin")
    if o is not None:
        t[:3,3]=np.fromstring(o.get("xyz","0 0 0"),sep=" ")
        t[:3,:3]=Rotation.from_euler("xyz",np.fromstring(o.get("rpy","0 0 0"),sep=" ")).as_matrix()
    return t


def landing_sweep(view,palm_frame,out_mm,yaw_deg):
    """Rigid palm screening from logged leveling pose, never a robot command."""
    center=np.asarray(view["level"]["goal"],float)[:3,3]
    drop=float(view["live_landing"]["attempts"][0]["drop_m"])
    home=np.asarray(view["home"]["home_xy"])
    if not (0<drop<.01 and 0<=out_mm<=10 and abs(yaw_deg)<=30 and
            np.all(abs(center[:2]-[0,out_mm*.001]-home)<=[.020,.010])):
        raise ValueError("outside placement bounds")
    n=max(1,int(np.ceil(max(out_mm/.2,abs(yaw_deg)/.1))))
    for f in np.linspace(0,1,n+1):
        shift=np.eye(4)
        shift[:3,:3]=Rotation.from_euler("z",yaw_deg*f,degrees=True).as_matrix()
        shift[:3,3]=center-shift[:3,:3]@center
        shift[1,3]-=out_mm*.001*f
        yield shift@palm_frame
    for z in np.linspace(0,drop,int(np.ceil(drop/.0001))+1)[1:]:
        lower=shift.copy()
        lower[2,3]-=z
        yield lower@palm_frame


def leveling_sweep(view,palm_frame,dx,dy,yaw_deg=0.,drop_mm=0.):
    pose=np.array(view["return_preview"]["triangulation"]["fit"]["pose"])
    center,axis=pose[:3,3],pose[:3,2]
    pivot=np.cross(axis,[0.,0.,1.])
    sine=np.linalg.norm(pivot)
    angle=np.arctan2(sine,axis[2])
    if not (0<angle<=np.deg2rad(5.) and abs(dx)<=16 and abs(dy)<=9
            and abs(yaw_deg)<=20 and 0<=drop_mm<=10):
        raise ValueError("outside local palm diagnostic")
    offset=np.array([dx,dy,0.])*.001
    count=max(1,int(np.ceil(max(np.linalg.norm(offset)/.00025,abs(yaw_deg)/.15))))
    for f in np.linspace(0.,1.,count+1):
        m=np.eye(4)
        m[:3,:3]=Rotation.from_euler("z",yaw_deg*f,degrees=True).as_matrix()
        m[:3,3]=center+f*offset-m[:3,:3]@center
        yield m@palm_frame
    for f in np.linspace(0.,1.,51)[1:]:
        transform=np.eye(4)
        transform[:3,:3]=m[:3,:3]@Rotation.from_rotvec(pivot*(angle*f/sine)).as_matrix()
        transform[:3,3]=center+offset-transform[:3,:3]@center
        yield transform@palm_frame
    for d in np.linspace(0.,drop_mm,int(np.ceil(drop_mm/.1))+1)[1:]:
        lowered=transform.copy()
        lowered[2,3]-=d*.001
        yield lowered@palm_frame


def run(root,dry,landing=False,level=False,yaw_scan=False):
    t=json.loads((root/"full_shelf_visual_readback.json").read_bytes())["trials"][0]
    v=t["active_view"]
    s=json.loads(dry.read_bytes())
    r=s["candidates"][s["checked_recipe"]["candidate_index"]]
    if v["contact_plan_sha"]!=__import__("hashlib").sha256(dry.read_bytes()).hexdigest():
        raise ValueError("different route")
    urdf=ET.parse(root/"fetch_basket_lift800.urdf")
    joints=[urdf.find("joint[@name='%s']"%name) for name in t["station"]["arm_joints"]+["gripper_axis"]]
    def fk(q):
        m=np.eye(4)
        for j,a in zip(joints[:7],q,strict=True):
            rot=np.eye(4)
            axis=np.fromstring(j.find("axis").get("xyz"),sep=" ")
            rot[:3,:3]=Rotation.from_rotvec(a*axis).as_matrix()
            m=m@origin(j)@rot
        return m@origin(joints[-1])
    ref=r["shelf_arm_frames"]["entered_frames"]["gripper_link"]["shelf_from_frame"]
    base=ref@np.linalg.inv(fk(r["approach"]["arm_path_rad"][-1]))
    shelf=mesh_object(trimesh.load(root/"scene/shelf_metal_lateral_gap2.glb",force="scene").to_mesh())
    for kind in ["visual","collision"]:
        e=urdf.find("link[@name='gripper_link']/"+kind)
        spec=e.find("geometry/mesh")
        mesh=trimesh.load(spec.get("filename"),force="scene").to_mesh()
        mesh.vertices*=np.fromstring(spec.get("scale","1 1 1"),sep=" ")
        palm=mesh_object(mesh)
        for key in ["measured_rad","commanded_rad"]:
            nodes=[base@fk(s[key])@origin(e) for s in v["return_trace"]]
            def sample(m):
                palm.setTransform(fcl.Transform(m[:3,:3].copy(),m[:3,3].copy()))
                res=fcl.CollisionResult()
                if fcl.collide(shelf,palm,fcl.CollisionRequest(num_max_contacts=8,enable_contact=True),res):
                    return -1,[np.round(c.pos,5).tolist() for c in res.contacts[:1]]
                return 1000*fcl.distance(shelf,palm),[]
            if level and yaw_scan:
                for dx,out in ((-14,8.6),(-13,8.5),(-12,8.7)):
                    row=[]
                    for yaw in (3.5,3.75,3.9,4,4.25):
                        gaps=[sample(m)[0] for m in leveling_sweep(v,nodes[-1],dx,-out,yaw,5.)]
                        row.append((yaw,round(min(gaps[:-50]),3),round(min(gaps),3)))
                    print(kind,key,dx,out,row)
                continue
            if level:
                for dx,dy in [(0,0),(-4,0),(-8,0),(4,0),(8,0),(0,-4),(0,-8),(-8,-8)]:
                    gaps=[sample(m)[0] for m in leveling_sweep(v,nodes[-1],dx,dy)]
                    print(kind,key,dx,dy,round(min(gaps),3),round(gaps[-1],3))
                continue
            if landing:
                start=base@fk(v["home"]["trace"][-1][key])@origin(e)
                for mm,deg in [(0,0),(8,0),(6,10)]:
                    try:
                        gaps=[sample(m)[0] for m in landing_sweep(v,start,mm,deg)]
                    except ValueError as exc:
                        print(kind,key,mm,deg,str(exc))
                        continue
                    print(kind,key,mm,deg,len(gaps),"min_mm",round(min(gaps),3),
                          "last_mm",round(gaps[-1],3),"hits",sum(x<0 for x in gaps))
                continue
            values=[sample(m) for m in nodes]
            hits=[i+1 for i,x in enumerate(values) if x[1]]
            print(kind,key,"count",len(nodes),"hit",len(hits),hits[:1],hits[-1:],"last",values[-1])
            if hits:
                for axis in (1,2):
                    clearance=[]
                    for mm in [-6,-4,-2,0,2,4,6]:
                        shift=np.eye(4)
                        shift[axis,3]=mm*.001
                        clearance.append(round(min(sample(shift@m)[0] for m in nodes[max(0,hits[0]-24):]),3))
                    print("axis",axis,"offset_mm -6:2:6",clearance)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),landing=sys.argv[3:]==["--landing"],
        level=sys.argv[3:4]==["--level"],yaw_scan=sys.argv[3:]==["--level","--yaw"])
