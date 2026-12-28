"""No-motion pad prediction from camera frames, shelf, stock profile and URDF."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from audit_can_axis import FRAMES, Meridian, track
from audit_can_pixels import exclude_shelf, load_mesh
from audit_can_reach import reach
from audit_can_pads import closure_screen
from audit_pregrasp_shelf import origin
from audit_search_extent import read_views
from full_shelf_visual_probe import package_asset


def hand_mesh(urdf):
    tree=ET.parse(urdf)
    result={}
    for name in ("gripper_link","l_gripper_finger_link","r_gripper_finger_link"):
        link=tree.find(f"link[@name='{name}']")
        collision,=link.findall("collision")
        mesh=collision.find("geometry/mesh")
        scale=np.fromstring(mesh.get("scale","1 1 1"),sep=" ")
        vertices=trimesh.load(mesh.get("filename"),force="mesh").vertices*scale
        result[name]=[trimesh.transform_points(vertices,origin(collision))]
    return result


def predict(folder,assets,case,station,shelf_from_world,nominal,search,*,planner_screen=None,bridge=False,opposite=False,center=None):
    frame=np.asarray(shelf_from_world)
    model=Meridian.from_rings(load_mesh(package_asset(assets,case)))
    shelf=load_mesh(folder.parent/"scene/shelf_metal_lateral_gap2.glb")
    before=read_views(folder/"upright.npz",frame)
    frames={k:read_views(folder/(k+".npz"),frame) for k in FRAMES}
    region=np.array(search,float)
    region[:,0]+=np.array([-1,1])*model.z[-1]
    for views in frames.values():
        exclude_shelf(views,shelf,region)
    fit,cloud=track(before,frames,np.asarray(nominal),np.asarray(search),model,frontal=True,bridge=bridge)
    axis=np.asarray(fit["upright"])
    lateral=np.cross([0.,0.,1.],axis)
    if not np.linalg.norm(lateral)>.9:
        raise ValueError("not a lateral fall")
    lateral/=np.linalg.norm(lateral)
    pose=np.eye(4)
    pose[:3,:3]=np.column_stack((lateral,np.cross(axis,lateral),axis))
    pose[:3,3]=fit["origin_m"]
    # Unknown rotation about the axis: bound the profile with circumscribed rings.
    points=model.support_points(128)
    points[:,:2]/=np.cos(np.pi/128)
    shape=dict(target="fit",poses={"fit":pose},parts=[points],
               hand=hand_mesh(folder.parent/"fetch_basket_lift800.urdf"))
    half=float(model.z[-1]/2)
    offset=-min(.026,max(0.,half-.038))
    if opposite:
        offset=-offset
    setback=.022
    if center is not None:
        if case!='TonicWaterCan' or bridge or opposite or planner_screen is None or half<.055:
            raise ValueError('isolated tonic planner required')
        offset,setback=center['offset_m'],center['setback_m']
    radius=float(np.interp(half+offset,model.z,model.radius))
    if half<=.035 or not .0025<radius<=.048:
        raise ValueError("shape outside jaw envelope")
    def screen(fk,joints,q,path,jaw):
        palm=fk(path[-1])
        if planner_screen is not None:
            return planner_screen(fit,q,path,palm,radius)
        return closure_screen(shape,palm[:3,3],palm[:3,:3],radius)
    trial=dict(case=case,station=station,shelf_from_world=frame)
    return reach(folder,trial,fit,cloud,model,65,offset,reverse=True,
                 tilt=0. if half<.055 and not opposite else -8.,score=screen,setback=setback)


if __name__=="__main__":
    import sys
    from audit_multi_pose import sources
    from audit_shape_falls import inspect_trial
    job=Path(sys.argv[1]).resolve()
    sources(job)
    for i in range(5):
        vision=job/f"fixture_{i}"/"vision"
        t,=[r for r in json.loads((vision/"full_shelf_visual_readback.json").read_bytes())["trials"]
            if r["case"]=="TonicWaterCan"]
        status=inspect_trial(t,vision)
        if status!="clear":
            print(i,"excluded",status,flush=True)
            continue
        print(i,predict(vision/(t["case"]+"_tip"),job.parents[2]/"shelf_recovery_assets_v01",
                        t["case"],t["station"],t["shelf_from_world"],t["nominal_box_shelf_m"],
                        t["search_box_shelf_m"]),flush=True)
