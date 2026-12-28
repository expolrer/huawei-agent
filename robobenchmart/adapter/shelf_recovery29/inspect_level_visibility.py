"""Offline line-of-sight projection, not a motion or release certificate."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def height_signature(render, pose, x, y, visible, depth):
    """Ideal millimetre depth bins, restricted to the same unblocked reference rays."""
    ref = np.floor(depth[y,x][visible]*1000)+.5
    counts = []
    for dz in (0.,-.006,.006):
        shifted = pose.copy()
        shifted[2,3] += dz
        d = depth if dz==0 else render(shifted)
        counts.append(int(np.count_nonzero(abs(d[y,x][visible]*1000-ref)<=1.)))
    return counts


def predict(folder, project, stations):
    import trimesh
    from inspect_aisle_visibility import arm_visuals, blocked, readback_kinematics
    from inspect_rest_stereo import inspect
    from full_shelf_visual_probe import package_asset
    from full_shelf_recipe_close96 import half_level_targets,level_targets
    from full_shelf_temporal_track import SingleSidedVisual,mesh_depth,prepare_landing_depth,resolved_fixed_height
    from short_bottle_upright_audit import read_views
    from radial_pose import RadialProfile
    source = folder/"full_shelf_visual_readback.json"
    data = inspect(source,project,review_spin=True,detail=True)
    fit = data.get("offline_axial",{})
    if fit.get("status")!="three_view_contact_pose" or data["errors"]:
        raise ValueError("unverified native hover")
    trial, = json.loads(source.read_bytes())["trials"]
    name = trial["case"]
    station, = [s for s in json.loads(stations.read_bytes())["poses"] if s["case"]==name]
    root,joints,bounds,fk = readback_kinematics(folder/"fetch_basket_lift800.urdf",station["profile"],trial)
    visuals = arm_visuals(root,joints)
    view = trial["active_view"]
    q = np.array(view["return_trace"][-1]["measured_rad"])
    jaws = view["return_preview"]["hover"]["measured_jaws_m"]
    pose = np.array(fit["pose"])
    tool = np.linalg.solve(pose,fk(q,jaws)["gripper_link"])
    cameras = read_views(folder/(name+"_tip")/"recipe_hover_detail.npz",np.array(trial["shelf_from_world"]))
    asset = package_asset(project/"shelf_recovery_assets_v01",data["sku"])
    mesh = trimesh.load(asset,force="mesh")
    if prepare_landing_depth(mesh,RadialProfile.from_glb(asset))!="native_mesh":
        raise ValueError("expected native visual mesh")
    optical = SingleSidedVisual(mesh)
    deck = trial["nominal_box_shelf_m"][0][2]+.004
    stages = {"hover":pose}
    if pose[2,2]<np.cos(np.deg2rad(3)):
        stages["half"] = list(half_level_targets(pose))[-1]
    stages["level"] = list(level_targets(stages.get("half",pose),deck,mesh))[-1]
    stages["seat"] = stages["level"].copy()
    stages["seat"][2,3] -= .004
    rows = {}
    for stage,m in stages.items():
        desired = m@tool
        def err(x):
            tcp = fk(x,jaws)["gripper_link"]
            return np.r_[tcp[:3,3]-desired[:3,3],
                         Rotation.from_matrix(tcp[:3,:3]@desired[:3,:3].T).as_rotvec(),x[2]-q[2]]
        sol = least_squares(err,q,bounds=bounds,gtol=1e-11)
        if not sol.success or np.max(abs(sol.fun))>1e-6:
            raise ValueError("unresolved projected arm posture: "+stage)
        q = sol.x
        row = rows[stage] = {}
        for key in ("head","right_head"):
            z,_,k,cam = cameras[key]
            d = mesh_depth(optical,m,z.shape,k,cam)
            y,x = np.where(np.isfinite(d))
            if not len(y):
                raise ValueError("out of frame")
            visible = np.ones(len(y),bool)
            for pair in (jaws,jaws[::-1]):
                frames = fk(q,pair)
                for n,part in visuals:
                    visible &= ~blocked(part,frames[n],cam,k,x,y,d[y,x])
            counts = height_signature(lambda shifted:mesh_depth(optical,shifted,z.shape,k,cam),
                                      m,x,y,visible,d)
            row[key] = dict(projected=int(visible.sum()),total=len(y),ideal_counts=counts)
            if stage=="hover":
                matches = abs(d[y,x]-z[y,x]-.0005)<=.001
                row[key].update(observed=int(matches.sum()),shared=int((matches&visible).sum()))
        row["ideal_height_separable"] = resolved_fixed_height(row["head"]["ideal_counts"],
                                                               row["right_head"]["ideal_counts"])
    return dict(motion_authorized=False,arm_occlusion_only=True,stages=rows)


if __name__=="__main__":
    import sys
    print(json.dumps(predict(*(Path(f) for f in sys.argv[1:])),allow_nan=False))
