"""Isolated FCL bottle pair, never installed in the simulator or used to command motion."""
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation


def record_row(guard):
    from full_shelf_recovery_probe import matrix
    from full_shelf_recipe_close96 import entity_names
    from sapien.physx import PhysxRigidDynamicComponent
    from cola_near_contact_audit96 import rigid_readback
    items = [guard.target]
    for index in (1,2):
        match, = [item for item, _ in guard.origins
                  if any(f"YogurtDrinkBottle:0:3:11:{index}" in name for name in entity_names(item))]
        items.append(match)
    bodies = [item._objs[0].find_component_by_type(PhysxRigidDynamicComponent) for item in items]
    names = {name for item in items for name in entity_names(item)}
    guard.row_history = []
    def observe(g, contacts):
        tick = len(g.release_ticks)
        states = [bool(rigid_readback(body)["sleeping"]) for body in bodies]
        if tick % 100 and all(states[1:]) and g.row_history and states == g.row_history[-1]["sleep"]:
            return
        poses = [g.shelf_inverse @ matrix(item) for item in items]
        g.row_history.append(dict(tick=tick, command=g.guard_commands, phase=g.phase, sleep=states,
                                  y_mm=[float(m[1,3]*1000) for m in poses],
                                  axis_y=[float(m[1,2]) for m in poses],
                                  contacts=[[list(k),float(v)] for k,v in contacts.items() if names.intersection(k)]))
    guard.row_observer = observe


def passive_pair(stimulus, mode):
    from full_shelf_recovery_probe import matrix
    from sapien.physx import PhysxRigidDynamicComponent
    from cola_near_contact_audit96 import rigid_readback
    from full_shelf_recipe_close96 import entity_names

    samples, items = [], []
    def observe(hold, shelf, tick):
        if not items:
            for i in range(3):
                suffix = f"YogurtDrinkBottle:0:3:11:{i}"
                item, = [x for x in hold.env.unwrapped.actors["products"].values()
                         if any(suffix in name for name in entity_names(x))]
                items.append((item,item._objs[0].find_component_by_type(PhysxRigidDynamicComponent)))
        inv = np.linalg.inv(matrix(shelf))
        rows = []
        for item, body in items:
            p = inv @ matrix(item)
            rows.append([float(p[1,3]*1000), float(p[1,2]), float(p[2,2]),
                         bool(rigid_readback(body)["sleeping"])])
        samples.append([tick,*rows])

    def apply(*args):
        if mode == "impact":
            return stimulus(*args)
    apply.stock_observer = observe

    def stationary(hold, shelf, target, before, settled, nominal, search, model, out):
        import json
        start = samples[-1][0]
        for tick in range(start+1,start+601):
            hold.step()
            observe(hold,shelf,tick)
        path = out / "passive_rear.json"
        path.write_text(json.dumps(dict(mode=mode, fields=["y_mm","axis_y","axis_z","sleeping"],
                                        samples=samples),allow_nan=False))
        return dict(status="passive_rear_only", mode=mode, samples=len(samples),
                    station=hold.report(), path=str(path))
    return apply, stationary


def pitch_survey(pair, pose, nominal, home, mode):
    from cola_supported_pivot import collision_support_points
    from scipy.spatial import ConvexHull
    from wine_deck_support29 import polygon_margin
    from radial_pose import upright_to

    vertices = collision_support_points(pair)
    normals = np.unique(np.round(-ConvexHull(vertices).equations[:,:3],8),axis=0)
    normals = normals[normals[:,2] >= np.cos(np.deg2rad(8))]
    bases = [upright_to(n).T for n in normals]
    height = np.ptp(vertices[:,2])
    com = np.array([[0.,0.,z*height] for z in (.28,.44,.60)])
    report = dict(mode=mode,vertices=len(vertices),face_count=len(bases), by_tilt={}, best=[])
    center = nominal[:,0].mean()
    floor = nominal[0,2]+.004
    rows = []
    for yaw in range(-30,31):
        rz = Rotation.from_euler("z",yaw,degrees=True).as_matrix()
        if mode == "faces":
            rotations = [rz @ Rotation.from_euler("z",90,degrees=True).as_matrix() @ base for base in bases]
        else:
            rotations = [Rotation.from_euler("x",p,degrees=True).as_matrix() @ rz @ pose[:3,:3]
                         for p in np.arange(0.,4.01,.5)]
        for rot in rotations:
            tilt = round(float(np.rad2deg(np.arccos(np.clip(rot[2,2],-1.,1.)))),2)
            tally = report["by_tilt"].setdefault(str(tilt),dict(tried=0,clear=0,robust=0,supported=0))
            transformed = vertices @ rot.T
            low = transformed[:,2].min()
            bottom = transformed[transformed[:,2] <= low + (.000001 if mode=="faces" else .0006)]
            bottom = bottom[bottom[:,1]+home[1] >= -.25117233395576477]
            margins = [polygon_margin(bottom[:,:2],xy[:2]) for xy in com @ rot.T]
            margin = min(margins) if None not in margins else -1.
            for dx in (-1.,0.,1.):
                point = pose.copy()
                point[:3,:3] = rot
                point[:2,3] = center+dx*.001,home[1]
                tally["tried"] += 1
                clear = True
                for j,(ox,oy) in enumerate(((0,0),(0,1),(0,-1),(-1,0),(1,0))):
                    point[:2,3] = center+(dx+ox)*.001,home[1]+oy*.001
                    for z in np.linspace(pose[2,3],floor-low,12):
                        point[2,3] = z
                        if pair.contacts(point):
                            clear = False
                            break
                    if not clear:
                        break
                    if j == 0:
                        tally["clear"] += 1
                if clear:
                    tally["robust"] += 1
                    tally["supported"] += int(margin>0)
                    rows.append(dict(tilt=tilt, yaw=yaw, dx=dx, margin_mm=margin*1000,
                                     orientation=rot.tolist(),z=floor-low))
    report["best"] = sorted(rows,key=lambda x:(-x["margin_mm"],abs(x["dx"]),abs(x["yaw"])))[:8]
    report["totals"] = {k:sum(t[k] for t in report["by_tilt"].values())
                        for k in ("tried","clear","robust","supported")}
    return report


def replay(scene, pose, nominal, home, mode=None):
    import mplib
    from mplib.collision_detection.fcl import FCLObject
    # yogurt_geomlive96.1yqgpp45, report SHA256 24632c101d1b9618e314e93646e3ee0769a0d4038d384629675aefa5def78df6
    rear = np.array([
        [-.5066388559218974,-.8620297085279804,-.014889557634064599,1.081577549192619],
        [.8618170722066544,-.5058769772306556,-.036873643735698125,-.16880555866974875],
        [.02425389564892012,-.03151370044395642,.9992090047783696,1.3797762393951418],
        [0.,0.,0.,1.]])
    (name, obj), = [(n,o) for n,o in scene.obstacles if "YogurtDrinkBottle:0:3:11:1_" in n]
    pair = copy(scene)
    result = {}
    for phase in ("static", "live", "live_origin_static_angle", "static_origin_live_angle"):
        initial = np.linalg.solve(scene.plan_from_slot, obj.pose.to_transformation_matrix())
        transform = initial.copy()
        if phase in ("live","live_origin_static_angle"):
            transform[:3,3] = rear[:3,3]
        if phase in ("live","static_origin_live_angle"):
            transform[:3,:3] = rear[:3,:3]
        m = scene.plan_from_slot @ transform
        p = mplib.Pose(p=m[:3,3], q=Rotation.from_matrix(m[:3,:3]).as_quat()[[3,0,1,2]])
        pair.obstacles = [(name,FCLObject(name,p,obj.shapes,obj.shape_poses))]
        if mode:
            if phase == "live":
                return pitch_survey(pair,pose,nominal,home,mode)
            continue
        rows = []
        for dx in np.arange(-2.,2.01,.5):
            for angle in range(-30,31):
                point = pose.copy()
                point[:2,3] = [nominal[:,0].mean()+dx*.001,home[1]]
                point[:3,:3] = Rotation.from_euler("z",angle,degrees=True).as_matrix() @ pose[:3,:3]
                hits = pair.contacts(point)
                rows.append(dict(dx_mm=float(dx),yaw_deg=angle,depth_mm=hits[0]["depth_m"]*1000 if hits else 0.,
                                 blocked=bool(hits)))
        result[phase] = dict(tested=len(rows),free=sum(not row["blocked"] for row in rows),
                             minimum=min(rows,key=lambda row:row["depth_mm"]),rows=rows)
    return result
