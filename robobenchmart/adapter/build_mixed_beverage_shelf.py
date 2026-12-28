"""Build and verify a mixed beverage scene on the unchanged three-level metal rack."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

PROJECT = Path("/work/robot/robobenchmart-dexgraspvla")
RBM = PROJECT.parent / "RoboBenchMart"
SOURCE = PROJECT / "data/beverage_shelf_lift800_v2_8fz9ope8"
SCENE_FILE = "pick_to_basket_1_c018431d_5_mixed_shelf.json"
LAYOUT_FILE = "layout_data_pick_to_basket_1_c018431d_5.json"
LEVELS = (2, 3, 4)
FANTA = "FantaSaborNaranja2L"
# Keep Fanta in its established third column. A column is consistent across all three levels.
LANES = [
    ("DRINKS_SODA", "CocaColaPETProxy"), ("DRINKS_SODA", "SpritePETProxy"),
    ("DRINKS_SODA", FANTA), ("BEER", "DuffBeerCan"),
    ("DRINKS_SODA", "PepsiPETProxy"), ("DRINKS_SODA", "BlueCylinder2L"),
    ("WINE", "GenericRedWineBottle"), ("ENERGY_DRINKS", "MonsterEnergyDrink"),
    ("DRINKS_SODA", "GreenCylinder2L"), ("DRINKS_SODA", "RedCylinder2L"),
    ("DRINKS_SODA", "VioletCylinder2L"), ("ENERGY_DRINKS", "LitEnergyDrinkClassic"),
]
PROXIES = {
    "CocaColaPETProxy": ("COCA-COLA", "#c91626", "#362020", "#c91626"),
    "SpritePETProxy": ("SPRITE", "#007e41", "#62a64e", "#008d42"),
    "PepsiPETProxy": ("PEPSI", "#0f4294", "#342329", "#2354aa"),
}

# These two meshes tip on the original shelf lip at the outer collision edge.
FRONT_SETBACK_M = {"DuffBeerCan": .008, "GenericRedWineBottle": .008}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def proxy_bottle(path, spec):
    label, band, body, cap = spec
    height = .300
    width, pixels = 1024, 512
    texture = Image.new("RGB", (width, pixels), body)
    draw = ImageDraw.Draw(texture)
    y0, y1 = round(pixels * .37), round(pixels * .63)
    draw.rectangle((0, y0, width-1, y1), fill=band)
    for y in (y0+9, y1-9):
        draw.line((0, y, width-1, y), fill="#efefef", width=3)
    font = ImageFont.truetype("/usr/share/fonts/truetype/open-sans/OpenSans-Bold.ttf", 58)
    for u in (.25, .75):
        draw.text((round(width*u), (y0+y1)//2), label, font=font, fill="white", anchor="mm")
    draw.rectangle((0, 0, width-1, round(pixels*.066)), fill=cap)

    profile = np.array([
        [0., .00001], [.0001, .038], [.009, .042], [.027, .0443], [.057, .0443],
        [.076, .0433], [.107, .0443], [.192, .0443], [.214, .043], [.238, .0325],
        [.255, .0205], [.272, .0135], [.281, .0135], [.283, .016], [.299, .016], [.300, .00001],
    ])
    count = 64
    u = np.linspace(0, 1, count+1)
    phi = u*2*np.pi
    xyz = [[radius*np.cos(a), radius*np.sin(a), z] for z, radius in profile for a in phi]
    tex = [[v, z/height] for z, _ in profile for v in u]
    faces = []
    for ring in range(len(profile)-1):
        for k in range(count):
            a = ring*(count+1)+k
            b = a+count+1
            faces.extend(((a,a+1,b+1),(a,b+1,b)))
    mesh = trimesh.Trimesh(vertices=xyz, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=tex, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=texture, metallicFactor=0., roughnessFactor=.48))
    mesh.export(path)

def wine_bottle(path):
    original = RBM / "assets/3d_wine_bottle_model_rotated.glb"
    mesh = trimesh.load(original, force="scene", process=False)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1,0,0]))
    factor = .310 / mesh.extents[2]
    mesh.apply_scale(factor)
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]])
    mesh.export(path)
    return dict(source=str(original), scale_factor=float(factor), native_up_axis="Y", upright_axis="Z")

def load_scene(path):
    env = collect.gym.make(
        "PickToBasketContFantaEnv", robot_uids="ds_fetch_basket", config_dir_path=str(path),
        num_envs=1, control_mode="pd_joint_pos", sim_backend="cpu", render_backend="cuda:0",
        render_mode="rgb_array", obs_mode="rgb+segmentation", parallel_in_single_scene=False,
    )
    try:
        env.reset(seed=1, options={"reconfigure": True})
    except BaseException:
        env.close()
        raise
    base = env.unwrapped
    return env, base, base.actors["fixtures"]["shelves"][base.active_shelves[0][0]]

def actor_bounds(actor, transform):
    vertices = np.asarray(actor.get_collision_meshes(first_only=True).vertices)
    local = (vertices-transform[:3,3]) @ transform[:3,:3]
    return local.min(axis=0), local.max(axis=0)

def render(base, transform, path, eye, focus, fov):
    camera = base.scene.sub_scenes[0].add_camera(path.stem, 1440, 1000, fov, .01, 15)
    forward = np.asarray(focus)-eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0.,0.,1.],forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward,left)
    r = transform[:3,:3]
    camera.set_pose(sapien.Pose(p=r@eye+transform[:3,3],
        q=mat2quat(r@np.stack([forward,left,up],axis=1))))
    base.scene.update_render()
    camera.take_picture()
    pixels = np.asarray(camera.get_picture("Color"))[...,:3]
    rgb = ((np.clip(pixels,0,1)*255).astype(np.uint8) if np.issubdtype(pixels.dtype,np.floating)
           else pixels.astype(np.uint8))
    assert rgb.std()>10 and cv2.imwrite(str(path), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))

def run():
    prior=SOURCE/"scene"
    source_graph = json.loads((prior/SCENE_FILE).read_text())
    levels = {}
    for _, key, prop in source_graph["graph"]:
        product, shelf, layer, column, depth = key.split(":")
        if product.split(".")[-1] == FANTA and column == "2" and depth == "0":
            levels[int(layer)+1] = np.array(prop["matrix"],dtype=float)
    assert sorted(levels)==list(LEVELS) and len(set(LANES))==12
    variant=json.loads((SOURCE/"variant.json").read_text())
    assert digest(Path(variant["extended_robot_urdf"]))==variant["extended_robot_sha256"]

    out = Path(tempfile.mkdtemp(prefix="mixed_beverage_shelf_v3_", dir=PROJECT/"data"))
    print("OUTPUT",out,flush=True)
    scene = out/"scene"
    shutil.copytree(prior, scene, ignore=shutil.ignore_patterns("scene_items.csv"))
    assets = scene/"bottles"
    cfg = yaml.safe_load((scene/"input_config.yaml").read_text())
    food = cfg["assets"]["products_hierarchy"]["food"]
    template = food["DRINKS_SODA"][FANTA]

    for _, key in LANES:
        asset = assets/(key+".glb")
        if key in PROXIES:
            proxy_bottle(asset, PROXIES[key])
            food["DRINKS_SODA"][key] = dict(copy.deepcopy(template),
                asset_name=PROXIES[key][0]+" PET simulation proxy", asset_file_path=str(asset))
        elif key.endswith("Cylinder2L"):
            assert asset.is_file()
            food["DRINKS_SODA"][key]["asset_file_path"]=str(asset)
    wine = assets/"GenericRedWineBottle.glb"
    wine_meta=wine_bottle(wine)
    food["WINE"]["GenericRedWineBottle"] = dict(copy.deepcopy(template),
        asset_name="Generic 310mm wine bottle", asset_file_path=str(wine))
    assert digest(scene/LAYOUT_FILE)==digest(prior/LAYOUT_FILE)
    (scene/"input_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")

    old_x = [item[2]["matrix"][0][3] for item in source_graph["graph"]]
    fanta_x=float(levels[3][0,3])
    # Use the original outer column positions, re-spacing lanes by measured collision widths.
    lane_x=np.linspace(min(old_x),max(old_x),len(LANES))
    lane_x[2]=fanta_x

    def save_layout(xs,y_starts,thickness):
        graph=[]
        for level in LEVELS:
            for col, (group,key) in enumerate(LANES):
                for row in range(3):
                    actor=f"food.{group}.{key}:0:{level-1}:{col}:{row}"
                    matrix=levels[level].copy()
                    matrix[0,3]=xs[col]
                    matrix[1,3]=y_starts[col]+row*thickness[col]
                    graph.append(["world",actor,{"matrix":matrix.tolist()}])
        write_json(scene/SCENE_FILE,{"graph":graph,"scene_cache":{}})
        return graph

    rough_y=np.full(len(LANES),-.232)
    save_layout(lane_x,rough_y,np.full(len(LANES),.0885))
    env, base, shelf=load_scene(scene)
    try:
        transform=np.asarray(shelf.pose.sp.to_transformation_matrix(),dtype=float)
        front=actor_bounds(shelf,transform)[0][1]
        bounds=[]
        for col, (group,key) in enumerate(LANES):
            a=base.actors["products"][f"[ENV#0]_food.{group}.{key}:0:2:{col}:0"]
            lo,hi=actor_bounds(a,transform)
            bounds.append((lo-np.r_[lane_x[col],rough_y[col],levels[3][2,3]],
                           hi-np.r_[lane_x[col],rough_y[col],levels[3][2,3]]))
    finally:
        env.close()
    offsets=np.array(bounds)
    depth=offsets[:,1,1]-offsets[:,0,1]
    # Leave three rows in each lane exactly tangent by collision bounds, independent of SKU diameter.
    setbacks=np.array([FRONT_SETBACK_M.get(key,0.) for _,key in LANES])
    y0=front-offsets[:,0,1]+setbacks
    for lo,hi in ((0,2),(2,len(LANES)-1)):
        needs=offsets[lo:hi,1,0]-offsets[lo+1:hi+1,0,0]
        gap=(lane_x[hi]-lane_x[lo]-needs.sum())/(hi-lo)
        assert gap>.012, gap
        lane_x[lo+1:hi]=lane_x[lo]+np.cumsum(needs+gap)[:-1]
    assert lane_x[2]==fanta_x
    graph=save_layout(lane_x,y0,depth)

    env,base,shelf=load_scene(scene)
    try:
        transform=np.asarray(shelf.pose.sp.to_transformation_matrix(),dtype=float)
        slo,shi=actor_bounds(shelf,transform)
        floor_vertices=np.asarray(shelf.get_collision_meshes(first_only=True).vertices)
        floor_z=((floor_vertices-transform[:3,3])@transform[:3,:3])[:,2]
        actors=base.actors["products"]
        assert len(actors)==len(graph)==108
        boxes={}
        for _,name,d in graph:
            l,c,row=map(int,name.rsplit(":",3)[1:])
            a=actors["[ENV#0]_"+name]
            lo,hi=actor_bounds(a,transform)
            assert np.all(lo[:2]>=slo[:2]-1e-5) and np.all(hi[:2]<=shi[:2]+1e-5)
            # For each level the model's bottom belongs on the corresponding original shelf surface.
            expected=levels[l+1][2,3]
            assert abs(lo[2]-expected)<.003 and min(abs(floor_z-expected))<.002,(name,lo[2],expected)
            assert .10 <= hi[2]-lo[2] <= .315
            boxes[l,c,row]=(lo,hi)
        front_error=max(abs(v[0][1]-slo[1]-setbacks[k[1]]) for k,v in boxes.items() if k[2]==0)
        row_gap=max(abs(boxes[l,c,i][0][1]-boxes[l,c,i-1][1][1])
            for l in (1,2,3) for c in range(len(LANES)) for i in (1,2))
        lateral_gap=min(boxes[l,c+1,0][0][0]-boxes[l,c,0][1][0]
            for l in (1,2,3) for c in range(len(LANES)-1))
        assert max(front_error,row_gap)<1e-4 and lateral_gap>.012,(front_error,row_gap,lateral_gap)
        initial=np.array([a.pose.sp.p.copy() for a in actors.values()])
        control=np.zeros(env.action_space.shape,dtype=np.float32)
        controller=base.agent.controller
        control[:7]=collect.arm_state(base,collect.arm_joint_names(base))[:7]
        control[7]=1.
        a,b=controller.action_mapping["body"]
        control[a:b]=collect.as_numpy(controller.controllers["body"].qpos)[0]
        moved=0.
        for _ in range(60):
            env.step(control)
            moved=max(moved,float(np.linalg.norm(np.array([a.pose.sp.p for a in actors.values()])-initial,axis=1).max()))
        assert moved<.005,moved
        render(base,transform,out/"mixed_beverage_shelf.jpg",np.asarray([1.18,-2.65,1.76]),[0.,0.,1.04],.68)
        render(base,transform,out/"beverage_bottles_and_cans.jpg",np.asarray([.52,-1.43,1.41]),[.02,0.,1.12],.76)
        lanes=[dict(column=i+1,category=g,sku=k,grasp_shape="upright_cylindrical",
                    asset_kind=("synthetic_labeled_PET_proxy" if k in PROXIES else
                                "fanta_color_variant" if k.endswith("Cylinder2L") else "existing_mesh"),
                    front_setback_m=float(setbacks[i]),depth_pitch_m=float(depth[i]),
                    collision_extent_m=(offsets[i,1]-offsets[i,0]).tolist())
               for i,(g,k) in enumerate(LANES)]
        manifest=dict(status="placement_verified",scene_dir=str(scene),levels=list(LEVELS),
            columns_per_level=len(LANES),rows_per_column=3,actor_count=len(actors),
            shared_grasp_interface="same upright cylindrical grasp, conditioned on instance pose and measured dimensions",
            grasp_replays_performed=0, column_lanes=lanes, wine=wine_meta,
            fanta_previous_column_and_x_retained=True, verified_front_error_against_setbacks_m=front_error,
            verified_row_gap_error_m=row_gap, min_lateral_gap_m=lateral_gap, max_settling_motion_m=moved,
            settling_steps=60, settling_control_hz=int(base.control_freq),
            lift_variant_config=str(SOURCE/"variant.json"), retained_layout_sha256=digest(scene/LAYOUT_FILE))
        write_json(out/"manifest.json",manifest)
        print("RESULT",json.dumps({k:v for k,v in manifest.items() if k!="column_lanes"}),flush=True)
    finally:
        env.close()

if __name__=="__main__":
    lock=(PROJECT/"data/after_contact_collection.lock").open("rb")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if shutil.disk_usage(PROJECT).free<8*1024**3:
        raise RuntimeError("Less than 8 GiB project storage available")
    if subprocess.check_output(["nvidia-smi","-i","1","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
        raise RuntimeError("GPU1 is in use; no simulation launched")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    signal.alarm(190)
    sys.path[:0]=[str(PROJECT),str(RBM)]
    os.chdir(RBM)
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import sapien
    from transforms3d.quaternions import mat2quat
    import trimesh
    import yaml
    import collect_fixed_arm as collect

    run()
