"""Build and verify a mixed, unique-SKU beverage arrangement in RoboBenchMart."""

from collections import Counter
import colorsys
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

import build_mixed_beverage_shelf as shared

PROJECT = shared.PROJECT
RBM = shared.RBM
SOURCE = PROJECT / "data/mixed_beverage_shelf_v3_2g5a8ada"
LEVELS = (2, 3, 4)
# SKU, short label, container profile, overall diameter and height (mm), label color.
CATALOG = {
    2: [
        ("CocaColaPETProxy", "COCA-COLA", "contour", 77, 275, "bc172d"),
        ("SpritePETProxy", "SPRITE", "pet", 72, 252, "15924d"),
        ("PepsiPETProxy", "PEPSI", "pet", 75, 268, "1555a6"),
        ("SparklingLime", "LIME WATER", "water", 65, 222, "75a233"),
        ("SpringWater", "SPRING WATER", "water", 69, 236, "386e9b"),
        ("MineralWater", "MINERAL WATER", "glass", 62, 231, "6c9989"),
        ("TonicWaterCan", "TONIC WATER", "can", 66, 116, "bea452"),
        ("GingerAleCan", "GINGER ALE", "can", 64, 120, "346d3d"),
        ("CherrySodaCan", "CHERRY SODA", "can", 65, 115, "a33c5e"),
        ("GrapeSodaCan", "GRAPE SODA", "can", 65, 118, "6d3ca0"),
        ("ColaZeroCan", "COLA ZERO", "can", 58, 148, "373338"),
        ("GrapefruitSodaCan", "GRAPEFRUIT", "can", 60, 127, "ca5c74"),
    ],
    3: [
        ("MonsterEnergyDrink", "MONSTER", "native", 0, 0, ""),
        ("LitEnergyDrinkClassic", "LIT ENERGY", "native", 0, 0, ""),
        ("FantaSaborNaranja2L", "FANTA", "native", 0, 0, ""),
        ("GreenTeaPET", "GREEN TEA", "tea", 69, 211, "537c25"),
        ("OolongTeaPET", "OOLONG TEA", "tea", 70, 224, "a36532"),
        ("LemonTeaPET", "LEMON TEA", "pet", 64, 213, "a78b19"),
        ("BlackCoffeeCan", "BLACK COFFEE", "can", 54, 105, "493629"),
        ("MilkCoffeeCan", "MILK COFFEE", "can", 58, 114, "a76a41"),
        ("BerryEnergyCan", "BERRY ENERGY", "can", 59, 154, "443b98"),
        ("CoconutWaterPET", "COCONUT WATER", "water", 66, 198, "36967d"),
        ("OrangeJuicePET", "ORANGE JUICE", "juice", 71, 196, "e47e1d"),
        ("AppleJuicePET", "APPLE JUICE", "juice", 67, 183, "a96a1e"),
    ],
    4: [
        ("GenericRedWineBottle", "RED WINE", "native", 0, 0, ""),
        ("DuffBeerCan", "DUFF", "native", 0, 0, ""),
        ("AmberLagerBottle", "AMBER LAGER", "glass", 61, 232, "9a511e"),
        ("WheatBeerCan", "WHEAT BEER", "can", 67, 149, "d29941"),
        ("DryAppleCiderCan", "DRY CIDER", "can", 66, 131, "8f8438"),
        ("PearCiderBottle", "PEAR CIDER", "glass", 64, 246, "83954b"),
        ("LemonRadlerCan", "LEMON RADLER", "can", 60, 137, "c09b29"),
        ("PlumWineBottle", "PLUM WINE", "wine", 66, 270, "853c56"),
        ("SakeBottle", "SAKE", "glass", 60, 248, "46697b"),
        ("KombuchaBottle", "KOMBUCHA", "juice", 65, 192, "a25d4c"),
        ("SportsDrinkPET", "SPORTS DRINK", "sport", 76, 235, "187baf"),
        ("YogurtDrinkBottle", "YOGURT DRINK", "juice", 56, 145, "795a80"),
    ],
}
NATIVE = {
    "MonsterEnergyDrink": "ENERGY_DRINKS",
    "LitEnergyDrinkClassic": "ENERGY_DRINKS",
    "FantaSaborNaranja2L": "DRINKS_SODA",
    "GenericRedWineBottle": "WINE",
    "DuffBeerCan": "BEER",
}
PROFILES = {
    "contour": [(0,.01),(.005,.82),(.025,.92),(.15,1),(.32,.92),(.47,.86),(.62,1),(.71,.96),(.81,.65),(.90,.44),(.925,.36),(.98,.37),(1,.01)],
    "pet": [(0,.01),(.006,.89),(.025,1),(.69,1),(.76,.90),(.87,.49),(.92,.34),(.98,.37),(1,.01)],
    "water": [(0,.01),(.005,.86),(.025,1),(.29,1),(.31,.94),(.35,1),(.60,1),(.62,.94),(.66,1),(.78,.99),(.88,.56),(.93,.35),(.99,.37),(1,.01)],
    "juice": [(0,.01),(.006,.90),(.028,1),(.76,1),(.83,.92),(.90,.53),(.94,.48),(.99,.48),(1,.01)],
    "tea": [(0,.01),(.005,.94),(.02,1),(.71,1),(.78,.94),(.85,.78),(.92,.48),(.985,.47),(1,.01)],
    "sport": [(0,.01),(.005,.91),(.035,1),(.25,1),(.37,.91),(.56,.91),(.60,1),(.72,1),(.84,.67),(.90,.57),(.99,.56),(1,.01)],
    "glass": [(0,.01),(.005,.92),(.035,1),(.52,1),(.62,.94),(.71,.67),(.82,.49),(.96,.45),(.99,.47),(1,.01)],
    "wine": [(0,.01),(.005,.94),(.035,1),(.64,1),(.73,.87),(.83,.44),(.95,.37),(.99,.39),(1,.01)],
    "can": [(0,.01),(.001,.86),(.018,.87),(.05,1),(.91,1),(.962,.90),(.982,.90),(.999,.92),(1,.01)],
}
FONTS = "/usr/share/fonts/truetype/open-sans/OpenSans-Bold.ttf"
SETBACKS = {"DuffBeerCan": .008, "GenericRedWineBottle": .008}
SLOT_YAWS_DEG = (0, 120, 240)

def front_setback(record):
    # Keep the narrow-base proxy meshes clear of the original shelf lip.
    return SETBACKS.get(record[0], 0. if record[2]=="native" else .025)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")

def make_texture(label, color, family, serial):
    w, h = 1536, 512
    band = tuple(int(color[i:i+2],16) for i in (0, 2, 4))
    hue,sat,val=colorsys.rgb_to_hsv(*(v/255 for v in band))
    if family in ("glass","wine"):
        base = (44,47,30)
    elif family=="can":
        base = (182,186,190)
    else:
        base = tuple(int(v*255) for v in colorsys.hsv_to_rgb(hue,min(.85,sat*.46),max(.20,min(.72,val*.61))))
    img=Image.new("RGB",(w,h),base)
    draw=ImageDraw.Draw(img)
    top,bottom=(56,455) if family=="can" else (198,382)
    draw.rectangle((0,top,w-1,bottom),fill=band)
    draw.rectangle((0,top+5,w-1,top+11),fill="#f3e5be")
    draw.rectangle((0,bottom-11,w-1,bottom-5),fill="#f3e5be")
    for frac,kind in ((.75,"front"),(.4166667,"side"),(.0833333,"back")):
        x=round(w*frac)
        mid=(top+bottom)//2
        if kind=="front":
            font=ImageFont.truetype(FONTS,51)
            while draw.textlength(label,font=font)>292:
                font=ImageFont.truetype(FONTS,font.size-2)
            draw.text((x,mid-6),label,font=font,fill="white",anchor="mm")
            draw.text((x,mid+41),"BEVERAGE",font=ImageFont.truetype(FONTS,19),fill="#fff5d2",anchor="mm")
        elif kind=="side":
            draw.rounded_rectangle((x-68,mid-32,x+68,mid+32),radius=15,fill="#f1e6c9")
            draw.text((x,mid),family.upper(),font=ImageFont.truetype(FONTS,21),fill="#25282c",anchor="mm")
        else:
            draw.rectangle((x-82,mid-58,x+82,mid+58),fill="#f6f0db")
            for n in range(27):
                xpos=x-68+n*5
                draw.rectangle((xpos,mid-39,xpos+1+(n*serial)%3,mid+24),fill="#242528")
            draw.text((x,mid+40),f"SIM {serial:03}",font=ImageFont.truetype(FONTS,18),fill="#25282c",anchor="mm")
    if family!="can":
        draw.rectangle((0,0,w-1,round(.047*h)),fill=band)
    return img

def make_proxy(path, record, serial):
    _, label, family, diameter_mm, height_mm, color=record
    n=48
    u=np.linspace(0,1,n+1)
    az=u*2*np.pi
    verts, uv, faces=[],[],[]
    for z,rel in PROFILES[family]:
        radius=diameter_mm*.0005*rel
        verts.extend((radius*np.cos(a),radius*np.sin(a),height_mm*.001*z) for a in az)
        uv.extend((v,z) for v in u)
    for ring in range(len(PROFILES[family])-1):
        for k in range(n):
            a=ring*(n+1)+k
            b=a+n+1
            faces.extend(((a,a+1,b+1),(a,b+1,b)))
    # Preserve the UV seam, with explicit end faces on the two small terminal rings.
    end=(len(PROFILES[family])-1)*(n+1)
    faces.extend((0,k+1,k) for k in range(1,n-1))
    faces.extend((end,end+k,end+k+1) for k in range(1,n-1))
    mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=False)
    mesh.visual=trimesh.visual.TextureVisuals(uv=uv,material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=make_texture(label,color,family,serial),
        metallicFactor=.20 if family=="can" else 0., roughnessFactor=.50))
    mesh.export(path)

def sku_path(sku):
    return f"food.{NATIVE.get(sku,'DRINKS_SODA')}.{sku}"

def key(level,col,row,sku):
    return f"{sku_path(sku)}:0:{level-1}:{col}:{row}"

def catalog_slots():
    for level in LEVELS:
        for col,record in enumerate(CATALOG[level]):
            for row,az in enumerate(SLOT_YAWS_DEG):
                yield level,col,row,record,az

def mount_helpers():
    for name in ("np","cv2","sapien","mat2quat","collect"):
        setattr(shared,name,globals()[name])

def construct_scene(out):
    old=SOURCE/"scene"
    scene=out/"scene"
    scene.mkdir()
    models=scene/"bottles"
    models.mkdir()
    shutil.copy2(old/shared.LAYOUT_FILE,scene/shared.LAYOUT_FILE)
    config=yaml.safe_load((old/"input_config.yaml").read_text())
    food=config["assets"]["products_hierarchy"]["food"]
    soda=food["DRINKS_SODA"]
    for sku in ("BlueCylinder2L","GreenCylinder2L","RedCylinder2L","VioletCylinder2L"):
        soda.pop(sku,None)
    template=soda[shared.FANTA]
    for serial, record in enumerate(sum((CATALOG[i] for i in LEVELS),[]),1):
        sku,label,family,*_=record
        dest=models/(sku+".glb")
        if family!="native":
            make_proxy(dest,record,serial)
            soda[sku]=dict(copy.deepcopy(template),asset_name=f"{label} (simulated {family})",
                           asset_file_path=str(dest),ss_params={"scale":1,"origin":["center","center","bottom"]})
        elif sku=="GenericRedWineBottle":
            shutil.copy2(old/"bottles"/dest.name,dest)
            food["WINE"][sku]["asset_file_path"]=str(dest)
    (scene/"input_config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    old_graph=json.loads((old/shared.SCENE_FILE).read_text())["graph"]
    offset_lim=(
        min(item[2]["matrix"][0][3] for item in old_graph),
        max(item[2]["matrix"][0][3] for item in old_graph),
    )
    z_by_level={int(name.split(":")[2])+1: prop["matrix"][2][3] for _,name,prop in old_graph}
    fanta_x=next(prop["matrix"][0][3] for _,name,prop in old_graph if name.endswith("FantaSaborNaranja2L:0:2:2:0"))
    return scene,offset_lim,z_by_level,fanta_x

def save_layout(scene, z_by_level, xs, ys):
    graph=[]
    for level,col,row,record,yaw in catalog_slots():
        theta=math.radians(yaw)
        c,s=math.cos(theta), math.sin(theta)
        m=[[c,-s,0.,float(xs[level,col])],[s,c,0.,float(ys[level,col,row])],
           [0.,0.,1.,z_by_level[level]],[0.,0.,0.,1.]]
        graph.append(["world",key(level,col,row,record[0]),{"matrix":m}])
    dump(scene/shared.SCENE_FILE,{"graph":graph,"scene_cache":{}})

def simulate(out):
    slots=list(catalog_slots())
    unique={r[0] for items in CATALOG.values() for r in items}
    assert len(unique)==36 and all(len(CATALOG[l])==12 for l in LEVELS)
    scene,lim,z_by_level,fanta_x=construct_scene(out)
    xs={(l,c):v for l in LEVELS for c,v in enumerate(np.linspace(*lim,12))}
    xs[3,2]=fanta_x
    ys={(l,c,r):-.230+r*.088 for l,c,r,_,_ in slots}
    save_layout(scene,z_by_level,xs,ys)
    approx={}
    env,b,shelf=shared.load_scene(scene)
    try:
        t=np.asarray(shelf.pose.sp.to_transformation_matrix(),dtype=float)
        slo,_=shared.actor_bounds(shelf,t)
        for l,c,r,record,yaw in slots:
            a=b.actors["products"]["[ENV#0]_"+key(l,c,r,record[0])]
            lo,hi=shared.actor_bounds(a,t)
            origin=np.array([xs[l,c],ys[l,c,r],z_by_level[l]])
            approx[l,c,r]=(lo-origin,hi-origin)
    finally:
        env.close()

    for l in LEVELS:
        x_min=[min(approx[l,c,r][0][0] for r in range(3)) for c in range(12)]
        x_max=[max(approx[l,c,r][1][0] for r in range(3)) for c in range(12)]
        intervals=((0,2),(2,11)) if l==3 else ((0,11),)
        for first,last in intervals:
            need=np.array(x_max[first:last])-np.array(x_min[first+1:last+1])
            gap=(xs[l,last]-xs[l,first]-need.sum())/(last-first)
            assert gap>.012,(l,first,last,gap)
            for c,delta in zip(range(first+1,last),np.cumsum(need+gap)[:-1]):
                xs[l,c]=xs[l,first]+delta
        for c,record in enumerate(CATALOG[l]):
            lead=slo[1]+front_setback(record)
            for r in range(3):
                lo,hi=approx[l,c,r]
                ys[l,c,r]=lead-lo[1]
                lead=ys[l,c,r]+hi[1]
    save_layout(scene,z_by_level,xs,ys)
    env,b,shelf=shared.load_scene(scene)
    try:
        t=np.asarray(shelf.pose.sp.to_transformation_matrix(),dtype=float)
        slo,shi=shared.actor_bounds(shelf,t)
        actors=b.actors["products"]
        assert len(actors)==108, len(actors)
        initial={}
        boxes={}
        placements=[]
        for l,c,r,record,yaw in slots:
            sku=record[0]
            name="[ENV#0]_"+key(l,c,r,sku)
            a=actors[name]
            lo,hi=shared.actor_bounds(a,t)
            boxes[l,c,r]=lo,hi
            assert np.all(lo[:2]>=slo[:2]-1e-5) and np.all(hi[:2]<=shi[:2]+1e-5),(name,lo,hi)
            assert abs(lo[2]-z_by_level[l])<.003,(name,lo,z_by_level[l])
            p=a.pose.sp
            initial[name]=p.p.copy()
            via=np.linalg.solve(t,np.asarray(p.to_transformation_matrix(),dtype=float))
            observed=math.degrees(math.atan2(via[1,0],via[0,0]))%360.
            angle_error=abs((observed-yaw+180)%360-180)
            assert angle_error<.01,(name,observed,yaw)
            placements.append(dict(sku=sku,level=l,column=c+1,row=r+1,yaw_deg=yaw,loaded_yaw_deg=observed,
                collision_min_m=lo.tolist(),collision_max_m=hi.tolist(),actor=name))
        front_err=max(abs(boxes[l,c,0][0][1]-slo[1]-front_setback(record))
                      for l,c,r,record,_ in slots if r==0)
        row_err=max(abs(boxes[l,c,r][0][1]-boxes[l,c,r-1][1][1])
                    for l,c,r,_,_ in slots if r>0)
        side_gap=min(min(boxes[l,c+1,r][0][0] for r in range(3))-
                     max(boxes[l,c,r][1][0] for r in range(3))
                     for l in LEVELS for c in range(11))
        assert max(front_err,row_err)<.0001 and side_gap>.012,(front_err,row_err,side_gap)
        assert all(n==3 for n in Counter(x["sku"] for x in placements).values())
        shared.render(b,t,out/"assorted_beverage_shelf.jpg",np.asarray([1.12,-2.65,1.76]),[0,0,1.06],.68)
        for l in LEVELS:
            z=z_by_level[l]
            shared.render(b,t,out/f"level_{l}_detail.jpg",np.asarray([.98,-2.5,z+.64]),[0,0,z+.16],.63)
        # A closer view from the aisle shows the axis rotations as well as all three rows.
        shared.render(b,t,out/"packaging_yaw_detail.jpg",np.asarray([-.88,-1.02,z_by_level[2]+.61]),
                      [-.21,.0,z_by_level[2]+.16],.72)
        controller=b.agent.controller
        action=np.r_[collect.arm_state(b,collect.arm_joint_names(b))[:7],1.,
                     collect.as_numpy(controller.controllers["body"].qpos)[0],0.,0.].astype(np.float32)
        assert action.shape==env.action_space.shape
        max_shift={n:0. for n in actors}
        for _ in range(60):
            env.step(action)
            for n,a in actors.items():
                max_shift[n]=max(max_shift[n],float(np.linalg.norm(a.pose.sp.p-initial[n])))
        bad={n:d for n,d in max_shift.items() if d>.005}
        roc={str(l):[dict(column=c+1,sku=record[0],label=record[1],
                    kind=("native_mesh" if record[2]=="native" else "procedural_proxy"),
                    container=record[2],first_row_setback_m=front_setback(record),
                    diameter_m=float(boxes[l,c,0][1][0]-boxes[l,c,0][0][0]),
                    height_m=float(boxes[l,c,0][1][2]-boxes[l,c,0][0][2]))
                for c,record in enumerate(CATALOG[l])] for l in LEVELS}
        result=dict(status="placement_verified" if not bad else "settling_failed",
            scene_dir=str(scene),levels=list(LEVELS),columns_per_level=12,distinct_skus=len(unique),
            native_skus=len(NATIVE),procedural_skus=len(unique)-len(NATIVE),rows_per_column=3,actor_count=len(actors),
            axis="shelf Z",yaw_by_row_deg=list(SLOT_YAWS_DEG),max_front_error_against_setbacks_m=front_err,
            max_initial_row_gap_error_m=row_err,min_intercolumn_clearance_m=side_gap,
            settling_steps=60,control_hz=int(b.control_freq),max_settling_motion_m=max(max_shift.values()),
            unstable_actors=bad,layout_unchanged=digest_ok(scene),fanta_level3_column3_x_unchanged=xs[3,2]==fanta_x,
            per_level_catalog=roc,placement_records=placements,lift_variant_manifest=previous_lift(),
            grasp_replays_performed=0)
        dump(out/"manifest.json",result)
        print("RESULT",json.dumps({k:v for k,v in result.items() if k not in ("per_level_catalog","placement_records")}),flush=True)
        assert not bad,bad
    finally:
        env.close()

def digest_ok(scene):
    return sha(scene/shared.LAYOUT_FILE)==sha(SOURCE/"scene"/shared.LAYOUT_FILE)

def previous_lift():
    return json.loads((SOURCE/"manifest.json").read_text())["lift_variant_config"]

if __name__=="__main__":
    lock=(PROJECT/"data/after_contact_collection.lock").open("rb")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(PROJECT).free>=8*1024**3
    assert not subprocess.check_output(["nvidia-smi","-i","1","--query-compute-apps=pid","--format=csv,noheader"],
                                       text=True).strip(), "GPU1 is already in use"
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="1",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    signal.alarm(220)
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
    mount_helpers()
    out=Path(tempfile.mkdtemp(prefix="assorted_beverage_shelf_v4_",dir=PROJECT/"data"))
    print("OUTPUT",out,flush=True)
    simulate(out)
