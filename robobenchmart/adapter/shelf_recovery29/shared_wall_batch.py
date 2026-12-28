"""One isolated full-shelf load per shard. External disturbances, vision only."""
import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
import full_shelf_visual_probe as probe
from bottle_inboard_recovery import disturb
from short_bottle_trial96 import STATION29, STATION96
from recovery import Rejected

CASES = """SpritePETProxy PepsiPETProxy SparklingLime SpringWater MineralWater
TonicWaterCan GingerAleCan CherrySodaCan GrapeSodaCan ColaZeroCan GrapefruitSodaCan
GreenTeaPET OolongTeaPET LemonTeaPET BlackCoffeeCan MilkCoffeeCan BerryEnergyCan
CoconutWaterPET OrangeJuicePET AppleJuicePET AmberLagerBottle WheatBeerCan DryAppleCiderCan
PearCiderBottle LemonRadlerCan PlumWineBottle SakeBottle KombuchaBottle SportsDrinkPET YogurtDrinkBottle""".split()
EXPLICIT_CASES = CASES + ["cola","lit","MonsterEnergyDrink","FantaSaborNaranja2L",
                          "GenericRedWineBottle","DuffBeerCan"]


ARM_PACKETS = {
    ("29","BlackCoffeeCan"):"5866b29d00beeb75ae4cd955703bf777d789cecdab1b36114fd35540552e38a6",
    ("96","TonicWaterCan"):"6d3aa2e7038b1240dac5d46f6277127e15ac90a128fc8100ce94fb224dbb5c6f",
}

ARM_GRID_TRIALS = {
    ("96","BerryEnergyCan"):([3,9,1],"c7f11dcc95676503d9faebee87964d12f66bf051cc691787913333a2846d7874"),
    ("29","YogurtDrinkBottle"):([4,12,1],"2f61a04c5abfea872fea0cc8bed3feffe358263973dff9da868889fa609de186"),
    ("29","MilkCoffeeCan"):([3,8,1],"00984c53604c5f508e92b27f8054806533188aefcc35df11bcfd1ff6e919941b"),
    ("96","AppleJuicePET"):([3,12,1],"e26071c8c8ff95b848d96c23b683a4db471f6c23b41f8d2188d4c6d181e971fa"),
    ("96","GrapefruitSodaCan"):([2,12,1],"6aa2925c318839eb359b54f445bb39545ba8aaa1e8a9a5f9817ad6be13c02193"),
    ("29","lit"):([3,2,1],"33060f0e3bfad94dae0057140ecb0471391fe976c9f83cb3cb528cb5cb233dd3"),
}


def shoulder_source(host,sku,packet):
    """Pin the selected trial, independent of other products finishing in this batch."""
    import hashlib
    from short_bottle_upright_push import shoulder_contact_window
    doc=json.loads(packet)
    key=host,sku
    station={"29":STATION29,"96":STATION96}[host]
    if doc["aligned_stations_sha256"]!=station or doc["loaded_product_actors"]!=108:
        raise Rejected("wrong shoulder station or incomplete stock")
    source,=[t for t in doc["trials"] if t["case"]==sku]
    if key in ARM_GRID_TRIALS:
        slot,expected=ARM_GRID_TRIALS[key]
        if source["slot"]!=slot:
            raise Rejected("wrong shoulder slot")
        packet=(json.dumps(source,indent=2,allow_nan=False)+"\n").encode()
    else:
        expected=ARM_PACKETS.get(key)
    digest=hashlib.sha256(packet).hexdigest()
    if digest!=expected:
        raise Rejected("wrong empty entry geometry")
    view=source["active_view"]
    if (source["disturbance_source"]!="stationary_preview" or source["imposed_disturbance"]
            or view["status"]!="shoulder_offset_geometry_only" or view["arm_commands"]!=0
            or view["motion_authorized"] is not False):
        raise Rejected("not a stationary geometry proof")
    shoulder_contact_window(view)
    return source,digest


EMPTY_TOUCH_RECEIPTS = {
    ("96","AppleJuicePET"): "e36c6ed0bd7d1676b5a17c5235c134e8fc1b8f7a04224b17cf2c016a41542fb4",
    ("29","YogurtDrinkBottle"): "7577ad92512a74c445abaeaa85a290763cc8833a9c8c12379797f2de92015a02",
    ("96","BerryEnergyCan"): "ac7e9a70f8fba5ce7687c7b198419932fce2323db39ff598942158d03616d434",
    ("29","MilkCoffeeCan"): "f2162b5c86f43dd311b2a5cd176e3c5d7bcd129dcf270bb618e4008836dbf965",
    ("96","GrapefruitSodaCan"): "6c88d846293b42ff4779cb2810f7e63855d0fea4aa4d7d05faa130bfdc1f0ea0",
    ("29","lit"): "e7e842b77ac3bc004b0e1455cbecf625a54fe6bf7e4b07288bf688caa2f17b8b",
    ("29","BlackCoffeeCan"): "76d7bce90458ee6b672813555f7c96eeb3e3b57b86a72bd40f59fb255c71f128",
    ("96","TonicWaterCan"): "fe2ea7ab3e67930b0f1d62034360a34ef9760d54f953c2cbb1174eb5e52de9f4",
}


def reviewed_touch_window(source, geometry_sha, empty_sha):
    """An inherited shape proposal never inherits permission to contact stock."""
    for key, receipt in EMPTY_TOUCH_RECEIPTS.items():
        if source["case"] != key[1] or not empty_sha or receipt != empty_sha:
            continue
        if key in ARM_GRID_TRIALS:
            slot, expected = ARM_GRID_TRIALS[key]
            return source["slot"] == slot and geometry_sha == expected
        return bool(geometry_sha) and ARM_PACKETS.get(key) == geometry_sha
    return False


def reviewed_turn_endpoints(legs,expected,*,stereo=False):
    from full_shelf_temporal_track import verified_turn_views
    if not legs or len(legs)!=expected:
        return False
    for i,leg in enumerate(legs):
        status=leg.get("final_wrist",{}).get("status")
        if stereo and i==expected-1:
            if status!="wrist_pose_ambiguous" or not verified_turn_views(leg.get("fused_turn",{})):
                return False
        elif status!="wrist_pose_confirmed_against_offsets":
            return False
    return True


def rest_turn_reference(view, plan, lift, lengths):
    """Only a complete, collision-free calibrated turn can seed a hover replay."""
    legs=view["retreat"]
    if (view["status"]!="yogurt_held_upright" or view["contact_plan_sha"]!=plan
            or view["rest_carry_sha"]!=lift or not view.get("encoder_pilot_verified")
            or not clean_contact_history(view) or not reviewed_turn_endpoints(legs,len(lengths)-1)):
        raise Rejected("unmatched rest turn")
    for number,(leg,nodes) in enumerate(zip(legs,lengths[1:]),1):
        trace=leg["trace"]
        dwell=20 if number==len(legs) else 12
        if (leg["leg"]!=number or leg["dwell_ticks"]!=dwell or leg["interpolation"] not in (20,40)
                or leg["commands"]!=nodes*leg["interpolation"]+dwell or len(trace)!=leg["commands"]
                or not 0<=leg["center_error_m"]<=.005
                or not all(.35<=row[side]["force_n"]<=50 for row in trace for side in ("left","right"))):
            raise Rejected("incomplete loaded retreat")
        # Every move is checked at midpoint and endpoint, before the dwell.
        probes=2*(len(trace)-dwell)
        for name in ("drive","measured"):
            lane=leg.get(name+"_lane",{})
            offsets=leg.get(name,[])
            if (lane.get("status")!="shelf_arm_frames_passed" or lane.get("samples")!=probes+1
                    or [row.get("lateral_mm") for row in offsets]!=[0,1,-1]
                    or any(row.get("samples")!=probes or row.get("support_contacts")!=[] for row in offsets)):
                raise Rejected("incomplete loaded sweep")
    last=legs[-1]
    dry=view["return_preview"]
    if (dry["status"]!="dry_sweep_checked" or not dry.get("diagnostic_only")
            or not 0<=dry["end_deg"]<=8 or not np.linalg.norm(dry["hover_error_m"])<=.005
            or not 0<=last["visual_tilt_deg"]<=8 or np.shape(last.get("turn_trim_rad"))!=(7,)
            or not np.max(np.abs(last["turn_trim_rad"]))<=.00445):
        raise Rejected("rest return sweep not verified")
    return dict(leg=last["leg"],turn_trim_rad=last["turn_trim_rad"],trace=last["trace"][-8:])


def rest_closure_gate(host,case,receipts,packet,station):
    import hashlib
    from short_bottle_trial96 import compare_water_pads
    from fallen_transfer import REST_ENTRIES,LEVEL_ENTRIES,REGISTERED_ENTRY_PROOFS
    expected={("29","lit",REST_ENTRIES["29","lit"]):"b0627d79a8593626dc9b9d9243df51208b74145135127ce7699955c1d9aa6722",
              ("96","BerryEnergyCan",REST_ENTRIES["96","BerryEnergyCan"]):"a149e523694855d1e8960dcff1dd67e62f20ed23658db024106fd4f586586ff6",
              ("96","BerryEnergyCan",LEVEL_ENTRIES["96","BerryEnergyCan"]):"79125a39d91a499b79a9f0400420725cf5fc5f8f67db28470c57da3f1830b5b8"}
    expected["96","MineralWater",REGISTERED_ENTRY_PROOFS["96","MineralWater"]]="891984063a1408cb3b748ce0a9f48d007a34899c03137fc900d7b205712c50e4"
    expected["29","SakeBottle",REGISTERED_ENTRY_PROOFS["29","SakeBottle"]]="1cd4e414dd7c01fd34a053f174a6ed523e9b0645212dfa0885ab3f5ccaf9c464"
    expected["29","PearCiderBottle",REGISTERED_ENTRY_PROOFS["29","PearCiderBottle"]]="5ff45fd91ddae7f8cb755855024eb7bf25fd76d97b75a36c0f4b264f199a0c86"
    expected["29","AmberLagerBottle",REGISTERED_ENTRY_PROOFS["29","AmberLagerBottle"]]="6498b7be7553eee17b2b726e650d68af8d5d6414cff61b34c58029f9d953031c"
    wheat=("c7e9c5cda098e7b195b9ef95ab7e4d29e63c46436619b702f8dacd84d64f55aa",
           "55209220ab1cedf3f5f713665a47f88ac4e292d12639d72f39d9200de0c8fe59")
    expected["96","WheatBeerCan",wheat]="e32eb520763f6d4095ea2c4d33a21a0ec9a80912366fdf008532a09c9c62ca21"
    digest=hashlib.sha256(packet).hexdigest()
    if expected.get((host,case,receipts))!=digest:
        raise ValueError("unreviewed rest approach")
    doc=json.loads(packet)
    trial,=doc["trials"]
    prior=trial["active_view"]
    if (doc["aligned_stations_sha256"]!=station or trial["case"]!=case
            or trial["disturbance_source"]!="centered_rest_fixture" or prior["closure_commands"]!=0
            or prior["status"]!="open_approach_and_pad_geometry_verified"
            or (prior["trajectory_sha256"],prior["sweep_sha256"])!=receipts
            or not clean_contact_history(prior)):
        raise ValueError("unmatched rest approach")
    def gate(guard,report):
        if guard.shelf_arm_frames is None or report["approach_commands"]!=prior["approach_commands"]:
            raise Rejected("changed rest approach")
        for view in (prior,report):
            if case=="WheatBeerCan":
                sweeps=view["wheat_measured_sweep"]
                if (view["scheduled_visual_checkpoints"]!=[98,138]
                        or view["open_sweeps"]!=prior["open_sweeps"]
                        or [s["offset_mm"] for s in sweeps]!=[0,1,-1]
                        or any(s["status"]!="bilateral_pads" or not 0<=s["max_depth_m"]<=.003
                               or "first_conflict" in s for s in sweeps)):
                    raise Rejected("wheat synchronized pad evidence changed")
            valid=[m["command"] for m in view["visual_checkpoints"]
                   if m["status"]=="visible_target_pose_confirmed" and
                   m["wrist_profile"]["status"]=="wrist_pose_confirmed_against_offsets"]
            if (not valid or valid!=prior["scheduled_visual_checkpoints"]
                    or view["close_range_wrist_witness"]["status"]!="wrist_pose_confirmed_against_offsets"):
                raise Rejected("incomplete rest approach confirmation")
        error=compare_water_pads(prior["preclose_pad_geometry"],report["preclose_pad_geometry"])
        return dict(entry_sha256=digest,max_pad_delta_m=error)
    return gate


def clean_contact_history(view):
    v=view["contact_verdict"]
    return (v["steps"]>0 and v["disturbance_steps"]>0
            and all(v[key]==[] for key in ("disturbance_collisions","collisions","initial_collisions"))
            and v["surface"]["hits"]==[]
            and v["surface"]["steps"]==v["steps"]+v["disturbance_steps"])


# Only reviewed, independent full-shelf returns can supply a loaded encoder reference.
SHAPE_HOVER_RECEIPTS = {
    "e80cc06c8ed0d9481a4660529db8b05ec293d536e4352881dd065f74f82786e0": "358c51d86730a30eeff8883954b9f76de04c29985da3c8aa5fbbd5d17c077180",
    "d76b9a4518d202926a398c117b37e0626f668b7da3e41f25441f5b0d5c60be7a": "4073fa9a0d1cf1b63892cd0c03f86ec7480aec061b8ad19511a25ab545726298",
    "ba08608a0c50bedf0c4e77db4f674713049aa1efbde9de983bb63e9949bb6a81": "fd1a269a085315ed8c2c62dca7c7e5340da14ae2725fc8879a587d4021b29493",
    "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4": "b470a75dd82d770e1592fa17c6b5cd4d1d0644359549f78f103f30c1d6f0944a",
    "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187": "1e0e54cc9bbd92d80fc8151e5d5d45532c61d152f7d36c3f18b5ccea1158605a",
    "b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688": "a035ee5bf3303a80ca1b4153756216934aa1e54950eb23ad039785419f8b0cbd",
    "4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c": "6c087cce101f467b809b4e2bc86a95f78dc1fa7102bdd2581f7ae5c78d0a180e",
}


def shape_hover_reference(trial,sku,plan,turn):
    """A loaded hover is encoder evidence only. Re-estimate the object live before descent."""
    from full_shelf_recipe_close96 import paired_hover_bias
    v=trial["active_view"]
    audit=v["return_preview"]
    if (trial["case"]!=sku or v["return_sha"]!=turn or v["contact_plan_sha"]!=plan
            or not clean_contact_history(v) or audit.get("stage")!="hover"
            or audit.get("status")!="dry_sweep_checked"
            or audit.get("aisle",{}).get("refinement",{}).get("status")!="held_profile_consistent"
            or not (v["status"]=="yogurt_held_hover" or
                    (v["status"]=="yogurt_return_guarded_stop" and
                     v.get("reason")=="return wrist pose unresolved"))):
        raise Rejected("unconfirmed shape hover replay")
    trace=v["return_trace"][-8:]
    paired_hover_bias(trace,trace)
    return [dict(commanded_rad=x["commanded_rad"],measured_rad=x["measured_rad"],
                 left=dict(force_n=x["left"]["force_n"]),right=dict(force_n=x["right"]["force_n"]))
            for x in trace]


def centered_rest_pose(nominal):
    """Independent synthetic rest fixture, with the long axis pointing left."""
    box=np.asarray(nominal,float)
    if box.shape!=(2,3) or not np.isfinite(box).all():
        raise ValueError("missing reference box")
    span=box[1]-box[0]-.008
    if np.all(span>0) and span[2]>.30:
        raise Rejected(f"side fixture height {span[2]*1000:.2f} mm exceeds 300 mm")
    if not (.03<=min(span[:2])<=max(span[:2])<=.10 and .06<=span[2]<=.30):
        raise ValueError("invalid package envelope")
    transform=np.eye(4)
    transform[:3,:3]=[[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]]
    transform[:3,3]=box.mean(axis=0)
    transform[0,3]+=span[2]/2
    transform[2,3]=box[0,2]+.004+max(span[:2])/2+.0005
    return transform


def supported_rest_pose(nominal,vertices,com):
    """Find the closest stable side facet for a *passive* synthetic test only."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    v=np.asarray(vertices,float)
    if (v.ndim!=2 or v.shape[1]!=3 or np.shape(com)!=(3,)
            or not np.isfinite(v).all() or not np.isfinite(com).all()):
        raise ValueError("invalid physical hull")
    pose=centered_rest_pose(nominal)
    original=pose[:3,:3].copy()
    center=np.mean(nominal,axis=0)
    normal=np.array([0.,0.,-1.])
    options=[]
    for face in ConvexHull(v).equations:
        axis=original@face[:3]
        if axis@normal<np.cos(np.deg2rad(12.)) or abs(face[2])>np.sin(np.deg2rad(3.)):
            continue
        tangent=np.cross(axis,normal)
        angle=np.arctan2(np.linalg.norm(tangent),axis@normal)
        rot=Rotation.from_rotvec(tangent*angle/max(1e-12,np.linalg.norm(tangent))).as_matrix()@original
        xyz=v@rot.T
        supported=xyz[xyz[:,2]<=xyz[:,2].min()+1e-6,:2]
        if len(supported)<3 or np.linalg.matrix_rank(supported-supported.mean(0))<2:
            continue
        edges=ConvexHull(supported).equations
        margin=-np.max(edges[:,:2]@(rot@com)[:2]+edges[:,2])
        if margin>=.0005:
            options.append((angle,margin,rot,xyz))
    if not options:
        raise Rejected("no nearby side face supporting the center of mass")
    angle,margin,rot,xyz=min(options,key=lambda x:(x[0],-x[1]))
    pose[:3,:3]=rot
    pose[:2,3]=center[:2]-(xyz.min(0)+xyz.max(0))[:2]/2
    pose[2,3]=nominal[0,2]+.004+.0005-xyz[:,2].min()
    return pose,dict(angle_deg=float(np.degrees(angle)),support_margin_m=float(margin))


def centered_rest_fixture(rigid,frame,nominal,tick,*,facet=False,mirror=False):
    if tick!=1:
        return None
    import sapien
    info={}
    if facet:
        from bottle_base_probe import points
        vertices=np.vstack([points(s) for s in rigid.collision_shapes])
        transform,info=supported_rest_pose(nominal,vertices,rigid.cmass_local_pose.p)
    else:
        transform=centered_rest_pose(nominal)
    if mirror:
        center=nominal.mean(axis=0)
        transform[:2,:]*=-1.
        transform[:2,3]+=2*center[:2]
        info["mirror"]=True
    rigid.entity.set_pose(sapien.Pose((frame@transform).astype(np.float32)))
    rigid.linear_velocity=np.zeros(3,dtype=np.float32)
    rigid.angular_velocity=np.zeros(3,dtype=np.float32)
    return dict(fixture="centered_rest_only",motion_authorized=False,**info)


def observe(hold,shelf,target,before,settled,nominal,search,model,out):
    from short_bottle_upright_audit import compare_upright
    views = probe.sensor_views(settled,np.linalg.inv(probe.matrix(shelf)))
    report = dict(arm_commands=0)
    for key,current in (("initial",before),("after",views)):
        try:
            fit = compare_upright(before,current,nominal,model,lane=search,front_depth_margin=.005)
            report[key] = dict(status=fit["status"],axes=fit.get("absolute_tilt_deg_range"),
                               usable=sum("post" in v for v in fit["views"].values()))
        except Rejected as exc:
            report[key] = dict(reason=str(exc))
    return report


def deck_baseline(hold,shelf,target,before,settled,nominal,search,model,out):
    from full_shelf_recipe_close96 import LiveGuard, target_z_impulses
    from sapien.physx import PhysxRigidDynamicComponent
    body=target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    guard=LiveGuard(hold,shelf,target)
    rows=[]
    def sample(g,contacts):
        raw=g.env.scene.get_contacts()
        z=target_z_impulses(raw,g.target_names,g.fingers,g.deck)
        peaks=[]
        vectors=[]
        for contact in raw:
            pair=[getattr(b,"entity",b).name for b in contact.bodies]
            names=set(pair)
            if names & g.target_names:
                sign=1 if pair[0] in g.target_names else -1
                vectors.append(dict(pair=pair,points=[
                    dict(j=(sign*np.asarray(p.impulse)).tolist(),
                         normal=(sign*np.asarray(p.normal)).tolist(),
                         position=np.asarray(p.position).tolist(),gap=float(p.separation))
                    for p in contact.points]))
            if names & g.target_names and names & g.deck:
                peaks.extend(float(np.linalg.norm(p.impulse)) for p in contact.points if np.linalg.norm(p.impulse)>1e-5)
        rows.append(dict(peak=max(peaks,default=0.),n=len(peaks),vertical=z,vectors=vectors,
                         angular=body.angular_velocity.tolist(),
                         position=np.asarray(body.entity.pose.p).tolist(),
                         velocity=body.linear_velocity.tolist(),
                         sleeping=bool(body.is_sleeping() if callable(body.is_sleeping) else body.is_sleeping)))
        body.wake_up()
    body.wake_up()
    guard.row_observer=sample
    report=dict(status="awake_side_support",mass_kg=float(body.mass),hz=float(guard.env.sim_freq),
                gravity=guard.env.scene.px.get_config().gravity.tolist(),rows=rows)
    with guard:
        try:
            for _ in range(40):
                hold.step()
        except Rejected as exc:
            report.update(status="baseline_stop",reason=str(exc))
    return report


def archived_retreat(hold,shelf,target,before,obs,nominal,search,model,out,*,planner,root,archive,jaws):
    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import cell_from_verified_shelf,ShelfArmFrames,require_arm_frames,measured_exit
    from screen_roll_release96 import outward_retreat_ik
    frame=matrix(shelf)
    if (not np.allclose(np.linalg.inv(frame),archive["shelf_from_world"],rtol=0,atol=.00001)
            or not np.allclose(nominal,archive["nominal_box_shelf_m"],rtol=0,atol=.00001)):
        raise Rejected("archived shelf frame mismatch")
    checker=SharedExitCheck(hold.env,target,frame,planner)
    checker.shelf_arm_frames=ShelfArmFrames(checker,cell_from_verified_shelf(root,nominal))
    view=archive["active_view"]
    if view.get("reason")=="invalid withdrawal configuration":
        u=view["unload"]
        end=u["withdraw_tracking"][-1]
        if (len(u["withdraw_tracking"])!=u["withdraw_commands"] or
                u["withdraw_commands"]!=u["withdraw_planned_commands"]):
            raise Rejected("incomplete withdrawal trace")
        q=checker.start.copy()
        q[checker.indices]=np.asarray(end["command"])+end["error_rad"]
        q[checker.jaws]=view["measured_jaws_m"]
        return dict(status="offline_encoder_exit",arm_commands=0,
                    active_joints=[j.name for j in hold.robot.get_active_joints()[4:]],
                    arm_indices=list(map(int,checker.indices)),jaw_indices=checker.jaws,
                    q=q.tolist(),exit=measured_exit(checker,q))
    import os
    if os.environ.get("CONTACT_SPLIT_EXIT")=="1":
        from wine_landing29 import dry_landing
        from shelf_base_repair import support_mesh
        view=archive["active_view"]
        pose=np.asarray(view["level"]["joint_views"]["fit"]["pose"])
        q=checker.start.copy()
        q[checker.indices]=view["level"]["trace"][-1]["measured_rad"]
        q[checker.jaws]=view["measured_jaws_m"]
        checker.start=q.copy()
        result=dry_landing(checker,pose,q,pose,q,model,support_mesh(target),float(nominal[0,2]+.004),
                           -.25117233395576477,open_reference=jaws,contact_conditioned=True,live_bilateral=True,
                           seek_support=True,full_exit=True,split_exit=True)
        audit=[]
        if result["status"]=="wine_landing_and_open_retreat_geometry_checked":
            from full_shelf_recipe_close96 import return_commands,checked_landing_row
            from carry_check import contact_depths
            last=np.asarray(view["level"]["trace"][-1]["commanded_rad"])
            start=q[checker.indices]
            bias=last-start
            nodes=np.asarray(checked_landing_row(result)["lowering_arm_rad"])
            path=return_commands(last,nodes+bias,float(hold.env.control_timestep))
            from cola_supported_pivot import collision_support_points
            from mplib.collision_detection.fcl import CollisionRequest
            stock=collision_support_points(checker.scene)
            frame=checker.scene.plan_from_slot
            fk=checker.pp.pinocchio_model
            def tip(state):
                fk.compute_forward_kinematics(state)
                return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
            # Diagnostic only: log the contact pairs on each envelope, never drive the arm.
            for tag,origin,route in (("drive",last,path),("measured",start,path-bias)):
                initial=q.copy()
                initial[checker.indices]=origin
                for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                    variant=pose.copy()
                    variant[:2,3]+=np.array([dx,dy])*.001
                    checker.place(variant,initial,attach=True)
                    relative=np.linalg.solve(tip(initial),frame@variant)
                    contacts={}
                    for i,arm in enumerate(route):
                        checker.world.set_qpos_all(arm)
                        for pair,d in contact_depths(checker.world).items():
                            hit=contacts.setdefault(pair,dict(pair=list(pair),first=i,peak_m=0.,first_over=None))
                            hit["peak_m"]=max(float(d),hit["peak_m"])
                            if d>.0004 and hit["first_over"] is None:
                                hit["first_over"]=i
                            if dx==dy==0 and i in (hit["first"],hit["first_over"],len(route)-1):
                                state=initial.copy()
                                state[checker.indices]=arm
                                base=np.linalg.solve(frame,tip(state)@relative)
                                cloud=stock@base[:3,:3].T+base[:3,3]
                                detail=[]
                                req=CollisionRequest(num_max_contacts=16,enable_contact=True)
                                for col in checker.world.check_collision(req):
                                    if tuple(sorted((col.link_name1,col.link_name2)))!=pair:
                                        continue
                                    for point in col.res.get_contacts():
                                        detail.append(dict(depth=float(point.penetration_depth),
                                            normal=(frame[:3,:3].T@point.normal).tolist(),
                                            pos=(frame[:3,:3].T@(point.pos-frame[:3,3])).tolist()))
                                hit.setdefault("samples",[]).append(dict(i=i,depth=d,
                                    gap=float(cloud[:,2].min()-nominal[0,2]-.004),
                                    bounds=[cloud.min(axis=0).tolist(),cloud.max(axis=0).tolist()],detail=detail))
                    audit.append(dict(route=tag,offset_mm=[dx,dy],steps=len(route),pairs=list(contacts.values())))
        widths=[]
        if audit:
            seat=np.asarray(checked_landing_row(result)["landing_pose_shelf"])
            for mm in (44.15,43,42,41,40,39,38,37,36,35):
                for tag,arm in (("drive",nodes[-1]+bias),("measured",nodes[-1])):
                    sample=q.copy()
                    sample[checker.indices]=arm
                    sample[checker.jaws]=mm*.001
                    hits=[]
                    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                        variant=seat.copy()
                        variant[:2,3]+=np.array([dx,dy])*.001
                        checker.place(variant,sample)
                        checker.world.set_qpos_all(arm)
                        for pair,d in contact_depths(checker.world).items():
                            if any("finger" in name for name in pair):
                                hits.append(dict(offset=[dx,dy],pair=list(pair),depth_m=float(d)))
                    widths.append(dict(mm=mm,route=tag,hits=hits))
        seated=[]
        if audit:
            # Read-only regression fixture: shallowActual96.w1Ahusj0, first deck
            # support at index 92. Never use these encoder values for control.
            from screen_roll_release96 import full_outward_ik
            from carry_check import verify_sweep
            measured=np.array([.40601110458,.24180625379,-.40907558799,.15002696216,
                               -1.21686458588,1.36864554882,-1.18229174614])
            drive=np.array([.40600273521,.23888493104,-.42185849904,.14831670267,
                            -1.21775975822,1.36911638421,-1.18230368755])
            base=np.array([[.9947646163,-.102185344,.001230293,.149722153],
                           [.102185053,.994765363,.000297638,-.22033302],
                           [-.001254267,-.000170362,.999999199,.579821106],[0.,0.,0.,1.]])
            stop=float(np.mean(checked_landing_row(result)["release"]["opening_jaws_m"][-1]))
            full_center="split_opening_m" in result
            for width in ((stop,) if full_center else (stop,.045,.044,.043,.042)):
                item=dict(width_m=width,checks=[],probes=[])
                seated.append(item)
                sample=q.copy()
                sample[checker.indices]=measured
                sample[checker.jaws]=width
                try:
                    checker.place(base,sample)
                    retreat=full_outward_ik(checker,base,sample,-.005,item["checks"],split=True)
                    bias=drive-measured
                    cmds=return_commands(drive,retreat+bias,float(hold.env.control_timestep),unloaded_exit=True)
                    count=len(cmds) if full_center else 8
                    item.update(diagnostic_only=True,total_commands=len(cmds),tested_prefix=count)
                    for tag,origin,sweep in (("drive",drive,cmds[:count]),("measured",measured,cmds[:count]-bias)):
                        for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                            variant=base.copy()
                            variant[:2,3]+=np.array([dx,dy])*.001
                            checker.place(variant,sample)
                            evidence=dict(route=tag,offset=[dx,dy])
                            item["probes"].append(evidence)
                            try:
                                verify_sweep(checker.world,origin,sweep,{},evidence=evidence)
                            except Rejected as exc:
                                evidence["error"]=str(exc)
                        (out/"seated_sweep_partial.json").write_text(json.dumps(seated,allow_nan=False))
                        print("seated_sweep",width,tag,len(item["probes"]),flush=True)
                except Rejected as exc:
                    item["error"]=str(exc)
        return dict(status="offline_split_landing",arm_commands=0,live_landing=result,contact_audit=audit,
                    jaw_audit=widths,seated_audit=seated)
    row=archive["active_view"]["live_landing"]["attempts"][0]
    base=np.asarray(row["landing_pose_shelf"])
    opened=checker.start.copy()
    opened[checker.indices]=row["lowering_arm_rad"][-1]
    opened[checker.jaws]=jaws
    tests=[]
    for dx in (0.,-.004,.004,-.006,.006):
        for lift,yaw in ((0.,0.),(.004,0.),(.004,8.),(.004,-8.)):
            item=dict(lateral_m=dx,lift_m=lift,yaw_deg=yaw)
            tests.append(item)
            try:
                path=outward_retreat_ik(checker,base,opened,distance_m=.025,lateral_m=dx,lift_m=lift,yaw_deg=yaw)
                require_arm_frames(checker,opened[checker.indices],path,item)
                q=opened.copy()
                q[checker.indices]=path[-1]
                item["exit"]=measured_exit(checker,q)
            except Rejected as exc:
                item["reason"]=str(exc)
    from screen_roll_release96 import full_outward_ik
    for dx in (-.004,-.005,-.006):
        item=dict(lateral_m=dx,lift_m=0.,yaw_deg=0.,split=True)
        tests.append(item)
        try:
            path=full_outward_ik(checker,base,opened,dx,item.setdefault("checks",[]),split=True)
            require_arm_frames(checker,opened[checker.indices],path,item)
            q=opened.copy()
            q[checker.indices]=path[-1]
            item["exit"]=measured_exit(checker,q)
        except Rejected as exc:
            item["reason"]=str(exc)
    return dict(status="offline_split_exit",arm_commands=0,tests=tests)


def stationary_arm_preview(planner, root,*,ring=False):
    from short_bottle_upright_push import preview_shoulder_entry

    def stationary(*args):
        return None
    stationary.rear_gap3=True
    stationary.stationary_preview=True

    def preview(*args):
        result=preview_shoulder_entry(*args,planner=planner,stationary_can=True,
            ring_assets=root/"shelf_recovery_assets_v01" if ring else None,
            published=root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
        if result.get("arm_commands")!=0 or result.get("motion_authorized") is not False:
            raise Rejected("motion not allowed in stationary geometry screen")
        return result
    return stationary,preview


def main():
    p=argparse.ArgumentParser()
    p.add_argument("host",choices=("29","96"))
    p.add_argument("root",type=Path)
    p.add_argument("stations",type=Path)
    p.add_argument("--screen-planner",type=Path)
    p.add_argument("--arm-geometry",action="store_true")
    p.add_argument("--empty-shoulder",type=Path)
    p.add_argument("--first-touch-proof",type=Path)
    p.add_argument("--cases", nargs="+", choices=EXPLICIT_CASES)
    p.add_argument("--open-proof",type=Path)
    p.add_argument("--entry-proof",type=Path)
    p.add_argument("--grip-proof",type=Path)
    p.add_argument("--contact-lift",type=Path)
    p.add_argument("--contact-upright",type=Path)
    p.add_argument("--contact-hover",type=Path)
    p.add_argument("--center-probe",action="store_true")
    p.add_argument("--side-comparison",action="store_true")
    p.add_argument("--quick-separation",action="store_true")
    p.add_argument("--ramp-separation",action="store_true")
    p.add_argument("--regrasp",action="store_true")
    p.add_argument("--second-proof",type=Path)
    p.add_argument("--stationary-deck-probe",action="store_true")
    p.add_argument("--natural-support",action="store_true")
    p.add_argument("--preload", type=int, choices=(12,20), default=12)
    p.add_argument("--transfer-proof",type=Path)
    p.add_argument("--hover-proof",type=Path)
    p.add_argument("--seat-proof",type=Path,nargs=2,metavar=("HELD","OFFLINE"))
    p.add_argument("--audit-hover",type=Path)
    p.add_argument("--mirror-survey",action="store_true")
    p.add_argument("--lateral-survey",choices=("left","right"))
    p.add_argument("--centered-rest-survey",action="store_true")
    p.add_argument("--rest-facet",action="store_true")
    p.add_argument("--rest-mirror",action="store_true")
    p.add_argument("--rest-screen",type=Path)
    p.add_argument("--rest-entry",type=Path,nargs=2,metavar=("PLANNER","DRY"))
    p.add_argument("--rest-close",type=Path)
    p.add_argument("--rest-lift",type=Path)
    p.add_argument("--mirror-screen",action="store_true")
    p.add_argument("--lateral-screen",action="store_true")
    p.add_argument("--wheat-aperture",type=Path,nargs=2)
    p.add_argument("--fixture-index",type=int,choices=range(5))
    p.add_argument("--can-planner-screen",type=Path)
    p.add_argument("--tonic-aperture",type=Path)
    p.add_argument("--tonic-sweep-digest")
    p.add_argument("--tonic-open-digest")
    p.add_argument("--tonic-changed-rays",action="store_true")
    p.add_argument("--tonic-close",action="store_true")
    p.add_argument("--counter", action="store_true")
    p.add_argument("--delayed", action="store_true")
    p.add_argument("--outpulse", action="store_true")
    p.add_argument("--trimpulse", action="store_true")
    p.add_argument("--coffee-screen",type=int,choices=range(5))
    p.add_argument("--berry-screen",type=int,choices=range(5))
    p.add_argument("--berry-aperture",action="store_true")
    p.add_argument("--berry-sweep",action="store_true")
    p.add_argument("--long-fixture",type=int,choices=range(5))
    p.add_argument("--berry-open-digest")
    args=p.parse_args()
    if args.berry_open_digest is not None and (not args.berry_sweep or len(args.berry_open_digest)!=64):
        p.error("missing berry sweep evidence")
    if args.berry_sweep and not args.berry_aperture:
        p.error("berry sweep requires aperture verification")
    if args.berry_aperture and args.berry_screen!=0:
        p.error("berry aperture requires fixture zero")
    if args.berry_screen is not None and (not args.can_planner_screen or args.fixture_index is not None
                                          or args.coffee_screen is not None):
        p.error("berry planner only")
    if args.coffee_screen is not None and (not args.can_planner_screen or args.fixture_index is not None):
        p.error("coffee is a separate no-motion screen")
    import os
    if sum((args.counter,args.delayed,args.outpulse,args.trimpulse))>1:
        p.error("independent perturbations only")
    if args.counter or args.delayed or args.outpulse or args.trimpulse:
        from multi_pose_survey import COUPLE_CASES
        if args.fixture_index is None or tuple(args.cases or ())!=COUPLE_CASES:
            p.error("counter needs passive bottle fixtures")
    if args.fixture_index is not None:
        from multi_pose_survey import CASES as fixture_cases,FIXTURES,CAN_CASES,MORE_CANS
        from multi_pose_survey import COUPLE_GROUPS, couple
        if (args.host!="29" or tuple(args.cases or ()) not in (fixture_cases,CAN_CASES,MORE_CANS,*COUPLE_GROUPS) or args.preload!=12
                or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY","CONTACT_POSTHOC_GEOMETRY"))
                or any(v for k,v in vars(args).items() if k not in
                       {"host","root","stations","cases","fixture_index","preload","counter","delayed","outpulse","trimpulse"})):
            p.error("passive disturbance fixtures only")
    if args.wheat_aperture and (args.host!="96" or args.cases!=["WheatBeerCan"]
            or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY","CONTACT_PAD_AUDIT"))
            or any(v for k,v in vars(args).items() if k not in
                   {"host","root","stations","cases","wheat_aperture","preload"})):
        p.error("isolated wheat calibration required")
    passive_screen=args.mirror_screen or args.lateral_screen
    if os.getenv("SIM_REST_CONTINUOUS")=="1" and (
            not args.rest_screen or os.getenv("SIM_REST_LEVEL")!="1" or args.rest_entry):
        raise ValueError("continuous rest IK requires passive level-jaw screen")
    if os.getenv("SIM_REST_LEVEL")=="1" and (not args.rest_screen or os.getenv("SIM_REST_BALANCE")=="1"):
        p.error("level jaw poses require an independent dry rest screen")
    if os.getenv("SIM_REST_BALANCE")=="1" and not args.rest_screen:
        p.error("balanced side poses require the dry rest screen")
    if args.rest_close and not args.rest_entry:
        p.error("missing rest approach")
    if args.rest_lift and not args.rest_close:
        p.error("missing rest closure")
    if args.rest_entry and (not args.cases or len(args.cases)!=1 or (args.preload!=12 and not args.rest_lift)
            or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY","SIM_SHAPE_WRIST"))
            or any(v for k,v in vars(args).items() if k not in
                   {"host","root","stations","cases","rest_entry","rest_close","rest_lift","preload"})):
        p.error("isolated rest approach required")
    if bool(args.rest_screen)!=(os.getenv("SIM_CENTERED_REST_GEOMETRY")=="1"):
        p.error("centered candidates are restricted to the dry rest screen")
    if args.rest_screen and (not args.centered_rest_survey or not args.rest_facet
            or any(os.getenv(k)!="1" for k in ("SIM_SHAPE_PROPOSALS","SIM_RECOVERED_TEMPLATES_ONLY",
                                               "CONTACT_TIP_AUDIT","CONTACT_LANE_FIT"))):
        p.error("centered screen requires passive facet fixture and full transfer checks")
    if (args.rest_facet or args.rest_mirror) and not args.centered_rest_survey:
        p.error("side facet initialization requires the passive survey")
    if args.centered_rest_survey and (
            not args.cases or args.preload!=12
            or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY"))
            or any(v for k,v in vars(args).items() if k not in
                   {"host","root","stations","cases","centered_rest_survey","rest_screen","rest_facet","rest_mirror","preload"})):
        p.error("centered rest is a passive full-shelf fixture only")
    if os.environ.get("SIM_CAN_VERTICAL")=="1" and (
            not args.mirror_screen or os.environ.get("SIM_CENTROID_BANDS")!="1"):
        p.error("vertical can approach requires passive centroid screening")
    if os.environ.get("SIM_CENTROID_BANDS")=="1" and (
            not passive_screen or os.environ.get("SIM_BALANCE_SCREEN")!="1"
            or os.environ.get("SIM_SHAPE_PROPOSALS")!="1"):
        p.error("centroid bands require passive shape balance screening")
    if os.environ.get("SIM_SPLIT_EXIT")=="1" and (not args.lateral_screen or os.environ.get("SIM_TALL_SCREEN")!="1"):
        p.error("split exit requires passive lateral tall screen")
    if os.environ.get("SIM_AXIAL_TURN")=="1" and (not args.lateral_screen or
            os.environ.get("SIM_JOINT_RESERVE")!="1" or os.environ.get("SIM_SPLIT_EXIT")!="1"):
        p.error("axial turn requires the isolated tall joint-reserve screen")
    if os.environ.get("SIM_JOINT_RESERVE")=="1" and (
            not args.lateral_screen or os.environ.get("SIM_BALANCE_LOCAL_IK")!="1"):
        raise SystemExit("joint reserve only for passive lateral IK comparison")
    if os.environ.get("SIM_RAISED_TURN")=="1" and (
            not args.lateral_screen or os.environ.get("SIM_BALANCE_LOCAL_IK")!="1"
            or os.environ.get("SIM_SPLIT_EXIT")!="1"):
        raise ValueError("raised turn requires split lateral local IK screen")
    if os.environ.get("SIM_NECK_REVERSE")=="1" and (
            not args.lateral_screen or os.environ.get("SIM_BALANCE_LOCAL_IK")!="1"
            or os.environ.get("SIM_NECK_60_SCREEN")=="1"):
        raise ValueError("reverse neck screen requires separate lateral local IK comparison")
    if os.environ.get("SIM_BALANCE_LOCAL_IK")=="1" and (
            not args.lateral_screen or os.environ.get("SIM_BALANCE_SCREEN")!="1"):
        raise ValueError("local IK comparison requires passive lateral balance screen")
    if os.environ.get("SIM_NECK_60_SCREEN")=="1" and (
            not args.lateral_screen or os.environ.get("SIM_BALANCE_SCREEN")!="1"):
        raise ValueError("neck angle comparison requires passive lateral balance screen")
    if os.environ.get("SIM_BALANCE_SCREEN")=="1" and (
            not passive_screen or os.environ.get("SIM_INNER_PAD_SCREEN")!="1"):
        raise ValueError("balance ranking requires passive inner pad screen")
    if os.environ.get("SIM_INNER_PAD_SCREEN")=="1" and not passive_screen:
        p.error("new pad geometry requires an isolated mirror screen")
    if any(os.environ.get(k)=="1" for k in ("SIM_TALL_SCREEN","SIM_MIRROR_YAW_SCREEN")) and (
            not passive_screen or not args.cases or not set(args.cases)<={"cola","MonsterEnergyDrink","GenericRedWineBottle"}
            or os.environ.get("SIM_INNER_PAD_SCREEN")!="1"):
        p.error("new return geometry requires a passive tall object screen")
    if passive_screen:
        allowed={"GenericRedWineBottle"} if args.lateral_screen else {
            "cola","CherrySodaCan","MonsterEnergyDrink","BlackCoffeeCan","MilkCoffeeCan"}
        flag="lateral_screen" if args.lateral_screen else "mirror_screen"
        if (not args.screen_planner or not args.cases or args.preload!=12
                or not set(args.cases)<=allowed
                or any(os.getenv(k)!="1" for k in ("SIM_SHAPE_PROPOSALS","CONTACT_TIP_AUDIT",
                                                     "CONTACT_RECOVERY","CONTACT_SURFACE"))
                or any(v for k,v in vars(args).items() if k not in
                       {"host","root","stations","cases",flag,"screen_planner","preload"})):
            p.error("mirror screen needs reviewed cases, collision checks and no execution proofs")
    if args.lateral_survey and (not args.cases or args.preload!=12
            or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY"))
            or any(v for k,v in vars(args).items() if k not in
                   {"host","root","stations","cases","lateral_survey","preload"})):
        p.error("lateral survey requires passive full collision observation only")
    if args.mirror_survey and (not args.cases or args.preload!=12 or any(
            v for k,v in vars(args).items()
            if k not in {"host","root","stations","cases","mirror_survey","preload"})):
        p.error("mirror survey is observation-only; no motion or planning inputs")
    if args.first_touch_proof and (not args.empty_shoulder or not args.cases or len(args.cases)!=1
                                  or (args.host,args.cases[0]) not in EMPTY_TOUCH_RECEIPTS):
        p.error("first contact requires a reviewed station-specific empty replay")
    if args.empty_shoulder and args.arm_geometry:
        p.error("choose either preview or empty replay")
    if (args.arm_geometry or args.empty_shoulder) and (not args.screen_planner or not args.cases or any(
            value for name,value in vars(args).items() if name not in
            {"host","root","stations","screen_planner","cases","arm_geometry","preload","empty_shoulder",
             "first_touch_proof"})):
        p.error("stationary geometry screen cannot use a recovery or execution proof")
    if args.contact_hover and not args.contact_upright:
        p.error("hover requires upright receipt")
    if args.contact_upright and not args.contact_lift:
        p.error("upright reference requires a contact lift")
    if args.contact_lift and not args.grip_proof:
        p.error("contact lift requires a verified grip")
    second=None
    if args.second_proof:
        import hashlib
        raw_second=args.second_proof.read_bytes()
        expected={"96":"06ecd9fb9caa8f5a6fd6315dfcf9436e2668e52bd41a8461507d0543ea70e698",
                  "29":"6284badcebc53c906dbd73de0467e87cc7e2a90915acc8656c2b9e8f99cf8c60"}
        if not args.regrasp or hashlib.sha256(raw_second).hexdigest()!=expected[args.host]:
            p.error("second lift requires reviewed stationary closure")
        second=json.loads(raw_second)["trials"][0]["active_view"]["second_grasp"]
    if args.transfer_proof:
        import hashlib
        raw=args.transfer_proof.read_bytes()
        receipts={"29":"273d9e4a4a5e6aba861386d1d5a3dbe77a65c9112ed8a0e15e261a017190015b",
                  "96":"30a8040437f362f40709fec547dde0559745e8e831add978475a59b1ce436a14"}
        if second is None or hashlib.sha256(raw).hexdigest()!=receipts[args.host]:
            p.error("transfer needs the reviewed host lift")
        second["reviewed_path"]=json.loads(raw)["trials"][0]["active_view"]["second_grasp"]["transfer"]
    if args.hover_proof:
        import hashlib
        raw=args.hover_proof.read_bytes()
        expected={"29":"27cf45a119ee474d3856beee47b4099c67d09139c30ed43d32694ab4f60794bb",
                  "96":"0c1063003d83ff81f3cd594438cff9b45d7d1def84431c294dec043140c5e430"}
        if not args.transfer_proof or hashlib.sha256(raw).hexdigest()!=expected[args.host]:
            p.error("descent requires this station's reviewed held return")
        witness=json.loads(raw)["trials"][0]["active_view"]
        if witness.get("status")!="held_hover_verified":
            p.error("unconfirmed prior hover")
        second["prior_hover"]=witness["second_grasp"]["legs"][-1]["vision"]["pose"]
        second["hover_sha256"]=expected[args.host]
        second["seat_asset"]=args.root/"shelf_recovery_assets_v01/shelf/scene/bottles"/(
            ("ColaZeroCan" if args.host=="29" else "WheatBeerCan")+".glb")
    if args.seat_proof:
        import hashlib
        if (not args.hover_proof or not args.side_comparison or not args.open_proof
                or args.audit_hover or args.quick_separation):
            p.error("grounded release needs the frozen side-grasp and hover chain")
        approved={
            "29":("f2c5554fcabacb001bcdc22aaa6ecc7621141d2a45727731a4bfb9e7fc8480bd",
                  "739ad8305cd48aa018380906133afe60b747f4e52c50a3a42b7487d18153e4f9"),
            "96":("aa8cce7b4e2f5fbf71e57adf232557ff79ab4526799fa7adb96d90b65c741523",
                  "f89c9ab3629a391f3e455627132861f9b35095d194afd7a2172c38ef19acc12b")}[args.host]
        pair=[f.read_bytes() for f in args.seat_proof]
        if tuple(hashlib.sha256(b).hexdigest() for b in pair)!=approved:
            p.error("unexpected support or opening archive")
        held,offline=[json.loads(b)["trials"][0]["active_view"] for b in pair]
        lower=held["second_grasp"]["landing_trial"]
        screen=offline["screen"]["joint"]
        if (offline["sha"]!=approved[0] or offline["arm_commands"]!=0 or
                lower["hover_sha256"]!=second["hover_sha256"] or
                lower["status"]!="held_at_deck_contact" or lower["descent"]["support_ticks"]<40 or
                not offline["pad_observation"]["wrist_candidate"] or not screen["checks"][-1]["clear"]
                or screen["height"]["status"]!="three_view_height_supported"
                or screen["release"]["status"]!="grounded_release_geometry_checked"):
            p.error("incomplete support or visibility witness")
        leg=lower["live_landing"]["attempts"][-1]["retreat_candidates"][-1]
        second["seat_witness"]=dict(sha256=approved[1],held_sha256=approved[0],
            hover_sha256=second["hover_sha256"],observed=offline["pad_observation"]["pose"],
            lateral_m=leg["lateral_m"])
    if args.regrasp and not args.ramp_separation:
        p.error("second closure requires host-specific ramp trial")
    if ((args.quick_separation or args.ramp_separation) and not args.side_comparison
            or args.quick_separation and args.ramp_separation):
        p.error("separation profile only available in side comparison")
    selected = {key for key in CASES if key.endswith("Can")== (args.host=="96")}
    if args.cases:
        selected = set(args.cases)
        if len(selected) != len(args.cases):
            p.error("duplicate diagnostic case")
        print("diagnostic subset", sorted(selected))
    out = Path.cwd()/"vision"
    if args.side_comparison and (selected!={("ColaZeroCan" if args.host=="29" else "WheatBeerCan")}
            or not args.center_probe or not args.grip_proof or args.stationary_deck_probe
            or args.natural_support or args.preload!=12):
        p.error("side comparison requires the reviewed host-specific can trial")
    station = STATION29 if args.host=="29" else STATION96
    event = partial(disturb,direction=(-1. if args.mirror_survey or args.mirror_screen else 1.,.08),scale=1.)
    if args.lateral_survey or args.lateral_screen:
        event=partial(disturb,direction=(-1. if args.lateral_screen or args.lateral_survey=="left" else 1.,0.),scale=1.)
    if args.centered_rest_survey:
        event=partial(centered_rest_fixture,facet=args.rest_facet,mirror=args.rest_mirror)
    if args.fixture_index is not None:
        dx,sign,inward=FIXTURES[args.fixture_index]
        event=partial(disturb,direction=(sign,inward),scale=1.)
        if tuple(args.cases) in COUPLE_GROUPS:
            event=partial(couple,direction=(sign,inward),counter=args.counter)
        if args.delayed or args.outpulse or args.trimpulse:
            from multi_pose_survey import delayed
            event=partial(delayed,direction=(sign,inward),outward=args.outpulse,trim=args.trimpulse)
        event.fixture_index=args.fixture_index
        event.dx_m=dx*.001
    event.rear_gap3=True
    scan=observe
    if args.long_fixture is not None:
        from multi_pose_survey import COUPLE_CASES,FIXTURES,delayed
        from long_planner_batch import CAL76
        from can_planner_screen import scan as long_check
        long_cases=COUPLE_CASES
        focus=None
        if os.getenv('SIM_LONG_ENTRY') in ('sakeMid','sakeDepth','sakeTransition'):
            from sake_plan import CASES as sake_indices,verify
            if args.long_fixture not in sake_indices or os.getenv('SIM_PEAR_APERTURE') or os.getenv('SIM_LONG_BAND_MM')!='60':
                p.error('isolated sake planner only')
            (angle,setback),_=verify(args.root/'audits/recovery_v02',os.environ['SIM_SAKE_PROOF'],
                                     deeper=os.environ['SIM_LONG_ENTRY']=='sakeDepth',
                                     transition=os.environ['SIM_LONG_ENTRY']=='sakeTransition')
            os.environ['SIM_SAKE_SELECTED']=f'{angle}:{setback}'
            focus='SakeBottle'
        if os.getenv('SIM_LONG_ENTRY')=='pearBand76':
            if args.long_fixture not in (0,1):
                p.error('76 mm paired pear planner only')
            from pear_plan import verify_band76
            verify_band76(args.root/'audits/recovery_v02')
            focus='PearCiderBottle'
        if os.getenv('SIM_LONG_ENTRY') in CAL76:
            if args.long_fixture!=0 or os.getenv('CONTACT_PAD_AUDIT')!='1' or os.getenv('CONTACT_POSTHOC_GEOMETRY')!='1':
                p.error('isolated 76 mm stationary calibration only')
            from pear_plan import calibrate76 as long_check
            focus='PearCiderBottle'
        if os.getenv('SIM_LONG_ENTRY')=='pearBand75':
            if args.long_fixture not in (0,1) or 'SIM_PEAR_APERTURE' in os.environ or os.getenv('SIM_LONG_BAND_MM')!='75':
                p.error('75 mm pear planner only')
            from pear_plan import verify_band75
            verify_band75(args.root/'audits/recovery_v02')
            focus='PearCiderBottle'
            if 'SIM_PEAR75_STAGE' in os.environ:
                if args.long_fixture!=0 or any(k.startswith('SIM_PEAR_') or k=='SIM_STATIONARY_SWEEP' for k in os.environ):
                    p.error('isolated 75 mm calibration only')
                from pear75 import calibrate as long_check
        if os.getenv('SIM_LONG_ENTRY') in ('pear2475','pear2300'):
            if args.long_fixture not in (0,1) or os.getenv('SIM_PEAR_APERTURE','1')!='1' or os.getenv('SIM_LONG_BAND_MM')!='60':
                p.error('expected isolated pear planner')
            from pear_plan import verify
            verify(args.root/'audits/recovery_v02')
            focus='PearCiderBottle'
        if os.getenv('SIM_PEAR_APERTURE')=='1':
            if args.long_fixture!=0 or os.getenv('SIM_LONG_ENTRY') not in ('split565','pear2300') or os.getenv('SIM_LONG_BAND_MM')!='60':
                p.error('expected fixed pear reference')
            from long_stationary import calibrate as long_check
            focus='PearCiderBottle'
        if (args.host!='29' or tuple(args.cases)!=long_cases or args.preload!=12
                or not args.can_planner_screen or args.fixture_index is not None
                or any(os.getenv(k)!='1' for k in ('CONTACT_SURFACE','CONTACT_RECOVERY','CONTACT_SECTIONS'))
                or any(v for k,v in vars(args).items() if k not in
                       {'host','root','stations','cases','can_planner_screen','preload','long_fixture'})):
            p.error('isolated long fixture only')
        dx,sign,inward=FIXTURES[args.long_fixture]
        event=partial(delayed,direction=(sign,inward),outward=False,trim=True)
        event.fixture_index=args.long_fixture
        event.dx_m=dx*.001
        event.rear_gap3=True
        scan=partial(long_check,root=args.root,planner=args.can_planner_screen,long_fixture=args.long_fixture)
        if focus:
            # Preserve the archived scene reset order; only the selected trial invokes the planner.
            planner_scan=scan
            def scan(hold,shelf,target,before,settled,nominal,search,model,out):
                inputs=(hold,shelf,target,before,settled,nominal,search,model,out)
                if out.name==focus+'_tip':
                    return planner_scan(*inputs)
                return observe(*inputs)
        scan.require_clear_fall=True
    if args.tonic_close and not args.tonic_changed_rays:
        p.error("missing changed-surface approach")
    if args.tonic_changed_rays and not args.tonic_open_digest:
        p.error("changed rays require the open approach proof")
    if args.tonic_open_digest is not None and (not args.tonic_sweep_digest or len(args.tonic_open_digest)!=64):
        p.error("missing tonic sweep proof")
    if args.tonic_sweep_digest is not None and not args.tonic_aperture:
        p.error("missing tonic planner")
    if args.tonic_aperture:
        if (args.host!="29" or args.cases!=["TonicWaterCan"] or args.preload!=12
                or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY","CONTACT_SECTIONS","CONTACT_PAD_AUDIT"))
                or any(v for k,v in vars(args).items() if k not in
                       {"host","root","stations","cases","tonic_aperture","tonic_sweep_digest","tonic_open_digest","tonic_changed_rays","tonic_close","preload"})):
            p.error("isolated stationary tonic aperture only")
        from tonic_aperture import calibrate
        scan=partial(calibrate,root=args.root,planner=args.tonic_aperture,sweep_digest=args.tonic_sweep_digest,
                     open_digest=args.tonic_open_digest,changed=args.tonic_changed_rays,close=args.tonic_close)
        scan.require_clear_fall=True
    if args.can_planner_screen and args.long_fixture is None:
        coffee=args.coffee_screen
        berry=args.berry_screen
        sku="BerryEnergyCan" if berry is not None else "BlackCoffeeCan" if coffee is not None else "TonicWaterCan"
        if (args.host!="29" or args.cases!=[sku] or args.preload!=12
                or any(os.getenv(k)!="1" for k in ("CONTACT_SURFACE","CONTACT_RECOVERY","CONTACT_SECTIONS"))
                or any(v for k,v in vars(args).items() if k not in
                       {"host","root","stations","cases","can_planner_screen","preload","coffee_screen","berry_screen","berry_aperture","berry_sweep","berry_open_digest"})):
            p.error("isolated full-shelf can screen only")
        from can_planner_screen import scan as can_check
        if args.berry_aperture:
            from berry_batch import calibrate as can_check
        if coffee is not None or berry is not None:
            from multi_pose_survey import FIXTURES,couple
            if berry is not None:
                from multi_pose_survey import CAN_COUPLE
                selected=set(CAN_COUPLE)
            idx=berry if berry is not None else coffee
            dx,sign,inward=FIXTURES[idx]
            event=(partial(couple,direction=(sign,inward)) if berry is not None
                   else partial(disturb,direction=(sign,inward),scale=1.))
            event.fixture_index=idx
            event.dx_m=dx*.001
            event.rear_gap3=True
        scan=partial(can_check,root=args.root,planner=args.can_planner_screen,coffee=coffee,berry=berry)
        if args.berry_sweep:
            scan.keywords['sweep']=True
            scan.keywords['open_digest']=args.berry_open_digest
        scan.require_clear_fall=True
    if args.screen_planner:
        from fallen_transfer import screen_pose
        scan=partial(screen_pose,planner=args.screen_planner,check_instance_pixels=passive_screen,
                     published=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
        if not args.open_proof:
            import os
            scan.shape_screen_only=os.environ.get("SIM_SHAPE_PROPOSALS")=="1"
    if args.open_proof:
        import hashlib
        from full_shelf_recipe_close96 import run_close
        raw=args.open_proof.read_bytes()
        path_digest=hashlib.sha256(raw).hexdigest()
        receipts={
            "c7ee83417c99f7508b090207a5261b81a29eff1eee359c2b15ecad7d07f7d524": ("972b138dae53f89f1dff3d7baf9e10e7154f5a9f4016dfec2df48295f8e896ba","a67bfab7fc24d257cec27cdf1ec567210702e9e458432632120eaf602c273b74"),
            "cc16a42b4bb398336e0be6f96bb2aec55cfc874ed096775917785d51713554ab": ("a723de283ee7a8de9b166c7306f9fdf8052094c343724112f8caa92ae0ae3d0d","e8080cf5ecf621d41adf0973818203ff9913936c8c48d0ec9cd8257b1c76f1b4"),
            "42e892e1fb404130eee53ed821aad4fcc5a7cee51f30696bf3714801a0b3edb7": ("acfc55b6eb7dcd55a22b328c3c14f9b2acf1dceec6c4a7b28b28955059e7cdb2",None),
            "105e7d8bf29e7254e92c39794260225c5f9ddeba9926526fd09a15ef605be38f":
            ("85327468aa313045a5dbaf9116b349ae29a1757e645cf0bfd860d2cbae2692c9",
             "61200293764bf5d6dbad0352b55f0d54e21b5fd2381e64de9e4a63ea7da80f01"),
            "074f910fbd3b58b442fa592a3c407e76122938dbffb3acfd8705c49ce5f9109b": ("d4b350f36bc25e121b6bf3936754654bcce0941f903699a08e969f3fc202f5bb","e7509ae6bd8eda577b8ad49a388b237d33b00346a4201111e14b79d8f9b2d8c1"),
            "fd77b94c453b85b5b6a2711522ce4f194b9888340eb647efe3146a8835c2b66a": (None,None),
            "7a7a7735057679e9500e1b9018feef81b6626facd1fdcd0ca83b0b636367f977": ("41d342e1d9f0f4d72e0cc4737bf71e10284d91ef7f9a7446dd768e9b82fa9df9","6c7446e7d6c2312dc85d44929236dc04ef054b463a6cf20ac83958198c222b4b"),
        }
        # Only admit dry trajectories inspected for this station and SKU.
        lane_plans={
            "8f6e12cf3aa6098e5a19a730d72e1de653a50170e54e5bb26f3eae2b90ab0231": ("29","SpringWater"),
            "2e681ebb9acdda56c96a91b9ebcc9b9e648bc16374e596d7bcf2dcc831cd6201": ("96","SpringWater"),
            "90010f0997758dde07130a5509f59cee393e1ad065a3a186b9750ac75941168f": ("29","SpringWater"),
        }
        receipts["8f6e12cf3aa6098e5a19a730d72e1de653a50170e54e5bb26f3eae2b90ab0231"]=("89b1ed0107af6d1ebfac5b2fc0c0c877f11740e24d827933c08ef6cc6b5f89b9","b673a03ccf27c17a78841fa458502501bd9bc004635b28a8f125804104b5cd89")
        receipts["2e681ebb9acdda56c96a91b9ebcc9b9e648bc16374e596d7bcf2dcc831cd6201"]=("ee8e69983a4f2681787825823324f4b1c8f8f6993a3f0626c4d9ffab0071f1f5","b7e23b34bd2dc2a381e57be253496c2bf9cf22d3fda21c9c34c17166b8d86371")
        receipts["90010f0997758dde07130a5509f59cee393e1ad065a3a186b9750ac75941168f"]=(
            "d6379cd7d811a1e68bb17b5fed10ca1ef11ba83e0a96b2e9e5a06afa4437406f",
            "1636fba727241efc53100a6f18f0f3dda6b1a8911288f0e1db143278ac0a44df")
        compound_plans={
            "347e531c1468cccdd7b59043831e3f719cbaca26d53f5becbbf6020318097fa8":("29","BlackCoffeeCan"),
            "1160d375d80e0b421384898d08cc76d75861d242d1619e552c206987224042cc":("96","TonicWaterCan"),
        }
        if path_digest in compound_plans:
            import os
            if not all(os.environ.get(k)=="1" for k in
                       ("CONTACT_SECTIONS","CONTACT_PROFILE","CONTACT_SURFACE","CONTACT_LOCAL_RETURN")):
                p.error("compound route requires matching geometry and dual audit")
            entries={"29":"7eef0824ea704f562761d791749ae870845a7f376e909aa9142322bce8307500",
                     "96":"470ceba012d4b54ed575cb088cd91ae8727da516ea3d85e61389564e6fa26c1a"}
            grips={"29":"ac199249fddf3afc3042094347137ff03418a9149b5787a6e5ad690a63cff356","96":"f697517bae5549d6332095fd6c4aad5137aee49a72656461d67d249b7a8af565"}
            receipts[path_digest]=(entries.get(args.host),grips.get(args.host))
            lane_plans[path_digest]=compound_plans[path_digest]
        from shape_skill import SHAPE_TRIALS as entry_cases, ENCODER_LIFTS
        loaded_replay = path_digest in ENCODER_LIFTS and bool(args.contact_lift)
        if loaded_replay and (not os.environ.get("SIM_ENCODER_LOAD_REPLAY")
                or args.preload!=(12 if args.host=="29" else 20)
                or (args.host=="29" and os.environ.get("SIM_AXIAL_WITNESS")!="1")):
            p.error("shape carry needs the reviewed load and vision configuration")
        if path_digest in entry_cases:
            import os
            reviewed = entry_cases[path_digest]
            host, product = reviewed.host, reviewed.sku
            if (args.host != host or selected != {product} or
                    args.audit_hover or args.natural_support or args.arm_geometry or args.empty_shoulder
                    or args.stationary_deck_probe
                    or (args.contact_hover and (path_digest not in SHAPE_HOVER_RECEIPTS
                                                or os.environ.get("CONTACT_ENCODER_UNLOAD")!="1"))
                    or not all(os.environ.get(k) == "1" for k in
                        ("CONTACT_RECOVERY","CONTACT_SECTIONS","CONTACT_PROFILE","CONTACT_SURFACE",
                         "CONTACT_LOCAL_RETURN","SIM_SHAPE_TRIAL"))):
                p.error("shape trial requires isolated simulation entry only")
            lane_plans[path_digest] = (host, product)
            receipts[path_digest] = (reviewed.entry, reviewed.grip)
        station_case={
            "c7ee83417c99f7508b090207a5261b81a29eff1eee359c2b15ecad7d07f7d524": ("96",{"WheatBeerCan"}),
            "cc16a42b4bb398336e0be6f96bb2aec55cfc874ed096775917785d51713554ab": ("29",{"YogurtDrinkBottle"}),
            "42e892e1fb404130eee53ed821aad4fcc5a7cee51f30696bf3714801a0b3edb7": ("96",{"WheatBeerCan"}),
            "fd77b94c453b85b5b6a2711522ce4f194b9888340eb647efe3146a8835c2b66a": ("96",{"BlackCoffeeCan"}),
            "7a7a7735057679e9500e1b9018feef81b6626facd1fdcd0ca83b0b636367f977": ("96",{"WheatBeerCan"}),
        }.get(path_digest,("29",{"ColaZeroCan"}))
        if path_digest in lane_plans:
            host,sku=lane_plans[path_digest]
            station_case=(host,{sku})
        if (args.host,selected)!=station_case or not args.screen_planner or path_digest not in receipts:
            p.error("trajectory does not match the reviewed host and product")
        proof=json.loads(raw)
        recipe=dict(proof["checked_recipe"],radial_rays=path_digest=="074f910fbd3b58b442fa592a3c407e76122938dbffb3acfd8705c49ce5f9109b")
        candidate=proof["candidates"][recipe["candidate_index"]]
        if path_digest in entry_cases:
            if reviewed.mirror_sweep:
                from shape_skill import mirror_entry_direction
                direction=mirror_entry_direction(reviewed,recipe,args.open_proof.with_name("tip_sweep.json").read_bytes())
                event=partial(disturb,direction=direction,scale=1.)
                event.rear_gap3=True
                if os.environ.get("SIM_SHAPE_WRIST")!="1":
                    p.error("mirror entry requires live wrist confirmation")
                # Match the exact radial depth projection used at approach checkpoints.
                recipe["radial_rays"]=True
            recipe["sim_preopen_m"] = min(candidate["carry_preview"]["start_closed_jaws_m"]) + .005
            recipe["shape_wrist_check"] = os.environ.get("SIM_SHAPE_WRIST") == "1"
            if os.environ.get("SIM_AXIAL_WITNESS")=="1":
                if (path_digest not in {"e379d1b74122c2b70ca5072eeba8ae308466f8b0467cba6f9425f84ea25c080d",
                                        "d76b9a4518d202926a398c117b37e0626f668b7da3e41f25441f5b0d5c60be7a"}
                        or (args.contact_lift and not loaded_replay) or not recipe["shape_wrist_check"]):
                    p.error("axial witness is limited to the reviewed approach, grip and trial lift")
                recipe["sim_axial_witness"]=True
            if path_digest == "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4" and recipe["shape_wrist_check"]:
                recipe["radial_rays"] = True
            if product in ("GrapefruitSodaCan","MilkCoffeeCan","AppleJuicePET") and args.entry_proof and not recipe["shape_wrist_check"]:
                p.error("live wrist confirmation required")
        if path_digest in compound_plans and selected=={"BlackCoffeeCan"}:
            recipe["radial_rays"]=True
        if path_digest in lane_plans or path_digest in ("cc16a42b4bb398336e0be6f96bb2aec55cfc874ed096775917785d51713554ab",
                           "c7ee83417c99f7508b090207a5261b81a29eff1eee359c2b15ecad7d07f7d524"):
            import os
            inward_load=(path_digest in {"8f6e12cf3aa6098e5a19a730d72e1de653a50170e54e5bb26f3eae2b90ab0231",
                                         "2e681ebb9acdda56c96a91b9ebcc9b9e648bc16374e596d7bcf2dcc831cd6201"}
                         and args.grip_proof and not args.contact_lift and args.preload==20
                         and os.environ.get("CONTACT_PLANE_FULL")=="1")
            apple_load=(path_digest=="31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4"
                        and args.entry_proof and args.grip_proof
                        and (not args.contact_lift or os.environ.get("SIM_THIRD_LIFT_NODE")=="1")
                        and args.preload==20 and recipe.get("shape_wrist_check"))
            wine_pilot=(path_digest in {"65a5dc5e50130666305eb271d608d322e196f0369777e44e8e43acf954229a3b",
                                        "e80cc06c8ed0d9481a4660529db8b05ec293d536e4352881dd065f74f82786e0",
                                        "d39d8c3e9400c0b356a96b2e35805ff23631b21e02e29a3854ca75acafc31028",
                                        "e379d1b74122c2b70ca5072eeba8ae308466f8b0467cba6f9425f84ea25c080d"}
                        and args.entry_proof and args.grip_proof and (not args.contact_lift or loaded_replay)
                        and args.preload==20 and recipe.get("shape_wrist_check")
                        and os.environ.get("SIM_THIRD_LIFT_NODE")!="1")
            if os.environ.get("CONTACT_RECOVERY")!="1" or args.center_probe or (args.preload!=12 and not (inward_load or apple_load or wine_pilot)):
                p.error("requires the isolated contact trial")
            recipe["fine_contact_sweep"]=True
        if args.contact_lift:
            raw_lift=args.contact_lift.read_bytes()
            digest_lift=hashlib.sha256(raw_lift).hexdigest()
            expected_lift = {"29":"50543a895a3a7cdab0ba6f8bce4a47316e8c9ca285247144e8bc636d0732d55d",
                             "96":"e3e892d41338db5959eb8b9228b738def9efd62d2fd239d6dddeb8b0d9a5b368"}
            if path_digest in compound_plans:
                expected_lift={"29":"babb2856ba99228e4c1c72a58bb85b6b84f6413241cb523f473644342d8e0d90",
                               "96":"92494f24978355aee67b2ad32faeef2f7946e9925ec2adf16d552b307897ce89"}
            if path_digest in entry_cases:
                shape_lifts={
                    **ENCODER_LIFTS,
                    "ba08608a0c50bedf0c4e77db4f674713049aa1efbde9de983bb63e9949bb6a81":"8020d3c56f8559af255995d229d566a8efdd1a913a5fa51a022a620d04a82d60",
                    "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4":"d3be60f84aa4e2e3d38b11587d110718df97365a29708d291c5de36533b2b4b0",
                    "b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688":"5e249e3c421d12e49735bc351ced2738bcc24aee75207900a7f4696b5d5dfec1",
                    "4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c":"c137abf6fbc895d9581bf0ece4308e776f094bcaeb614ebaca198113326ea50f",
                    "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187":"aa7164d2e8f9354fc38aec10d05a5d788d6c2db35b10200c77353a6a6bb986b0",
                }
                if path_digest not in shape_lifts:
                    p.error("no shape lift reviewed for this trajectory")
                expected_lift={host:shape_lifts[path_digest]}
                if not args.entry_proof or not args.grip_proof:
                    p.error("missing shape trial proof")
            if not recipe.get("fine_contact_sweep") or digest_lift!=expected_lift.get(args.host):
                p.error("unverified contact lift")
            prior_lift=json.loads(raw_lift)["trials"][0]["active_view"]
            if path_digest in entry_cases and not clean_contact_history(prior_lift):
                p.error("collision in shape lift evidence")
            if (prior_lift["status"]!="trial_lift_verified" or prior_lift["trajectory_sha256"]!=path_digest
                    or prior_lift["stationary_proof"]!=receipts[path_digest][1]):
                p.error("different approach or grip for contact lift")
            recipe.update(contact_lift=digest_lift,contact_plan_sha=path_digest)
            if path_digest in compound_plans:
                if not args.grip_proof or not args.entry_proof:
                    p.error("compound lift requires the verified entry and closure")
                recipe["compound_transfer"]=True
            if args.contact_upright:
                raw_turn=args.contact_upright.read_bytes()
                turn_sha=hashlib.sha256(raw_turn).hexdigest()
                turns={"29":"6885aefe3fa89422721085a3c4fc941a753fc43ddfb7a9c17baea9d860cc6dff",
                       "96":"a172cd925612d8bf7efda569f3728c4db8e0c7a76b3f8f604f9e78ef04b4b814"}
                if path_digest in compound_plans:
                    turns={"29":"cba229c6588d3e8fdb7387ce1ec1a75b53fd9707f1f2d48d887ebcda591db18e",
                           "96":"373e22d4f083833795f0175bbbcfc681d67b64450eee4967ed249c08b345ec71"}
                if path_digest in entry_cases:
                    shape_turns={
                        "GenericRedWineBottle":("6a99e1b7cc589a84d37424700c537f2c0a84ce24b6e18b706b25e656d258ed89",15,"dry_sweep_checked"),
                        "MonsterEnergyDrink":("1217fce625df182a015ea3088016978a2f8ec61b9f9e9c2de128ce86b393a0fd",12,"dry_sweep_checked"),
                        "CherrySodaCan":("65bb464d5638a50280f95090751c9e255222cef1e9c8c73b25d6d2242a93dc94",6,"blocked"),
                        "AppleJuicePET":("4f69207f0a940d28c988d0e82ca4cb21508e22c0a1e6413a396810fc3d9d83a8",18,"dry_sweep_checked"),
                        "YogurtDrinkBottle":("a2b2c48d439432178eab51333397fb1593571b9820fddfebd92ff9e697f03eb2",14,"dry_sweep_checked"),
                        "GrapefruitSodaCan":("5f36ba0910ae2d7076d65d64c8f3eb6260399d2ee92c92dc9b53278502c30965",17,"blocked"),
                        "MilkCoffeeCan":("bd93faa507de38b738ac9da0f091eb0d46ae115bae603aa17af8f4c33a29a719",8,"blocked"),
                    }
                    if product not in shape_turns:
                        p.error("no reviewed turn for this shape")
                    turn_digest,expected,preview_status=shape_turns[product]
                    if product=="AppleJuicePET" and (not apple_load or not all(
                            os.environ.get(k)=="1" for k in ("SIM_SHAPE_LOAD_TRIM","SIM_OUTWARD_TRIM",
                                                           "SIM_THIRD_LIFT_NODE","SIM_SHAPE_WRIST"))):
                        p.error("apple return requires verified lift and outward clearance")
                    turns={host:turn_digest}
                if turn_sha!=turns[args.host]:
                    p.error("unverified contact turn")
                turn=json.loads(raw_turn)["trials"][0]["active_view"]
                if (turn["status"]!="yogurt_held_upright" or turn["contact_plan_sha"]!=path_digest
                        or turn["yogurt_lift_sha"]!=digest_lift):
                    p.error("contact turn references a different lift or plan")
                recipe["contact_upright"]=turn_sha
                if path_digest in entry_cases:
                    stereo=path_digest=="e80cc06c8ed0d9481a4660529db8b05ec293d536e4352881dd065f74f82786e0"
                    if stereo and (not turn.get("encoder_pilot_verified") or not all(
                            os.environ.get(k)=="1" for k in ("SIM_TURN_STEREO","SIM_LANDING_DETAIL"))):
                        p.error("stereo return requires reviewed loaded turn and native camera")
                    if (not clean_contact_history(turn)
                            or not reviewed_turn_endpoints(turn["retreat"],expected,stereo=stereo)
                            or turn["return_preview"]["status"]!=preview_status):
                        p.error("incomplete upright replay for shape return")
                    if turn.get("encoder_pilot_verified"):
                        final=turn["retreat"][-1]
                        dry=turn["return_preview"]
                        if (not loaded_replay or not os.environ.get("SIM_TURN_RESIDUAL")
                                or dry["status"]!="dry_sweep_checked" or not dry.get("diagnostic_only")
                                or final.get("dwell_ticks")!=20 or not final.get("turn_trim_rad")
                                or not dry["end_deg"]<=8 or not np.linalg.norm(dry["hover_error_m"])<=.005):
                            p.error("calibrated reentry requires a verified dry hover")
                        recipe["turn_reference"]={k:final[k] for k in ("leg","turn_trim_rad")}
                        recipe["turn_reference"]["stereo_required"]=stereo
                        recipe["turn_reference"]["trace"]=[
                            dict(commanded_rad=s["commanded_rad"],measured_rad=s["measured_rad"],
                                 left=dict(force_n=s["left"]["force_n"]),right=dict(force_n=s["right"]["force_n"]))
                            for s in final["trace"][-8:]]
                if path_digest in compound_plans:
                    if (turn["return_preview"]["status"]!="dry_sweep_checked"
                            or not clean_contact_history(turn)):
                        p.error("compound turn requires complete collision-free replay")
                if args.contact_hover:
                    raw_hover=args.contact_hover.read_bytes()
                    digest=hashlib.sha256(raw_hover).hexdigest()
                    hovers={"29":"25c662a8fed9f1f1faf934317c2659ce8b4bd8933cc737ac7624f9c7851d2647",
                            "96":"5070f9070988b1ec23b7a50f868faa134d5a277a89510d1826582e58d7bfd83f"}
                    if path_digest in compound_plans:
                        hovers={"29":"4aaf04c344d1c4bca1d28920e6ac682d363637bfd5da89ad6b8b2bbf0a4814e5",
                                "96":"1257b6f9cbae5a5faba130a59a41979c1ff412d18872d3de22c61a6ea3e39e4d"}
                        # Evidence of reaching hover only. Live triangulation is mandatory.
                        trial=json.loads(raw_hover)["trials"][0]
                        view=trial["active_view"]
                        if ({trial["case"]}!=selected or view["return_sha"]!=turn_sha
                                or view["contact_plan_sha"]!=path_digest
                                or view["return_preview"]["stage"]!="hover"
                                or view["reason"]!="return wrist pose unresolved"
                                or not clean_contact_history(view)):
                            p.error("wrong compound hover evidence")
                    if path_digest in entry_cases:
                        if digest!=SHAPE_HOVER_RECEIPTS.get(path_digest):
                            p.error("shape hover was not independently reviewed")
                        recipe["hover_reference"]=shape_hover_reference(
                            json.loads(raw_hover)["trials"][0],product,path_digest,turn_sha)
                    elif digest!=hovers[args.host]:
                        p.error("unverified contact hover")
                    if path_digest in compound_plans:
                        recipe["hover_reference"]=[
                            dict(commanded_rad=r["commanded_rad"],measured_rad=r["measured_rad"],
                                 left=dict(force_n=r["left"]["force_n"]),right=dict(force_n=r["right"]["force_n"]))
                            for r in view["return_trace"][-8:]]
                    recipe["contact_hover"]=digest
                    recipe["contact_barrel"]=path_digest in compound_plans or selected=={"WheatBeerCan"}
        admission=None
        grip_digest=None
        if args.grip_proof:
            raw_grip=args.grip_proof.read_bytes()
            grip_digest=hashlib.sha256(raw_grip).hexdigest()
            if grip_digest=="a67bfab7fc24d257cec27cdf1ec567210702e9e458432632120eaf602c273b74" and (
                    os.environ.get("CONTACT_PAD_TIGHT")!="1" or os.environ.get("CONTACT_PAD_AUDIT")!="1"):
                p.error("can lift needs matched jaw geometry and contact audit")
            if not args.entry_proof or grip_digest!=receipts[path_digest][1]:
                p.error("unreviewed grip")
            grip=json.loads(raw_grip)["trials"][0]["active_view"]
            if path_digest in entry_cases and not clean_contact_history(grip):
                p.error("collision in shape grip evidence")
            if (grip["held_tail"]!=[True]*8 or grip["status"]!="grasp_confirmed_without_lift"
                    or grip.get("trajectory_sha256",path_digest)!=path_digest
                    or grip["closure_admission"]["entry_sha256"]!=receipts[path_digest][0]):
                p.error("missing stationary grasp")
        if args.entry_proof:
            witness=args.entry_proof.read_bytes()
            digest=hashlib.sha256(witness).hexdigest()
            if digest!=receipts[path_digest][0]:
                p.error("unreviewed entry")
            prior=json.loads(witness)["trials"][0]["active_view"]
            if path_digest in entry_cases and (prior.get("trajectory_sha256") != path_digest
                    or prior["status"] != "open_approach_and_pad_geometry_verified"
                    or not clean_contact_history(prior)):
                p.error("missing verified collision-free shape entry")
            def admission(guard,report):
                from short_bottle_trial96 import compare_water_pads
                if recipe.get("sim_axial_witness"):
                    for view in (prior,report):
                        if ([m["command"] for m in view["visual_checkpoints"]
                             if m["status"]=="visible_target_pose_confirmed"
                             and (m.get("axial_witness",{}).get("confirmed") is True
                                  or m["wrist_profile"]["status"]=="wrist_pose_confirmed_against_offsets")]
                                !=prior["scheduled_visual_checkpoints"]
                                or len(set(prior["scheduled_visual_checkpoints"]))!=2
                                or view["scheduled_visual_checkpoints"]!=prior["scheduled_visual_checkpoints"]
                                or view["close_range_wrist_witness"]["status"]
                                !="wrist_pose_confirmed_against_offsets"):
                            raise Rejected("missing independent axial approach evidence")
                if (guard.shelf_arm_frames is None or report["approach_commands"]!=prior["approach_commands"]
                        or [v["command"] for v in report["visual_checkpoints"]
                            if v["status"]=="visible_target_pose_confirmed" or (
                                recipe.get("shape_wrist_check") and v.get("wrist_profile",{}).get("status")
                                =="wrist_pose_confirmed_against_offsets")]!=prior["scheduled_visual_checkpoints"]
                        or report.get("close_range_wrist_witness",{}).get("status")!="wrist_pose_confirmed_against_offsets"):
                    raise Rejected("missing live approach evidence")
                error=compare_water_pads(prior["preclose_pad_geometry"],report["preclose_pad_geometry"])
                return dict(entry_sha256=digest,max_pad_delta_m=error)
        def scan(*arguments):
            report=run_close(*arguments,recipe=recipe,candidate=candidate,planner=args.screen_planner,
                slowdown=4,verify_occluded=True,trace_contacts=True,approach_only=admission is None,side_fall_entry=True,
                admit_closure=admission,encoder_closure=admission is not None,
                landing_asset=(probe.package_asset(args.root/"shelf_recovery_assets_v01",next(iter(selected)))
                               if recipe.get("contact_hover") else None),
                side_grip_digest=grip_digest,can_preload_n=args.preload,center_probe=args.center_probe,
                stationary_deck_probe=args.stationary_deck_probe,
                side_comparison=args.host if args.side_comparison else False,
                ramp_separation=args.ramp_separation,
                regrasp=args.regrasp,
                second_proof=second,
                quick_separation=args.quick_separation,
                shelf_cell_root=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
            return dict(report, trajectory_sha256=path_digest)
        scan.require_clear_fall=path_digest in entry_cases
    if args.audit_hover and args.open_proof:
        raw_exit=args.audit_hover.read_bytes()
        audits={"96":("TonicWaterCan","7e37952d10e2c1981f6a6458bdefca4cad4da17daf84bad42c08fbf1bf19bd2a"),
                "29":("BlackCoffeeCan","78401c19bdc72b0a3de652e787081ad5214bd525b06c2ea3ec3c6d3bec58175b")}
        sku,expected=audits[args.host]
        if (hashlib.sha256(raw_exit).hexdigest()!=expected or selected!={sku} or args.natural_support
                or args.entry_proof or args.grip_proof):
            p.error("unverified offline exit reference")
        archived,=json.loads(raw_exit)["trials"]
        if archived["active_view"]["contact_plan_sha"]!=path_digest:
            p.error("wrong jaw reference")
        scan=partial(archived_retreat,planner=args.screen_planner,archive=archived,
                     jaws=recipe["measured_start_jaws_m"],
                     root=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
    elif args.audit_hover:
        import hashlib
        from supported_center import archived_exit
        raw=args.audit_hover.read_bytes()
        archived=json.loads(raw)["trials"][0]
        if (args.open_proof or args.natural_support or not args.screen_planner or
                selected!={archived["case"]} or
                archived["active_view"].get("second_grasp",{}).get("stage") not in ("held_hover","lowering","supported_hold")):
            p.error("isolated hover requires one matched archive")
        scan=partial(archived_exit,archived=archived,sha=hashlib.sha256(raw).hexdigest(),
                     images=args.audit_hover.parent/(archived["case"]+"_tip"),
                     asset=args.root/"shelf_recovery_assets_v01/shelf/scene/bottles"/(archived["case"]+".glb"),
                     planner=args.screen_planner,root=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
    if args.natural_support:
        if args.open_proof or args.center_probe:
            p.error("passive baseline cannot execute an approach")
        scan=deck_baseline
    if args.arm_geometry:
        event,scan=stationary_arm_preview(args.screen_planner,args.root,ring=os.getenv("SIM_ARM_RING")=="1")
    if args.empty_shoulder:
        import os
        import hashlib
        from short_bottle_upright_push import empty_shoulder_replay
        packet=args.empty_shoulder.read_bytes()
        if len(selected)!=1:
            p.error("empty replay requires exactly one reviewed item")
        sku,=selected
        source,digest=shoulder_source(args.host,sku,packet)
        event,_=stationary_arm_preview(args.screen_planner,args.root)
        touch_sha=None
        if args.first_touch_proof:
            raw=args.first_touch_proof.read_bytes()
            touch_sha=hashlib.sha256(raw).hexdigest()
            if touch_sha!=EMPTY_TOUCH_RECEIPTS.get((args.host,sku)):
                p.error("unverified empty approach")
            empty_doc=json.loads(raw)
            empty,=empty_doc["trials"]
            motion=empty["active_view"]
            if (empty_doc["aligned_stations_sha256"]!=station or empty["imposed_disturbance"]
                    or empty["disturbance_source"]!="stationary_preview"
                    or empty["case"]!=sku or empty["slot"]!=source["slot"] or motion["source_sha256"]!=digest
                    or motion["status"]!="upright_empty_approach_and_retreat_verified"
                    or motion["empty_trial"]["empty_sweep_hypotheses"]!=9 or not clean_contact_history(motion)):
                p.error("unmatched empty replay")
        scan=partial(empty_shoulder_replay,planner=args.screen_planner,source=source,digest=digest,
                     assets=args.root/"shelf_recovery_assets_v01",
                     touch_sha=touch_sha,
                     published=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
        if touch_sha and os.environ.get("SIM_SHAPE_PROPOSALS")=="1":
            from fallen_transfer import screen_after_touch,post_touch_open
            callback=post_touch_open if os.getenv("SIM_POST_TOUCH_OPEN")=="1" else screen_after_touch
            scan.after_touch_screen=partial(callback,planner=args.screen_planner,
                                            assets=args.root/"shelf_recovery_assets_v01",
                                            published=scan.keywords["published"])
    if (args.mirror_survey or args.lateral_survey or args.centered_rest_survey) and scan is not observe:
        p.error("survey requires a passive observer")
    if args.rest_screen:
        from fallen_transfer import centered_rest_screen
        scan=partial(centered_rest_screen,planner=args.rest_screen,
                     assets=args.root/"shelf_recovery_assets_v01",
                     published=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work")
        scan.shape_screen_only=True
    if args.rest_entry:
        import trimesh
        from fallen_transfer import rest_entry_recipe,side_depth_profile,registered_scene,REGISTERED_ENTRY_PROOFS
        from full_shelf_recipe_close96 import run_close
        from review_fallen_neighbors import verified_layout
        planner,dry=args.rest_entry
        checked_slot=None
        if args.host=="96" and args.cases==["WheatBeerCan"]:
            from fallen_transfer import wheat_entry
            if args.rest_lift or dry.name!="dry_grasp.json":
                p.error("wheat stationary closure only")
            recipe,candidate,receipts,checked_slot=wheat_entry(dry.parent,station)
            if os.getenv("SIM_WHEAT_LIFT")=="1":
                from audit_wheat_prefix import verify
                ref=verify(dry.resolve().parents[3])
                if not args.rest_close or receipts!=(ref["trajectory_sha256"],ref["sweep_sha256"]):
                    raise ValueError("wrong wheat closure source")
                recipe=dict(recipe,wheat_reference=ref)
        else:
            recipe,candidate,receipts=rest_entry_recipe(args.host,args.cases[0],dry.read_bytes(),
                                                        dry.with_name("tip_sweep.json").read_bytes())
        if REGISTERED_ENTRY_PROOFS.get((args.host,args.cases[0]))==receipts:
            from fallen_transfer import REST_GRIPS
            if args.rest_lift and (args.preload!=12 or receipts[0] not in REST_GRIPS):
                raise ValueError("registered lift not reviewed")
            checked_slot=registered_scene(dry.parent,args.cases[0],station)
        entry=args.rest_close.read_bytes() if args.rest_close else None
        gate=rest_closure_gate(args.host,args.cases[0],receipts,entry,station) if args.rest_close else None
        grip_sha=None
        if args.rest_lift:
            from fallen_transfer import rest_grip_proof
            grip_sha=rest_grip_proof(receipts,entry,args.rest_lift.read_bytes(),station)
        event=partial(centered_rest_fixture,facet=True)
        event.rear_gap3=True
        published=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
        def scan(hold,shelf,target,before,settled,nominal,search,model,out):
            slot,records=verified_layout(published,nominal)
            if checked_slot is not None and tuple(slot)!=checked_slot:
                raise ValueError("registered slot changed")
            sku=records[slot[:2]]
            if sku!=("LitEnergyDrinkClassic" if args.cases[0]=="lit" else args.cases[0]):
                raise ValueError("rest entry slot differs from proof")
            mesh=trimesh.load(probe.package_asset(args.root/"shelf_recovery_assets_v01",sku),force="mesh")
            local=dict(recipe,rest_profile=side_depth_profile(mesh,model),rest_path=receipts[0])
            if os.getenv("SIM_REST_IN_AIR_PROOF"):
                if (args.host!="29" or tuple(slot)!=(3,2,1) or sku!="LitEnergyDrinkClassic"
                        or not grip_sha or not gate or args.preload!=20):
                    raise ValueError("in-air check requires the verified Lit rest station")
                local["rest_scene"] = dict(fixture="synthetic_rest",slot=list(slot),station=station)
            result=run_close(hold,shelf,target,before,settled,nominal,search,model,out,
                             recipe=local,candidate=candidate,planner=planner,slowdown=4,
                             verify_occluded=True,trace_contacts=True,approach_only=gate is None,
                             admit_closure=gate,encoder_closure=gate is not None,side_grip_digest=grip_sha,
                             can_preload_n=args.preload,
                             side_fall_entry=True,shelf_cell_root=published)
            return dict(result,fixture="synthetic_rest",trajectory_sha256=receipts[0],sweep_sha256=receipts[1])
        scan.require_clear_fall=True
    if args.wheat_aperture:
        import hashlib
        import trimesh
        from fallen_transfer import centered_side_estimate,side_depth_profile
        from review_fallen_neighbors import verified_layout
        from shared_exit import SharedExitCheck
        from shelf_arm_frames import ShelfArmFrames,cell_from_verified_shelf
        from full_shelf_recipe_close96 import LiveGuard,as_array
        planner,proof=args.wheat_aperture
        raw=(proof/"dry_grasp.json").read_bytes()
        audit=(proof/"sync_diagnostic.json").read_bytes()
        if (hashlib.sha256(raw).hexdigest()!="c7e9c5cda098e7b195b9ef95ab7e4d29e63c46436619b702f8dacd84d64f55aa"
                or hashlib.sha256(audit).hexdigest()!="b36a8df9f65eb722d56e256149c98a0c2a5356082ce4c03d77443d59bc9a2f1a"):
            raise ValueError("calibration evidence changed")
        dry=json.loads(raw)
        sync=dry["candidates"][9]["sync_probe"]
        if sync["commands"] or sync["motion_authorized"] or sync["status"]!="synchronous_sweep_checked":
            raise ValueError("invalid preview")
        event=partial(centered_rest_fixture,facet=True)
        event.rear_gap3=True
        published=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
        def scan(hold,shelf,target,before,settled,nominal,search,model,out):
            slot,records=verified_layout(published,nominal)
            sku=records[slot[:2]]
            if sku!="WheatBeerCan": raise Rejected("wrong calibration slot")
            mesh=trimesh.load(probe.package_asset(args.root/"shelf_recovery_assets_v01",sku),force="mesh")
            frame=probe.matrix(shelf)
            centered_side_estimate(before,probe.sensor_views(settled,np.linalg.inv(frame)),
                                   nominal,side_depth_profile(mesh,model),with_points=True)
            checker=SharedExitCheck(hold.env,target,frame,planner)
            arm=checker.start[checker.indices].copy()
            if (not np.allclose(arm,dry["arm_seed_measured_rad"],rtol=0,atol=1e-6)
                    or not np.allclose(checker.start[checker.jaws],dry["jaw_seed_measured_m"],rtol=0,atol=1e-6)):
                raise Rejected("calibration seed differs")
            rows=[]
            result=dict(status="incomplete",motion_authorized=False,readback=rows)
            try:
                with LiveGuard(hold,shelf,target) as guard:
                    guard.shelf_arm_frames=ShelfArmFrames(checker,cell_from_verified_shelf(published,nominal))
                    for drive in sync["finger_drives"][:48]:
                        guard.step(arm,float(drive))
                        q=as_array(hold.robot.get_qpos()).reshape(-1)[4:].astype(float)
                        drift=float(np.max(abs(q[checker.indices]-arm)))
                        rows.append(dict(drive=drive,desired_m=.02+.03*drive,
                                         jaws_m=q[checker.jaws].tolist(),drift_rad=drift))
                        if not np.isfinite(q).all() or drift>.004:
                            raise Rejected("stationary arm drift")
                    result.update(status="stationary_readback_only",substeps=guard.guard_substeps)
            finally:
                (out/"calibration.json").write_text(json.dumps(result,allow_nan=False))
            return dict(status=result["status"],motion_authorized=False,samples=len(rows))
        scan.require_clear_fall=True
    if passive_screen and (getattr(scan,"func",None) is not screen_pose
                               or not getattr(scan,"shape_screen_only",False)):
        p.error("mirror screen cannot execute arm motion")
    if args.fixture_index is not None and scan is not observe:
        raise ValueError("fixture survey cannot execute motion")
    if (args.coffee_screen is not None or args.berry_screen is not None) and (getattr(scan,"func",None) is not can_check or not scan.require_clear_fall):
        raise ValueError("coffee screen cannot execute motion")
    from shelf_base_repair import install
    with patch.object(probe,"PREVIEWS",selected),install("recovery",out):
        probe.run(args.root/"shelf_recovery_assets_v01",args.root/"recovery_v01/shelf_calibration.json",
                  out,"cuda:0",use_catalog=True,selected_impulse="tip",scan=scan,
                  published_shelf=args.root/"data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
                  aligned_stations=(args.stations,station),disturbance=event)
    data = json.loads((out/"full_shelf_visual_readback.json").read_text())
    seen = [row["case"] for row in data["trials"]]
    if sorted(seen)!=sorted(selected):
        raise ValueError("incomplete shard")
    print("observed",len(seen),"errors",sum("error" in r for r in data["trials"]))


if __name__=="__main__":
    main()
