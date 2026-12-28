"""Short shelf-supported probe after an independently verified stationary closure."""
import numpy as np
from recovery import Rejected


def compare_support(history, peak, total, vz, host="29"):
    """Isolated side-rest simulation only. Never credit a fresh impact."""
    # No-hand baselines from vectorCan29 and vectorCan96, at 100 Hz.
    weight,static={"29":(.037187,.0195011),"96":(.0499188,.026428)}[host]
    if (len(history)!=5 or not np.isfinite([*history,peak,total,vz]).all()
            or min(history)<=1e-5 or not 0 < peak <= total
            or abs(vz)>.003 or total>weight+.015
            or peak>min(static,min(history))+.015):
        raise Rejected("unsupported or abrupt deck load in side comparison")


def barrel_center(points,center,radius):
    """Fit only the cylindrical middle of a known standing can, before the tip."""
    from scipy.optimize import least_squares
    xy=np.asarray(points,float)
    center=np.asarray(center,float)
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<20 or not np.isfinite(xy).all()
            or center.shape!=(2,) or not np.isfinite(center).all()
            or not .01<radius<.07 or np.ptp(xy[:,0])<1.25*radius):
        raise Rejected("missing front barrel coverage")
    fit=least_squares(lambda c:np.linalg.norm(xy-c,axis=1)-radius,center,loss="soft_l1",f_scale=.0004)
    residual=float(np.percentile(np.abs(fit.fun),90))
    if (not fit.success or not np.linalg.cond(fit.jac)<=3 or not residual<=.0007
            or not np.linalg.norm(fit.x-center)<=.002):
        raise Rejected("unresolved upright barrel")
    return dict(xy_m=fit.x.tolist(),points=len(xy),p90_m=residual)


def displaced_barrel(points,radius):
    """Get a seed from the visible arc, not the original slot center."""
    from scipy.optimize import least_squares
    xy=np.asarray(points,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<20 or not np.isfinite(xy).all():
        raise Rejected("missing shifted barrel")
    center=np.array([np.median(xy[:,0]),xy[:,1].min()+radius])
    fit=least_squares(lambda c:np.linalg.norm(xy-c,axis=1)-radius,center,loss="soft_l1",f_scale=.001)
    if not fit.success or fit.x[1]<np.median(xy[:,1]):
        raise Rejected("ambiguous front arc")
    return barrel_center(xy,fit.x,radius)


def shifted_front_can(before,after,nominal,search,model,audit):
    from full_shelf_visual_probe import fixed_view_pairs,points_and_pixels
    from radial_pose import barrel_band,cylindrical_body
    old,new,_=fixed_view_pairs(before,after)
    if not cylindrical_body(model) or not {"head","right_head"}<=set(new):
        raise Rejected("need two fixed views of a cylinder")
    band,radii=barrel_band(model)
    radius=float(np.median(radii))
    box=nominal.copy()
    box[:,0]=search[:,0]
    box[:,2]=nominal[0,2]+.004+band
    box[0,1]=search[0,1]
    box[1,1]=nominal[:,1].mean()
    centers=[]
    for views,phase in ((old,"before"),(new,"after")):
        rows=audit[phase]={}
        for key in ("head","right_head"):
            depth,rgb,k,t=views[key]
            view=np.where(depth>0,depth+.0005,depth),rgb,k,t
            pts=points_and_pixels({key:view},box)[0]
            rows[key]=displaced_barrel(pts[:,:2],radius)
        xy=np.array([r["xy_m"] for r in rows.values()])
        if np.linalg.norm(xy[0]-xy[1])>.001:
            raise Rejected("shifted barrel views disagree")
        center=xy.mean(axis=0)
        if not (box[0,0]+radius<center[0]<box[1,0]-radius and
                abs(center[1]-nominal[:,1].mean())<.010):
            raise Rejected("outside front lane")
        centers.append(center)
    audit.update(delta_m=(centers[1]-centers[0]).tolist(),status="two_view_barrel_fit")


def can_home(before,nominal,model,audit):
    from full_shelf_visual_probe import points_and_pixels
    from recovery_acceptance import placement_bounds
    box=np.asarray(nominal,float).copy()
    center=box[:,:2].mean(axis=0)
    box[1,1]=center[1]
    deck=box[0,2]+.004
    from radial_pose import barrel_band, cylindrical_body
    band,radii=barrel_band(model)
    box[:,2]=deck+band
    if not cylindrical_body(model):
        raise Rejected("noncylindrical home reference")
    rows=audit["barrel_views"]={}
    cameras=("head","right_head","wrist")
    if audit.get("compound_transfer") or (audit.get("shape_release") and audit.get("contact_barrel")):
        cameras=("head","right_head")
        if not all(k in before for k in cameras) or not np.linalg.norm(
                before["head"][3][:3,3]-before["right_head"][3][:3,3])>.02:
            raise Rejected("missing independent upright cameras")
    for key in cameras:
        if key not in before:
            raise Rejected("missing upright camera")
        depth,rgb,k,t=before[key]
        mm=depth[np.isfinite(depth)&(depth>0)].astype(float)*1000
        if not len(mm) or not np.max(abs(mm-np.rint(mm)))<=.002:
            raise Rejected("expected millimetre depth observations")
        view=np.where(depth>0,depth+.0005,depth),rgb,k,t
        points=points_and_pixels({key:view},box)[0]
        rows[key]=barrel_center(points[:,:2],center,float(np.median(radii)))
    estimates=np.asarray([v["xy_m"] for v in rows.values()])
    if not np.max(np.ptp(estimates,axis=0))<=.001:
        raise Rejected("camera disagreement on original barrel location")
    return placement_bounds(np.median(estimates,axis=0))


def trace_unloading(guard,target,out):
    """Record before LiveGuard checks the step; do not feed readings to control."""
    import json
    from sapien.physx import PhysxRigidDynamicComponent
    body=target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    path=out/"center_load.jsonl"
    prior=getattr(guard,"row_observer",None)
    history=[]
    def sample(g,contacts):
        if prior is not None:
            prior(g,contacts)
        points=[]
        pad_pairs=[]
        for c in g.env.scene.get_contacts():
            pair=[getattr(b,"entity",b).name for b in c.bodies]
            if not g.target_names.intersection(pair):
                continue
            idx=int(pair[1] in g.target_names)
            other=pair[1-idx]
            name="deck" if other in g.deck else other
            for pt in c.points:
                if other in g.fingers:
                    pad_pairs.append([other,float(pt.separation),float(np.linalg.norm(pt.impulse)),
                                      ((1-2*idx)*np.asarray(pt.normal)).tolist(),np.asarray(pt.position).tolist()])
                if np.linalg.norm(pt.impulse)>1e-6:
                    points.append([name,((1-2*idx)*np.asarray(pt.impulse)).tolist(),
                                   float(pt.separation),np.asarray(pt.position).tolist()])
        row=dict(phase=g.phase,points=points,pad_pairs=pad_pairs,velocity=body.linear_velocity.tolist(),
                 angular=body.angular_velocity.tolist(),mass=float(body.mass),
                 hz=float(g.env.sim_freq),position=np.asarray(body.entity.pose.p).tolist(),
                 gravity=float(g.env.scene.px.get_config().gravity[2]),
                 pads=g.hold.joints_now()[11:13].tolist())
        g.comparison_event = None
        if g.phase=="lower":
            g.seat_history = getattr(g,"seat_history",[])[-4:]+[row]
        if hasattr(g,"can_comparison") and g.phase in ("release","withdraw","standing"):
            try:
                g.comparison_event = g.can_comparison.inspect(row)
            except ValueError as exc:
                row["comparison_rejected"] = str(exc)
        with path.open("a",encoding="utf-8") as log:
            log.write(json.dumps(row,allow_nan=False)+"\n")
        if "comparison_rejected" in row:
            raise Rejected(row["comparison_rejected"])
        if getattr(g,"side_comparison",None) is not None:
            deck=[float(np.linalg.norm(j)) for name,j,*_ in points if name=="deck"]
            peak=max(deck,default=0.)
            if g.phase=="release":
                host=g.side_comparison["host"]
                if row["hz"]!=100 or abs(row["mass"]-{"29":.37907174,"96":.50885618}[host])>1e-6:
                    raise Rejected("incorrect side reference")
                compare_support(history,peak,sum(deck),row["velocity"][2],host)
                g.side_comparison["legacy_over"]+=int(peak>.015)
                g.side_comparison["checked_peak"]=peak
            history[:]=history[-4:]+[peak]
    guard.row_observer=sample


def center_step(package, height, nominal):
    center = package[:3,3] + .5 * height * package[:3,2]
    dx = float(nominal[:,0].mean() - center[0])
    if not np.isfinite(dx) or abs(dx) < .004 or abs(package[0,2]) < .8:
        raise Rejected("no unambiguous supported lateral correction")
    return np.copysign(.002,dx)


def roll_prior(wrist,pose,model):
    """Track supported roll across the shelf depth; full multiview refit still required."""
    depth,_,intrinsic,camera=wrist
    y,x=np.where(np.isfinite(depth)&(depth>.08))
    rays=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(intrinsic).T
    points=(rays*depth[y,x,None])@camera[:3,:3].T+camera[:3,3]
    local=(points-pose[:3,3])@pose[:3,:3]
    radius=np.linalg.norm(local[:,:2],axis=1)
    residual=radius-np.interp(local[:,2],model.z,model.radius)
    derivative=local[:,:2]@pose[1,:2]/np.maximum(radius,1.e-6)
    valid=((local[:,2]>model.z[0]+.004)&(local[:,2]<model.z[-1]-.004)
           &(np.abs(derivative)>.55)&(np.abs(residual)<.003))
    if np.count_nonzero(valid)<80:
        return None
    estimate=residual[valid]/derivative[valid]
    delta=float(np.median(estimate))
    if abs(delta)>.0025 or np.median(abs(estimate-delta))>.001:
        return None
    return delta


def open_supported(guard,frame,target,planner,package,model,arm,grip,out,report,colors,opening,nominal):
    from short_bottle_upright_audit import read_views
    from full_shelf_temporal_track import refine_held_profile
    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck
    from carry_check import contact_depths
    from wine_landing29 import separating_pad_load
    from dataset_station import capture
    report["status"]="recenter_visual_check"
    proof=report["release_probe"]=dict(commands=0)
    inv=np.linalg.inv(frame)
    a,b=[read_views(out/(key+"_center.npz"),inv) for key in ("before","after")]
    prediction=b["wrist"][3]@np.linalg.solve(a["wrist"][3],package)
    fit=proof["vision"]=refine_held_profile(b["wrist"],prediction,model,colors,fixed=b)
    if fit["status"]!="held_profile_consistent":
        raise Rejected("ambiguous centered can")
    pose=np.asarray(fit["pose"])
    report["status"]="opening_sweep"
    checker=SharedExitCheck(guard.env,target,frame,planner)
    import os
    if os.environ.get("CAN_PAD_FEEDBACK")=="1":
        from can_pad_feedback import verify_mapping
        names=[j.name for j in checker.b.agent.robot.get_active_joints()][4:]
        verify_mapping(names,guard.hold.labels[4:11],checker.indices,checker.jaws)
        print("PAD_JOINT_MAP",names,list(checker.indices),list(checker.jaws),flush=True)
    q=checker.start.copy()
    jaws=q[checker.jaws].copy()
    if not np.all(np.asarray(opening)>jaws+.003):
        raise Rejected("insufficient initial aperture")
    previous=None
    for i,pair in enumerate(np.linspace(jaws,opening,201)):
        q[checker.jaws]=pair
        checker.place(pose,q)
        hits=contact_depths(checker.world)
        proof["sweep_sample"]=i
        if i==0 or hits:
            proof["last_hits"]={str(k):float(v) for k,v in hits.items()}
        previous=separating_pad_load(previous,hits,checker.label)
    if previous or not guard.held() or not guard.lift_measurement["touching_deck"]:
        raise Rejected("missing supported opening or contact evidence")
    if getattr(guard,"stationary_deck_probe",False):
        from full_shelf_contact_release import scene_contacts
        report["status"]="deck_hold_diagnostic"
        peaks=proof["held_deck_ns"]=[]
        start=matrix(target)
        for _ in range(40):
            guard.step(arm,grip)
            contacts=scene_contacts(guard.env)
            peaks.append(max((v for pair,v in contacts.items() if guard.target_names.intersection(pair)
                              and guard.deck.intersection(pair)),default=0.))
            if not guard.held() or not guard.lift_measurement["touching_deck"]:
                raise Rejected("stationary baseline lost support")
        proof["hold_drift_m"]=float(np.linalg.norm(matrix(target)[:3,3]-start[:3,3]))
        return
    report["status"]="grounded_open_guarded_stop"
    guard.unload_start=matrix(target).copy()
    guard.unload_limits=guard.previous_pad_impulses.copy()
    guard.remaining_pads=guard.fingers.copy()
    guard.free_ticks=0
    guard.deck_window=True
    guard.deck_impulse=0.
    guard.phase="release"
    end=(min(opening)-.02)/.03
    if not grip<end<=1.00001:
        raise Rejected("invalid aperture command")
    end=min(1.,end)
    try:
        values=np.r_[np.linspace(grip,end,241)[1:],np.repeat(end,24)]
        if getattr(guard,"ramp_separation",False):
            # Enter the final unloading interval with a continuous speed ramp.
            strides=np.r_[np.ones(106),np.linspace(1,4,7),np.full(26,4.),4.,3.,2.,1.]
            steps=np.cumsum(strides)
            values=np.r_[grip+(end-grip)*steps/steps[-1],np.repeat(end,24)]
        index=0
        rolling=report.get("axial_pull") is not None
        if rolling:
            from full_shelf_visual_probe import sensor_views
            tracked=pose.copy()
            proof["roll_updates"]=[]
        while index<len(values):
            if (getattr(guard,"quick_separation",False) and index<239
                    and (proof.get("first_stride") is not None
                         or min(guard.hold.joints_now()[11:13])>.02918)):
                if "first_stride" not in proof:
                    proof["first_stride"]=index
                index+=1
            value=values[index]
            index+=1
            guard.step(arm,float(value))
            proof["commands"]+=1
            if rolling and index%4==0:
                wrist=sensor_views(guard.hold.env.get_obs(),inv)["wrist"]
                dy=roll_prior(wrist,tracked,model)
                if dy is not None and abs(tracked[1,3]+dy-pose[1,3])<=.010:
                    tracked[1,3]+=dy
                proof["roll_updates"].append([index,dy,float(tracked[1,3])])
            if np.max(abs(guard.hold.joints_now()[4:11]-arm))>.005:
                raise Rejected("arm tracking lost during release")
        if guard.free_ticks<100 or guard.held():
            raise Rejected("release not confirmed")
        if rolling:
            proof["tracked_pose"]=tracked.tolist()
        report["status"]=("side_comparison_separated" if hasattr(guard,"side_comparison")
                          else "side_can_released_on_deck")
    finally:
        proof.update(free_ticks=guard.free_ticks,deck_peak_ns=guard.deck_impulse)
        capture(guard.hold.env.get_obs(),out/"release_end.npz",include_right_head=True)


    if hasattr(guard,"side_comparison"):
        post=read_views(out/"release_end.npz",inv)
        fit=proof["post_vision"]=refine_held_profile(post["wrist"],pose,model,colors,fixed=post)
        if fit["status"]!="held_profile_consistent":
            proof["regrasp_blocked"]="post-release visual fit"
            return
        after=SharedExitCheck(guard.env,target,frame,planner)
        proof["dry_regrasp"]=regrasp_screen(after,guard.shelf_arm_frames,np.asarray(fit["pose"]),
                                             float(guard.hold.env.control_timestep),model,align=True)
        if getattr(guard,"regrasp",False):
            choice=next((x for x in proof["dry_regrasp"] if x["verified"]),None)
            if choice is None:
                proof["regrasp_blocked"]="no bilateral closure route"
                return
            record=report["second_grasp"]=dict(shift_mm=choice["shift_mm"],steps=0,
                                                opening_m=np.asarray(opening).tolist())
            report["status"]="second_grasp_guarded_stop"
            try:
                second_grasp(guard,after,frame,target,planner,np.asarray(fit["pose"]),model,
                             arm,end,out,record,colors,np.asarray(choice["arm_path"]),nominal)
                if record["stage"]=="supported_hold" and "seat_witness" in guard.second_proof:
                    from full_shelf_recipe_close96 import supported_open_exit
                    from shelf_base_repair import support_mesh
                    lower=record["landing_trial"]
                    seat=guard.second_proof["seat_witness"]
                    match_seat(lower,seat)
                    lower["seat_sha256"]=seat["sha256"]
                    lower["held_sha256"]=seat["held_sha256"]
                    record["stage"]="upright_release"
                    report["status"]="upright_release_guarded_stop"
                    before=read_views(out/"upright.npz",inv)
                    observed=np.asarray(lower["observed"])
                    opening_grip=lower["descent"]["settled_state"]["grip"]
                    supported_open_exit(guard,frame,target,planner,observed,opening_grip,
                                        support_mesh(target),model,nominal,before,out,lower,full_exit=True)
                    record["stage"]="upright_scored"
                    report["status"]="side_comparison_"+lower["status"]
                    return
                report["status"]=("supported_hold_verified" if record["stage"]=="supported_hold"
                                  else "held_hover_verified" if record["stage"]=="held_hover"
                                  else "second_clearance_verified" if record["stage"]=="held_clear"
                                  else "second_grasp_confirmed_without_lift")
            finally:
                capture(guard.hold.env.get_obs(),out/"second_end.npz",include_right_head=True)


def match_seat(lower,seat):
    if (lower.get("status")!="held_support_visually_verified"
            or lower.get("hover_sha256")!=seat["hover_sha256"]
            or lower["descent"]["support_ticks"]<40
            or lower["descent"]["release_commands"]!=0):
        raise Rejected("unverified support before final release")
    a,b=(np.asarray(r["observed"],float) for r in (lower,seat))
    if (any(t.shape!=(4,4) or not np.isfinite(t).all() for t in (a,b))
            or np.linalg.norm(a[:3,3]-b[:3,3])>.001
            or min(a[2,2],b[2,2],a[:3,2]@b[:3,2])<np.cos(np.deg2rad(.25))):
        raise Rejected("supported pose differs from reviewed trial")
    leg=lower["live_landing"]["attempts"][-1]["retreat_candidates"][-1]
    if (leg["lateral_m"]!=seat["lateral_m"] or not leg["checks"][-1]["clear"]):
        raise Rejected("withdrawal preview changed")


def lift_corridor(measured,prefix):
    """Bound servo lag to a single already issued, swept arm configuration."""
    points=np.asarray(prefix,float)
    q=np.asarray(measured,float)
    if points.ndim!=2 or points.shape[1]!=7 or not len(points) or q.shape!=(7,):
        raise Rejected("invalid lift feedback")
    errors=np.max(np.abs(points-q),axis=1)
    if not (errors[-1]<=.025 and errors.min()<=.005):
        raise Rejected("loaded arm outside swept lift corridor")
    return dict(nearest=int(errors.argmin()),offset_rad=float(errors.min()),lag_rad=float(errors[-1]))


def loaded_increment(measured,previous,command):
    m,p,c=np.asarray([measured,previous,command],float)
    if m.shape!=(7,) or not (np.max(abs(m-p))<=.009 and np.max(abs(c-p))<=.003):
        raise Rejected("unexpected load deflection or drive step")
    return m+(c-p)


def check_loaded_increment(checker,frames,relative,measured,predicted):
    from full_shelf_recipe_close96 import check_lift_prefix
    q=checker.start.copy()
    q[checker.indices]=measured
    palm=palm_pose(checker,q)
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    path=predicted[None,:]
    if (not np.all((path>=limits[:,0])&(path<=limits[:,1]))
            or frames.audit(measured,path)["status"]!="shelf_arm_frames_passed"):
        raise Rejected("loaded increment leaves arm lane")
    return check_lift_prefix(checker,palm@relative,path,arm_reference=measured,deck_slide=True)


def second_grasp(guard,checker,frame,target,planner,pose,model,arm,end,out,record,colors,path,nominal):
    from carry_check import contact_depths,verify_sweep
    from full_shelf_recipe_close96 import observed_palm_grasp_height, verify_preclose_pads
    from full_shelf_temporal_track import refine_held_profile
    from full_shelf_recovery_probe import matrix
    from short_bottle_upright_audit import read_views
    from visual_closure import EncoderLimitedClose
    from shared_exit import SharedExitCheck
    from dataset_station import capture
    hold=guard.hold
    ids=checker.indices
    seed=checker.start.copy()
    bias=arm-seed[ids]
    drive=path+bias
    limits=np.asarray(checker.pp.joint_limits)[ids]
    if (not np.max(abs(bias))<=.005 or not np.all((drive>=limits[:,0])&(drive<=limits[:,1]))
            or guard.shelf_arm_frames.audit(arm,drive)["status"]!="shelf_arm_frames_passed"):
        raise Rejected("invalid open shift command")
    record["stage"]="check_command"
    seed[ids]=arm
    for delta in (0.,-.001,.001):
        moved=pose.copy()
        moved[:3,3]+=delta*pose[:3,2]
        checker.place(moved,seed)
        if contact_depths(checker.world):
            raise Rejected("shift starts with contact")
        verify_sweep(checker.world,arm,drive,{})
    record["stage"]="shift"
    for cmd in np.vstack((drive,np.repeat(drive[-1:],12,axis=0))):
        guard.step(cmd,end)
        record["steps"]+=1
        if not np.max(abs(hold.joints_now()[4:11]-cmd))<=.005:
            raise Rejected("second grasp arm tracking")
    record["stage"]="refit"
    capture(hold.env.get_obs(),out/"second_open.npz",include_right_head=True)
    views=read_views(out/"second_open.npz",np.linalg.inv(frame))
    fit=record["vision"]=refine_held_profile(views["wrist"],pose,model,colors,fixed=views)
    if fit["status"]!="held_profile_consistent":
        raise Rejected("second grasp visual ambiguity")
    pose=np.asarray(fit["pose"])
    actual=SharedExitCheck(guard.env,target,frame,planner)
    axial=observed_palm_grasp_height(actual,pose,model.z[-1])
    pads=verify_preclose_pads(actual,pose,actual.start,float(np.interp(axial,model.z,model.radius)),
                              step_m=.00015)
    record["pads"]=pads
    encoder=EncoderLimitedClose(end,[x["jaws_m"] for x in pads],float(hold.env.control_timestep))
    # Anchor only the drift watchdog; the target estimate comes from the cameras.
    guard.initial_pose=matrix(target).copy()
    guard.phase="close"
    # The side-rest static load reference expires before lifting.
    if hasattr(guard,"side_comparison"):
        del guard.side_comparison
    if "prior_hover" in (getattr(guard,"second_proof",None) or {}):
        guard.release_ticks=[]
        guard.release_log=out/"second_grasp_substeps.jsonl.gz"
        guard.shelf_inverse=np.linalg.inv(frame)
    guard.water_load_cap=1.5
    guard.second_closing=True
    record["stage"]="closure"
    trace=record["closure"]=[]
    steady=0
    for _ in range(240):
        grip,latched=encoder.advance(hold.joints_now()[11:13])
        guard.step(drive[-1],grip)
        if not np.max(abs(hold.joints_now()[4:11]-drive[-1]))<=.005:
            raise Rejected("second closure tracking")
        trace.append(dict(grip=float(grip),held=guard.held(),**guard.finger_readback()))
        steady=steady+1 if latched else 0
        if steady>=14:
            break
    if steady<14 or not all(x["held"] for x in trace[-8:]):
        raise Rejected("second closure not stable")
    record["stage"]="bilateral_hold"
    prior=getattr(guard,"second_proof",None)
    if prior is None:
        return
    from full_shelf_recipe_close96 import preload_water
    if (record["shift_mm"]!=prior["shift_mm"] or record["steps"]!=prior["steps"]
            or len(trace)!=len(prior["closure"]) or not all(x["held"] for x in prior["closure"][-8:])
            or not np.allclose([x["grip"] for x in trace],[x["grip"] for x in prior["closure"]],
                               atol=1e-6,rtol=0)):
        raise Rejected("previous second grip did not reproduce")
    guard.second_closing=False
    guard.water_jaw_start=hold.joints_now()[11:13].copy()
    record["stage"]="preload"
    preload=record["preload"]={}
    import os
    reduced = os.environ.get("CAN_REDUCED_PRELOAD") == "1"
    if reduced and ("reviewed_path" not in prior or not os.environ.get("CAN_LOAD_REFERENCE")
                    or os.environ.get("CAN_VERTICAL_ONLY") != "1"
                    or os.environ.get("CAN_PAD_FEEDBACK") != "1"):
        raise Rejected("reduced preload requires reviewed diagnostic path")
    grip=preload_water(guard,drive[-1],grip,50,preload,target_n=9 if reduced else 12)
    preload["status"]="loaded"
    record["stage"]="loaded_refit"
    capture(hold.env.get_obs(),out/"second_loaded.npz",include_right_head=True)
    views=read_views(out/"second_loaded.npz",np.linalg.inv(frame))
    fit=record["loaded_vision"]=refine_held_profile(views["wrist"],pose,model,colors,fixed=views)
    if fit["status"]!="held_profile_consistent":
        raise Rejected("loaded second pose ambiguous")
    record["stage"]="clearance_screen"
    actual=SharedExitCheck(guard.env,target,frame,planner)
    route,record["checks"]=vertical_probe_route(actual,guard.shelf_arm_frames,np.asarray(fit["pose"]),
                                                drive[-1],float(hold.env.control_timestep))
    record["stage"]="lift"
    guard.begin_lift(frame[:3,2])
    steps=record["lift"]=[]
    try:
        loaded=np.asarray(fit["pose"])
        origin=palm_pose(actual,actual.start)
        for index in range(2):
            issued=[drive[-1] if not index else steps[-1]["arm"]]
            branch=fresh if index else actual
            relative=np.linalg.solve(palm if index else origin,current if index else loaded)
            for cmd in np.vstack((route,np.repeat(route[-1:],12,axis=0))):
                local=None
                if record.get("axial_corridor"):
                    before=hold.joints_now()[4:11].copy()
                    predicted=loaded_increment(before,issued[-1],cmd)
                    if np.max(abs(before-issued[-1]))>.004:
                        local=check_loaded_increment(branch,guard.shelf_arm_frames,relative,before,predicted)
                issued.append(cmd)
                guard.step(cmd,grip)
                measured=hold.joints_now()[4:11]
                steps.append(dict(held=guard.held(),motion=guard.lift_measurement,
                                  arm=cmd.tolist(),measured=measured.tolist(),**guard.finger_readback()))
                if not steps[-1]["held"]:
                    raise Rejected("second lift lost grip")
                if record.get("axial_corridor"):
                    if local is not None:
                        steps[-1]["increment"]=local
                        loaded_increment(measured,cmd,cmd)
                        steps[-1]["corridor"]=lift_corridor(measured,[predicted,cmd])
                    else:
                        steps[-1]["corridor"]=lift_corridor(measured,issued)
                elif not np.max(abs(measured-cmd))<=.005:
                    raise Rejected("second lift lost arm tracking")
            fresh=SharedExitCheck(guard.env,target,frame,planner)
            palm=palm_pose(fresh,fresh.start)
            prediction=palm@np.linalg.solve(origin,loaded)
            image=out/f"lift_view_{index}.npz"
            capture(hold.env.get_obs(),image,include_right_head=True)
            now=read_views(image,np.linalg.inv(frame))
            witness=refine_held_profile(now["wrist"],prediction,model,colors,fixed=now)
            check=dict(vision=witness,arm_rise_m=float(palm[2,3]-origin[2,3]))
            record.setdefault("lift_checks",[]).append(check)
            if witness["status"]!="held_profile_consistent":
                raise Rejected("held clearance visual ambiguity")
            current=np.asarray(witness["pose"])
            check["visual_rise_m"]=float(current[2,3]-loaded[2,3])
            if index or check["visual_rise_m"]>=.008:
                break
            correction=lift_residual(check["arm_rise_m"],check["visual_rise_m"])
            check["correction_m"]=correction
            route,check["screen"]=vertical_probe_route(fresh,guard.shelf_arm_frames,current,
                cmd,float(hold.env.control_timestep),rise_m=correction,
                loaded_feedback=bool(record.get("axial_corridor")))
        if guard.deck_clear_substeps<40 or not guard.lift_measurement["rise_m"]>=.006:
            raise Rejected("second lift lacks sustained clearance")
        record["stage"]="held_clear"
        from full_shelf_supported_transfer import carry_preview
        home=np.eye(4)
        home[:3,3]=[*nominal[:,:2].mean(axis=0),nominal[0,2]+.004]
        fresh.shelf_arm_frames=guard.shelf_arm_frames
        height,radius=float(model.z[-1]),float(model.radius.max())
        outward=record.get("axial_corridor") and os.environ.get("CONTACT_DEPARTURE")=="1"
        for distance in ((.02,.04,.06) if outward else (None,)):
            try:
                record["transfer"]=carry_preview(fresh,current,fresh.start,
                    dict(jaws_m=fresh.start[fresh.jaws]),home,height=height,radius=radius,
                    aisle=(guard.shelf_arm_frames.cell.front,height,radius),reverse_return=True,
                    free_return_yaw=True,axis_depth_extent=True,raise_during_withdrawal=True,
                    search_retreat_corridor=True,fixed_center=True,departure_m=distance,
                    continuous_ik=bool(record.get("axial_corridor")))
            except Rejected as exc:
                record["transfer"]=dict(status="carry_blocked",reason=str(exc))
            if not outward:
                break
            record.setdefault("departures",[]).append(dict(distance=distance,plan=record["transfer"]))
            if record["transfer"]["status"]=="dry_transfer_to_hover_verified":
                break
        if "reviewed_path" in prior:
            follow_loaded(guard,frame,target,planner,current,model,colors,cmd,grip,
                          record,prior["reviewed_path"],out,home)
    finally:
        record["last_motion"]=guard.lift_measurement


def reviewed_legs(preview,prior,*,axial=False):
    outward=axial and len(prior["prefix_arm_paths_rad"])==9
    count=7 if outward else 6 if axial else 5
    names=["lift"]+[f"retreat_corridor_{i:02d}" for i in range(1,count+1)]+["right_in_aisle"]
    for item in (preview,prior):
        if (item.get("status")!="dry_transfer_to_hover_verified"
                or item.get("completed_prefix")!=names or item.get("yaw_deg")!=30.
                or len(item["prefix_arm_paths_rad"])!=len(names)):
            raise Rejected("unreviewed transfer topology")
    paths=[]
    for path,ref in zip(preview["prefix_arm_paths_rad"]+[preview["arm_path_rad"]],
                        prior["prefix_arm_paths_rad"]+[prior["arm_path_rad"]]):
        q=np.asarray(path,float)
        if (q.ndim!=2 or q.shape[1]!=7 or q.shape!=np.shape(ref) or not len(q)
                or not np.isfinite(q).all() or not np.allclose(q,ref,rtol=0,atol=.005)):
            raise Rejected("loaded path changed from reviewed branch")
        paths.append(q)
    if axial:
        expected=[5,4,4,3,4,3,3,4,39,125] if outward else [6,4,4,4,4,3,4,39,125]
        if [len(q) for q in paths]!=expected:
            raise Rejected("unknown axial transfer shape")
        paths[-2:-1]=np.array_split(paths[-2],2)
        names.insert(-1,"partial_righting")
    if any(len(q)>31 for q in paths[:-1]) or len(paths[-1])>155:
        raise Rejected("unexpected transfer length")
    return list(zip(names,paths[:-1]))+[(f"return_{i}",part) for i,part in enumerate(
        np.array_split(paths[-1],int(np.ceil(len(paths[-1])/31))))]


def follow_loaded(guard,frame,target,planner,pose,model,colors,last,grip,record,prior,out,home):
    import json
    import os
    from full_shelf_recipe_close96 import loaded_segment,blend_loaded_residual,check_lift_prefix
    from full_shelf_temporal_track import refine_held_profile
    from shared_exit import SharedExitCheck
    from short_bottle_upright_audit import read_views
    from dataset_station import capture
    hold=guard.hold
    dt=float(hold.env.control_timestep)
    ref=hold.joints_now()[4:11].copy()
    legs=record["legs"]=[]
    axial=bool(record.get("axial_corridor"))
    legs_to_run=reviewed_legs(record["transfer"],prior,axial=axial)
    for name,nodes in legs_to_run:
        record["stage"]=name
        leg=dict(name=name,trace=[])
        legs.append(leg)
        checker=SharedExitCheck(guard.env,target,frame,planner)
        initial=checker.start.copy()
        start=initial[checker.indices]
        origin=palm_pose(checker,initial)
        leg["interpolation"]=10 if name.startswith("return_") else 20
        commands,predicted=loaded_segment(ref,nodes,start,last,dt,interpolation=leg["interpolation"],
                                          loaded_feedback=axial)
        commands,predicted=blend_loaded_residual(commands,predicted,last,start,ref,dt)
        limits=np.asarray(checker.pp.joint_limits)[checker.indices]
        for key,q,path in (("arm",start,predicted),("drive",last,commands)):
            lane=guard.shelf_arm_frames.audit(q,path)
            if (lane["status"]!="shelf_arm_frames_passed" or np.any(path<limits[:,0])
                    or np.any(path>limits[:,1])):
                raise Rejected("loaded lane or joint limit")
            leg[key]=check_lift_prefix(checker,pose,path,arm_reference=q)
            if any(s["support_contacts"] for s in leg[key]):
                raise Rejected("insufficient loaded clearance")
        for cmd in np.vstack((commands,np.repeat(commands[-1:],12,axis=0))):
            guard.step(cmd,grip)
            actual=hold.joints_now()[4:11].copy()
            fingers=guard.finger_readback()
            leg["trace"].append(dict(command=cmd.tolist(),measured=actual.tolist(),
                                     jaws_m=hold.joints_now()[11:13].tolist(),
                                     motion=guard.lift_measurement,**fingers))
            if (not guard.held() or guard.deck_clear_substeps<40 or not np.max(abs(actual-cmd))<=.025
                    or any(not .35<=f["force_n"]<=50 for f in fingers.values())):
                raise Rejected("loaded tracking or grip lost")
        last=commands[-1]
        ref=nodes[-1]
        if not np.max(abs(actual-ref))<=.005:
            raise Rejected("loaded endpoint tracking")
        final=initial.copy()
        final[checker.indices]=actual
        estimate=palm_pose(checker,final)@np.linalg.solve(origin,pose)
        image=out/f"transfer_{name}.npz"
        capture(hold.env.get_obs(),image,include_right_head=True)
        views=read_views(image,np.linalg.inv(frame))
        fit=leg["vision"]=refine_held_profile(views["wrist"],estimate,model,colors)
        if name==legs_to_run[-1][0] and os.environ.get("CAN_HOVER_THREE_VIEW")=="1":
            leg["wrist_only"]=fit
            if fit.get("wrist",{}).get("status")!="wrist_pose_confirmed_against_offsets":
                raise Rejected("missing independent wrist confirmation at hover")
            fit=leg["vision"]=refine_held_profile(views["wrist"],estimate,model,colors,fixed=views)
            if fit["status"]=="held_profile_consistent":
                gap=np.linalg.norm(np.asarray(fit["pose"])[:3,3]-np.asarray(leg["wrist_only"]["pose"])[:3,3])
                leg["view_gap_mm"]=float(gap*1000)
                if not gap<=.0005:
                    raise Rejected("wrist and joint hover estimates disagree")
        if fit["status"]!="held_profile_consistent":
            raise Rejected("loaded wrist ambiguous")
        pose=np.asarray(fit["pose"])
        leg["tilt"]=float(np.degrees(np.arccos(np.clip(pose[2,2],-1,1))))
        if (not np.linalg.norm(pose[:3,3]-estimate[:3,3])<=.0015
                or not pose[:3,2]@estimate[:3,2]>=np.cos(np.deg2rad(3))):
            raise Rejected("loaded vision drift")
        if (name=="right_in_aisle" or name.startswith("return_")) and not leg["tilt"]<=5.:
            raise Rejected("loaded upright not confirmed")
        leg["measured_jaws_m"]=hold.joints_now()[11:13].tolist()
        leg["grip_command"]=float(grip)
        if name=="right_in_aisle" and os.environ.get("CAN_AISLE_EDGE")=="1":
            from sapien.physx import PhysxRigidStaticComponent, PhysxRigidDynamicComponent
            if (os.environ.get("CAN_EDGE_PROBE")=="1" or out.name!="WheatBeerCan_tip"
                    or guard.deck_clear_substeps<40 or not guard.held()):
                raise Rejected("edge comparison requires clear held can")
            bodies=[target._objs[0].find_component_by_type(PhysxRigidDynamicComponent),
                    guard.shelf_actor._objs[0].find_component_by_type(PhysxRigidStaticComponent)]
            shapes=[b.collision_shapes[0] for b in bodies if b is not None and len(b.collision_shapes)==1]
            if len(shapes)!=2 or any(abs(s.contact_offset-.02)>1e-7 or s.rest_offset!=0 for s in shapes):
                raise Rejected("unexpected aisle fixture")
            for shape in shapes:
                shape.set_contact_offset(.001)
                if abs(shape.contact_offset-.001)>1e-7 or shape.rest_offset!=0:
                    raise Rejected("aisle contact distance not applied")
            guard.aisle_edge_probe=True
            leg["diagnostic_contact_m"]=[s.contact_offset for s in shapes]
        # Diagnostic only: a partial leg log cannot authorize continuation or release.
        with (out/"held_legs.jsonl").open("a",encoding="utf-8") as log:
            log.write(json.dumps(leg,allow_nan=False)+"\n")
        print("HELD_LEG",name,len(leg["trace"]),leg["tilt"],flush=True)
    record.update(hover_offsets(pose,home,record["transfer"]["hover_pose_shelf"]))
    record["stage"]="held_hover"
    from shelf_base_repair import support_mesh
    from wine_landing29 import dry_landing
    from full_shelf_recipe_close96 import checked_landing_row
    fresh=SharedExitCheck(hold.env,target,frame,planner)
    fresh.shelf_arm_frames=guard.shelf_arm_frames
    q=fresh.start.copy()
    record["hover_arm_rad"]=q.tolist()
    proof=guard.second_proof
    if "prior_hover" in proof:
        pose,mesh=landing_refit(views,pose,colors,proof["seat_asset"],record)
    try:
        if os.environ.get("CAN_HOVER_CENTER")=="1":
            if "view_gap_mm" not in legs[-1] or "prior_hover" not in proof:
                raise Rejected("need verified three-view hover")
            log=record["hover_center"]={}
            pose=hover_pad_center(fresh,q,pose,guard.finger_readback(),log)
        plan=record["landing_preview"]=dry_landing(
            fresh,pose,q,pose,q,model,support_mesh(target),float(home[2,3]),
            guard.shelf_arm_frames.cell.front,open_reference=record["opening_m"],
            contact_conditioned=True,seek_support=True,full_exit="prior_hover" in proof)
        checked_landing_row(plan)
        record["landing_screen_passed"]=True
    except Rejected as exc:
        record.update(landing_screen_passed=False,landing_stop=str(exc))
    if record.get("landing_screen_passed") and "prior_hover" in proof:
        from full_shelf_recipe_close96 import lower_to_contact
        check_descent_hover(pose,proof["prior_hover"],home)
        record["stage"]="lowering"
        lower=record["landing_trial"]=dict(hover_sha256=proof["hover_sha256"],
            live_landing=plan,home=dict(trace=[dict(commanded_rad=last.tolist())]))
        checker=SharedExitCheck(hold.env,target,frame,planner)
        checker.shelf_arm_frames=guard.shelf_arm_frames
        hull=support_mesh(target)
        guard.deck_audit_geometry=np.asarray(hull.vertices).copy(),float(home[2,3])
        grounded=lower_to_contact(guard,checker,pose,grip,frame,out,lower,None,colors,
                                  float(home[2,3]),hull,held_profile=mesh)
        lower["observed"]=grounded.tolist()
        record["stage"]="supported_hold"


def landing_refit(views,pose,colors,asset,record):
    import trimesh
    from full_shelf_temporal_track import refine_sim_landing
    mesh=trimesh.load(asset,force="scene").to_mesh()
    fit=record["landing_fit"]=refine_sim_landing(views["wrist"],pose,mesh,colors,fixed=views,mean_facets=True)
    if fit["status"]!="held_profile_consistent" or not fit["tilt_deg"]<=.25:
        raise Rejected("inconsistent deck approach estimate")
    measured=np.asarray(fit["pose"])
    if not np.linalg.norm(measured[:3,3]-pose[:3,3])<=.0015:
        raise Rejected("deck approach refit drift")
    return landing_height_only(pose,measured,record),mesh


def landing_height_only(tracked,refit,record):
    # Preserve the jaw-relative lateral estimate. The depth quantization
    # correction is used for distance to the deck, not pad centering.
    p,q=(np.asarray(t,float) for t in (tracked,refit))
    if (any(t.shape!=(4,4) or not np.isfinite(t).all() for t in (p,q))
            or np.linalg.norm(q[:3,3]-p[:3,3])>.0015
            or np.linalg.norm(q[:2,3]-p[:2,3])>.0005
            or min(p[2,2],q[2,2])<np.cos(np.deg2rad(.25))):
        raise Rejected("inconsistent lateral or upright landing evidence")
    record["refit_delta_mm"]=((q[:3,3]-p[:3,3])*1000).tolist()
    result=p.copy()
    result[2,3]=q[2,3]
    record["height_only_pose"]=result.tolist()
    return result


def pad_center_estimate(pose,axis,depths,forces):
    """Project equal-load pad symmetry along the horizontal closing axis."""
    p,n,d,f=(np.asarray(v,float) for v in (pose,axis,depths,forces))
    if (p.shape!=(4,4) or n.shape!=(3,) or d.shape!=(2,) or f.shape!=(2,)
            or not all(np.isfinite(v).all() for v in (p,n,d,f))
            or abs(np.linalg.norm(n)-1.)>.001 or abs(n[2])>.02
            or not np.all((d>0)&(d<=.003)) or not np.all((f>=.35)&(f<=50))
            or min(f)<.90*max(f) or p[2,2]<np.cos(np.deg2rad(.25))):
        raise Rejected("not a symmetric supported grasp")
    # Translation toward the left pad increases its overlap.
    delta=(d[1]-d[0])*.5*n[:2]/(n[:2]@n[:2])
    if np.linalg.norm(delta)>.00025:
        raise Rejected("pad estimate outside quarter millimetre bound")
    result=p.copy()
    result[:2,3]+=delta
    return result


def hover_pad_center(checker,q,pose,state,log):
    """Estimate signed gaps using two virtual pad offsets. Never command the offsets."""
    from carry_check import contact_depths,FINGERS
    from wine_landing29 import separating_pad_load,pad_axes
    if not all(state[k]["passes_grasp_check"] for k in ("left","right")):
        raise Rejected("hover lacks measured bilateral grip")
    forces=[state[k]["force_n"] for k in ("left","right")]
    axis=pad_axes(checker,q)[0]
    log.update(forces_n=forces,axis=axis.tolist(),probes=[])
    def depths(p,joints):
        checker.place(p,joints)
        hits=separating_pad_load(None,contact_depths(checker.world),checker.label)
        return np.array([hits[tuple(sorted((k,checker.label)))] for k in FINGERS])
    estimates=[]
    try:
        for offset in (.0004,.0006):
            virtual=q.copy()
            virtual[checker.jaws]-=offset
            if min(virtual[checker.jaws])<0:
                raise Rejected("invalid virtual opening")
            d=depths(pose,virtual)
            log["probes"].append(dict(offset_m=offset,depths_m=d.tolist()))
            estimates.append(pad_center_estimate(pose,axis,d,forces))
        if np.linalg.norm(estimates[0]-estimates[1])>.000025:
            raise Rejected("inconsistent virtual pad estimates")
        result=pose.copy()
        result[:2,3]=np.mean([p[:2,3] for p in estimates],axis=0)
        log["delta_mm"]=((result-pose)[:3,3]*1000).tolist()
        observed=depths(result,q)
        log["actual_opening_depths_m"]=observed.tolist()
        if min(observed)<=0 or abs(observed[0]-observed[1])>.00005:
            raise Rejected("actual opening lacks centered bilateral geometry")
        return result
    finally:
        checker.place(pose,q)


def pad_observation(checker,q,pose,state,log):
    from carry_check import contact_depths,FINGERS
    from wine_landing29 import separating_pad_load,pad_axes
    if not all(state[k]["passes_grasp_check"] for k in ("left","right")):
        raise Rejected("missing measured two-pad support")
    forces=[state[k]["force_n"] for k in ("left","right")]
    checker.place(pose,q)
    hits=separating_pad_load(None,contact_depths(checker.world),checker.label)
    depths=[hits[tuple(sorted((k,checker.label)))] for k in FINGERS]
    axis=pad_axes(checker,q)[0]
    log.update(force_n=forces,depths_m=depths,axis=axis.tolist())
    symmetric=pad_center_estimate(pose,axis,depths,forces)
    # Equal-weight estimates along the closing direction; preserve optical Z and tilt.
    result=pose.copy()
    result[:2,3]=.5*(pose[:2,3]+symmetric[:2,3])
    log.update(pad_center_m=symmetric[:3,3].tolist(),pad_weight=.5)
    log.update(delta_mm=((result-pose)[:3,3]*1000).tolist(),pose=result.tolist())
    return result


def verified_can_pose(checker,views,fit,estimate,mesh,audit):
    from full_shelf_recipe_close96 import held_height_candidate
    from full_shelf_temporal_track import height_witness,ring_profile
    if not held_height_candidate(fit,estimate,audit,fixed_rays=True):
        raise Rejected("missing axial-only ambiguity evidence")
    state=audit["settled_state"]
    if state["support_ticks"]<40:
        raise Rejected("no continuous deck support")
    q=checker.start.copy()
    q[checker.indices]=state["arm_rad"]
    q[checker.jaws]=state["jaws_m"]
    log=audit["pad_observation"]={}
    visual=np.asarray(fit["pose"])
    fused=pad_observation(checker,q,visual,state,log)
    profile=ring_profile(mesh.vertices,mean_facets=True)
    for key,candidate in (("visual",visual),("joint",fused)):
        log[key]=height_witness(views,candidate,profile,fixed_rays=True)
        if log[key]["status"]!="three_view_height_supported":
            raise Rejected("unsupported three-camera height: "+key)
    return fused


def archived_seat(checker,s,images,inv,model,hull,nominal,report,asset):
    """Reconstruct measured support geometry only. Never advances the simulation."""
    from short_bottle_upright_audit import read_views
    from screen_roll_release96 import near_upright_settling_samples,full_outward_ik
    from full_shelf_recipe_close96 import checked_landing_row
    from wine_landing29 import contact_conditioned_screen,release_floor_gate
    from carry_check import contact_depths
    log=s["landing_trial"]["descent"]
    state=log["settled_state"]
    if state["support_ticks"]<40 or log["release_commands"]!=0:
        raise Rejected("missing pre-release support")
    row=checked_landing_row(s["landing_preview"])
    lateral=row["retreat_candidates"][-1]["lateral_m"]
    q=checker.start.copy()
    q[checker.indices]=state["arm_rad"]
    q[checker.jaws]=state["jaws_m"]
    checker.start=q.copy()
    opened=q.copy()
    opened[checker.jaws]=np.mean(row["release"]["opening_jaws_m"][-1])
    cell=checker.shelf_arm_frames.cell
    deck=nominal[0,2]+.004
    report["bounds"]=can_home(read_views(images/"upright.npz",inv),nominal,model,report)
    prev=read_views(images/"transfer_return_4.npz",inv)["wrist"][3]
    now=read_views(images/"recipe_lower.npz",inv)["wrist"][3]
    tracked=now@np.linalg.solve(prev,np.asarray(s["height_only_pose"]))
    fit=log["supported_fit"]
    measured=np.asarray(fit.get("raw_ring_pose",fit["pose"]))
    landing_height_only(tracked,measured,report)
    report.update(status="offline_seat_only",screen={})
    import trimesh
    from full_shelf_temporal_track import height_witness,ring_profile
    from full_shelf_recipe_close96 import held_height_candidate
    views=read_views(images/"recipe_lower.npz",inv)
    profile=ring_profile(trimesh.load(asset,force="scene").to_mesh().vertices,mean_facets=True)
    result=report["pad_observation"]={}
    try:
        result["wrist_candidate"]=bool(held_height_candidate(fit,tracked,log,fixed_rays=True))
        fused=pad_observation(checker,q,measured,state,result)
    except Rejected as exc:
        result["reason"]=str(exc)
        return report
    for label,pose in (("joint",fused),):
        item=report["screen"][label]=dict(checks=[],pads=[])
        try:
            item["height"]=height_witness(views,pose,profile,fixed_rays=True)
            item["floor"]=release_floor_gate(pose,hull,cell.front,deck)
            variants=[]
            for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                shifted=pose.copy()
                shifted[:2,3]+=np.array([dx,dy])*.001
                variants.append(near_upright_settling_samples(shifted,model.support_points(96)))
            for standing in variants[0]:
                checker.place(standing,q)
                item["pads"].append([(pair,float(depth)) for pair,depth in contact_depths(checker.world).items()])
            checker.place(pose,opened)
            path=full_outward_ik(checker,pose,opened,lateral,item["checks"])
            item["release"]=contact_conditioned_screen(checker,q,variants,opened[checker.jaws],
                                                        path,hull,cell.front,deck)
        except Rejected as exc:
            item["reason"]=str(exc)
        finally:
            checker.start=q.copy()
    return report


def archived_exit(hold,shelf,target,before,obs,nominal,search,model,out,*,archived,sha,planner,root,images,asset):
    from full_shelf_recovery_probe import matrix
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import cell_from_verified_shelf,ShelfArmFrames,measured_exit
    from full_shelf_recipe_close96 import solve_palm_translation
    from carry_check import contact_depths
    from wine_landing29 import dry_landing
    from shelf_base_repair import support_mesh
    from scipy.spatial.transform import Rotation
    checker=SharedExitCheck(hold.env,target,matrix(shelf),planner)
    ids=checker.indices
    s=archived["active_view"]["second_grasp"]
    if (not np.allclose(nominal,archived["nominal_box_shelf_m"],rtol=0,atol=.00001)
            or not np.allclose(np.linalg.inv(matrix(shelf)),archived["shelf_from_world"],rtol=0,atol=.00001)):
        raise Rejected("wrong archived shelf frame")
    checker.start=np.array(s["hover_arm_rad"])
    cell=cell_from_verified_shelf(root,nominal)
    checker.shelf_arm_frames=ShelfArmFrames(checker,cell)
    pose=np.array(s["legs"][-1]["vision"]["pose"])
    result=dict(arm_commands=0,status="offline_hover_audit",sha=sha,tests=[])
    if s.get("landing_trial",{}).get("descent",{}).get("supported_fit"):
        return archived_seat(checker,s,images,np.asarray(archived["shelf_from_world"]),
                             model,support_mesh(target),np.asarray(nominal),result,asset)
    from short_bottle_upright_audit import read_views
    from full_shelf_visual_probe import points_and_pixels
    inv=np.asarray(archived["shelf_from_world"])
    _,colors,_=points_and_pixels(read_views(images/"upright.npz",inv),np.asarray(nominal))
    pose,_=landing_refit(read_views(images/"transfer_return_4.npz",inv),pose,colors,asset,result)
    result["tests_reference"]="original archived straight withdrawal"
    q=checker.start.copy()
    hull=support_mesh(target)
    deck=float(nominal[0,2]+.004)
    result["diagonal"]=dry_landing(checker,pose,q,pose,q,model,hull,deck,cell.front,
        full_exit=True,open_reference=s["opening_m"],contact_conditioned=True,seek_support=True)
    for attempt in s["landing_preview"]["attempts"]:
        if not attempt.get("lowering_arm_rad"):
            continue
        opened=q.copy()
        opened[ids]=attempt["lowering_arm_rad"][-1]
        opened[checker.jaws]=s["opening_m"]
        standing=np.asarray(attempt["landing_pose_shelf"])
        checker.place(standing,opened)
        p0=palm_pose(checker,opened)
        item=dict(drop=attempt["drop_m"],checks=[])
        result["tests"].append(item)
        checker.start=opened.copy()
        try:
            for mm in range(126):
                p=palm_pose(checker,checker.start)
                delta=checker.scene.plan_from_slot[:3,:3]@(p0[:3,3]-[0,mm*.001,0]-p[:3,3])
                rotation=checker.scene.plan_from_slot[:3,:3]@Rotation.from_matrix(
                    p0[:3,:3]@p[:3,:3].T).as_rotvec()
                if mm:
                    checker.start[ids]+=solve_palm_translation(checker,delta,joint_step_max=.03,delta_rotation=rotation)
                clearance=measured_exit(checker,checker.start)
                checker.place(standing,checker.start)
                contacts=contact_depths(checker.world)
                item["checks"].append(dict(mm=mm,margin=clearance["minimum_m"],link=clearance["closest"],
                    contacts=[(k,v) for k,v in contacts.items()]))
                if contacts or clearance["clear"]:
                    break
        except Rejected as exc:
            item["reason"]=str(exc)
    return result


def check_descent_hover(pose,prior,home):
    a,b,c=(np.asarray(x,float) for x in (pose,prior,home))
    if (any(x.shape!=(4,4) or not np.isfinite(x).all() for x in (a,b,c))
            or np.linalg.norm(a[:3,3]-b[:3,3])>.0015
            or np.linalg.norm(a[:2,3]-c[:2,3])>.002
            or not .002<=a[2,3]-c[2,3]<=.006
            or a[2,2]<np.cos(np.deg2rad(.25))):
        raise Rejected("unconfirmed original-slot hover before descent")


def hover_offsets(pose,home,planned):
    observed,base,goal=(np.asarray(p,float) for p in (pose,home,planned))
    if any(p.shape!=(4,4) or not np.isfinite(p).all() for p in (observed,base,goal)):
        raise Rejected("invalid hover pose")
    error=observed[:3,3]-goal[:3,3]
    if (not np.linalg.norm(error)<=.005 or
            not np.allclose(goal[:3,3]-base[:3,3],[0,0,.004],rtol=0,atol=.00001)):
        raise Rejected("hover offset")
    return dict(hover_error_m=error.tolist(),from_landing_m=(observed[:3,3]-base[:3,3]).tolist())


def palm_pose(checker,q):
    fk=checker.pp.pinocchio_model
    fk.compute_forward_kinematics(q)
    return np.linalg.solve(checker.scene.plan_from_slot,
                           fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())


def lift_residual(arm_rise,visual_rise):
    if not (.002<=visual_rise<.008 and abs(arm_rise-visual_rise)<=.002 and arm_rise<.009):
        raise Rejected("inconsistent or inadequate observed lift")
    return min(.005,.009-arm_rise)


def vertical_probe_route(checker,frames,pose,latched,dt,*,rise_m=.009,loaded_feedback=False):
    """Build an independent 9 mm clearance probe from the *second* grasp."""
    from full_shelf_recipe_close96 import solve_palm_translation,check_lift_prefix
    initial=checker.start.copy()
    ids=checker.indices
    bias=np.asarray(latched)-initial[ids]
    if not 0<rise_m<=.009 or not 0<dt<=.1 or not np.max(abs(bias))<=(.009 if loaded_feedback else .005):
        raise Rejected("second lift starts outside its measured branch")
    up=checker.scene.plan_from_slot[:3,2]
    t=np.linspace(0.,1.,61)
    route=[]
    try:
        for rise in np.diff(rise_m*t**3*(10.-15.*t+6.*t*t)):
            correction=solve_palm_translation(checker,up*rise,joint_step_max=.003)
            checker.start[ids]+=correction
            route.append(checker.start[ids].copy())
    finally:
        checker.start=initial
    path=np.asarray(route)
    drive=path+bias
    limits=np.asarray(checker.pp.joint_limits)[ids]
    checks={}
    for key,start,nodes in (("measured",initial[ids],path),("drive",latched,drive)):
        v=np.diff(np.vstack((start,start,nodes,nodes[-1])),axis=0)/dt
        if not (np.all(nodes>=limits[:,0]) and np.all(nodes<=limits[:,1]) and
                np.max(abs(v))<=.9 and np.max(abs(np.diff(v,axis=0)))<=2.5*dt):
            raise Rejected("second lift rate or joint limit")
        if frames.audit(start,nodes)["status"]!="shelf_arm_frames_passed":
            raise Rejected("second lift leaves lane")
        checks[key]=check_lift_prefix(checker,pose,nodes,arm_reference=start)
    return drive,checks


def jaw_center_delta(palm,pose):
    """Lateral residual of the fitted cylinder axis at the working pad depth."""
    axis=pose[:3,2]
    point=palm[:3,3]+.024*palm[:3,2]
    lateral=palm[:3,1]
    radial=pose[:3,3]-point
    residual=float(lateral@(radial-axis*(axis@radial)))
    if not np.isfinite(residual) or abs(residual)>.003:
        raise Rejected("lateral estimate outside open adjustment envelope")
    return lateral*np.clip(residual,-.0006,.0006)


def cylinder_pad_targets(palm,pose):
    """Intersect the visual axis with the mid-width plane of both pads."""
    local=np.linalg.solve(palm,pose)
    axis=local[:3,2]
    if not np.isfinite(local).all() or abs(axis[0])<.94:
        raise Rejected("bottle axis not across the pads")
    cross=local[:3,3]-axis*(local[0,3]/axis[0])
    if abs(cross[1])>.003 or not .012<=cross[2]<=.040:
        raise Rejected("bottle outside open pad reach")
    # Keep the original jaw axis; independent shelf sweeps decide reachable depth.
    depths=[.020,.023,.017,.025]
    return cross,[(mm,float(cross[2]-z)) for z in depths
                  if abs(cross[2]-z)<=.012 for mm in (32,28,24)]


def regrasp_screen(checker,frames,pose,dt,model,*,align=False,axial=False):
    """Open-hand axial shifts only. No robot motion or reuse of old lift proof."""
    from full_shelf_recipe_close96 import solve_palm_translation, observed_palm_grasp_height, verify_preclose_pads
    from carry_check import contact_depths,verify_sweep
    if not np.isfinite(pose).all() or not .8<abs(pose[0,2])<=1.00001 or not 0<dt<=.1:
        raise Rejected("invalid side alignment or clock")
    initial=checker.start.copy()
    ids=checker.indices
    basis=checker.scene.plan_from_slot[:3,:3]
    t=np.linspace(0.,1.,81)
    weights=np.diff(t**3*(10.-15.*t+6.*t*t))
    limits=np.asarray(checker.pp.joint_limits)[ids]
    result=[]
    shift=np.zeros(3)
    if align:
        fk=checker.pp.pinocchio_model
        fk.compute_forward_kinematics(initial)
        palm=np.linalg.solve(checker.scene.plan_from_slot,
                             fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
        shift=jaw_center_delta(palm,pose)
    candidates=[(10,0.),(12,0.)]
    if align:
        candidates.extend([(10,.0006),(12,.0006),(10,.001),(12,.001)])
    if axial:
        if not align:
            raise Rejected("axial shift requires palm registration")
        cross,candidates=cylinder_pad_targets(palm,pose)
        shift=palm[:3,1]*cross[1]
    for mm,advance in candidates:
        if advance and any(x["verified"] for x in result):
            break
        offset_xyz=pose[:3,2]*(.001*mm)+shift
        if advance:
            offset_xyz+=advance*palm[:3,2]
        row=dict(shift_mm=mm,advance_m=advance,verified=False,lateral_shift_m=shift.tolist())
        if axial:
            row.update(axis_in_palm_m=cross.tolist(),pad_z_m=float(cross[2]-advance),
                       palm=palm.tolist())
        result.append(row)
        try:
            route=[]
            for w in weights:
                correction=solve_palm_translation(checker,basis@offset_xyz*w,
                                                  joint_step_max=.003)
                checker.start[ids]+=correction
                route.append(checker.start[ids].copy())
            path=np.asarray(route)
            vel=np.diff(np.vstack((initial[ids],initial[ids],path,path[-1])),axis=0)/dt
            if not (np.all(path>=limits[:,0]) and np.all(path<=limits[:,1])
                    and np.max(abs(vel))<=.9 and np.max(abs(np.diff(vel,axis=0)))<=2.5*dt):
                raise Rejected("regrasp joint or rate limit")
            if frames.audit(initial[ids],path)["status"]!="shelf_arm_frames_passed":
                raise Rejected("regrasp crosses lane")
            row["closure_checks"]=[]
            for offset in (0.,-.001,.001):
                shifted=pose.copy()
                shifted[:3,3]+=offset*pose[:3,2]
                checker.place(shifted,initial)
                if contact_depths(checker.world):
                    raise Rejected("open hand starts in contact")
                verify_sweep(checker.world,initial[ids],path,{})
                grasp_height=observed_palm_grasp_height(checker,shifted,model.z[-1])
                radius=float(np.interp(grasp_height,model.z,model.radius))
                sample=dict(axial_offset_m=offset,axial_m=grasp_height,radius_m=radius,sweep=[])
                row["closure_checks"].append(sample)
                verify_preclose_pads(checker,shifted,checker.start.copy(),radius,
                                     step_m=.00015,diagnostics=sample["sweep"])
            row.update(verified=True,arm_path=path.tolist())
        except Rejected as exc:
            row["reason"]=str(exc)
        finally:
            checker.start=initial.copy()
    return result


def probe(guard,frame,target,planner,package,nominal,model,arm,grip,out,report,*,colors,opening):
    from full_shelf_recipe_close96 import solve_palm_translation, check_lift_prefix
    from shared_exit import SharedExitCheck
    from full_shelf_recovery_probe import matrix
    from dataset_station import capture
    hold = guard.hold
    report["status"]="supported_center_precheck"
    proof=report["center_probe"]=dict(steps=0)
    dx=center_step(package,model.z[-1],nominal)
    segments=min(9,int((abs(nominal[:,0].mean()-package[0,3]-.5*model.z[-1]*package[0,2])-.002)/abs(dx)))
    proof["requested_m"]=dx*segments
    checker=SharedExitCheck(hold.env,target,frame,planner)
    start=checker.start[checker.indices].copy()
    if (not guard.held() or guard.shelf_arm_frames is None or
            not np.max(abs(start-arm))<=.005):
        raise Rejected("unsupported initial grasp")
    dt=float(hold.env.control_timestep)
    basis=checker.scene.plan_from_slot[:3,:3]
    fk=checker.pp.pinocchio_model
    def finger_reference():
        q=checker.start.copy()
        q[checker.indices]=hold.joints_now()[4:11]
        fk.compute_forward_kinematics(q)
        m=fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
        return np.linalg.solve(checker.scene.plan_from_slot,m)
    initial=finger_reference()
    p=np.r_[package[:3,3]+.5*model.z[-1]*package[:3,2],1.]
    local=np.linalg.solve(initial,p)
    t=np.linspace(0.,1.,41)[1:]
    def ramp(u):
        return u**3*(10.-15.*u+6.*u**2)
    proof["unload_m"]=.0008
    displacements=np.vstack([np.column_stack((dx*(i+ramp(t)),np.zeros_like(t),
                                   .0008*ramp(np.minimum(1.,2*(t+i))))) for i in range(segments)])
    origin=checker.start.copy()
    route=[]
    for delta in np.diff(np.vstack((np.zeros(3),displacements)),axis=0):
        dq=solve_palm_translation(checker,basis@delta,joint_step_max=.003)
        checker.start[checker.indices]+=dq
        route.append(checker.start[checker.indices].copy())
    checker.start=origin
    route=np.array(route)
    drive=arm+(route-start)
    limits=np.asarray(checker.pp.joint_limits)[checker.indices]
    for name,q,path in (("measured",start,route),("drive",arm,drive)):
        v=np.diff(np.vstack((q,q,path,path[-1])),axis=0)/dt
        if not (np.max(abs(v))<=.9 and np.max(abs(np.diff(v,axis=0)))<=2.5*dt
                and np.all(path>=limits[:,0]) and np.all(path<=limits[:,1])):
            raise Rejected("supported path violates dynamics or limits")
        if guard.shelf_arm_frames.audit(q,path)["status"]!="shelf_arm_frames_passed":
            raise Rejected("supported path violates arm lane")
        proof[name]=check_lift_prefix(checker,package,path,arm_reference=q,deck_slide=True)
    capture(hold.env.get_obs(),out/"before_center.npz",include_right_head=True)
    guard.begin_lift(frame[:3,2])
    guard.phase="supported_roll"
    guard.require_bilateral_roll=True
    report["status"]="supported_center_guarded_stop"
    try:
        proof["segments"]=[]
        previous=0.
        for leg in np.split(drive,segments):
            if len(proof["segments"])==segments-1:
                trace_unloading(guard,target,out)
            actual=hold.joints_now()[4:11]
            if guard.shelf_arm_frames.audit(actual,leg)["status"]!="shelf_arm_frames_passed":
                raise Rejected("measured entry invalidates segment lane")
            for q in np.vstack((leg,np.repeat(leg[-1:],12,axis=0))):
                proof["steps"]+=1
                guard.step(q,grip)
                if not guard.held() or np.max(abs(hold.joints_now()[4:11]-q))>.005:
                    raise Rejected("lost support grasp or arm tracking")
            shift=(finger_reference()@local-p)[:3]
            proof["segments"].append(shift.tolist())
            progress=shift[0]*np.sign(dx)
            if not (.00025 <= progress-previous <= .003 and np.linalg.norm(shift[1:])<=.002):
                raise Rejected("encoder displacement inconsistent with supported slide")
            previous=progress
        report["status"]="supported_center_probe_ran"
    finally:
        capture(hold.env.get_obs(),out/"after_center.npz",include_right_head=True)
        point=np.array([0.,0.,.5*model.z[-1],1.])
        proof["audit_center_delta_m"]=(frame[:3,:3].T@((matrix(target)-guard.lift_start)@point)[:3]).tolist()
        proof["last"]=guard.lift_measurement
        proof["encoder_delta_m"]=((finger_reference()@local-p)[:3]).tolist()
    open_supported(guard,frame,target,planner,package,model,drive[-1],grip,out,report,colors,opening,nominal)
