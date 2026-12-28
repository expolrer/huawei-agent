"""Offline RGB-D side-fall proposals. No simulator state or impact parameters in the estimator."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from radial_pose import RadialProfile, DepthView, axes
from short_bottle_upright_audit import read_views
from full_shelf_visual_probe import fixed_view_pairs
from recovery import Rejected, foreground


def changed(before, current, box, *, revealed=False):
    a,b,_ = fixed_view_pairs(before,current)
    pieces = []
    for k,(depth,_,K,T) in b.items():
        old = a[k][0]
        mask = (depth>old+.008)&(old>.08) if revealed else old>depth+.008
        pts,_ = foreground(depth+.0005,np.where(mask,depth+.05,depth),K,T,box,with_pixels=True)
        pieces.append(pts)
    if len(pieces)<2:
        raise Rejected("insufficient stable views")
    return np.vstack(pieces)


def vacated_front_evidence(before,after,nominal):
    """Require rays through the original upper body, not just new nearby pixels."""
    cameras=("head","right_head")
    if any(k not in before or k not in after for k in cameras):
        raise Rejected("missing fixed head view")
    old,new,_=fixed_view_pairs(before,{k:after[k] for k in cameras})
    evidence={}
    for name in cameras:
        if name not in old:
            raise Rejected("head camera moved after contact")
        depth,_,k,t=old[name]
        current=new[name][0]
        if depth.shape!=current.shape:
            raise Rejected("head depth dimensions changed")
        # Select the crop using only the original view, before evaluating the change.
        for fraction in (.65,.45):
            crop=np.asarray(nominal,float).copy()
            crop[0,2]+=fraction*(crop[1,2]-crop[0,2])
            _,(y,x)=foreground(depth,depth+.05,k,t,crop,with_pixels=True)
            if len(y)>=12:
                break
        revealed=np.isfinite(current[y,x]) & (current[y,x]>depth[y,x]+.008)
        n=int(revealed.sum())
        if n<12 or n<.5*len(y):
            raise Rejected("original front instance not visibly displaced")
        evidence[name]=dict(upper_pixels=len(y),revealed=n,start_fraction=fraction)
    return evidence


def side_depth_profile(mesh,model):
    """Preserve the end rims of regular cans without changing the grip catalog."""
    from full_shelf_temporal_track import ring_profile
    try:
        profile=ring_profile(mesh,mean_facets=True)
    except Rejected:
        return model
    if (abs(profile.z[-1]-model.z[-1])>.0001 or
            abs(profile.radius.max()-model.radius.max())>.0005):
        raise Rejected("side profile does not match the catalog")
    return profile


def centered_side_estimate(before,after,nominal,model,*,with_points=False):
    """No impact direction required. Fit both orientations, reserving the wrist for verification."""
    from full_shelf_temporal_track import radial_depth
    if any(key not in before or key not in after for key in ("head","right_head","wrist")):
        raise Rejected("missing independent views")
    heads={key:after[key] for key in ("head","right_head")}
    if np.linalg.norm(heads["head"][3][:3,3]-heads["right_head"][3][:3,3])<.02:
        raise Rejected("duplicate head views")
    if any(np.linalg.norm(after["wrist"][3][:3,3]-v[3][:3,3])<.02 for v in heads.values()):
        raise Rejected("duplicate wrist view")
    evidence=vacated_front_evidence(before,heads,nominal)
    h,r=float(model.z[-1]),float(np.max(model.radius))
    center=nominal.mean(axis=0)
    center[2]=nominal[0,2]+.004+r
    box=center+np.array([[-.61*h,-1.4*r,-r+.005],[.61*h,1.15*r,r+.002]])
    pts=changed(before,heads,box)
    if len(pts)<65 or np.ptp(pts[:,0])<.65*h:
        raise Rejected("insufficient centered sidewall")
    def solve(sign):
        def decode(x):
            axis=np.array([sign,x[3],x[4]])
            axis/=np.linalg.norm(axis)
            return center+x[:3]-.5*h*axis,axis
        def residual(x):
            o,u=decode(x)
            length=(pts-o)@u
            return model.residual(np.column_stack((length,np.linalg.norm(pts-o-length[:,None]*u,axis=1))))
        fits=[least_squares(residual,[dx,0.,0.,0.,0.],loss="cauchy",f_scale=.0015)
              for dx in (-.008,0.,.008)]
        best=min(fits,key=lambda f:f.cost)
        if not best.success or not np.isfinite(best.x).all():
            raise Rejected("sidewall optimization failed")
        p,u=decode(best.x)
        pose=np.eye(4)
        pose[:3,:3]=np.column_stack((*axes(u),u))
        pose[:3,3]=p
        return best,pose
    (best,pose),(other,reverse)=sorted(map(solve,(-1.,1.)),key=lambda pair:pair[0].cost)
    if not best.cost*1.25<other.cost or not np.all(abs(best.x)<=[.020,.010,.003,.15,.06]):
        raise Rejected("ambiguous or off-center sidewall")
    good=best.fun<.003
    if good.sum()<65 or good.mean()<.70 or np.ptp(pts[good,0])<.65*h:
        raise Rejected("unsupported sidewall fit")
    def count(view,transform):
        z,_,k,cam=view
        prediction=radial_depth(model,transform,z.shape,k,cam)
        visible=np.isfinite(prediction)
        matches=visible & (z>.08) & (abs(z+.0005-prediction)<.0015)
        return int(matches.sum()),int(visible.sum())
    scores={k:count(after[k],pose) for k in ("head","right_head","wrist")}
    if any(n<30 or n<.90*total for n,total in scores.values()):
        raise Rejected("unconfirmed centered depth projection")
    wr=scores["wrist"][0]
    rival=count(after["wrist"],reverse)[0]
    if wr-rival<5:
        raise Rejected("wrist cannot distinguish both ends")
    proposal=dict(origin_m=pose[:3,3].tolist(),axis=pose[:3,2].tolist(),inliers=int(good.sum()),
                current_depth=scores,opposite_wrist=rival,original_slot=evidence,
                motion_authorized=False)
    return (proposal,pts[good]) if with_points else proposal


REST_ENTRIES={
    ("29","lit"):("e7820e4066e2c825e76fda1772ea77d7c947f5ee9f5e27f41f37f0e3cc9f653d",
                  "ba0c129e5f07ba8f6e42c11dd0da7168b8090d97ae8d1a8a73117861320a83cf"),
    ("29","MonsterEnergyDrink"):("4c5c8527f3dc157d93e24f0ce3a40c5113e98d25f76aba7d94b67c39fcd3b222",
                                 "3e6b097c2a38063a8f3bdf530361f9a396a3b48d5c17c2deed52395dc9fd04ba"),
    ("96","BerryEnergyCan"):("af8bce3e5578d700764849889f2066e27238867bc94bc7bd16c7823c56d4def7",
                             "48c5cd104b311ed5277a08ae277b9ecb94b88df2b7d70ee5a1e5fe3bc8c89f5c"),
}


LEVEL_ENTRIES={
    ("96","BerryEnergyCan"):("13168de6d543b6acea78da135dff0b38a3d7b7f1ac1369b7ad5d23c2ed3e7ac7",
                             "763df236cfccfbe6ee48e9358b24e11df300254decad42f3b8661278cf7365d8"),
}


REST_GRIPS={
    "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def":("8a6544d65a97aa612ff54c287dcea85900f55120bd63c14fbd262fe82f4c6136",85),
    "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f":("1ad318514fbf9ca4c396e1589fac85e49119b370807eff4dd4d654f3ecc46418",84),
    "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba":("ab7dfea1c6bca2f090abf72e86f102a81eac6330a5e91067022a166bb4616ec5",83),
    "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0":("80c83fd4d8a7c581d424c2af5e86768729385ecd2f87ba0d5dd2ccbbc19190cd",84),
    REST_ENTRIES["29","lit"][0]:("53d71852d2bf978dc9e08df75bd561397db6a56c0885cb61e217e120bdeb2b07",80),
    REST_ENTRIES["96","BerryEnergyCan"][0]:("bbdfeea0341c05b0947bd0d52362c070c928beeada507d3f8ed6670f5c8be483",83),
}


def registered_closure_review(receipts,entry,packet,station):
    """Audit independent fixture replays before registering any lift."""
    import hashlib
    prior,doc=map(json.loads,(entry,packet))
    first,=prior["trials"]
    trial,=doc["trials"]
    v=trial["active_view"]
    trace=v["closure_contact_trace"]
    if (any(d["loaded_product_actors"]!=108 or d["aligned_stations_sha256"]!=station
            or not d["row_gap3"] for d in (prior,doc))
            or any(first[k]!=trial[k] for k in ("slot","case","nominal_box_shelf_m"))
            or any(t["disturbance_source"]!="centered_rest_fixture" for t in (first,trial))
            or first["active_view"]["status"]!="open_approach_and_pad_geometry_verified"
            or first["active_view"]["closure_commands"]!=0
            or first["active_view"]["approach_commands"]!=v["approach_commands"]
            or not v["station_recheck"]["consistent"] or not v["held_confirmed"]
            or len(trace)!=v["closure_commands"] or len(trace)<8
            or any(row["command"]!=i for i,row in enumerate(trace,1))
            or any(not row["held"] or not row[side]["passes_grasp_check"]
                   for row in trace[-8:] for side in ("left","right"))):
        raise Rejected("unmatched registered closure")
    forces=np.asarray([[row[k]["force_n"] for k in ("left","right")] for row in trace],float)
    if not (np.isfinite(forces).all() and forces.min()>=0 and forces.max()<=50 and forces[-8:].min()>0):
        raise Rejected("invalid closure force")
    for item in (first,trial):
        view=item["active_view"]
        audit=view["contact_verdict"]
        if ((view["trajectory_sha256"],view["sweep_sha256"])!=receipts or audit["steps"]<=0
                or any(audit[k] for k in ("initial_collisions","disturbance_collisions","collisions"))
                or audit["surface"]["hits"] or audit["surface"]["steps"]!=audit["steps"]+800
                or audit["disturbance_steps"]!=800 or audit["surface"]["tests"]<=0):
            raise Rejected("incomplete registered contact audit")
    if (v["closure_admission"]["entry_sha256"]!=hashlib.sha256(entry).hexdigest()
            or v["status"]!="grasp_confirmed_without_lift" or v["held_tail"]!=[True]*8
            or not v["encoder_closure"]["latched"] or v["shelf_arm_frames"]["status"]!="shelf_arm_frames_passed"):
        raise Rejected("missing registered closure evidence")
    return dict(case=trial["case"],slot=trial["slot"],commands=len(trace),peak_n=float(forces.max()),
                tail_min_n=float(forces[-8:].min()),sha256=hashlib.sha256(packet).hexdigest())


def rest_grip_proof(receipts,entry,packet,station):
    import hashlib
    digest=hashlib.sha256(packet).hexdigest()
    expected,steps=REST_GRIPS.get(receipts[0],(None,None))
    if digest!=expected:
        raise Rejected("wrong rest grip proof")
    if receipts in REGISTERED_ENTRY_PROOFS.values():
        registered_closure_review(receipts,entry,packet,station)
    doc=json.loads(packet)
    trial,=doc["trials"]
    v=trial["active_view"]
    audit=v["contact_verdict"]
    if (doc["aligned_stations_sha256"]!=station or trial["disturbance_source"]!="centered_rest_fixture"
            or v["closure_admission"]["entry_sha256"]!=hashlib.sha256(entry).hexdigest()
            or (v["trajectory_sha256"],v["sweep_sha256"])!=receipts
            or v["status"]!="grasp_confirmed_without_lift" or v["closure_commands"]!=steps
            or v["held_tail"]!=[True]*8 or not v["encoder_closure"]["latched"]
            or v["shelf_arm_frames"]["status"]!="shelf_arm_frames_passed"
            or any(audit[k] for k in ("initial_collisions","disturbance_collisions","collisions"))
            or audit["surface"]["hits"] or audit["surface"]["steps"]!=audit["steps"]+800
            or audit["disturbance_steps"]!=800 or audit["surface"]["tests"]<=0):
        raise Rejected("incomplete rest grip proof")
    return digest


REGISTERED_ENTRY_PROOFS={
    ("29","SakeBottle"):("c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba",
                         "1a6048e27945ada4ff447c948a01140dcba2ff57543aa79ccf7d6d078f60491a"),
    ("29","AmberLagerBottle"):("c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f",
                               "75bd1079690812ae55ee95edf912e10067c90f6c36b59fa8a01f01b22bdb498b"),
    ("29","PearCiderBottle"):("153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def",
                              "18279add78de90bd3c8e2084fd11c9effba0fb961ae19d775178e9d7e7d61fc6"),
    ("96","MineralWater"):("999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0",
                           "9be899e225904976b1dde0d93621b8c0f25624381fd4a81d9af953ecae2ada2d"),
}


def wheat_entry(folder,station):
    import hashlib
    from payload_geometry import visual_matrix
    def read(path,digest):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise Rejected("unreviewed wheat evidence: "+path.name)
        return raw
    doc=read(folder.parent/"full_shelf_visual_readback.json","5a01440be8fda5b4538b8520d43ae41d6a42f382d8733b183b28cc47c1dd0e66")
    proof=read(folder/"dry_grasp.json","c7e9c5cda098e7b195b9ef95ab7e4d29e63c46436619b702f8dacd84d64f55aa")
    sweep=read(folder/"sync_diagnostic.json","55209220ab1cedf3f5f713665a47f88ac4e292d12639d72f39d9200de0c8fe59")
    pose=json.loads(read(folder/"visual_pose.json","50acc189b4e3da313f2bbf95266bc346bd42a5f9bb9993ecdc73cc3e534517d1"))
    calibration=read(folder.parents[2]/"jawCalibration96.EfXtCH3q/vision/WheatBeerCan_tip/calibration.json",
        "ef34772a9e5bb2979f911ca595e2e7e38cfccd277863274542d5efb735b63ef2")
    plan,check=json.loads(proof),json.loads(sweep)
    row=plan["candidates"][9]
    sync=row["sync_probe"]
    measured=list(measured_jaw_sweeps(calibration,np.asarray(sync["finger_drives"])))
    if (check["status"]!="interpolated_hover_geometry_verified" or check["arm_commands"]
            or check["motion_authorized"] is not False or check["sync_steps"]!=184
            or check["extra_sweeps"]!=[k for k,_ in measured] or not row["matched_pads"]
            or plan["arm_commands"] or plan["closure_commands"] or sync["commands"]
            or sync["status"]!="synchronous_sweep_checked" or sync["motion_authorized"] is not False
            or json.loads(doc)["trials"][0]["active_view"]["proposal"]!=pose):
        raise Rejected("incomplete synchronized evidence")
    slot=registered_scene(folder,"WheatBeerCan",station,sync_digest=hashlib.sha256(sweep).hexdigest())
    if slot!=(4,4,1):
        raise Rejected("incorrect wheat station")
    recipe=dict(visual_pose_shelf=visual_matrix(dict(upright=pose["axis"],origin_m=pose["origin_m"])).tolist(),
                measured_start_arm_rad=plan["arm_seed_measured_rad"],measured_start_jaws_m=plan["jaw_seed_measured_m"],
                shape_wrist_check=True,radial_rays=True,sim_preopen_m=min(row["virtual_open_m"]),
                wheat_schedule=sync["finger_drives"],jaw_calibration=calibration)
    return recipe,dict(row,approach=row["narrowing_preview"]),tuple(hashlib.sha256(x).hexdigest() for x in (proof,sweep)),slot


def registered_scene(folder,case,station,*,sync_digest=None):
    """Verify the passive run before the independent live entry checks."""
    from stock_contact_audit import ARM_LINKS,pre_motion_rejection
    from types import SimpleNamespace
    doc=json.loads((folder.parent/'full_shelf_visual_readback.json').read_bytes())
    rows=[t for t in doc['trials'] if t['case']==case]
    if (len(rows)!=1 or folder.name!=case+'_tip' or doc['loaded_product_actors']!=108
            or doc['aligned_stations_sha256']!=station or doc['row_gap3']['counts']!=[36]*3
            or rows[0]['disturbance_source']!='centered_rest_fixture'):
        raise Rejected("registered station or stock changed")
    view=rows[0]['active_view']
    status=view.get('sweep_status')
    if sync_digest is not None:
        import hashlib
        raw=(folder/"sync_diagnostic.json").read_bytes()
        if (case!="WheatBeerCan" or hashlib.sha256(raw).hexdigest()!=sync_digest
                or sync_digest!="55209220ab1cedf3f5f713665a47f88ac4e292d12639d72f39d9200de0c8fe59"):
            raise Rejected("unregistered synchronized sweep")
        status=json.loads(raw)["status"]
    fall,before,surface,audit=[json.loads((folder/(name+'_contacts.json')).read_bytes())
                              for name in ('disturbance','before_motion','surface','recovery')]
    reason=pre_motion_rejection(SimpleNamespace(require_clear_fall=True),fall,before,surface)
    if reason:
        raise Rejected(reason)
    if (fall['steps']!=800 or surface['steps']!=800 or surface['tests']<800
            or view['arm_commands']!=0 or view['motion_authorized'] is not False
            or status!='interpolated_hover_geometry_verified'
            or view['fixture']!='synthetic_rest' or audit['steps']!=0 or audit['hits']
            or audit['hz']!=100 or audit['disturbance_steps']!=800
            or not all(audit['arm_shapes'].get(link,0)>0 for link in ARM_LINKS)):
        raise Rejected("invalid passive contact record")
    return tuple(rows[0]['slot'])


def registered_entry_check(plan,check,case):
    band=plan['shape_screen']['registration']
    hover=check.get('return_hover',{})
    recipe=plan['checked_recipe']
    preview=plan['candidates'][recipe['candidate_index']]['carry_preview']
    if (band['registration']['sku']!=case or band['mesh_check']['mesh_band_passed'] is not True
            or recipe['simulation_commands']!=0 or not recipe['release_not_checked']
            or check['phase']!='return_hover' or check['status']!='interpolated_hover_geometry_verified'
            or not 0<=hover.get('endpoint_error_m',float('inf'))<=.005
            or hover.get('sample_count')!=20*len(preview['arm_path_rad'])
            or hover.get('status')!='dry_sweep_checked'
            or len(hover.get('projected_bases_m',[]))!=hover['sample_count']
            or any([row['lateral_mm'] for row in hover.get(k,[])]!=[0,1,-1]
                   or any(row['support_contacts'] or row['samples']<hover['sample_count']
                          for row in hover[k]) for k in ('measured','drive'))
            or [leg['name'] for leg in check['legs']]!=preview['completed_prefix']
            or not 0<=check['legs'][-1]['tilt_deg']<=8):
        raise Rejected("incomplete registered bottle sweep")


def rest_entry_recipe(host,case,proof,sweep):
    import hashlib
    digests=tuple(hashlib.sha256(b).hexdigest() for b in (proof,sweep))
    registered=REGISTERED_ENTRY_PROOFS.get((host,case))==digests
    if not registered and not any(table.get((host,case))==digests for table in (REST_ENTRIES,LEVEL_ENTRIES)):
        raise Rejected("unverified rest entry path or sweep")
    plan,check=map(json.loads,(proof,sweep))
    if registered:
        registered_entry_check(plan,check,case)
    if (plan["arm_commands"] or check["arm_commands"] or plan["closure_commands"]
            or check["status"]!="interpolated_hover_geometry_verified"):
        raise Rejected("not a dry rest plan")
    recipe=plan["checked_recipe"]
    candidate=plan["candidates"][recipe["candidate_index"]]
    recipe.update(shape_wrist_check=True,radial_rays=True,
                  sim_preopen_m=min(candidate["carry_preview"]["start_closed_jaws_m"])+.005)
    return recipe,candidate,digests


def passive_band(sku,mesh,result):
    from bottle_registration import registered_sites
    from shape_skill import library
    return registered_sites(library(),sku,mesh,result['axis'][0])


def centered_rest_screen(hold,shelf,target,before,settled,nominal,search,model,out,*,planner,published,assets):
    import trimesh
    from full_shelf_visual_probe import matrix,sensor_views,package_asset
    from review_fallen_neighbors import verified_layout
    slot,records=verified_layout(published,nominal)
    sku=records[slot[:2]]
    mesh=trimesh.load(package_asset(assets,sku),force="mesh")
    after=sensor_views(settled,np.linalg.inv(matrix(shelf)))
    try:
        result,points=centered_side_estimate(before,after,nominal,side_depth_profile(mesh,model),with_points=True)
    except Rejected as e:
        return dict(status="centered_pose_rejected",reason=str(e),motion_authorized=False,arm_commands=0)
    import os
    extra={}
    if os.getenv('SIM_BOTTLE_REGISTRATION_SCREEN')=='1':
        extra['registered_band']=passive_band(sku,mesh,result)
    plan=screen_fit(hold,shelf,target,nominal,model,out,result,points,planner,published,**extra)
    return dict(plan,motion_authorized=False,fixture="synthetic_rest")


def early_fall_warning(before, sequence, nominal):
    """Advisory stop only. Consume consecutive fixed-camera RGB-D frames in order."""
    nominal=np.asarray(nominal,float)
    if nominal.shape!=(2,3) or not np.isfinite(nominal).all() or np.any(nominal[1]<=nominal[0]):
        raise Rejected("invalid nominal slot")
    h=nominal[1,2]-nominal[0,2]-.008
    r=(nominal[1,0]-nominal[0,0]-.008)/2
    if h<=0 or r<=0:
        raise Rejected("empty nominal slot")
    previous=None
    for tick,current in enumerate(sequence,1):
        pair={k:current[k] for k in ("head","right_head") if k in current}
        if len(pair)!=2 or set(pair)-set(before) or len(fixed_view_pairs(before,pair)[1])!=2:
            raise Rejected("missing stable stereo observation")
        if previous is not None:
            try:
                sign=direction_sign(before,[previous,pair],nominal,h,r)
                evidence=vacated_front_evidence(before,pair,nominal)
            except Rejected:
                pass
            else:
                return dict(status="lateral_fall_warning",frame=tick,sign=sign,
                            evidence=evidence,motion_authorized=False)
        previous=pair
    return dict(status="unconfirmed",motion_authorized=False)


def touch_watcher(before,nominal,window=5):
    """Observe consecutive backoff frames only. A warning never authorizes motion."""
    previous=None
    def observe(log,command,current):
        nonlocal previous
        prior=log.get("warning",{})
        if prior.get("status") in ("lateral_fall_warning","observation_rejected"):
            return
        tick=command-log["first_command"]
        try:
            if window not in (5,10) or tick!=prior.get("frame",0)+1 or not 1<=tick<=window:
                raise Rejected("unexpected post-touch timing")
            pair={k:current[k] for k in ("head","right_head") if k in current}
            sequence=[pair] if previous is None else [previous,pair]
            notice=early_fall_warning(before,sequence,nominal)
            previous=pair
        except Rejected as exc:
            notice=dict(status="observation_rejected",reason=str(exc),motion_authorized=False)
        log["warning"]=dict(notice,frame=tick,command=command)
    return observe


class NoEarlyDirection(Rejected):
    """Neither side has enough changed depth pixels to indicate motion."""


def direction_sign(before, early, nominal, height, radius):
    low = nominal[0,2]+.004
    center = nominal[:,0].mean()
    box = nominal.copy()
    box[:,0] = center+np.array([-1.,1.])*height
    box[0,2] = low+.50*height
    votes = []
    lateral_evidence=False
    for view in early:
        pts = changed(before,view,box)
        lateral = pts[:,0]-center
        right,left = (int(np.sum(s*lateral>radius+.003)) for s in (1,-1))
        lateral_evidence |= max(right,left)>=10
        if len(pts)<15:
            continue
        if max(right,left)>=10 and max(right,left)>4*min(right,left):
            votes.append(1 if right>left else -1)
    if not lateral_evidence and len(early) in (5,10):
        raise NoEarlyDirection("ambiguous fall direction: no early lateral displacement")
    if len(votes)<2 or min(votes)!=max(votes):
        raise Rejected("ambiguous fall direction")
    return votes[0]


def axial_crop(crop,base,height,radius,slope,offset):
    """Continue a slanted long body beyond the original near-wall depth strip."""
    result=crop.copy()
    reach=height*slope/np.hypot(1.,slope)
    y=base[1]+offset
    result[0,1]=min(crop[0,1],y+min(0.,reach)-radius-.003)
    result[1,1]=max(crop[1,1],y+max(0.,reach)+radius+.003)
    return result


def estimate(before,early,after,nominal,model,*,extend=False,with_points=False,follow=False):
    height,radius = float(model.z[-1]),float(model.radius.max())
    sign = direction_sign(before,early,nominal,height,radius)
    floor = nominal[0,2]+.004
    base = nominal.mean(axis=0)
    base[2] = floor+radius
    crop = nominal.copy()
    crop[:,0] = np.sort(base[0]+sign*np.array([-.8*radius,height+2*radius]))
    crop[:,1] = base[1]+np.array([-2.5,1.25])*radius
    # Extended fit assumes a level axis at one radius over the shelf.
    # Points higher than the diameter plus the fit tolerance cannot be inliers.
    crop[:,2] = floor+np.array([.006,2*radius+(.003 if extend else .012)])
    pts = changed(before,after,crop)
    if len(pts)<65:
        raise Rejected("no continuous shelf surface")
    xx = (pts[:,0]-base[0])*sign
    lo,hi = np.quantile(xx,[.02,.98])
    if hi-lo<.48*height:
        raise Rejected("short axial span")
    # Initialize from the moving upper body, not from the original upright lane.
    central = pts[(xx>lo+.08*height)&(xx<hi-.08*height)]
    if len(central)<25:
        raise Rejected("insufficient body samples")
    slope,offset = np.polyfit(sign*(central[:,0]-base[0]),central[:,1]-base[1],1)
    added = 0
    if extend:
        # Fit only the near body, before considering newly exposed surfaces.
        def wall(v):
            y = pts[:,1]-base[1]-v[0]-v[1]*xx
            return np.hypot(y/np.hypot(1.,v[1]),pts[:,2]-base[2])-radius
        offset,slope = least_squares(wall,[offset+.3*radius,slope],loss="cauchy",f_scale=.0025).x
        if abs(slope)>.65 or abs(offset)>radius:
            raise Rejected("unresolved central sidewall")
        if follow:
            wide=axial_crop(crop,base,height,radius,slope,offset)
            outside=changed(before,after,wide)
            outside=outside[(outside[:,1]<crop[0,1]) | (outside[:,1]>crop[1,1])]
            sx=(outside[:,0]-base[0])*sign
            sy=(outside[:,1]-base[1]-offset-slope*sx)/np.hypot(1.,slope)
            pts=np.vstack((pts,outside[np.hypot(sy,outside[:,2]-base[2])<=radius+.003]))
        crop[1,1]=base[1]+2.5*radius
        extra=changed(before,after,crop,revealed=True)
        sx=(extra[:,0]-base[0])*sign
        sy=(extra[:,1]-base[1]-offset-slope*sx)/np.hypot(1.,slope)
        keep=np.hypot(sy,extra[:,2]-base[2])<radius+.003
        extra=extra[keep]
        added=len(extra)
        pts=np.vstack((pts,extra))
        offset-=.3*radius
    def decode(v):
        u = np.array([sign,v[2],0.])
        return base+[sign*v[0],v[1],0.], u/np.linalg.norm(u)
    def residual(v):
        p,u = decode(v)
        a = (pts-p)@u
        r = np.linalg.norm(pts-p-a[:,None]*u,axis=1)
        return model.residual(np.column_stack((a,r)))
    solutions=[]
    starts = [lo,hi-height,.5*(lo+hi-height)]
    if extend:
        starts.extend(np.linspace(-.5*radius,1.5*radius,9))
    for start in starts:
        v = np.array([start,offset+slope*start+.3*radius,slope])
        fit = least_squares(residual,v,loss="cauchy",f_scale=.0025,max_nfev=65)
        p,u=decode(fit.x)
        err=residual(fit.x)
        ok=err<.003
        if ok.sum()<65:
            continue
        along=(pts[ok]-p)@u
        span=np.ptp(np.quantile(along,[.02,.98]))/height
        if span<.65 or np.mean(ok)<.70:
            continue
        score=float(np.mean(np.minimum(err,.006)**2))
        solutions.append((score,p,u,float(span),int(ok.sum())))
    if not solutions:
        raise Rejected("no consistent supported fit")
    score,p,u,span,n=min(solutions,key=lambda x:x[0])
    if any(np.linalg.norm(p-x)> .004 and cost<score+1e-6 for cost,x,*_ in solutions):
        raise Rejected("ambiguous axial position")
    v,w=axes(u)
    cloud=model.support_points(64)@np.column_stack((v,w,u)).T+p
    tests=[DepthView.measured(z,k,np.linalg.inv(t)).conflict(cloud) for z,_,k,t in after.values()]
    seen=[r for r in tests if r]
    if len(seen)<2 or max(r["conflict_rate"] for r in seen)>.16:
        raise Rejected("depth reprojection conflict")
    proposal=dict(origin_m=p.tolist(),axis=u.tolist(),span=span,inliers=n,total=len(pts),views=seen,revealed=added)
    if with_points:
        return proposal,pts[residual([sign*(p[0]-base[0]),p[1]-base[1],u[1]/abs(u[0])])<.003]
    return proposal


def supported_estimate(*args,with_points=False):
    try:
        return estimate(*args,with_points=with_points)
    except Rejected as exc:
        if str(exc) not in ("no consistent supported fit","ambiguous axial position"):
            raise
        try:
            return estimate(*args,extend=True,with_points=with_points)
        except Rejected as extended:
            model=args[4]
            if (str(exc)!="no consistent supported fit" or str(extended)!=str(exc)
                    or model.z[-1]<6*model.radius.max()):
                raise
            return estimate(*args,extend=True,with_points=with_points,follow=True)


def fresh_entry(before,views,nominal,model,out,inverse,*,arm_trial=None):
    if arm_trial is not None:
        if (arm_trial.get("status")!="shoulder_touch_and_return_verified"
                or arm_trial.get("stage")!="retreat" or not arm_trial.get("touch")):
            raise Rejected("unverified arm retreat")
        return after_touch_entry(before,views,nominal,model,out,inverse,arm_trial["touch"])
    if (out/"shoulder_touch.npz").exists() or (out/"after_touch_001.npz").exists():
        raise Rejected("post-touch view requires the same episode touch history")
    early=[read_views(out/f"early_{i:03}.npz",inverse) for i in range(1,5)]
    early.append(read_views(out/"disturbed_005.npz",inverse))
    return fit_entry(before,early,views,nominal,model)


def after_touch_entry(before,views,nominal,model,out,inverse,touch,*,with_points=False):
    """Only fixed heads during finger retreat. Pre-contact snapshots have no fall signal."""
    frames=touch.get("backoff_frames",[])
    first=touch.get("first_command")
    window=touch.get("observation_window",5)
    if (not touch.get("loaded") or type(first) is not int or first<1 or window not in (5,10)
            or len(frames)!=window or (window==10 and not touch.get("warning"))):
        raise Rejected("incomplete post-touch sequence")
    early=[]
    for i,row in enumerate(frames,1):
        name=f"after_touch_{i:03}.npz"
        if row["file"]!=name or row["command"]!=first+i:
            raise Rejected("unexpected post-touch timing")
        current=read_views(out/name,inverse)
        early.append({k:current[k] for k in ("head","right_head")})
    touch["vacated_front"]=vacated_front_evidence(before,views,nominal)
    warning=touch.get("warning")
    try:
        result=fit_entry(before,early,views,nominal,model,with_points=with_points)
    except NoEarlyDirection:
        if not warning or warning.get("status")!="unconfirmed":
            raise
        proposal,points=centered_side_estimate(before,views,nominal,model,with_points=True)
        check_touch_warning(warning,first,proposal["axis"],window)
        proposal["source"]="post_touch_stereo_wrist"
        result=entry_pixels(before,views,model,proposal,points,with_points=with_points)
        touch["delayed_fit"]=dict(source=proposal["source"],current_depth=proposal["current_depth"],
                                  motion_authorized=False)
    if warning is not None:
        fitted=result[0]
        axis=fitted["axis"] if with_points else fitted["catalog_pose"]["upright"]
        check_touch_warning(warning,first,axis,window)
    return result


def check_touch_warning(warning,first,axis,window=5):
    """A live warning can veto a conflicting replay fit, never authorize motion."""
    axis=np.asarray(axis,float)
    tick=warning.get("frame")
    if (axis.shape!=(3,) or not np.isfinite(axis).all() or type(tick) is not int
            or warning.get("motion_authorized") is not False or warning.get("command")!=first+tick):
        raise Rejected("incomplete live post-touch observation")
    if window not in (5,10):
        raise Rejected("invalid retreat observation window")
    if warning.get("status")=="unconfirmed" and tick==window:
        return
    if (warning.get("status")!="lateral_fall_warning" or not 2<=tick<=window
            or warning.get("sign") not in (-1,1) or warning["sign"]*axis[0]<=0):
        raise Rejected("live retreat warning conflicts with final target fit")


def fit_entry(before,early,views,nominal,model,*,with_points=False):
    proposal,points=supported_estimate(before,early,views,nominal,model,with_points=True)
    return entry_pixels(before,views,model,proposal,points,with_points=with_points)


def entry_pixels(before,views,model,proposal,points,*,with_points=False):
    p,u=map(np.asarray,(proposal["origin_m"],proposal["axis"]))
    r=model.radius.max()+.004
    box=np.sort([p,p+model.z[-1]*u],axis=0)+np.array([[-r],[r]])
    pixels=[]
    old,current,_=fixed_view_pairs(before,views)
    for name,(depth,_,k,t) in current.items():
        bg=np.where(old[name][0]>depth+.008,depth+.05,depth)
        pts,(y,x)=foreground(depth+.0005,bg,k,t,box,with_pixels=True)
        axial=(pts-p)@u
        radial=np.linalg.norm(pts-p-axial[:,None]*u,axis=1)
        ok=model.residual(np.column_stack((axial,radial)))<.003
        pixels.extend((name,int(i),int(j)) for i,j in zip(y[ok],x[ok]))
    if len(pixels)<65 or len({p[0] for p in pixels})<2:
        raise Rejected("insufficient fixed-camera target evidence")
    if with_points:
        return proposal,points
    return dict(catalog_pose=dict(origin_m=p.tolist(),upright=u.tolist())),pixels


def measured_jaw_sweeps(raw,drives):
    import hashlib,json
    if hashlib.sha256(raw).hexdigest()!="ef34772a9e5bb2979f911ca595e2e7e38cfccd277863274542d5efb735b63ef2":
        raise Rejected("jaw calibration changed")
    data=json.loads(raw)
    rows=data["readback"]
    if (data["status"]!="stationary_readback_only" or len(rows)!=48 or len(drives)!=184
            or not np.array_equal([r["drive"] for r in rows],drives[:48])
            or not np.all(drives[48:]==drives[47])):
        raise Rejected("different calibration commands")
    measured=np.asarray([r["jaws_m"] for r in rows])
    desired=.02+.03*drives[:,None]
    bound=np.ceil(np.max(abs(measured-desired[:48]))*1e6)/1e6
    # Last measured aperture is extrapolated only for the constant-drive tail.
    yield "stationary_extrapolated",np.pad(measured,((0,len(drives)-48),(0,0)),mode="edge")
    for left,right in ((1,1),(-1,-1),(1,-1),(-1,1)):
        yield f"bound_{left}_{right}",desired+bound*np.array([left,right])


def audit_tip_sweep(checker,screen,height,dt,report,*,progress=None,sync_only=None):
    """Offline FK only. Check the interpolated motion with a nominal rigid grasp."""
    from full_shelf_recipe_close96 import slow_interpolation,verify_open_replay,loaded_segment,check_lift_prefix
    from shelf_arm_frames import require_arm_frames
    recipe=screen["checked_recipe"]
    row=screen["candidates"][recipe["candidate_index"]]
    preview=row["carry_preview"]
    package=np.asarray(recipe["visual_pose_shelf"])
    arm=checker.indices
    start=checker.start.copy()
    route=slow_interpolation(start[arm],np.asarray(row["approach"]["arm_path_rad"]),4)
    report["phase"]="open"
    if progress:
        progress("open",len(route))
    require_arm_frames(checker,start[arm],route,report)
    if sync_only is None:
        report["entry"]=verify_open_replay(checker,package,route,diagnostics=report.setdefault("entry_checks",[]))
    else:
        from full_shelf_recipe_close96 import verify_sim_preopen
        drives=verify_sim_preopen(checker,package,route,min(row["virtual_open_m"]))
        if not np.array_equal(drives,sync_only["finger_drives"]):
            raise Rejected("different synchronized finger commands")
        report["sync_steps"]=len(drives)
        import os
        if os.getenv("SIM_WHEAT_READBACK"):
            from pathlib import Path
            raw=Path(os.environ["SIM_WHEAT_READBACK"]).read_bytes()
            report["extra_sweeps"]=[]
            for name,widths in measured_jaw_sweeps(raw,drives):
                report["phase"]="open_"+name
                verify_sim_preopen(checker,package,route,min(row["virtual_open_m"]),extra_widths=widths)
                report["extra_sweeps"].append(name)
                if progress:
                    progress(name,len(route))
    paths=preview["prefix_arm_paths_rad"]
    centers=preview["retreat_corridor"]["payload_centers_shelf_m"]
    phases=preview["completed_prefix"]
    if len(paths)!=len(centers)+2 or phases!=["lift"]+[
            f"retreat_corridor_{i+1:02}" for i in range(len(centers))]+["right_in_aisle"]:
        raise Rejected("unexpected carry sequence")
    q=start.copy()
    q[arm]=route[-1]
    q[checker.jaws]=preview["start_closed_jaws_m"]
    fk=checker.pp.pinocchio_model
    def palm():
        fk.compute_forward_kinematics(q)
        return np.linalg.solve(checker.scene.plan_from_slot,
            fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix())
    attachment=np.linalg.solve(palm(),package)
    report["legs"]=[]
    for i,(phase,path) in enumerate(zip(phases,paths)):
        report["phase"]=phase
        origin=q[arm].copy()
        checker.start=q.copy()
        from full_shelf_recipe_close96 import loaded_turn
        segment=loaded_turn if phase=="right_in_aisle" and len(path)>31 else loaded_segment
        _,nodes=segment(origin,np.asarray(path),origin,origin,dt)
        if progress:
            progress(phase,len(nodes))
        audit=dict(name=phase,commands=len(nodes))
        report["legs"].append(audit)
        require_arm_frames(checker,origin,nodes,audit)
        audit["samples"]=check_lift_prefix(checker,palm()@attachment,nodes,arm_reference=origin)
        if i and any(x["support_contacts"] for x in audit["samples"]):
            raise Rejected("unexpected support in airborne preview")
        q[arm]=nodes[-1]
        pose=palm()@attachment
        audit["tilt_deg"]=float(np.degrees(np.arccos(np.clip(pose[2,2],-1.,1.))))
        if i:
            center=pose[:3,3]+.5*height*pose[:3,2]
            audit["center_error_m"]=float(np.linalg.norm(center-centers[min(i,len(centers))-1]))
            if audit["center_error_m"]>.005:
                raise Rejected("FK center deviates from planned corridor")
    if audit["tilt_deg"]>8:
        raise Rejected("FK upright endpoint missing")
    report["status"]="interpolated_prefix_geometry_verified"
    if preview.get("stage")=="fixed_center":
        from full_shelf_recipe_close96 import return_preview
        report.update(phase="return_hover",status="rejected")
        audit=report["return_hover"]={}
        checker.start=q.copy()
        origin=q[arm].copy()
        route=np.asarray(preview["arm_path_rad"],float)
        bridge=preview["bridge_samples"]
        if (route.shape!=(bridge+preview["reverse_samples"],7) or not 0<bridge<len(route)
                or not np.isfinite(route).all()
                or np.max(abs(np.diff(np.vstack((origin,route)),axis=0)))>.0150001):
            raise Rejected("invalid fixed return knots")
        dense=slow_interpolation(origin,route,20)
        if len(dense)!=20*len(route) or not np.allclose(dense[19::20],route,atol=1e-8,rtol=0):
            raise Rejected("return interpolation changed knots")
        refined=dict(preview,arm_path_rad=dense,bridge_samples=20*bridge,
                     reverse_samples=20*(len(route)-bridge))
        audit["sample_count"]=len(dense)
        if progress:
            progress("return_hover",len(dense))
        samples=return_preview(checker,checker,pose,origin,origin,refined,audit,nominal_only=True)
        err=float(np.linalg.norm(samples[-1,:3,3]-np.asarray(preview["hover_pose_shelf"])[:3,3]))
        audit["endpoint_error_m"]=err
        if not np.isfinite(samples).all() or err>.005 or samples[-1,2,2]<np.cos(np.radians(5)):
            raise Rejected("return hover endpoint mismatch")
        report["status"]="interpolated_hover_geometry_verified"


def screen_pose(hold,shelf,target,before,settled,nominal,search,model,out,*,planner,published,
                check_instance_pixels=False):
    from full_shelf_visual_probe import sensor_views, matrix
    inverse=np.linalg.inv(matrix(shelf))
    early=[read_views(out/f"early_{i:03}.npz",inverse) for i in range(1,5)]
    early.append(read_views(out/"disturbed_005.npz",inverse))
    args=(before,early,sensor_views(settled,inverse),nominal,model)
    report=dict(arm_commands=0,status="no_pose")
    try:
        estimator=fit_entry if check_instance_pixels else supported_estimate
        result,points=estimator(*args,with_points=True)
    except Rejected as exc:
        return dict(report,reason=str(exc))
    return screen_fit(hold,shelf,target,nominal,model,out,result,points,planner,published)


def screen_after_touch(hold,shelf,target,before,settled,nominal,search,model,out,*,trial,planner,published,assets=None,entry_sink=None):
    """Never reuse the pre-touch settled frame or execute the proposed motion."""
    from full_shelf_visual_probe import matrix
    stopped=dict(arm_commands=0,motion_authorized=False)
    if trial.get("status")!="shoulder_touch_and_return_verified" or trial.get("stage")!="retreat":
        return dict(stopped,status="incomplete_retreat")
    inverse=np.linalg.inv(matrix(shelf))
    try:
        after=read_views(out/"upright_empty_retreat.npz",inverse)
        result,points=after_touch_entry(before,after,nominal,model,out,inverse,trial["touch"],with_points=True)
        from review_fallen_neighbors import verified_layout,inspect_column,edge_depth_review,edge_screen_only
        if assets is None:
            raise Rejected("missing neighboring product catalog")
        slot,slots=verified_layout(published,nominal)
        review=inspect_column(before,after,nominal,model,result,slot,slots,assets)
        stopped["column_review"]=review
        if review["warning"]=="edge_check_post_and_rear":
            review["edge"]=edge_depth_review(after,nominal,model,result,slot,published)
        if review["warning"]!="no_lateral_warning" and not edge_screen_only(review):
            return dict(stopped,status="require_new_view",reason=review["warning"])
    except (Rejected,OSError,KeyError,ValueError) as exc:
        return dict(stopped,status="require_new_view",reason=str(exc))
    import os
    band=None
    if os.getenv('SIM_BOTTLE_REGISTRATION_SCREEN')=='1':
        import trimesh
        from full_shelf_visual_probe import package_asset
        sku=slots[slot[:2]]
        mesh=trimesh.load(package_asset(assets,sku),force="mesh")
        band=passive_band(sku,mesh,result)
    transfer={}
    plan=dict(screen_fit(hold,shelf,target,nominal,model,out,result,points,planner,published,
                         require_sweep=True,registered_band=band,transfer=transfer),
              motion_authorized=False,column_review=review)
    if plan.get("sweep_status")!="interpolated_hover_geometry_verified":
        return plan
    # Reobserve after planning; never hand a pre-impact image to the entry check.
    from full_shelf_visual_probe import sensor_views
    try:
        live=sensor_views(hold.env.get_obs(),inverse)
        fit,pixels=fresh_entry(before,live,nominal,model,out,inverse,arm_trial=trial)
        pose=fit["catalog_pose"]
        displacement=float(np.linalg.norm(np.subtract(pose["origin_m"],result["origin_m"])))
        angle=float(np.degrees(np.arccos(np.clip(np.dot(pose["upright"],result["axis"]),-1.,1.))))
        if not (displacement<=.001 and angle<=1.):
            raise Rejected("post-touch target moved during planning")
        from full_shelf_recipe_close96 import entry_alignment
        from payload_geometry import visual_matrix
        alignment=entry_alignment(plan["swept_start"],visual_matrix(pose),hold.joints_now())
        plan["station_recheck"]=alignment
        if not alignment["consistent"]:
            raise Rejected("post-touch observation or station differs from swept approach")
        refreshed=dict(result,origin_m=pose["origin_m"],axis=pose["upright"])
        live_review=inspect_column(before,live,nominal,model,refreshed,slot,slots,assets)
        if live_review["warning"]=="edge_check_post_and_rear":
            live_review["edge"]=edge_depth_review(live,nominal,model,refreshed,slot,published)
        if (live_review["warning"]!=review["warning"] or
                (live_review["warning"]!="no_lateral_warning" and not edge_screen_only(live_review))):
            raise Rejected(live_review["warning"])
        plan["entry_recheck"]=dict(source="arm_touch_probe",pixels=len(pixels),
                                   displacement_m=displacement,angle_deg=angle,column_review=live_review)
        if entry_sink is not None and live_review["warning"]=="no_lateral_warning":
            entry_sink.update(transfer)
    except (Rejected,OSError,KeyError,ValueError) as exc:
        plan.update(status="require_new_view",reason=str(exc))
    return plan


def post_touch_open(hold,shelf,target,before,settled,nominal,search,model,out,*,trial,planner,published,assets):
    """Simulation only: use the newly swept route and a new post-retreat observation."""
    from full_shelf_recipe_close96 import run_close
    transfer={}
    result=screen_after_touch(hold,shelf,target,before,settled,nominal,search,model,out,
                              trial=trial,planner=planner,published=published,assets=assets,entry_sink=transfer)
    if not transfer:
        return result
    plan,check=transfer["plan"],transfer["check"]
    recipe=plan["checked_recipe"]
    recheck=result["entry_recheck"]
    if (not result["station_recheck"]["consistent"] or recheck["source"]!="arm_touch_probe"
            or recheck["column_review"]["warning"]!="no_lateral_warning" or recheck["pixels"]<65
            or plan["arm_commands"] or plan["closure_commands"] or check["arm_commands"]
            or check["status"]!="interpolated_hover_geometry_verified" or check["phase"]!="return_hover"
            or recipe["simulation_commands"] or not recipe["release_not_checked"]
            or trial["touch"].get("observation_window")!=10 or not trial["touch"].get("loaded")):
        raise Rejected("post-touch entry missing live sweep evidence")
    candidate=plan["candidates"][recipe["candidate_index"]]
    preview=candidate["carry_preview"]
    local=dict(recipe,shape_wrist_check=True,radial_rays=True,
               sim_preopen_m=min(preview["start_closed_jaws_m"])+.005)
    execution=run_close(hold,shelf,target,before,hold.env.get_obs(),nominal,search,model,out,
                        recipe=local,candidate=candidate,planner=planner,slowdown=4,
                        verify_occluded=True,trace_contacts=True,approach_only=True,
                        side_fall_entry=True,shelf_cell_root=published,arm_trial=trial)
    return dict(result,entry=execution,arm_commands=execution["approach_commands"],status=execution["status"])


def screen_fit(hold,shelf,target,nominal,model,out,result,points,planner,published,*,require_sweep=False,registered_band=None,transfer=None):
    import os
    from full_shelf_visual_probe import matrix
    from full_shelf_supported_transfer import screen_grasps
    from shelf_arm_frames import cell_from_verified_shelf
    inverse=np.linalg.inv(matrix(shelf))
    report=dict(arm_commands=0,status="pose_only",proposal=result)
    (out/"visual_pose.json").write_text(json.dumps(result,allow_nan=False))
    fit=dict(upright=result["axis"],origin_m=result["origin_m"])
    try:
        cell=cell_from_verified_shelf(published,nominal)
        extra={}
        if registered_band is not None:
            if (registered_band['motion_authorized'] is not False or
                    any(os.getenv(k)!='1' for k in ('SIM_SHAPE_PROPOSALS','SIM_RECOVERED_TEMPLATES_ONLY',
                                                    'CONTACT_LANE_FIT','CONTACT_REFINE'))):
                raise Rejected('registration is passive only')
            extra['registered_band']=registered_band
            report['registered_band']=registered_band
        screen=screen_grasps(hold,shelf,target,fit,points,nominal,model,planner,**extra,
                             check_approach=True,diagnose=True,approach_mode="shared_fallen_screen",
                             recenter=True,aisle_front_y=cell.front,reverse_return=True,
                             free_return_yaw=True,axis_depth_extent=True,staged_insertion=True,
                             raise_during_withdrawal=True,search_retreat_corridor=True,
                             jaw_sweep_step_m=.0001 if os.environ.get("CONTACT_REFINE")=="1" else None,
                             shelf_cell=cell,candidate_limit=48 if os.environ.get("CONTACT_CENTER") in ("1","body","level","geometry","heel") else 12)
        (out/"dry_grasp.json").write_text(json.dumps(screen,allow_nan=False))
        if os.getenv("SIM_WHEAT_DENSE"):
            import hashlib
            from pathlib import Path
            from shared_exit import SharedExitCheck
            from shelf_arm_frames import ShelfArmFrames
            from payload_geometry import visual_matrix
            raw=Path(os.environ["SIM_WHEAT_DENSE"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!="c7e9c5cda098e7b195b9ef95ab7e4d29e63c46436619b702f8dacd84d64f55aa":
                raise Rejected("synchronized evidence changed")
            prior=json.loads(raw)["candidates"][9]["sync_probe"]
            row=screen["candidates"][9]
            if prior["status"]!="synchronous_sweep_checked" or prior!=row.get("sync_probe"):
                raise Rejected("synchronized preview did not reproduce")
            carry=Path(os.environ["SIM_SYNC_WHEAT"]).read_bytes()
            if hashlib.sha256(carry).hexdigest()!=prior["source"]:
                raise Rejected("carry evidence changed")
            candidate=dict(row,approach=row["narrowing_preview"],
                           carry_preview=json.loads(carry)["candidates"][9]["diagnostic_carry"])
            dry=dict(checked_recipe=dict(candidate_index=0,visual_pose_shelf=visual_matrix(fit)),
                     candidates=[candidate])
            checker=SharedExitCheck(hold.env,target,matrix(shelf),planner)
            checker.shelf_arm_frames=ShelfArmFrames(checker,cell)
            audit=dict(status="rejected",arm_commands=0,motion_authorized=False)
            try:
                audit_tip_sweep(checker,dry,model.z[-1],float(hold.env.control_timestep),audit,
                                sync_only=prior,progress=lambda s,n:print("SYNC_SWEEP",s,n,flush=True))
            except Rejected as exc:
                audit["reason"]=str(exc)
            (out/"sync_diagnostic.json").write_text(json.dumps(audit,allow_nan=False))
        report.update(status=screen["status"],count=len(screen["candidates"]))
        if (require_sweep or os.environ.get("CONTACT_TIP_AUDIT")=="1") and "checked_recipe" in screen:
            from shared_exit import SharedExitCheck
            from shelf_arm_frames import ShelfArmFrames
            checker=SharedExitCheck(hold.env,target,matrix(shelf),planner)
            checker.shelf_arm_frames=ShelfArmFrames(checker,cell)
            audit=dict(status="rejected",arm_commands=0)
            try:
                audit_tip_sweep(checker,screen,model.z[-1],float(hold.env.control_timestep),audit,
                                progress=lambda stage,n: print("TIP_SWEEP_START",stage,n,flush=True))
            except Rejected as exc:
                audit["reason"]=str(exc)
            (out/"tip_sweep.json").write_text(json.dumps(audit,allow_nan=False))
            report["sweep_status"]=audit["status"]
            if require_sweep and audit["status"]=="interpolated_hover_geometry_verified":
                if transfer is not None:
                    transfer.update(plan=screen,check=audit)
                report["swept_start"]={key:screen["checked_recipe"][key] for key in
                    ("visual_pose_shelf","measured_start_arm_rad","measured_start_jaws_m")}
    except Rejected as exc:
        report["reason"]=str(exc)
    # Simulator pose is read only for scoring after perception and planning finish.
    actual=inverse@matrix(target)
    report["audit"]=dict(axis_deg=float(np.rad2deg(np.arccos(np.clip(actual[:3,2]@result["axis"],-1.,1.)))),
                         origin_error_m=float(np.linalg.norm(actual[:3,3]-result["origin_m"])))
    return report


def main(folder,assets):
    from full_shelf_visual_probe import package_asset
    data=json.loads((folder/"full_shelf_visual_readback.json").read_text())
    for row in data["trials"]:
        case=row["case"]
        src=folder/(case+"_tip")
        if row.get("front_track",{}).get("reasons"):
            print(json.dumps(dict(case=case,arm_commands=0,reason="tracking veto")),flush=True)
            continue
        sku={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}.get(case,case)
        # Preserve the older direct bottle-directory interface as well as the full catalog.
        asset=package_asset(assets,sku) if (assets/"shelf").is_dir() else assets/(sku+".glb")
        model=RadialProfile.from_glb(asset)
        def view(name):
            return read_views(src/(name+".npz"),np.array(row["shelf_from_world"]))
        record=dict(case=case,arm_commands=0)
        try:
            args=(view("upright"),[view(f"early_{i:03}") for i in range(1,5)]+[view("disturbed_005")],
                  view("disturbed_100"),np.array(row["nominal_box_shelf_m"]),model)
            record["proposal"]=supported_estimate(*args)
        except Rejected as exc:
            record["reason"]=str(exc)
        # Evaluate only after the proposal is frozen.
        truth=row["samples"][-1]
        actual=np.array(truth["target_root_shelf_m"])
        record["audit"]=dict(z_from_deck_m=float(actual[2]-row["nominal_box_shelf_m"][0][2]-.004))
        if "proposal" in record:
            record["audit"]["base_error_m"]=float(np.linalg.norm(actual-record["proposal"]["origin_m"]))
        print(json.dumps(record,allow_nan=False),flush=True)


if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]),Path(sys.argv[2]))
