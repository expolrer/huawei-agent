"""Transfer grasp geometry, never a joint trajectory or a success label."""
from pathlib import Path
from typing import NamedTuple
import json
import numpy as np

EVIDENCE_ORDER = ("full_recovery", "held_hover", "grip_only", "entry_only", "geometry_only")


class ShapeTrial(NamedTuple):
    host: str
    sku: str
    entry: str = None
    grip: str = None
    closure_steps: int = None
    mirror_sweep: str = None
    prefix_lengths: tuple = ()
    disturbance_xy: tuple = (-1.,.08)


def mirror_entry_direction(trial, recipe, sweep_bytes):
    """Pin reverse disturbances to an independently checked zero-motion sweep."""
    import hashlib
    if not trial.mirror_sweep or hashlib.sha256(sweep_bytes).hexdigest()!=trial.mirror_sweep:
        raise ValueError("unreviewed mirror sweep")
    sweep=json.loads(sweep_bytes)
    pose=np.asarray(recipe["visual_pose_shelf"],float)
    if (pose.shape!=(4,4) or not np.isfinite(pose).all() or not -1.000001<=pose[0,2]<=-.2
            or sweep.get("status")!="interpolated_hover_geometry_verified"
            or sweep.get("arm_commands")!=0 or not 0<=sweep["return_hover"]["endpoint_error_m"]<=.005):
        raise ValueError("inconsistent mirror trajectory or endpoint")
    if trial.disturbance_xy not in ((-1.,.08),(-1.,0.)):
        raise ValueError("unreviewed simulated fall direction")
    return trial.disturbance_xy


REST_ENCODER_LIFTS = {
    "153e6c229d75f821ab6aedf233264b2237867cd4f22c9a1886a087dc2f363def":
        "ef6055b348b299d0017ba08d9f5ed74fc4df353cc16a2bfa920261bcf4c58fc4",
    "c80a52eb3c4dccdf915a638abd8034cbbe582062881ad10c4c93c52b8d498a8f":
        "1852b6c12a47549c0799ec183023f7121d1c4eead2a5b231a12683cfa8614565",
    "c03db3f4b27fa3c2b1e7bfb859ba5152e14710cda371d99dffc503588af82aba":
        "81eaf24a1981e55079e2ef50ba95d48875e6092f2785309b2b13ac414a7c6416",
    "999f79e14a621b55a266c467acbc39876d1c93f9d18d36cd836f29842ce4b7e0": "71f19db31cb1facd3c9bb43e3a324db4fbecbfa5ca8f7ea41807559a9b8f208e",
    "e7820e4066e2c825e76fda1772ea77d7c947f5ee9f5e27f41f37f0e3cc9f653d": "54e6a752aebfdf6ec32eb4c069191a28b1a5dfd3dba9eade16fdbf3401b278a9",
    "af8bce3e5578d700764849889f2066e27238867bc94bc7bd16c7823c56d4def7": "47ecfb106f053fdaf36494a909de39e044d713a4ae8b3d6008c1860c100900f9",
}

ENCODER_LIFTS = {
    "d76b9a4518d202926a398c117b37e0626f668b7da3e41f25441f5b0d5c60be7a": "692601d05aeb06af067e8b15631bb68bc660f3fa171ea9df4b347d6a310995f4",
    "e80cc06c8ed0d9481a4660529db8b05ec293d536e4352881dd065f74f82786e0": "78ecb3e69267122e548007c15a2fa93502296beed65d8d2497922639a2d8dbec",
}

# Indexed by the exact dry trajectory, not by the SKU or its shape family.
SHAPE_TRIALS = {
    "e80cc06c8ed0d9481a4660529db8b05ec293d536e4352881dd065f74f82786e0": ShapeTrial("96", "GenericRedWineBottle",
        entry="7663616d733991a497c34bb333dfc92e6caecdafb981bfcf1e50427df792da3d",
        grip="b1106a083f94ab96af9c73276a489129e2dd5843e311517e53587aabc3c0a4be", closure_steps=87,
        mirror_sweep="6349ff8238666e831899672500b85528ff156a2b1b120661debef4436cb8949b", disturbance_xy=(-1.,0.),
        prefix_lengths=(6,3,6,6,6,6,6,6,6,6,6,16,16,25,25,25)),
    "d76b9a4518d202926a398c117b37e0626f668b7da3e41f25441f5b0d5c60be7a": ShapeTrial("29", "MonsterEnergyDrink",
        entry="aabd3258813bd95579f30b5faa32671182678a7615b29b6f37e038386ffc5ebf",
        grip="6d22314b829464050efe030aa9b254673d68b621c537c800266ffb9e48b17248", closure_steps=85,
        mirror_sweep="8b9f5555d104a172fc63a53590e46d95a39d2a2402395304b671b03ae49797ae",
        prefix_lengths=(6,3,4,4,4,4,4,4,4,4,4,16,16)),
    "d39d8c3e9400c0b356a96b2e35805ff23631b21e02e29a3854ca75acafc31028": ShapeTrial("96", "GenericRedWineBottle",
        entry="d738e649fc3440c2b2f03f3401e597493c166bc0b54c197540dd6a97bf6e9764",
        grip="1acef373419467d1ddea520adcbe1fd886af19f1b4c32ef1872a3db7b3705099", closure_steps=89,
        mirror_sweep="71802611077ed40729b3f40d41a2ad855f8f898cca62ec447eb4da48f6002316", disturbance_xy=(-1.,0.),
        prefix_lengths=(6,3,6,6,6,6,6,6,6,6,6,16,16,25,25,25)),
    "17581d79f7a3563f10d94dc4cdec76180c241364f85debe283d0e6f49c721b03": ShapeTrial("29", "BlackCoffeeCan",
        mirror_sweep="2c5b00790299aff05efc4f7b24abe57a37d7d20e7b00d999fe91d5324eb771c1",
        prefix_lengths=(6,3,4,3,3,4,31)),
    "c6433d4a9144ea628bf4ee518eb6296b3b42756c60c8a911c564c4aa964a2be7": ShapeTrial("29", "MilkCoffeeCan",
        mirror_sweep="8d715e110dbcf095a4b06e071d13ac48fdb290812d71f195d778c7c03e0e6d28",
        prefix_lengths=(6,3,3,3,4,3,3,4,31)),
    "0e356bd6c6d2576ff7c0f5ecf556b075cd39d513bb396bd3d562685232c5d12e": ShapeTrial("29", "cola",
        entry="3588a9acbf4f9cdb196887951adc877e68ad993a131867c4ff96309cb72bb813",
        grip="b35c04118a1cce3b11b1166e86b56b208ea5d90b976345e2cfdd3a5c40fe2dbb", closure_steps=97,
        mirror_sweep="874cb20c7d65ad390f06bf8677043894be36131106c9de39ccaba2b565c1a0cf",
        prefix_lengths=(6,3,5,5,5,5,5,5,5,5,5,5,5,20,18)),
    "65a5dc5e50130666305eb271d608d322e196f0369777e44e8e43acf954229a3b": ShapeTrial("96", "GenericRedWineBottle",
        entry="c4ff4048031dfe07ce42b4ccb65243beb30a7280c72c768d495a69368a000eed",
        grip="83c8640b6f745dfec6fcd4f6a2fe83e8764b718a12755b68217e2fcb79e321c0", closure_steps=88,
        mirror_sweep="d6e5d749c42b3ddff8b6ee75f7add0045ced9b1d31de69d248d5da65ee40d43b", disturbance_xy=(-1.,0.),
        prefix_lengths=(6,3,6,6,6,6,6,6,6,6,6,16,16,25)),
    "e379d1b74122c2b70ca5072eeba8ae308466f8b0467cba6f9425f84ea25c080d": ShapeTrial("29", "MonsterEnergyDrink",
        entry="4d13089e5378a489345a9fd4527eec97f3f6d7fecf3be5f33ca9af636e3a465b",
        grip="37feeea85dc63d85d65ba1ac55c15b68c0c09e1f4e255103d198e47b66effd18", closure_steps=86,
        mirror_sweep="c649f0aea07f908407ea490ba93a11c2302ec55fdc8430b25ffddc293047c63e",
        prefix_lengths=(6,3,4,4,4,4,4,4,4,4,4,16,16)),
    "372d3ec1f0e40a232113485f7c22ee3a397b32b2fdc507c4ec93a059e59ac5b8": ShapeTrial("29", "cola",
        entry="be54e7bbc8b80a47285c55f2d43e5eb68fe6ae7cb002c4910045e8a32ee4d26a",
        grip="636f411d5859c2fd44e8bca6c944ec21af6b6107c7e3a97f25278cd0e627eb38", closure_steps=98,
        mirror_sweep="216470a427106762ae9a4909f5a0bcb3b104d7146852bd001ce74c2672a1424f",
        prefix_lengths=(6,3,5,5,5,5,5,5,5,5,5,5,5,20,18)),
    "ba08608a0c50bedf0c4e77db4f674713049aa1efbde9de983bb63e9949bb6a81": ShapeTrial("96", "CherrySodaCan",
        "00eced8c0da054e9253e75e191a77416e5f4670cf330f9c26856487511ed4106",
        "e547837273e561b9fcb89b3fa4dbdf1b9b433f43edc0644cbafbe2a4c382b99e", 81,
        mirror_sweep="da10f465a4571cab1526de0579b5d1bf06df74996afdacf9f3dc2b5d2a9cc41e",
        prefix_lengths=(6,3,4,3,3,4,31)),
    "31dc0a39a30bfa4b89a265c45ae216c339b2d5c5403be8a59bdeeaa86ce8e4b4": ShapeTrial("29", "AppleJuicePET",
        "6a08f849e5570a7c710dcd1cb4cd86fc93d4999e0f23563494e1c83a9d180f5f",
        "383d419d77828625dd33c073ac5d409bcfde1f5a6e053a3dc698d693df3290dd", 74),
    "b400ff42fe73e180063b548cb340e3d578bf07884ce374e40f824edfbd5f7187": ShapeTrial("96", "MilkCoffeeCan",
        "2f97d30001cfde741bcec1adb63f5b7767a1ca2f671b24b5449f48e17dc27727",
        "b72083039a894bc8fa18001c723299a111ea9fd4b3cab14b57f260dbdfa6cd29", 81),
    "b8f0896eaca485384d6ab367d61eb4bdf68fd674d09dc15fd021f4a2fb848688": ShapeTrial("29", "YogurtDrinkBottle",
        "7da690cb8e513d1d1bec208b16f0c866683e65829556979f8947928e03f9fe08",
        "dbd4c131a9a0d2e951e0ec062a1f67e34064168f973408a5c3078aa19a4a7d50", 87),
    "4acc09ba8d9eeb4142c5378dc790bfe3ba4d210dae3463ab0b1775fc2b46923c": ShapeTrial("96", "GrapefruitSodaCan",
        "7685f1aadb9b19340bd543cb5a6105df3a35ffe5d4bfc560b1d8e75cf0ddeabe",
        "316fc0999419612d77493833594d4c6e0261166f808575b9420ecdb044aaa9d3", 87),
    "acca28b94609437b1099bad7cf25d9f237df01456cec88d955f1402f0b2ac73c": ShapeTrial("29", "AppleJuicePET"),
    "69a178bee1987b60f3e89c2e1aa5ba13f4af4007ddb60ed5474c183e41715e7d": ShapeTrial("29", "MilkCoffeeCan"),
}


def profile_home_views(views):
    """Use bin centers for truncated simulated millimetre depth, once, before fitting."""
    corrected={}
    for name,(z,rgb,k,pose) in views.items():
        valid=np.isfinite(z)&(z>0)
        mm=z[valid].astype(float)*1000
        if not len(mm) or np.max(abs(mm-np.rint(mm)))>.002:
            raise ValueError("expected raw simulated millimetre depth")
        corrected[name]=(np.where(valid,z+.0005,z),rgb,k,pose)
    return corrected


def family(rad):
    r = rad / np.max(rad)
    if np.median(r[55:61]) > .84:
        return "can"
    if np.median(r[47:54]) < .65:
        return "long_neck"
    return "shouldered"


def upper_wall_bands(z,radius):
    """Candidate contact heights for a simulated brush, independent of SKU."""
    z=np.asarray(z,float)
    radius=np.asarray(radius,float)
    if (z.ndim!=1 or len(z)<3 or z.shape!=radius.shape or not np.isfinite([z,radius]).all()
            or z[0]!=0 or np.any(np.diff(z)<=0) or np.any(radius<0) or radius.max()<=0):
        raise ValueError("invalid contact profile")
    u=z/z[-1]
    bands=[]
    for f in (.84,.74,.68):
        lo,hi=f-.05,f+.05
        r=np.r_[radius[(u>=lo)&(u<=hi)],np.interp([lo,hi],u,radius)]
        if r.min()>=.97*radius.max():
            bands.append(f)
    return tuple(bands)


def placement_profile(model):
    """Select the home estimator from the live catalog cross-sections, never a SKU."""
    from radial_pose import barrel_band,cylindrical_body
    from recovery import Rejected
    z,r=np.asarray(model.z),np.asarray(model.radius)
    if (z.shape!=(65,) or r.shape!=z.shape or not np.isfinite([z,r]).all()
            or not .055<=z[-1]<=.4 or not np.allclose(z,np.linspace(0,z[-1],65),atol=2e-6,rtol=0)
            or not np.all(r>0) or not .015<r.max()<.075):
        raise Rejected("invalid placement profile")
    label=family(r)
    return dict(family=label,barrel=label=="can" and cylindrical_body(model),
                radius_span_mm=float(1000*np.ptp(barrel_band(model)[1])))


def band_radius(height,r,center):
    if min(center,height-center)<35:
        return None
    band=np.interp(center+np.arange(-10,11),np.linspace(0,height,65),r)
    if np.ptp(band)>2 or max(band)+5>=50:
        return None
    return float(band[10])


def proposals(height, radii, library, axis_x=1., *, transfer_only=False):
    """Millimetre profile from 65 catalog slices; return SI lateral grasp sites."""
    r = np.asarray(radii, float)
    if (r.shape != (65,) or not np.isfinite(r).all() or not np.all(r > 0)
            or not 55 <= height <= 400 or not .20 <= abs(axis_x) <= 1):
        raise ValueError("invalid package or axis")
    label = family(r)
    choices = []
    for ref in library:
        if not ref["recipe"]:
            continue
        q = np.asarray(ref["rad"], float)
        if family(q) != label:
            continue
        offset, angle, fraction, tilt, evidence = ref["recipe"]
        if transfer_only and evidence != "full_recovery":
            continue
        if evidence in ("held_hover","full_recovery"):
            digest = ref.get("hover_sha256" if evidence=="held_hover" else "recovery_sha256", "")
            if (ref.get("jaw_side") not in (-1, 1) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("missing template receipt or jaw orientation")
        shape = np.max(abs((r/r.max()-q/q.max())[2:63]))
        scale = max(abs(height/ref["height"]-1),abs(r.max()/q.max()-1))
        if shape > .22 or scale > .40:
            continue
        # Preserve the axial fraction and reject a rim, shoulder or ungraspable diameter.
        center = height * (.5 + offset/ref["height"])
        radius=band_radius(height,r,center)
        if radius is None:
            continue
        mode = "same" if shape < .01 and scale < .01 else "adapt"
        # Keep an exact profile first. Rank compatible transfers by demonstrated stage.
        rank = (mode != "same", EVIDENCE_ORDER.index(evidence), float(shape+scale), ref["sku"])
        choices.append((rank,dict(template=ref["sku"], evidence=evidence, mode=mode,
                         site=[float((center-height/2)/1000),float(-np.sign(axis_x)*angle),fraction,tilt],
                         preferred_jaw=ref.get("jaw_side"), source_hover_sha256=ref.get("hover_sha256"),
                         source_recovery_sha256=ref.get("recovery_sha256"),
                         source_exit_recheck_sha256=ref.get("exit_recheck_sha256"),
                         source_trajectory_sha256=ref.get("trajectory_sha256"),
                         source_grip_sha256=ref.get("grip_sha256"),
                         source_clearance_out_mm=ref.get("clearance_out_mm"),
                         source_yaw_deg=ref.get("yaw_deg"),
                         source_lateral_mm=ref.get("lateral_mm"),
                         source_pivot_stage=ref.get("pivot_stage"),
                         source_trim_axis=ref.get("trim_axis"),
                         source_fine_seat=ref.get("fine_seat"),
                         radius_mm=radius)))
    if not choices and not transfer_only:
        last=-np.inf
        for center in range(35,int(height*.5)+1):
            if center-last<10:
                continue
            radius=band_radius(height,r,center)
            if radius is None or radius<.85*r.max():
                continue
            last=center
            choices.append((center,dict(template=None,evidence="unverified",mode="geometry",
                site=[(center-height/2)/1000,float(-np.sign(axis_x)*65),.81,-8.],radius_mm=radius)))
    return label,[x for _,x in sorted(choices,key=lambda pair:pair[0])]


def jaw_motion_audit(view):
    """Offline only. Fetch logs left (-Y), right (+Y); palm motion includes jaw travel."""
    trace=view["lift_force_trace"]
    if not trace or [x["command"] for x in trace]!=list(range(1,len(trace)+1)):
        raise ValueError("incomplete lift command samples")
    q=np.array([view["preload_trace"][-1]["measured_m"]]+[x["measured_jaws_m"] for x in trace],float)
    delta=np.array([x["motion"]["translation_in_palm_m"] for x in trace],float)
    if (q.shape!=(len(trace)+1,2) or delta.shape!=(len(trace),3) or not np.isfinite(delta).all()
            or not np.isfinite(q).all() or np.any((q<0)|(q>.05))):
        raise ValueError("invalid measured jaw or palm history")
    midpoint=(q[:,1]-q[:,0])*.5
    shift=midpoint[1:]-midpoint[0]
    residual=delta.copy()
    residual[:,1]-=shift
    return dict(samples=len(trace),last_command=trace[-1]["command"],
                palm_y_mm=float(delta[-1,1]*1000),jaw_center_y_mm=float(shift[-1]*1000),
                peak_y_residual_mm=float(np.max(abs(residual[:,1]))*1000),
                peak_center_relative_mm=float(np.linalg.norm(residual,axis=1).max()*1000),
                motion_authorized=False)


def balance_sites(sites, model):
    """Rank already screened bands by uniform-density volume centroid, not measured mass."""
    z=np.asarray(model.z,float)
    r=np.asarray(model.radius,float)
    if (z.ndim!=1 or len(z)<2 or r.shape!=z.shape or not np.isfinite([z,r]).all()
            or np.any(np.diff(z)<=0) or np.any(r<0) or not r.max()>0):
        raise ValueError("invalid axial profile")
    weights=np.diff(z)*(r[:-1]**2+r[1:]**2)
    center=float(np.average((z[:-1]+z[1:])/2,weights=weights))
    return sorted(sites,key=lambda s:abs(z[-1]/2+s[0]-center)),center


def balanced_bands(sites, model):
    """Keep template orientation, testing only its segment toward the profile centroid."""
    _,center=balance_sites(sites,model)
    offset=center-model.z[-1]/2
    bands={}
    for old,angle,depth,tilt in sites:
        for ratio in (1.,.75,.5,.25):
            x=old+(offset-old)*ratio
            if abs(x-old)<.003:
                continue
            key=(round(x,6),angle,depth,tilt)
            bands[key]=(x,angle,depth,tilt)
    return balance_sites(list(bands.values()),model)[0]


def inner_pad_sites(sites, model):
    """Place the local round cross-section within the pad window, not at the fingertip."""
    unique={}
    for offset,angle,_,tilt in sites:
        z=float(model.z[-1]/2+offset)
        if min(z,model.z[-1]-z)<=.035:
            continue
        radius=float(np.interp(z,model.z,model.radius))
        if not .015<radius<.075:
            continue
        for depth in (.024,.022):
            fraction=depth/radius
            if .4<=fraction<=.95:
                unique[(offset,angle,fraction,tilt)]=None
    return list(unique)


def bridge_sites(height, radii, stock, axis_x):
    """Combine a recovered donor's axial band with a matching proven approach."""
    _, choices=proposals(height,radii,stock,axis_x)
    if any(c["mode"]=="same" and c["evidence"]=="full_recovery" for c in choices):
        return []
    grips={r.sku:r.grip for r in SHAPE_TRIALS.values() if r.grip}
    local=next((c for c in choices if c["mode"]=="same" and c["template"] in grips),None)
    donor=next((c for c in choices if c["mode"]=="adapt" and c["evidence"]=="full_recovery"),None)
    if not local or not donor:
        return []
    start, goal=local["site"][0],donor["site"][0]
    if abs(goal)>=abs(start) or goal*start<0:
        return []
    rows=[]
    for part in (1., .75, .5, .25):
        x=start+(goal-start)*part
        radius=band_radius(height,np.asarray(radii),height/2+1000*x)
        if radius is not None and abs(radius-local["radius_mm"])<=1.:
            rows.append(dict(template=donor["template"],source_recovery_sha256=donor["source_recovery_sha256"],
                approach_template=local["template"],source_grip_sha256=grips[local["template"]],
                mode="bridge",evidence="unverified",radius_mm=radius,site=[x,*local["site"][1:]]))
    return rows


def library():
    return json.loads(Path(__file__).with_name("recovery_profiles.json").read_text())


def coverage_plan():
    """Offline only: rank prospective donor shapes without registering a trial."""
    stock = library()
    donors = [p for p in stock if p["recipe"] and p["recipe"][-1] == "full_recovery"]
    verified = {p["sku"] for p in donors}
    transfer, missing = {}, {}
    for item in stock:
        sku = item["sku"]
        if sku in verified:
            continue
        _, sites = proposals(item["height"], item["rad"], donors)
        if sites and sites[0]["template"]:
            transfer[sku] = sites[0]["template"]
        else:
            missing[sku] = item
    groups = []
    while missing:
        options = []
        for sku, item in missing.items():
            label, sites = proposals(item["height"], item["rad"], [])
            for site in sites:
                offset, angle, fraction, tilt = site["site"]
                hypothetical = dict(item, recipe=[offset*1000, -angle, fraction, tilt, "geometry_only"])
                matches = []
                for name, target in missing.items():
                    _, candidates = proposals(target["height"], target["rad"], [hypothetical])
                    if candidates and candidates[0]["template"] == sku:
                        matches.append(name)
                if sku in matches:
                    options.append((-len(matches), abs(offset), sku, offset, label, sorted(matches)))
        if not options:
            break
        _, _, sku, offset, label, matches = min(options)
        groups.append(dict(representative=sku, family=label, offset_mm=round(offset*1000, 3),
                           potential_peers=[name for name in matches if name != sku]))
        for name in matches:
            del missing[name]
    return dict(verified=sorted(verified), transfer_candidates=transfer,
                untested_groups=groups, no_grasp_band=sorted(missing))


def survey_plan(rows):
    """Offline pairing only. A clear scene is not a motion receipt."""
    plan=coverage_plan()
    aliases={"cola":"CocaColaPETProxy","lit":"LitEnergyDrinkClassic"}
    paired={}
    for row in rows:
        sku=aliases.get(row["case"],row["case"])
        views=paired.setdefault(sku,{})
        if row["survey"] in views or str(row["motion_authorized"]).lower()!="false":
            raise ValueError("expected one observation per survey and SKU")
        views[row["survey"]]=row
    stock=library()
    if set(paired)!={item["sku"] for item in stock}:
        raise ValueError("incomplete catalog")
    surveys=sorted({s for views in paired.values() for s in views})
    if len(surveys)!=2:
        raise ValueError("expected two surveys")
    for item in stock:
        sku=item["sku"]
        views=paired[sku]
        if len(views)!=2 or len({r["slot"] for r in views.values()})!=1:
            raise ValueError("unpaired slot")
        donor=plan["transfer_candidates"].get(sku)
        verified=sku in plan["verified"]
        def state(r):
            if str(r["below_deck"]).lower()=="true":
                return "below_deck"
            if str(r["below_deck"]).lower()!="false" or r["contacts"]!="clear":
                return "blocked"
            return "screen" if r["method"]=="side" else "review_vision"
        flags=[state(views[s]) for s in surveys]
        yield [sku,family(np.asarray(item["rad"])),sku if verified else donor or "none",
               *flags,"verified_external" if verified else "review_scene" if "screen" not in flags
               else "transfer_check" if donor else "new_geometry_check"]


def worklist():
    profiles = library()
    rows=[]
    for item in profiles:
        label, candidates = proposals(item["height"],item["rad"],profiles)
        rows.append(dict(sku=item["sku"],family=label,candidates=candidates))
    rows.sort(key=lambda row:(row["family"],row["sku"]))
    # Alternate within each contiguous family, pin ongoing trials to their current hosts.
    for i,row in enumerate(rows):
        row["host"]=(29,96)[i%2]
    for sku,host in [("GrapefruitSodaCan",96),("YogurtDrinkBottle",29)]:
        row=next(r for r in rows if r["sku"]==sku)
        if row["host"]!=host:
            swap=next(r for r in rows if r["family"]==row["family"] and r["host"]==host)
            row["host"],swap["host"]=swap["host"],row["host"]
    return rows


if __name__ == "__main__":
    print(json.dumps(worklist(),indent=2,allow_nan=False))
