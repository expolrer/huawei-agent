"""Quasi-static centered load estimate for ordering simulations, not a motion gate."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull


def directional_pad_gap(parts,pads,direction):
    """Signed travel to first contact along a specified inward direction, in mm."""
    from scipy.optimize import linprog
    u=np.asarray(direction,float)
    if u.shape!=(3,) or not np.isfinite(u).all() or not np.isclose(np.linalg.norm(u),1.):
        raise ValueError("invalid pad approach")
    best=None
    for target in parts:
        a=ConvexHull(np.asarray(target)*1000).equations
        for pad in pads:
            b=ConvexHull(np.asarray(pad)*1000).equations
            matrix=np.vstack((np.c_[a[:,:3],np.zeros(len(a))],np.c_[b[:,:3],-b[:,:3]@u]))
            rhs=-np.r_[a[:,3],b[:,3]]
            fit=linprog([0.,0.,0.,1.],A_ub=matrix,b_ub=rhs,bounds=(None,None),method="highs")
            if fit.status==2:
                continue
            if not fit.success:
                raise ValueError("pad sweep unresolved")
            if fit.x[3]<0:
                # Ignore a part whose entire contact interval is behind the pad.
                end=linprog([0.,0.,0.,-1.],A_ub=matrix,b_ub=rhs,bounds=(None,None),method="highs")
                if not end.success:
                    raise ValueError("pad overlap unresolved")
                if end.x[3]<-1e-7:
                    continue
            if best is None or fit.x[3]<best["gap_mm"]:
                best=dict(gap_mm=float(fit.x[3]),point_mm=fit.x[:3].tolist())
    return best


def pad_gap_history(audit):
    """Offline FK probe: use target coordinates so the reported z is contact height."""
    data=audit["pad_geometry"]
    if data["motion_authorized"] is not False or len(data["pads"])!=2:
        raise ValueError("expected isolated two-pad probe")
    for index,row in enumerate(data["ticks"],1):
        body=np.asarray(row["target"])
        record=dict(tick=index,phase=row["phase"])
        for side,sign in (("l",1),("r",-1)):
            key="fk_proxy_"+side+"_gripper_finger_link"
            relative=np.linalg.solve(body,row["pads"][key])
            pads=[np.asarray(v)@relative[:3,:3].T+relative[:3,3] for v in data["pads"][key]]
            direction=body[:3,:3].T@np.array([1.,.08,0.])
            record[side]=directional_pad_gap(data["target"],pads,sign*direction/np.linalg.norm(direction))
        yield record


def pad_incident_summary(audit):
    """Describe the recorded 100 Hz FK proxy only, excluding any rejected step."""
    rows=audit["samples"]
    if not rows:
        raise ValueError("no pad observations")
    values=np.asarray([[r["force_n"],r["tilt_deg"],*r["delta_m"]] for r in rows],float)
    if (values.shape!=(len(rows),5) or not np.isfinite(values).all()
            or np.any(values[:,:2]<0) or np.any(values[:,1]>180)):
        raise ValueError("invalid pad observations")
    load,tilt=values[:,:2].T
    xy=values[:,2:4]
    loaded=np.flatnonzero(load>0)
    tipped=np.flatnonzero(tilt>5)
    complete=audit["status"]=="isolated_cycle_observed"
    drift=float(np.linalg.norm(xy,axis=1).max()*1000)
    kind="slide" if drift>20 else "small_motion"
    if not loaded.size:
        kind="no_load"
    elif tipped.size:
        kind="tilted"
        if tipped[0]<=loaded[0]:
            kind="onset_uncertain"
        elif (complete and len(rows)-100>max(tipped[-1],loaded[-1])
              and np.linalg.norm(values[-100:,2:]-values[-1,2:],axis=1).max()<=.001):
            kind="upright_without_regrasp"
    return dict(kind=kind,complete=complete,phase=audit["phase"],ticks=len(rows),
                first_load_tick=int(loaded[0])+1 if loaded.size else None,
                last_load_tick=int(loaded[-1])+1 if loaded.size else None,
                first_tilt_tick=int(tipped[0])+1 if tipped.size else None,
                peak_tilt_deg=float(tilt.max()),max_xy_mm=drift,motion_authorized=False)


def tip_screen(parts, heights, direction=(1.,.08), friction=.3, center_xy=(0.,0.)):
    v=np.vstack(parts).astype(float)
    u=np.array(direction,float)
    h=np.asarray(heights,float)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or
            u.shape!=(2,) or not np.isfinite(u).all() or np.linalg.norm(u)<1e-9
            or not 0<friction<=2 or h.ndim!=1 or not h.size or not np.isfinite(h).all()
            or h.min()<=0 or h.max()>np.ptp(v[:,2])+.001):
        raise ValueError("invalid support geometry or contact height")
    u/=np.linalg.norm(u)
    foot=v[v[:,2]<=v[:,2].min()+1.e-7,:2]
    if len(foot)<3 or np.linalg.matrix_rank(foot-foot.mean(0))<2:
        raise ValueError("support polygon unresolved")
    center=np.asarray(center_xy,float)
    if center.shape!=(2,) or not np.isfinite(center).all():
        raise ValueError("invalid mass center")
    planes=ConvexHull(foot-center).equations
    if np.max(planes[:,2])>=0:
        raise ValueError("mass center outside support")
    rate=planes[:,:2]@u
    valid=rate>1.e-10
    radius=float(np.min(-planes[valid,2]/rate[valid]))
    # F_tip / weight = radius / height. Compare to F_slide / weight = mu.
    return dict(radius_mm=radius*1000,threshold_mm=radius*1000/friction,
                contact_mm=(1000*h).tolist(),ratio=(radius/h/friction).tolist(),
                motion_authorized=False)


def save_inventory(path,products,bodies,deck,shelf_frame):
    from bottle_base_probe import points
    from full_shelf_visual_probe import matrix
    def coefficients(body):
        return sorted(set(float(s.physical_material.static_friction) for s in body.collision_shapes))
    rows=[]
    for (name,actor),body in zip(products.items(),bodies,strict=True):
        if not name.endswith(":0"):
            continue
        pose=np.linalg.solve(shelf_frame,matrix(actor))
        rows.append(dict(actor=name,pose=pose.tolist(),mass_kg=float(body.mass),
                         center_m=np.asarray(body.cmass_local_pose.p).tolist(),friction=coefficients(body),
                         parts=[points(s).tolist() for s in body.collision_shapes]))
    if len(rows)!=36:
        raise ValueError("incomplete front inventory")
    with path.open("x") as stream:
        json.dump(dict(deck_friction=coefficients(deck),rows=rows),stream,allow_nan=False)


def inventory_screen(data):
    if len(data["rows"])!=36 or len({r["actor"] for r in data["rows"]})!=36:
        raise ValueError("invalid stock")
    for row in data["rows"]:
        pose=np.array(row["pose"])
        if (pose[2,2]<.99999 or row["friction"]!=data["deck_friction"] or len(row["friction"])!=1):
            raise ValueError("ambiguous friction or pose")
        height=np.ptp(np.vstack(row["parts"])[:,2])
        result=tip_screen(row["parts"],[.68*height],pose[:2,:2].T@np.array([1.,.08]),
                          row["friction"][0],row["center_m"][:2])
        yield dict(result,sku=row["actor"].split(":")[0].split(".")[-1],height_mm=height*1000)


def pivot_corridor(parts, center, direction, neighbors, front, mass_center, step_deg=1., *, sides=None):
    """Offline fixed-edge roll. Planar envelope vs vertical enclosing cylinders."""
    v=np.asarray(np.vstack(parts),float)
    u=np.asarray(direction,float)
    c=np.asarray(center,float)
    mass=np.asarray(mass_center,float)
    obstacles=np.asarray(neighbors,float)
    if (c.shape!=(2,) or mass.shape!=(3,) or obstacles.ndim!=2 or obstacles.shape[1]!=3
            or not len(obstacles) or not np.isfinite(obstacles).all() or min(obstacles[:,2])<=0
            or not np.isfinite(c).all() or not np.isfinite(mass).all() or not np.isfinite(front)
            or not .25<=step_deg<=5 or not min(v[:,2])<=mass[2]<=max(v[:,2])):
        raise ValueError("invalid corridor")
    radius=tip_screen(parts,[np.ptp(v[:,2])],direction,center_xy=mass[:2])["radius_mm"]*.001
    u=u/np.linalg.norm(u)
    pivot=mass[:2]+radius*u
    axial=(v[:,:2]-pivot)@u
    z=v[:,2]-min(v[:,2])
    angles=np.linspace(0,np.pi/2,int(np.ceil(90/step_deg))+1)
    # Expand by half a sample's arc to bound gaps between sampled orientations.
    reserve=np.hypot(axial,z).max()*angles[1]/2
    best=np.full(len(obstacles),np.inf)
    if sides is not None and (np.shape(sides)!=(2,) or not np.isfinite(sides).all()
                              or not sides[0]<c[0]<sides[1]):
        raise ValueError("invalid deck boundaries")
    side_gap=np.inf
    for a in angles:
        xy=c+v[:,:2]+np.outer(axial*(np.cos(a)-1)+z*np.sin(a),u)
        if sides is not None:
            side_gap=min(side_gap,xy[:,0].min()-sides[0],sides[1]-xy[:,0].max())
        hull=ConvexHull(xy).equations
        gaps=(obstacles[:,:2]@hull[:,:2].T+hull[:,2]).max(axis=1)-obstacles[:,2]
        best=np.minimum(best,gaps)
    end=c+pivot+(mass[2]-min(v[:,2]))*u
    return dict(clearance_bound_mm=float(1000*(best.min()-reserve)),
                side_bound_mm=None if sides is None else float(1000*(side_gap-reserve)),
                limiting_index=int(best.argmin()),end_center_front_mm=float(1000*(end[1]-front)),
                motion_authorized=False)


def direction_inventory(inventory,poses,front,sides):
    """Offline only: nominal upright footprints and same-layer stock, not controller inputs."""
    from scipy.spatial.transform import Rotation
    rows={r["actor"]:r for r in inventory["rows"]}
    expected={k[:-1]+j for k in rows for j in "012"}
    if (len(rows)!=36 or len(expected)!=108 or set(poses)!=expected
            or not all(k.endswith(":0") for k in rows)):
        raise ValueError("incomplete shelf")
    radii={}
    for k,record in rows.items():
        radii[k[:-1]]=np.linalg.norm(np.vstack(record["parts"])[:,:2],axis=1).max()
    result={}
    for k,record in rows.items():
        m=np.asarray(poses[k],float)
        if m.shape!=(4,4) or not np.isfinite(m).all() or not m[2,2]>.99999:
            raise ValueError("not an upright reference")
        rotation=Rotation.from_euler("z",np.arctan2(m[1,0],m[0,0])).as_matrix()
        parts=[np.asarray(x)@rotation.T for x in record["parts"]]
        keys=[n for n in poses if n!=k and n.split(":")[-3]==k.split(":")[-3]]
        if len(keys)!=35:
            raise ValueError("incomplete shelf level")
        obs=[[*np.asarray(poses[n])[:2,3],radii[n[:-1]]] for n in keys]
        result[k]=[]
        for direction in ([1.,.08],[-1.,0.]):
            row=pivot_corridor(parts,m[:2,3],direction,obs,front,rotation@record["center_m"],
                               .5,sides=sides)
            row.update(direction=direction,nearest=keys[row["limiting_index"]],
                       screen_clear=min(row["side_bound_mm"],row["end_center_front_mm"],
                                        row["clearance_bound_mm"])>1.)
            result[k].append(row)
    return result


# Offline support survey 404b0b63f687cd114f802d4565f2bfcbabe7038b67e2030ae2ae2c48def8109e.
# Radius along the surveyed direction and mass-center height in mm, not live poses.
BRUSH_PROFILES={
    "GrapefruitSodaCan":(25.440,63.507),
    "MilkCoffeeCan":(24.606,57.011),
    "YogurtDrinkBottle":(24.868,66.529),
    "AppleJuicePET":(29.764,83.970),
}


def brush_preview(sku,model,initial_band):
    """Fixed-pivot travel of a surface point. Terminal simulator preview only."""
    from shape_skill import upper_wall_bands
    radius,com=np.asarray(BRUSH_PROFILES[sku])*.001
    h=model.z[-1]
    bands=upper_wall_bands(model.z,model.radius)
    if (not bands or not .4*h<=com<=.6*h or not np.isclose(initial_band,.68*h)
            or not .020<=radius<=np.max(model.radius)):
        raise ValueError("unmatched contact profile")
    height=h*bands[0]
    angle=np.arctan2(radius,com)
    wall=np.interp(height,model.z,model.radius)
    travel=height*np.sin(angle)+(wall+radius)*(1-np.cos(angle))
    if not (.020<=travel<=.055 and 0<=height-initial_band<=.022):
        raise ValueError("outside terminal preview range")
    return dict(height_m=float(height),rise_m=float(height-initial_band),
                pivot_deg=float(np.degrees(angle)),travel_m=float(travel),motion_authorized=False)


def pivot_pad_offsets(offsets,advance,up,profile):
    """Vertical motion of a sidewall point rotating around the opposite bottom edge."""
    p,a,z=map(lambda x:np.asarray(x,float),(offsets,advance,up))
    h=profile["height_m"]
    theta=np.radians(profile["pivot_deg"])
    travel=profile["travel_m"]
    length=np.linalg.norm(a)
    if (a.shape!=(3,) or z.shape!=(3,) or p.ndim!=2 or p.shape[1]!=3 or not len(p)
            or not np.isfinite(p).all() or not .02<=travel<=.055 or not .08<h<.15
            or not .2<theta<.55 or not travel<length<travel+.013
            or not np.isclose(np.linalg.norm(z),1.) or not abs(z@a)<1e-7
            or not np.allclose(p[0],0.) or not np.max(abs(p@z))<1e-7):
        raise ValueError("invalid simulated pivot geometry")
    reach=(travel-h*np.sin(theta))/(1-np.cos(theta))
    if not .035<reach<.08:
        raise ValueError("invalid pivot contact offset")
    x=np.clip(p@(a/length)-(length-travel),0.,travel)
    rise=np.sqrt(h*h+x*(2*reach-x))-h
    return p+rise[:,None]*z


def contact_energy(samples,poses,left,hz,mass_kg,radius_m,com_height_m):
    """Offline 100 Hz diagnostic. Net force times pad travel is not actual contact work."""
    if (hz!=100 or not samples or not np.isfinite([mass_kg,radius_m,com_height_m]).all()
            or min(mass_kg,radius_m,com_height_m)<=0):
        raise ValueError("incomplete load calibration")
    commands=np.array([s["command"] for s in samples])
    n=5*(commands[0]-1)
    if (n<1 or not np.issubdtype(commands.dtype,np.integer)
            or not np.array_equal(commands,np.repeat(np.arange(commands[0],commands[-1]+1),5))
            or poses.ndim!=4 or poses.shape[1:]!=(3,4,4) or n+len(samples)>len(poses)):
        raise ValueError("misaligned 20 Hz arm and 100 Hz contact records")
    pad=poses[n-1:n+len(samples),1]
    forces=np.array([s["left_n"] for s in samples])
    ids=np.flatnonzero(forces>.001)
    if (not len(ids) or not np.isfinite(forces).all() or np.min(forces)<0
            or not np.isfinite(pad).all() or not np.isfinite(left).all()
            or left.ndim!=2 or left.shape[1]!=3 or not len(left)):
        raise ValueError("unusable contact trace")
    translation=np.linalg.norm(np.diff(pad[:,:3,3],axis=0),axis=1)
    rotation=np.linalg.norm(np.diff(pad[:,:3,:3],axis=0),axis=(1,2))
    travel=translation+rotation*np.linalg.norm(left,axis=1).max()
    rise=np.hypot(radius_m,com_height_m)-com_height_m
    return dict(first_loaded_step=int(n+ids[0]+1),peak_n=float(forces.max()),
                first_speed_mm_s=float(translation[ids[0]]*hz*1000),
                scalar_impulse_ns=float(forces.sum()/hz),
                travel_scale_mj=float(1000*(forces@travel)),
                pivot_barrier_mj=float(1000*mass_kg*9.81*rise),motion_authorized=False)


def review(folder):
    folder=Path(folder)
    raw=json.loads((folder/"posthoc_geometry.json").read_bytes())
    trial=json.loads((folder/"visual_trial.json").read_bytes())
    if trial["active_view"]["status"]!="shoulder_offset_geometry_only":
        raise ValueError("unverified approach")
    row=trial["active_view"]["candidates"][-1]["branches"][-1]
    heights=[w["height_m"] for w in row["contact"]["witnesses"]]
    pose=np.array(raw["poses"][raw["target"]])
    if pose[2,2]<.99999:
        raise ValueError("fixture not upright")
    return tip_screen(raw["parts"],heights,pose[:2,:2].T@np.array([1.,.08]))
