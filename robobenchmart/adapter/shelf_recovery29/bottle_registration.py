"""Offline bottle-shape registration. No joint path or motion authorization."""
import numpy as np
from shape_skill import family, band_radius, proposals


def landmarks(radii):
    r=np.asarray(radii,float)
    if r.shape!=(65,) or not np.isfinite(r).all() or min(r)<=0:
        raise ValueError("invalid catalog profile")
    if family(r)=="can":
        return None
    widths=r/r.max()
    points=[0.]
    for width in (.90,.55):
        # Ignore the lower waist and the cap. Require a unique upper-body crossing.
        indices=np.flatnonzero((widths[32:61]>=width)&(widths[33:62]<width))+32
        if len(indices)!=1:
            return None
        i=int(indices[0])
        points.append(i+(widths[i]-width)/(widths[i]-widths[i+1]))
    if points[2]-points[1]<1 or points[2]>=61:
        return None
    return [*points,64.]


def register_bottle(item, donor):
    h=float(item["height"])
    dh=float(donor["height"])
    r=np.asarray(item["rad"],float)
    q=np.asarray(donor["rad"],float)
    target,source=landmarks(r),landmarks(q)
    if target is None or source is None or family(q)!=family(r):
        return None
    if not (55<=h<=400 and 55<=dh<=400):
        raise ValueError("invalid bottle height")
    scale=max(abs(h/dh-1),abs(r.max()/q.max()-1))
    if scale>.40:
        return None
    # Include the slope changes of both piecewise linear curves in the comparison.
    grid=np.arange(65)
    samples=np.unique(np.r_[grid,np.interp(grid,target,source),source])
    paired=np.interp(samples,source,target)
    mismatch=abs(np.interp(samples,grid,q/q.max())-np.interp(paired,grid,r/r.max()))
    # Same body interval as shape_skill.proposals; ends require separate support checks.
    body=(samples>=2)&(samples<=62)&(paired>=2)&(paired<=62)
    error=float(mismatch[body].max())
    if error>.22:
        return None
    _,validated=proposals(dh,q,[donor],transfer_only=True)
    if not validated:
        return None
    ref=validated[0]
    src=64*(.5+1000*ref["site"][0]/dh)
    if not 0<src<source[1]:
        return None
    center=float(h*np.interp(src,source,target)/64)
    radius=band_radius(h,r,center)
    if radius is None or center+10>target[1]*h/64:
        return None
    return dict(sku=item["sku"],donor=donor["sku"],source_sha=ref["source_recovery_sha256"],
                axial_mm=center-h/2,diameter_mm=2*radius,from_base_mm=center,
                profile_error=error,scale_error=float(scale),landmarks=target[1:3],
                donor_landmarks=source[1:3],end_error=float(mismatch[~body].max()),
                requires_support_review=True,motion_authorized=False)


def missing_candidates(stock):
    for item in stock:
        if proposals(item["height"],item["rad"],stock,transfer_only=True)[1]:
            continue
        rows=[]
        for donor in stock:
            if donor["recipe"] and donor["recipe"][-1]=="full_recovery":
                row=register_bottle(item,donor)
                if row:
                    rows.append(row)
        yield item["sku"],sorted(rows,key=lambda x:(x["profile_error"]+x["scale_error"],x["donor"]))


def shared_geometry_band(item, reference, mesh):
    """Dry screen only. A shared band is not evidence of a recovered grasp."""
    if family(np.asarray(reference["rad"]))!="shouldered":
        return None
    h=reference["height"]
    # Keep a 5 mm axial offset on the reference and scale it with bottle height.
    candidate=dict(reference,recipe=[-5.,65,.81,-8.,"geometry_only"])
    _,sites=proposals(item["height"],item["rad"],[candidate])
    if not sites or sites[0]["template"]!=reference["sku"]:
        return None
    site=sites[0]
    row=dict(sku=item["sku"],reference=reference["sku"],fraction=.5-5/h,
             from_base_mm=item["height"]/2+1000*site["site"][0],
             diameter_mm=2*site["radius_mm"],motion_authorized=False,
             evidence="geometry_only")
    row["mesh_check"]=mesh_band(mesh,item,row)
    return row


def registered_sites(stock,sku,mesh,axis_x):
    """Return only a passive grip proposal. Never inherit a motion proof."""
    items={item['sku']:item for item in stock}
    options=dict(missing_candidates(stock)).get(sku,[])
    for row in options:
        check=mesh_band(mesh,items[sku],row)
        if not check['mesh_band_passed']:
            continue
        donor=items[row['donor']]
        _,refs=proposals(donor['height'],donor['rad'],[donor],axis_x,transfer_only=True)
        _,angle,depth,tilt=refs[0]['site']
        return dict(registration=row,mesh_check=check,motion_authorized=False,
                    site=[row['axial_mm']/1000,angle,depth,tilt])
    return None


def mesh_band(mesh, item, row):
    """Check the outer silhouette over the 20 mm finger band, independent of roll."""
    import trimesh
    if (row["sku"]!=item["sku"] or row["motion_authorized"] is not False
            or not np.isfinite(mesh.bounds).all()
            or not np.allclose(mesh.bounds[:,2]*1000,[0,item["height"]],atol=.5,rtol=0)):
        raise ValueError("mesh and catalog disagree")
    center=row["from_base_mm"]
    radius=band_radius(item["height"],np.asarray(item["rad"]),center)
    if radius is None or abs(radius*2-row["diameter_mm"])>.001:
        raise ValueError("invalid grasp band")
    angles=np.deg2rad(np.arange(360))
    axes=np.array([np.cos(angles),np.sin(angles)])
    outlines=[]
    for z in center+np.arange(-10,11):
        segments=trimesh.intersections.mesh_plane(mesh,[0,0,1],[0,0,z/1000])
        if not len(segments):
            raise ValueError("empty mesh slice")
        outlines.append((segments.reshape(-1,3)[:,:2]*1000@axes).max(axis=0))
    extents=np.asarray(outlines)
    widths=extents[:,:180]+extents[:,180:]
    delta=float(np.max(np.abs(extents-radius)))
    span=float(np.ptp(extents,axis=0).max())
    return dict(min_width_mm=float(widths.min()),max_width_mm=float(widths.max()),
                radial_error_mm=delta,wall_span_mm=span,
                mesh_band_passed=bool(delta<=2 and span<=2 and extents.max()+5<50),
                motion_authorized=False)
