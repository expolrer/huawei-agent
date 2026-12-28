"""Resolve ambiguous color components using a recent, independently measured package pose."""

import numpy as np

from full_shelf_visual_probe import detect, fixed_view_pairs, points_and_pixels
from radial_pose import DepthView, estimate
from recovery import Rejected, cluster_indices, color_signature
from payload_geometry import visual_matrix


def continue_target(before, after, nominal, search, model, previous_pose):
    before, after, excluded = fixed_view_pairs(before, after)
    result = dict(status="no_unique_temporal_match", method="multiview_rgbd_pose_continuity",
                  compared_views=list(after), excluded_views=excluded, examined=[])
    if len(after) < 2 or previous_pose is None:
        return result, [], None
    previous_base = np.asarray(previous_pose["origin_m"])
    previous_axis = np.asarray(previous_pose["upright"])
    try:
        _, ref_color, _ = points_and_pixels(before, nominal)
        xy, color, pixels = points_and_pixels(after, search, previous=before)
        signature = color_signature(ref_color)
        groups = cluster_indices(xy)
    except Rejected as exc:
        return dict(result, reason=str(exc)), [], None
    camera_centers = [transform[:3, 3] for _, _, _, transform in after.values()]
    depth_views = [DepthView.measured(depth, k, np.linalg.inv(transform))
                   for depth, _, k, transform in after.values()]
    admitted = []
    for ids in groups:
        points = xy[ids]
        row = dict(points=len(ids), cameras=sorted({pixels[i][0] for i in ids}))
        result["examined"].append(row)
        if len(ids) < 65 or len(row["cameras"]) < 2:
            row["reason"] = "insufficient two-view surface support"
            continue
        row["color_similarity"] = float(np.sqrt(color_signature(color[ids]) * signature).sum())
        if row["color_similarity"] < .74:
            row["reason"] = "inconsistent package appearance"
            continue
        try:
            origin, axis, fit = estimate(points, model, camera_centers, views=depth_views)
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        shift = float(np.linalg.norm(origin - previous_base))
        rotation = float(np.rad2deg(np.arccos(np.clip(axis @ previous_axis, -1, 1))))
        row.update(origin_shift_m=shift, axis_change_deg=rotation)
        if shift > .008 or rotation > 5.:
            row["reason"] = "does not continue the last RGB-D pose"
            continue
        admitted.append((ids, fit))
    if len(admitted) != 1:
        return dict(result, matching_candidates=len(admitted)), [], None
    ids, fit = admitted[0]
    return (dict(result, status="candidate_observed", matching_candidates=1, catalog_pose=fit,
                 selected_points=len(ids)), [pixels[i] for i in ids], xy[ids])


def observe_with_prior(before, after, nominal, search, model, previous_pose):
    observed, selected, points = detect(before, after, nominal, search, model)
    if observed["status"] != "no_unique_color_component" or previous_pose is None:
        return observed, selected, points
    filtered, selected, points = continue_target(before, after, nominal, search, model, previous_pose)
    filtered["original_color_candidates"] = observed["candidates"]
    return filtered, selected, points


def confirm_visible_rays(reference, current, selected, *, surface_span_m=None):
    """Confirm still-visible target rays; do not treat closer occluders as target evidence."""
    reference, current, excluded = fixed_view_pairs(reference, current)
    counts = []
    for camera, (depth, rgb, k, _) in current.items():
        pixels = sorted({(y, x) for name, y, x in selected if name == camera})
        if not pixels:
            continue
        y, x = np.asarray(pixels).T
        old, colors, _, _ = reference[camera]
        delta = depth[y, x] - old[y, x]
        visual = np.linalg.norm(rgb[y, x].astype(float) - colors[y, x], axis=1)
        valid = np.isfinite(delta) & (depth[y, x] > .08)
        occluded = valid & (delta < -.003)
        reconsider = valid & ~occluded
        match = reconsider & (abs(delta) <= .0015) & (visual <= 25.)
        farther = reconsider & (delta > .004)
        enough_spread = bool(np.ptp(y[match]) >= 12 and np.ptp(x[match]) >= 8) if match.any() else False
        proof = int(match.sum())
        observable = int(reconsider.sum())
        span = None
        if surface_span_m is not None:
            enough_spread = False
            if proof >= 24:
                loc = np.column_stack((x[match], y[match], np.ones(proof)))
                xyz = np.linalg.solve(k, loc.T).T * depth[y[match], x[match], None]
                centered = xyz - xyz.mean(0)
                _, _, basis = np.linalg.svd(centered, full_matrices=False)
                span = np.diff(np.quantile(centered @ basis[:2].T, [.03, .97], axis=0), axis=0)[0].tolist()
                enough_spread = bool(np.all(np.asarray(span) >= surface_span_m))
        passed = bool(proof >= 24 and enough_spread and proof >= .85 * observable
                      and int(farther.sum()) <= .07 * observable)
        counts.append(dict(camera=camera, matching=proof, observable=observable, closer_occlusion=int(occluded.sum()),
                           farther_contradictions=int(farther.sum()), enough_spread=enough_spread,
                           measured_surface_span_m=span, passed=passed))
    passed = [row for row in counts if row["passed"]]
    ok = len(passed) >= 2 and sum(row["matching"] for row in passed) >= 64
    return dict(status="visible_target_pose_confirmed" if ok else "visible_target_pose_not_confirmed",
                views=counts, excluded_views=excluded)


def expand_reference_rays(reference, selected, target_pose, model):
    """Add measured neighbors on the fitted surface, not occluding stock pixels."""
    package = visual_matrix(target_pose)
    expanded = set(selected)
    for camera, (depth, rgb, k, pose) in reference.items():
        seeds = {(y, x) for name, y, x in selected if name == camera}
        h, w = depth.shape
        rows = {}
        for y0, x0 in seeds:
            for v in range(-2, 3):
                for u in range(-2, 3):
                    y, x = y0 + v, x0 + u
                    if 0 <= y < h and 0 <= x < w and depth[y, x] > .08:
                        if abs(depth[y, x] - depth[y0, x0]) <= .008 and np.linalg.norm(
                                rgb[y, x].astype(float) - rgb[y0, x0]) <= 30.:
                            rows[y, x] = float(depth[y, x])
        if not rows:
            continue
        y, x = np.asarray(list(rows)).T
        rays = np.linalg.solve(k, np.column_stack((x, y, np.ones(len(x)))).T).T
        points = (rays * depth[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
        local = (points - package[:3, 3]) @ package[:3, :3]
        body = np.column_stack((local[:, 2], np.linalg.norm(local[:, :2], axis=1)))
        near = model.residual(body) <= .003
        expanded.update((camera, int(yy), int(xx)) for yy, xx in zip(y[near], x[near]))
    return sorted(expanded)


def project_surface(points, depth_shape, k, pose):
    camera = np.linalg.inv(pose)
    projected = points @ camera[:3, :3].T + camera[:3, 3]
    projected = projected[projected[:, 2] > .08]
    uv = projected @ k.T
    x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
    h, w = depth_shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    expected = np.full(h * w, np.inf)
    np.minimum.at(expected, y[valid] * w + x[valid], projected[valid, 2])
    return expected.reshape(depth_shape)


class SingleSidedVisual:
    """Optical projection only. Leave the original collision and visual assets intact."""
    def __init__(self, mesh):
        self.native_visual_profile = mesh.native_visual_profile
        self.vertices = np.asarray(mesh.vertices)
        self.faces = np.asarray(mesh.faces)
        self.center = np.asarray(mesh.triangles_center)
        self.normal = np.asarray(mesh.face_normals)
        if (self.center.shape != (len(self.faces),3) or self.normal.shape != self.center.shape
                or not np.isfinite(self.center).all() or not np.isfinite(self.normal).all()):
            raise Rejected("invalid visual surface normals")

    def facing(self, package, camera):
        eye = np.linalg.solve(package,camera)[:3,3]
        visible = np.sum((eye-self.center)*self.normal,axis=1)>0
        if not visible.any():
            raise Rejected("no front-facing visual surface")
        return self.faces[visible]


def mesh_depth(mesh, package, shape, k, camera):
    """Depth of the first visible CAD triangle at each integer sensor ray."""
    transform=np.linalg.solve(camera,package)
    points=np.asarray(mesh.vertices)@transform[:3,:3].T+transform[:3,3]
    if not np.isfinite(points).all() or np.any(points[:,2]<=0):
        raise Rejected("invalid mesh depth projection")
    uv=points@np.asarray(k).T
    uv=uv[:,:2]/uv[:,2:]
    faces=mesh.facing(package,camera) if isinstance(mesh,SingleSidedVisual) else np.asarray(mesh.faces)
    xy=uv[faces]
    h,w=shape
    low=np.maximum(np.ceil(xy.min(axis=1)),0).astype(int)
    high=np.minimum(np.floor(xy.max(axis=1)),[w-1,h-1]).astype(int)
    size=np.maximum(0,high-low+1)
    counts=size.prod(axis=1)
    if counts.sum()>2000000:
        raise Rejected("oversized depth projection")
    tri=np.repeat(np.arange(len(faces)),counts)
    offset=np.arange(len(tri))-np.repeat(counts.cumsum()-counts,counts)
    x=low[tri,0]+offset%size[tri,0]
    y=low[tri,1]+offset//size[tri,0]
    a,b,c=xy[tri].transpose(1,0,2)
    u,v=b-a,c-a
    d=np.column_stack((x,y))-a
    def cross(l,r):
        return l[:,0]*r[:,1]-l[:,1]*r[:,0]
    det=cross(u,v)
    with np.errstate(divide="ignore",invalid="ignore"):
        beta=cross(d,v)/det
        gamma=cross(u,d)/det
    weights=np.column_stack((1-beta-gamma,beta,gamma))
    ok=(abs(det)>1e-12)&(weights.min(axis=1)>=-1e-8)
    depth=1/(weights[ok]/points[faces[tri[ok]],2]).sum(axis=1)
    out=np.full(shape,np.inf)
    np.minimum.at(out,(y[ok],x[ok]),depth)
    return out


def radial_depth(model, package, shape, k, camera):
    """Nearest ray hit on the piecewise conical profile, including both end disks."""
    if getattr(model,"visual_mesh",None) is not None:
        return mesh_depth(model.visual_mesh,package,shape,k,camera)
    local = np.linalg.solve(package, camera)
    origin = local[:3,3]
    yy, xx = np.indices(shape)
    directions = np.stack((xx.ravel(), yy.ravel(), np.ones(xx.size)), axis=1)
    directions = directions @ (local[:3,:3] @ np.linalg.inv(k)).T
    # Cull only rays that cannot intersect the enclosing sphere.
    center = np.array([0., 0., (model.z[0]+model.z[-1])/2])
    vec = center-origin
    radius2 = model.radius.max()**2 + ((model.z[-1]-model.z[0])/2)**2
    keep = (directions @ vec)**2 >= (vec @ vec-radius2)*np.sum(directions**2,axis=1)
    dx,dy,dz = directions[keep].T
    x,y,z = origin
    best = np.full(dx.shape, np.inf)
    def quotient(a,b):
        return np.divide(a,b,out=np.full_like(b,np.nan),where=np.abs(b)>1e-13)
    for i in (0,-1):
        t = quotient(model.z[i]-z,dz)
        valid = (t>.08) & ((x+t*dx)**2+(y+t*dy)**2 <= model.radius[i]**2)
        best = np.where(valid,np.minimum(best,t),best)
    for i,slope in enumerate(np.diff(model.radius)/np.diff(model.z)):
        intercept = model.radius[i]+slope*(z-model.z[i])
        a = dx*dx+dy*dy-(slope*dz)**2
        b = x*dx+y*dy-intercept*slope*dz
        c = x*x+y*y-intercept**2
        det = b*b-a*c
        root = np.sqrt(np.maximum(det,0.))
        for t in (quotient(-b-root,a),quotient(-b+root,a),
                  quotient(-c,np.where(abs(a)<=1e-13,2*b,0.))):
            h = z+t*dz
            valid = (det>=0.) & (t>.08) & (h>=model.z[i]-1e-10) & (h<=model.z[i+1]+1e-10)
            best = np.where(valid,np.minimum(best,t),best)
    depth = np.full(shape,np.inf)
    depth.flat[keep] = best
    return depth


def prepare_landing_depth(mesh, model):
    """Keep the analytic ring solver only when the complete CAD supports it."""
    from shape_skill import placement_profile
    placement_profile(model)
    xyz=np.asarray(mesh.vertices,float)
    faces=np.asarray(mesh.faces)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not len(xyz) or not np.isfinite(xyz).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min()<0 or faces.max()>=len(xyz)
            or not np.allclose([xyz[:,2].min(),xyz[:,2].max()],[0.,model.z[-1]],atol=1e-6,rtol=0)
            or np.max(abs(xyz[:,:2].min(axis=0)+xyz[:,:2].max(axis=0)))>.001
            or abs(np.linalg.norm(xyz[:,:2],axis=1).max()-model.radius.max())>.0005):
        raise Rejected("landing geometry does not match catalog frame")
    try:
        ring_profile(xyz,mean_facets=True)
    except Rejected:
        mesh.native_visual_profile=model
        return "native_mesh"
    return "regular_rings"


def seat_visual(mesh,model):
    mode=prepare_landing_depth(mesh,model)
    if mode=="regular_rings":
        return mode,mesh
    return mode,SingleSidedVisual(mesh)


def ring_profile(vertices, *, mean_facets=False):
    """Preserve CAD breakpoints on surfaces of revolution with complete rings."""
    from radial_pose import RadialProfile
    if hasattr(vertices,"vertices"):
        native=getattr(vertices,"native_visual_profile",None)
        if native is not None:
            return RadialProfile(native.z,native.radius,vertices)
        vertices=vertices.vertices
    xyz = np.asarray(vertices, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise Rejected("invalid CAD vertices")
    heights = np.unique(xyz[:, 2])
    if not (3 <= len(heights) <= 128 and abs(heights[0]) < 1e-6 and .055 <= heights[-1] <= .4):
        raise Rejected("unsupported CAD height or base origin")
    radii = []
    for h in heights:
        xy = xyz[xyz[:, 2] == h, :2]
        radius = np.linalg.norm(xy, axis=1)
        angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
        if (radius.min() <= 0 or np.ptp(radius) > 1e-6
                or np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) > np.pi/16 + 1e-6):
            raise Rejected("incomplete or noncircular CAD ring")
        scale = 1.
        if mean_facets:
            # Unknown axial yaw: average the ray radius R*cos(a)/cos(theta)
            # across a regular facet. Duplicate texture seam vertices have zero arc.
            arcs = np.diff(np.r_[angles, angles[0]+2*np.pi])
            arcs = arcs[arcs > 1e-6]
            if len(arcs) != 48 or not np.allclose(arcs, np.pi/24, atol=1e-6, rtol=0):
                raise Rejected("expected regular 48-sided visual rings")
            a = np.pi/len(arcs)
            scale = np.cos(a)*np.arctanh(np.sin(a))/a
        radii.append(radius.mean()*scale)
    return RadialProfile(heights, np.asarray(radii))


def refine_sim_landing(wrist, pose, mesh, colors, *, fixed=None, mean_facets=False, pooled=False, prior=None):
    from scipy.spatial.transform import Rotation
    depth, rgb, k, camera = wrist
    valid = np.isfinite(depth) & (depth > 0)
    mm = depth[valid].astype(float) * 1000
    if not len(mm) or np.max(abs(mm - np.rint(mm))) > .002:
        raise Rejected("expected simulated millimetre depth bins")
    corrected = np.where(valid, depth + .0005, depth)
    profile = ring_profile(mesh, mean_facets=mean_facets)
    initial = np.array(pose, dtype=float, copy=True)
    rotation = initial[:3,:3]
    if (initial.shape != (4,4) or not np.isfinite(initial).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) < .99999):
        raise Rejected("invalid held pose for CAD refinement")
    initial[:3,:3] = Rotation.from_matrix(rotation).as_matrix()
    result = refine_held_profile((corrected, rgb, k, camera), initial, profile, colors, fixed=fixed, pooled=pooled,
                                 **({"prior":prior} if prior is not None else {}))
    result.update(cad_rings=len(profile.z), depth_bin_midpoint_m=.0005)
    return result


def prior_head_views(camera,prior):
    """Transform only the earlier fixed cameras into the held object's current frame."""
    if not {"wrist","head","right_head"}.issubset(prior):
        raise Rejected("missing prior views")
    prev=prior["wrist"][3]
    for m in (camera,prev):
        if (np.shape(m)!=(4,4) or not np.isfinite(m).all()
                or not np.allclose(m[3],[0,0,0,1]) or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-5)
                or abs(np.linalg.det(m[:3,:3])-1)>1e-5):
            raise Rejected("invalid wrist registration")
    delta=camera@np.linalg.inv(prev)
    if np.linalg.norm(camera[:3,3]-prev[:3,3])<.02:
        raise Rejected("insufficient temporal baseline")
    return [(*prior[k][:3],delta@prior[k][3]) for k in ("head","right_head")]


def hover_bin_center(view):
    depth, rgb, k, camera = view
    valid = np.isfinite(depth) & (depth > 0)
    mm = depth[valid].astype(float) * 1000
    if not mm.size or np.max(abs(mm - np.rint(mm))) > .002:
        raise Rejected("expected raw millimetre hover depth")
    return np.where(valid, depth + .0005, depth), rgb, k, camera


def refine_held_profile(wrist, pose, model, colors, *, fixed=None, pooled=False, prior=None):
    """Audit held-object bias on independent checkerboard subsets of wrist depth."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    depth, _, intrinsic, camera = wrist
    def render(transform):
        return radial_depth(model, transform, depth.shape, intrinsic, camera)
    y, x = np.where(np.abs(depth-render(pose)) < .003)
    result = dict(status="unresolved", pixels=len(y), fits=[])
    if prior is not None and (not pooled or fixed is None):
        raise Rejected("prior requires multi-camera fit")
    if pooled and fixed is None:
        raise Rejected("pooled fit requires fixed cameras")
    if len(y) < (120 if pooled else 240):
        return result
    def transform(v):
        candidate = pose.copy()
        candidate[:3,:3] = pose[:3,:3] @ Rotation.from_rotvec(np.r_[v[3:],0.] * .01).as_matrix()
        candidate[:3,3] = pose[:3,3] + pose[:3,:3] @ v[:3] * .001
        return candidate
    samples = [(depth,intrinsic,camera,y,x)]
    if fixed is not None:
        second="aisle_head" if "aisle_head" in fixed else "right_head"
        if second=="aisle_head" and ("right_head" in fixed or prior is not None or not pooled):
            raise Rejected("ambiguous temporal head observation")
        if not {"head",second}.issubset(fixed):
            raise Rejected("missing fixed depth view")
        centers = [camera[:3,3]]
        sources=[fixed[name] for name in ("head",second)]
        if prior is not None:
            sources.extend(prior_head_views(camera,prior))
        for z,_,k,cam in sources:
            if not all(np.linalg.norm(cam[:3,3]-other)>.02 for other in centers):
                raise Rejected("duplicate camera baseline")
            centers.append(cam[:3,3])
            valid = np.isfinite(z)&(z>.08)
            if not valid.any() or not np.max(abs(z[valid]*1000-np.rint(z[valid]*1000)))<=.002:
                raise Rejected("invalid fixed depth bins")
            pred = radial_depth(model,pose,z.shape,k,cam)
            yy,xx = np.where(valid & np.isfinite(pred) & (abs(z+.0005-pred)<.003))
            if len(yy)<(5 if pooled else 25):
                raise Rejected("insufficient fixed views for joint fit")
            samples.append((z+.0005,k,cam,yy,xx))
    result["view_counts"] = [len(s[3]) for s in samples]
    if prior is not None and (sum(result["view_counts"][:3])<200 or sum(result["view_counts"][1:3])<50):
        raise Rejected("insufficient current depth support")
    if pooled and (sum(result["view_counts"])<240 or sum(result["view_counts"][1:])<50):
        raise Rejected("insufficient combined depth support")
    parity = np.concatenate([(u+v)%2 for _,_,_,u,v in samples])
    def residual(v):
        t = transform(v)
        return np.concatenate([np.clip((radial_depth(model,t,z.shape,k,cam)[yy,xx]-z[yy,xx])*1000.,-4.,4.)
                               for z,k,cam,yy,xx in samples])
    def jacobian(v):
        return np.column_stack([(residual(v+e)-residual(v-e))/.02 for e in np.eye(5)*.01])
    solutions = []
    for group in (0,1):
        train = parity == group
        if train.sum() < 100 or (~train).sum() < 100:
            return result
        fit = least_squares(lambda v: residual(v)[train], np.zeros(5),
                            jac=lambda v: jacobian(v)[train], bounds=(-3.,3.),
                            loss="soft_l1", f_scale=.4, max_nfev=30)
        v = fit.x
        error = float(np.median(abs(residual(v)[~train])))
        if prior is not None:
            live=(~train)&(np.arange(len(train))<sum(result["view_counts"][:3]))
            if live.sum()<100 or not np.median(abs(residual(v)[live]))<=.5:
                raise Rejected("current depth does not confirm temporal fit")
        result["fits"].append(dict(offset_mm=v[:3].tolist(), rotation_rad=(v[3:]*.01).tolist(),
                                   held_out_median_mm=error))
        if not error <= .5 or np.linalg.norm(v[:3]) > 3. or np.linalg.norm(v[3:])*.01 > np.deg2rad(3.):
            return result
        solutions.append(v)
    delta = solutions[0] - solutions[1]
    result.update(position_spread_mm=float(np.linalg.norm(delta[:3])),
                  angle_spread_deg=float(np.degrees(.01*np.linalg.norm(delta[3:]))))
    refined = transform(np.mean(solutions,axis=0))
    check = confirm_wrist_against_offsets(wrist, dict(origin_m=refined[:3,3],upright=refined[:3,2]),
                                          model, colors, exact_profile=True)
    result.update(pose=refined.tolist(), wrist=check,
                  tilt_deg=float(np.degrees(np.arccos(np.clip(refined[2,2],-1.,1.)))))
    if (result["position_spread_mm"] <= .75 and result["angle_spread_deg"] <= .5
            and check["status"] == "wrist_pose_confirmed_against_offsets"):
        result["status"] = "held_profile_consistent"
    return result


def bounded_wrist_refit(wrist, pose, model, colors):
    """Reproject once after a saturated local fit, retaining the original total motion budget."""
    from scipy.spatial.transform import Rotation
    first = refine_held_profile(wrist, pose, model, colors)
    if first["status"] != "held_profile_consistent":
        return first
    if not any(np.max(np.abs(f["rotation_rad"])) >= .02999 for f in first["fits"]):
        return first
    second = refine_held_profile(wrist, np.asarray(first["pose"]), model, colors)
    audit = dict(first=first, second=second, status="wrist_refit_unresolved")
    if second["status"] != "held_profile_consistent":
        return audit
    end = np.asarray(second["pose"])
    shift = float(np.linalg.norm(end[:3,3]-pose[:3,3]))
    angle = float(np.rad2deg(Rotation.from_matrix(end[:3,:3] @ pose[:3,:3].T).magnitude()))
    audit.update(total_m=shift,total_deg=angle)
    if (not shift <= .003 or not angle <= 3. or second["pixels"] < first["pixels"]
            or any(np.max(np.abs(f["rotation_rad"])) >= .02999 for f in second["fits"])
            or max(f["held_out_median_mm"] for f in second["fits"]) >
               max(f["held_out_median_mm"] for f in first["fits"])):
        return audit
    return dict(second, first=first, total_m=shift, total_deg=angle)


def confirm_projected_depth(current, previous_pose, model, reference_colors, *, exact_profile=False):
    """Use live extrinsics to confirm a known pose in close wrist and fixed head images."""
    package = visual_matrix(previous_pose)
    if not exact_profile:
        points = model.support_points(192) @ package[:3, :3].T + package[:3, 3]
    palette = color_signature(reference_colors)
    counts = []
    for camera, (depth, rgb, k, pose) in current.items():
        expected = (radial_depth(model, package, depth.shape, k, pose) if exact_profile
                    else project_surface(points, depth.shape, k, pose))
        valid = np.isfinite(expected) & np.isfinite(depth) & (depth > .08)
        y, x = np.where(valid)
        if len(y) == 0:
            continue
        delta = depth[y, x] - expected[y, x]
        # Foreground occlusion supplies no support for the expected surface.
        visible = delta >= -.0035
        close = visible & (abs(delta) <= .003)
        farther = visible & (delta > .006)
        count = int(close.sum())
        observable = int(visible.sum())
        spread = bool(np.ptp(x[close]) >= 12 and np.ptp(y[close]) >= 12) if count else False
        appearance = (float(np.sqrt(palette * color_signature(rgb[y[close], x[close]])).sum())
                      if count >= 25 else 0.)
        passed = bool(count >= 35 and count >= .65 * observable and int(farther.sum()) <= .12 * observable
                      and appearance >= .65 and spread)
        counts.append(dict(camera=camera, matching=count, observable=observable, projected=int(valid.sum()),
                           contradictions=int(farther.sum()), spread=spread, appearance=appearance, passed=passed))
    passed = {row["camera"]: row["matching"] for row in counts if row["passed"]}
    ok = "wrist" in passed and len(passed) >= 2 and sum(passed.values()) >= 95
    return dict(status="projected_target_pose_confirmed" if ok else "projected_target_pose_not_confirmed",
                views=counts)


def confirm_wrist_against_offsets(wrist, pose, model, reference_colors, *, exact_profile=False):
    def evaluate(candidate):
        rows = confirm_projected_depth({"wrist": wrist}, candidate, model, reference_colors,
                                       exact_profile=exact_profile)["views"]
        if not rows:
            return dict(score=-np.inf, passed=False)
        row = rows[0]
        row["score"] = row["matching"] - 1.4 * row["contradictions"] - .25 * (row["observable"] - row["matching"])
        return row

    nominal = evaluate(pose)
    alternatives = []
    for axis in range(3):
        for delta in (-.006, .006):
            shifted = dict(pose, origin_m=list(pose["origin_m"]))
            shifted["origin_m"][axis] += delta
            row = evaluate(shifted)
            alternatives.append(dict(axis=axis, offset_m=delta, **row))
    closest = max(alt["score"] for alt in alternatives)
    margin = nominal["score"] - closest
    valid = bool(nominal["passed"] and nominal["matching"] >= 120 and np.isfinite(margin) and margin >= 30.)
    for row in [nominal, *alternatives]:
        if not np.isfinite(row["score"]):
            row["score"] = None
    return dict(status="wrist_pose_confirmed_against_offsets" if valid else "wrist_pose_ambiguous",
                nominal=nominal, alternatives=alternatives,
                score_margin=float(margin) if np.isfinite(margin) else None)


def axial_witness(views, pose, model, colors, wrist, *, standing=False):
    """Compare the same displaced poses in three views, without authorizing motion."""
    axial = 2 if standing else 0
    result=dict(confirmed=False, motion_authorized=False)
    nominal=wrist["nominal"]
    axis=np.asarray(pose["upright"],float)
    if (not nominal["passed"] or nominal["matching"]<120 or axis.shape!=(3,)
            or not np.isclose(np.linalg.norm(axis),1.)
            or (axis[2] < np.cos(np.radians(5)) if standing else abs(axis[0]) < .95)
            or not {"head","right_head","wrist"}<=views.keys()):
        return result
    centers=[views[name][3][:3,3] for name in ("head","right_head","wrist")]
    if not all(np.linalg.norm(c-d)>.01 for i,c in enumerate(centers) for d in centers[:i]):
        return result
    def margins(check):
        ref=check["nominal"]["score"]
        if ref is None or any(a["score"] is None for a in check["alternatives"]):
            return {}
        return {(a["axis"],a["offset_m"]):ref-a["score"] for a in check["alternatives"]}
    gaps=margins(wrist)
    grid={(i,d) for i in range(3) for d in (-.006,.006)}
    if gaps.keys()!=grid or not all(v>=(1 if i==axial else 30) for (i,_),v in gaps.items()):
        return result
    result["head_checks"]={}
    for name in ("head","right_head"):
        check=confirm_wrist_against_offsets(views[name],pose,model,colors,exact_profile=True)
        row=check["nominal"]
        delta=margins(check)
        if (delta.keys()!=grid or row["matching"]<50 or row["matching"]<.8*row["observable"]
                or row["contradictions"]>.05*row["observable"] or not row["appearance"]>=.8
                or not all(v>0 for v in delta.values())):
            return result
        result["head_checks"][name]=dict(matching=row["matching"],margin=min(delta.values()))
        gaps={k:v+delta[k] for k,v in gaps.items()}
    result["joint_margin"]=min(gaps.values())
    result["confirmed"]=bool(result["joint_margin"]>=30)
    return result


def wrist_ray_groups(view):
    """Four interleaved native grids; intrinsics already use pixel-centre coordinates."""
    depth,rgb,k,camera=view
    if (depth.shape!=(256,256) or rgb.shape!=(256,256,3)
            or not np.allclose(k,[[82.187851,0,127.5],[0,82.187851,127.5],[0,0,1]],atol=.001,rtol=0)):
        raise Rejected("invalid detail wrist geometry")
    for dy in (0,1):
        for dx in (0,1):
            adjust=np.array([[.5,0,-.5*dx],[0,.5,-.5*dy],[0,0,1.]])
            yield (depth[dy::2,dx::2],rgb[dy::2,dx::2],adjust@k,camera)


def audit_upright_detail(view,pose,model,colors):
    """Diagnostic only: require each native subgrid to pass at the original pixel budget."""
    rows=[confirm_wrist_against_offsets(group,pose,model,colors,exact_profile=True)
          for group in wrist_ray_groups(view)]
    return dict(motion_authorized=False,groups=rows,
                confirmed=all(row["status"]=="wrist_pose_confirmed_against_offsets" for row in rows))


def verified_turn_views(proof):
    """Require a complete independent stereo verdict on each wrist ray group."""
    groups=proof.get("grids",[])
    if proof.get("confirmed") is not True or len(groups)!=4:
        return False
    for group in [proof.get("base",{})]+groups:
        heads=group.get("head_checks",{})
        if (group.get("confirmed") is not True or not 30<=group.get("joint_margin",0)<np.inf
                or set(heads)!={"head","right_head"}
                or not all(x.get("matching",0)>=50 and 0<x.get("margin",0)<np.inf for x in heads.values())):
            return False
    return True


def fused_turn_observation(views,native,pose,model,colors,low):
    """Resolve axial ambiguity with both fixed cameras, never pool sibling wrist grids."""
    report=dict(confirmed=False,grids=[])
    if not {"head","right_head","wrist"}<=views.keys():
        return report
    if not np.allclose(native[3],views["wrist"][3],atol=1e-6,rtol=0):
        return report
    if not np.isfinite(pose["origin_m"]).all():
        return report
    report["base"]=axial_witness(views,pose,model,colors,low,standing=True)
    if not report["base"]["confirmed"]:
        return report
    for group in wrist_ray_groups(native):
        check=confirm_wrist_against_offsets(group,pose,model,colors,exact_profile=True)
        evidence=axial_witness(dict(views,wrist=group),pose,model,colors,check,standing=True)
        report["grids"].append(evidence)
    report["confirmed"]=len(report["grids"])==4 and all(q["confirmed"] for q in report["grids"])
    return report


def resolved_fixed_height(left, right):
    # A clear rim in one camera can compensate for occlusion in the other.
    margins=[counts[0]-max(counts[1:]) for counts in (left,right)]
    return min(margins)>=0 and sum(margins)>=16 and left[0]+right[0]>=50


def contact_triangulation(views, pose, mesh, colors, audit, *, pooled=False, prior=None):
    """Use the fixed cameras for axial ambiguity on a cylindrical sidewall."""
    if "aisle_head" in views or "right_head" not in views:
        raise Rejected("current stereo views required")
    return _check_depth_views(views,pose,mesh,colors,audit,"right_head",pooled,prior)


def occluded_right_rays(view,pose,profile):
    z,_,k,cam=view
    predicted=radial_depth(profile,pose,z.shape,k,cam)
    mask=np.isfinite(predicted)
    if (mask.sum()<35 or not np.all(np.isfinite(z[mask]) & (z[mask]>.08)
                                   & (z[mask]+.01<predicted[mask]))):
        raise Rejected("right view is not fully occluded")
    return int(mask.sum())


def compare_aisle_views(current, previous, pose, model, colors):
    """Validate a simulated occlusion using two separately registered past views."""
    for name in ("head", "right_head"):
        if not np.allclose(current[name][3], previous[name][3], atol=1e-5, rtol=0):
            raise Rejected("fixed head moved during aisle transfer")
    hidden = occluded_right_rays(current["right_head"], pose, model)
    sources = prior_head_views(current["wrist"][3], previous)
    fits = []
    for source in sources:
        fixed = dict(head=current["head"], aisle_head=source)
        fit = refine_held_profile(current["wrist"], pose, model, colors, fixed=fixed, pooled=True)
        counts = fit.get("view_counts", [])
        if (fit["status"] != "held_profile_consistent" or len(counts) != 3
                or counts[0] < 240 or counts[1] < 50 or counts[2] < 5
                or not 0 <= fit["tilt_deg"] <= 8):
            raise Rejected("insufficient independent aisle evidence")
        refined = np.asarray(fit["pose"])
        occluded_right_rays(current["right_head"], refined, model)
        fits.append(fit)
    def ends(p):
        return np.array([p[:3,3], p[:3,3]+model.z[-1]*p[:3,2]])
    a,b = [ends(np.asarray(f["pose"])) for f in fits]
    disagreement = np.linalg.norm(a-b, axis=1)
    if not np.all(disagreement <= .00075):
        raise Rejected("temporal aisle endpoints disagree")
    if not all(np.all(np.linalg.norm(x-ends(pose),axis=1) <= .0015) for x in (a,b)):
        raise Rejected("aisle fit inconsistent with measured attachment")
    return dict(status="temporal_aisle_agreement", right_occluded_pixels=hidden,
                endpoint_difference_mm=(1000*disagreement).tolist(), fits=fits)


def audit_temporal_height(current,aisle,pose,mesh,colors,audit):
    """Diagnostic only. A displaced left-head observation is not a current stereo pair."""
    audit.update(motion_authorized=False,source="current_wrist_current_left_aisle_left")
    profile=ring_profile(mesh,mean_facets=True)
    audit["occluded_right_rays"]=occluded_right_rays(current["right_head"],pose,profile)
    previous=prior_head_views(current["wrist"][3],aisle)[0]
    views=dict(head=current["head"],wrist=current["wrist"],aisle_head=previous)
    fit=_check_depth_views(views,pose,mesh,colors,audit,"aisle_head",True,None)
    occluded_right_rays(current["right_head"],np.asarray(fit["pose"]),profile)
    return dict(fit,motion_authorized=False)


def audit_held_axis_pair(current, aisle, aisle_pose, mesh, colors, audit):
    """Offline only: register both package ends in the wrist frame, ignoring axial spin."""
    audit.update(motion_authorized=False, forward={}, reverse={})
    prior_head_views(current["wrist"][3],aisle)
    for key in ("head","right_head"):
        if not np.allclose(current[key][3],aisle[key][3],atol=1e-5,rtol=0):
            raise Rejected("fixed camera moved during return")
    first=aisle["wrist"][3]
    last=current["wrist"][3]
    predicted=last@np.linalg.solve(first,aisle_pose)
    f=audit_temporal_height(current,aisle,predicted,mesh,colors,audit["forward"])
    r=audit_temporal_height(aisle,current,aisle_pose,mesh,colors,audit["reverse"])
    height=float(np.ptp(mesh.vertices[:,2]))
    if not .05<=height<=.4:
        raise Rejected("invalid package height")
    def ends(camera,fit):
        local=np.linalg.solve(camera,np.asarray(fit["pose"]))
        if local.shape!=(4,4) or not np.isfinite(local).all():
            raise Rejected("invalid fitted contact pose")
        return np.stack([local[:3,3]+z*local[:3,2] for z in (0.,height)])
    errors=1000*np.linalg.norm(ends(last,f)-ends(first,r),axis=1)
    audit.update(base_error_mm=float(errors[0]),top_error_mm=float(errors[1]))
    if not np.all(errors<=.75):
        raise Rejected("held ends moved during return")
    return dict(status="held_axis_pair_consistent",motion_authorized=False,
                base_error_mm=audit["base_error_mm"],top_error_mm=audit["top_error_mm"])


def _check_depth_views(views,pose,mesh,colors,audit,second,pooled,prior):
    fit = audit["fit"] = refine_sim_landing(views["wrist"],pose,mesh,colors,
                                            fixed=views,mean_facets=True,pooled=pooled,
                                            **({"prior":prior} if prior is not None else {}))
    if ("pose" not in fit or not fit["position_spread_mm"] <= .75
            or not fit["angle_spread_deg"] <= .5 or not fit["tilt_deg"] <= 5):
        raise Rejected("three-view fits disagree")
    wrist = fit["wrist"]
    lateral = [v for v in wrist["alternatives"] if v["axis"] in (0,1)]
    if (not wrist["nominal"]["passed"] or len(lateral)!=4
            or not all(wrist["nominal"]["score"] > v["score"]+30 for v in lateral)):
        raise Rejected("unresolved lateral wrist profile")
    profile = ring_profile(mesh,mean_facets=True)
    for name in ("head",second,"wrist"):
        z,_,k,cam = views[name]
        counts = audit[name] = []
        for dz in (0.,-.006,.006):
            moved = np.array(fit["pose"])
            moved[2,3] += dz
            error = z+.0005-radial_depth(profile,moved,z.shape,k,cam)
            if not dz:
                # Use identical rays for all three hypotheses.
                sel = np.isfinite(error)&(z>.08)&(error>=-.0035)
                total = int(sel.sum())
                if (total < (120 if name=="wrist" else (5 if pooled else 35))
                        or (error[sel]>.006).sum() > .02*total):
                    raise Rejected("insufficient visible bottle surface")
            counts.append(int((abs(error[sel])<=.001).sum()))
        if counts[0]<.9*total or counts[0]-max(counts[1:]) < (0 if name=="wrist" or pooled else 8):
            raise Rejected(f"{name} depth cannot resolve held height")
    if pooled and not resolved_fixed_height(audit["head"],audit[second]):
        raise Rejected("combined fixed views cannot resolve height")
    if second=="aisle_head":
        return dict(fit,status="temporal_height_diagnostic")
    return dict(fit,status="three_view_contact_pose")


def height_witness(views, pose, profile, *, fixed_rays=False):
    """Independent simultaneous depth-only test, never a release authorization."""
    result = dict(status="unresolved", cameras={})
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return result
    total = np.zeros((2, 2))
    centers = []
    for name in ("wrist", "head", "right_head"):
        if name not in views:
            return result
        z, _, k, camera = views[name]
        if not np.isfinite(camera).all() or not np.isfinite(k).all():
            return result
        centers.append(camera[:3, 3])
        valid = np.isfinite(z) & (z > .08)
        mm = z[valid].astype(float)*1000
        if not len(mm) or np.max(abs(mm-np.rint(mm))) > .002:
            return result
        scores = []
        for dz in (0., -.006, .006):
            candidate = pose.copy()
            candidate[2, 3] += dz
            expected = radial_depth(profile, candidate, z.shape, k, camera)
            residual = z + .0005 - expected
            visible = valid & np.isfinite(expected) & (residual >= -.0035)
            if fixed_rays:
                # Compare the same measured pixels; a shifted silhouette cannot discard misses.
                if dz == 0:
                    support = visible.copy()
                    fine_hits = []
                if visible.sum() < 25:
                    return result
                visible = support
                fine_hits.append(int((support & (abs(residual) <= .0005)).sum()))
            n = int(visible.sum())
            if n < 25:
                return result
            bad = int((visible & (residual > .006)).sum())
            hits = [int((visible & (abs(residual) <= tol)).sum()) for tol in (.003, .001)]
            if dz == 0:
                if hits[1] < max(120 if name == "wrist" else 35, .9*n) or bad > .02*n:
                    return result
                result["cameras"][name] = dict(strict_hits=hits[1], observable=n)
            scores.append([h - 1.4*bad - .25*(n-h) for h in hits])
        margins = np.array(scores[0]) - np.array(scores[1:])
        result["cameras"][name]["margins"] = margins.tolist()
        if fixed_rays:
            fine = fine_hits[0] - np.array(fine_hits[1:])
            result["cameras"][name]["half_bin_margins"] = fine.tolist()
            if fine_hits[0] < .9*support.sum() or min(fine) < 1 or min(margins[:,1]) < 1:
                return result
            if name == "wrist" and (margins[:,0] >= 0).all():
                total += margins
                continue
        if not (margins > 0).all():
            return result
        total += margins
    if min(np.linalg.norm(p-q) for i,p in enumerate(centers) for q in centers[:i]) < .02:
        return result
    result["combined_margins"] = total.tolist()
    if (total >= 30.).all() and (total[:, 1] >= 45.).all():
        result["status"] = "three_view_height_supported"
    return result


def water_surface_rays(reference, rays, fit, model, colors):
    """Supplement the stationary reference only, never fill missing live measurements."""
    from scipy.spatial import cKDTree

    package = visual_matrix(fit)
    cloud = model.support_points(360) @ package[:3, :3].T + package[:3, 3]
    palette = cKDTree(np.asarray(colors, dtype=float))
    selected = set(rays)
    for name in ("head", "right_head"):
        depth, rgb, k, pose = reference[name]
        expected = project_surface(cloud, depth.shape, k, pose)
        y, x = np.where((depth > .08) & (abs(depth - expected) <= .0015))
        distance = palette.query(rgb[y, x].astype(float))[0]
        selected.update((name, int(v), int(u)) for v, u in zip(y[distance <= 25], x[distance <= 25]))
    return sorted(selected)


def water_height_witness(reference, current, rays, wrist):
    """Use a fixed, measured full-height surface when the wrist sees only a cylinder wall."""
    report = dict(status="water_height_unresolved", cameras=[])
    nominal = wrist["nominal"]
    if not nominal["passed"] or nominal["matching"] < 120 or not np.isfinite(nominal["score"]):
        return report
    alternatives = {(r["axis"], r["offset_m"]): r["score"] for r in wrist["alternatives"]}
    for axis in (0, 1, 2):
        for shift in (-.006, .006):
            score = alternatives.get((axis, shift))
            if score is None or not np.isfinite(score) or nominal["score"] - score < (30. if axis < 2 else 0.):
                return report
    check = confirm_visible_rays(reference, current, rays, surface_span_m=(.16, .012))
    report["fixed_views"] = check["views"]
    for info in check["views"]:
        name = info["camera"]
        if name not in ("head", "right_head") or not info["passed"] or info["matching"] < 64:
            continue
        depth, _, k, pose = reference[name]
        live, _, intrinsics, transform = current[name]
        y, x = np.array([(y, x) for camera, y, x in rays if camera == name]).T
        xyz = np.linalg.solve(k, np.vstack((x, y, np.ones_like(x)))).T * depth[y, x, None]
        points = xyz @ pose[:3, :3].T + pose[:3, 3]
        scores = []
        for dz in (0., -.006, .006):
            expected = project_surface(points + [0., 0., dz], live.shape, intrinsics, transform)
            valid = np.isfinite(expected) & np.isfinite(live) & (live > .08)
            delta = live[valid] - expected[valid]
            visible = delta[delta >= -.003]
            matches = int(np.sum(abs(visible) <= .0015))
            farther = int(np.sum(visible > .004))
            scores.append(dict(dz_m=dz, observable=len(visible), matching=matches, farther=farther,
                               score=matches - 1.4 * farther - .25 * (len(visible) - matches)))
        margin = scores[0]["score"] - max(row["score"] for row in scores[1:])
        passed = (scores[0]["matching"] >= 64 and min(row["observable"] for row in scores) >= 35
                  and margin >= 30.)
        report["cameras"].append(dict(reference=info, scores=scores, margin=margin, passed=passed))
    if report["cameras"] and all(row["passed"] for row in report["cameras"]):
        report["status"] = "water_height_confirmed"
    return report
