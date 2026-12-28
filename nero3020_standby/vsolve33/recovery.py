"""Simulation-only shelf recovery planning from before/after metric depth."""

from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp


class Rejected(ValueError):
    pass


def cloud(x, minimum=30):
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < minimum or not np.isfinite(x).all():
        raise Rejected("insufficient trusted depth")
    return x


def foreground(depth, background, k, slot_from_camera, roi, with_pixels=False):
    """Metric depth subtraction against a calibrated empty slot, not an instance ID."""
    d, bg = np.asarray(depth, float), np.asarray(background, float)
    k, t, roi = map(lambda x: np.asarray(x, float), (k, slot_from_camera, roi))
    if (d.shape != bg.shape or d.ndim != 2 or k.shape != (3, 3) or t.shape != (4, 4)
            or roi.shape != (2, 3) or not all(np.isfinite(x).all() for x in (k,t,roi))
            or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3,:3]) < .999 or not np.allclose(t[3], [0,0,0,1])
            or np.any(roi[0] >= roi[1])):
        raise Rejected("invalid camera calibration")
    y, x = np.nonzero(np.isfinite(bg) & np.isfinite(d) & (d > .08) & (bg - d > .008))
    try:
        p = (np.linalg.solve(k, np.stack((x, y, np.ones_like(x)))) * d[y, x]).T
    except np.linalg.LinAlgError as e:
        raise Rejected("singular camera calibration") from e
    p = p @ t[:3,:3].T + t[:3,3]
    inside = ((p >= roi[0]) & (p <= roi[1])).all(axis=1)
    return (p[inside], (y[inside], x[inside])) if with_pixels else p[inside]


def cluster_indices(points):
    p = cloud(points)
    _, idx = np.unique(np.floor(p/.004).astype(int), axis=0, return_index=True)
    p = cloud(p[idx])
    parents = list(range(len(p)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i,j in cKDTree(p).query_pairs(.012):
        parents[find(i)] = find(j)
    labels = np.array([find(i) for i in range(len(p))])
    ids, sizes = np.unique(labels, return_counts=True)
    return [idx[labels == label] for label, size in zip(ids, sizes) if size >= 25]


def isolate(points):
    groups = cluster_indices(points)
    if len(groups) != 1:
        raise Rejected("foreground is missing or contains multiple possible targets")
    return cloud(np.asarray(points)[groups[0]])


def color_signature(rgb):
    import cv2

    rgb = np.asarray(rgb)
    if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.dtype != np.uint8 or len(rgb) < 25:
        raise Rejected("color signature lacks measured pixels")
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, 0].astype(int)
    bins = ((hsv[:, 0] + 7) % 180) // 15
    bins[(hsv[:, 1] < 45) | (hsv[:, 2] < 35)] = 12
    hist = np.bincount(bins, minlength=13).astype(float)
    return hist / hist.sum()


def color_ranked_component(points, colors, signature):
    groups = cluster_indices(points)
    if not groups:
        raise Rejected("foreground has no supported component")
    signatures = [color_signature(np.asarray(colors)[g]) for g in groups]
    scores = np.asarray([np.sqrt(h * signature).sum() for h in signatures])
    order = np.argsort(-scores)
    best = order[0]
    evidence = [{"points": len(groups[i]), "color_similarity": float(scores[i])} for i in order]
    minimum = .74
    margin = .10
    # Similar packaging may not be distinguished by color. Geometry remains mandatory even after selection.
    if scores[best] < minimum or (len(order) > 1 and scores[best] - scores[order[1]] < margin):
        return None, evidence
    return cloud(np.asarray(points)[groups[best]]), evidence


def rigid(a,b):
    x,y=a.mean(0),b.mean(0)
    u,_,v=np.linalg.svd((a-x).T@(b-y))
    r=v.T@np.diag([1,1,np.linalg.det(v.T@u.T)])@u.T
    return r,y-r@x


def register(reference, disturbed, top_pair=None):
    a,b=cloud(reference),cloud(disturbed)
    A,B=cKDTree(a),cKDTree(b)
    x,y=a.mean(0),b.mean(0)
    U=np.linalg.svd(a-x,full_matrices=False)[2].T
    V=np.linalg.svd(b-y,full_matrices=False)[2].T
    top=None if top_pair is None else np.asarray(top_pair,float)
    if top is not None and (top.shape!=(2,3) or not np.isfinite(top).all()
            or A.query(top[0])[0]>.012 or B.query(top[1])[0]>.012 or top[0,2]-x[2]<.02):
        raise Rejected("top cue lacks depth support")
    solutions=[]
    for order in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            r=V[:,order]@np.diag(signs)@U.T
            if np.linalg.det(r)<0: continue
            t=y-r@x
            for _ in range(18):
                d,i=B.query(a@r.T+t)
                keep=d<=min(.04,np.quantile(d,.88)+1e-10)
                if keep.sum()<25: break
                r,t=rigid(a[keep],b[i[keep]])
            p=a@r.T+t
            d,e=B.query(p)[0],cKDTree(p).query(b)[0]
            coverage=float(min((d<.014).mean(),(e<.014).mean()))
            error=float((np.minimum(d,.04).mean()+np.minimum(e,.04).mean())/2)
            if top is not None and np.linalg.norm(r@top[0]+t-top[1])>.016: continue
            if coverage>=.77 and error<=.007:solutions.append((error,r,t,coverage))
    if not solutions:raise Rejected("depth registration lacks overlap or reliable correspondences")
    solutions.sort(key=lambda z:z[0])
    error,r,t,coverage=solutions[0]
    if any(z[0]<=error+.002 and z[1][:,2]@r[:,2]<np.cos(np.deg2rad(15)) for z in solutions[1:]):
        raise Rejected("upright axis ambiguous; need a cap or labelled upper face")
    return r,t,dict(error_m=error,coverage=coverage)


def plan(reference, disturbed, home_bounds, max_opening, withdraw, top_pair=None):
    """Build grasp, clear-shelf righting, and return targets. +Y points into shelf."""
    a,b=cloud(reference),cloud(disturbed)
    half=(a.max(0)-a.min(0))/2
    center=a.min(0)+half
    return plan_from_fit(a, center, half, home_bounds, max_opening, withdraw, *register(a,b,top_pair))


def plan_from_fit(a, center, half, home_bounds, max_opening, withdraw, r, t, fit):
    bounds=np.asarray(home_bounds,float)
    if (bounds.shape!=(2,3) or not np.isfinite(bounds).all()
            or np.any(bounds[0] > bounds[1])
            or np.any(center<bounds[0]-1e-10) or np.any(center>bounds[1]+1e-10)):
        raise Rejected("pre-contact center outside the calibrated return envelope")
    if not (0<max_opening<=.15 and .07<=withdraw<=.35):
        raise Rejected("invalid measured jaw aperture or withdrawal")
    at=r@center+t
    if r[2,2]>=np.cos(np.deg2rad(8)) and np.linalg.norm(at-center)<.008:
        return dict(status="already_upright", fit=fit)
    choices=[]
    for j in (0,1):
        close=r[:,j]
        if 2*half[j]+.008>max_opening: continue
        for priority,axis in enumerate(([0.,1.,0.],[0.,0.,-1.])):
            axis=np.array(axis)
            f=axis-close*(close@axis)
            norm=np.linalg.norm(f)
            if norm>.75:choices.append((priority,-norm,j,f/norm,close))
    if not choices:raise Rejected("no usable jaw opening or approach vector")
    _,_,j,f,c=min(choices,key=lambda x:x[:3])
    tool=np.column_stack((f,c,np.cross(f,c)))
    home=r.T@tool
    # Reserve the entire object radius before rotating, not just the visible edge.
    offset=np.array([0,-withdraw,.045])
    outside,home_out=at+offset,center+offset
    if max(outside[1],home_out[1])+np.linalg.norm(half)>-.015:
        raise Rejected("outside rotation would not clear the shelf face")
    path=[("pregrasp",at-.075*f,tool),("grasp",at,tool),
          ("raise",at+[0,0,.045],tool),("withdraw",outside,tool),("outside_align",home_out,tool)]
    turn=Slerp([0,1],Rotation.from_matrix([tool,home]))
    path.extend(("right_outside",home_out,q) for q in turn(np.linspace(.1,1,10)).as_matrix())
    path += [("place_above",center+[0,0,.045],home),
             ("place",center,home),("clear",center-.075*home[:,0],home)]
    return dict(status="planned", fit=fit, width_m=2*half[j], home_center=center,
                reference_points=a, observed_object_transform=(r,t), waypoints=path)


def run(backend, proposal, start):
    """Require a simulator adapter with continuous collision, hold and support checks."""
    if getattr(backend,"simulator_only",None) is not True:
        raise Rejected("no verified simulator adapter available")
    if proposal["status"]!="planned":return proposal["status"]
    if not backend.matches_dataset_start(start):raise Rejected("dataset start does not match")
    route=backend.check_entire_path(proposal)
    if route is None or [s for s,_ in route]!=[s for s,_,_ in proposal["waypoints"]]:
        raise Rejected("full path did not pass IK, collision and dynamics checks")
    held=False
    for stage,path in route:
        if not backend.station_locked_and_safe() or not backend.move_guarded(path,held):
            backend.stop_holding()
            return "guarded_stop"
        if stage=="grasp":
            held=backend.close_and_observe_attachment()
            if not held:
                backend.stop_holding()
                return "grasp_unverified"
        if stage=="place":
            if not held or not backend.verify_support_before_release():
                backend.stop_holding()
                return "placement_unverified"
            backend.release()
            held=False
    return "settled" if backend.verify_upright_stable(proposal["home_center"],frames=20) else "unverified"
