"""Evaluate a guarded grasp probe from finger load and calibrated RGB-D."""

from contextlib import contextmanager

import numpy as np


FINGER_LINKS = ("l_gripper_finger_link", "r_gripper_finger_link")


@contextmanager
def sample_finger_load(env):
    """Simulation adapter for two load sensors; it does not identify contact partners."""
    scene = env.scene
    raw_scene = scene.sub_scenes[0]
    if len(scene.sub_scenes) != 1:
        raise ValueError("finger load capture expects a single simulation")
    dt = float(raw_scene.get_timestep())
    if not .0005 <= dt <= .02:
        raise ValueError("invalid physics timestep for finger load")
    ids = {}
    for link in env.agent.robot.get_links():
        if link.name in FINGER_LINKS:
            for component in link._objs:
                ids[getattr(component, "entity", component).name] = FINGER_LINKS.index(link.name)
    if set(ids.values()) != {0, 1} or len(ids) != 2:
        raise ValueError("cannot bind the two simulated finger sensors")

    rows = []
    previous = env._after_simulation_step

    def after_step():
        previous()
        # Sum magnitude of each contact's normal impulse, irrespective of its other body.
        loads = np.zeros(2)
        for contact in scene.get_contacts():
            finger = [ids[n] for body in contact.bodies
                      if (n := getattr(body, "entity", body).name) in ids]
            if not finger:
                continue
            normal_ns = sum(abs(float(np.dot(p.impulse, p.normal))) for p in contact.points)
            for i in finger:
                loads[i] += normal_ns / dt
        rows.append(dict(t_s=(len(rows) + 1) * dt, left_n=float(loads[0]), right_n=float(loads[1])))

    env._after_simulation_step = after_step
    try:
        yield dict(dt_s=dt, samples=rows, method="unsigned total contact normal impulse / physics timestep")
    finally:
        env._after_simulation_step = previous


def load_window(sensor, *, duration_s=.15, threshold_n=.4):
    """Require paired load in most of the same final closure samples."""
    dt = float(sensor["dt_s"])
    if not np.isfinite([dt, duration_s, threshold_n]).all() or min(dt, duration_s, threshold_n) <= 0:
        raise ValueError("invalid load window")
    n = max(3, int(np.ceil(duration_s / dt - 1e-8)))
    rows = sensor["samples"][-n:]
    if len(rows) < n:
        return dict(status="load_unavailable", samples=len(rows), required_samples=n, threshold_n=threshold_n)
    time = np.asarray([r["t_s"] for r in rows])
    loads = np.asarray([[r["left_n"], r["right_n"]] for r in rows])
    if not np.isfinite(loads).all() or np.any(loads < 0) or not np.allclose(np.diff(time), dt, atol=1e-7):
        return dict(status="load_unavailable", samples=len(rows), threshold_n=threshold_n)
    active = loads >= threshold_n
    per_finger = active.mean(axis=0)
    paired = float(np.all(active, axis=1).mean())
    status = ("bilateral_sustained" if paired >= .8 else
              "one_sided" if per_finger.max() >= .8 and per_finger.min() <= .2 else "no_sustained_pair")
    return dict(status=status,samples=n,window_s=n*dt,start_s=float(time[0]-dt),end_s=float(time[-1]),
                threshold_n=threshold_n,bilateral_fraction=paired,active_fraction=per_finger.tolist(),
                median_n=np.median(loads,axis=0).tolist(),peak_n=loads.max(axis=0).tolist())


def jaw_readback(measured_m, closed_limit_m):
    measured, limit = [np.asarray(value, dtype=float) for value in (measured_m, closed_limit_m)]
    if measured.shape != (2,) or limit.shape != (2,) or not np.isfinite([measured, limit]).all():
        return dict(status="jaw_readback_unavailable")
    gap = measured - limit
    status = "jaw_readback_ambiguous"
    if np.all(abs(gap) <= .0015):
        status = "at_empty_closed_limit"
    elif np.all(gap > .0015):
        status = "not_at_empty_closed_limit"
    return dict(status=status, measured_m=measured.tolist(), closed_limit_m=limit.tolist(),
                clearance_to_closed_limit_m=gap.tolist())


def motion_feedback(before, after, frame, model, endpoint, palette):
    """Track the same visible package and predict its motion if rigid in the wrist."""
    from closure_tracking import track_held_step

    local = np.linalg.inv(frame)
    wrist0, wrist1 = [local @ obs["wrist_world_from_camera_cv"] for obs in (before,after)]
    moved = wrist1 @ np.linalg.inv(wrist0)
    center = np.asarray(endpoint["center_slot_m"])
    fit = track_held_step(before,after,frame,model,endpoint,palette)
    out = dict(tracking=fit,wrist_camera_delta_m=(wrist1[:3,3]-wrist0[:3,3]).tolist(),
               expected_gripped_delta_m=(moved[:3,:3]@center+moved[:3,3]-center).tolist())
    if fit["status"]=="pair_matched":
        out["object_delta_m"]=(np.asarray(fit["center_slot_m"])-center).tolist()
    return out


def depth_warp_follow(before, after, frame, model, endpoint, palette):
    """Compare unchanged and wrist-following target surfaces in existing RGB-D views."""
    from scipy.spatial.transform import Rotation
    from close_refit import rgb_bins
    from closure_tracking import CAMERAS, read_surface, target_support

    local = np.linalg.inv(frame)
    wrist0, wrist1 = [local @ obs["wrist_world_from_camera_cv"] for obs in (before,after)]
    delta = wrist1 @ np.linalg.inv(wrist0)
    rotation = Rotation.from_matrix(delta[:3,:3]).as_rotvec()
    center = np.asarray(endpoint["center_slot_m"],dtype=float)
    axis = np.asarray(endpoint["signed_axis_slot"],dtype=float)
    expected = delta[:3,:3]@center+delta[:3,3]-center
    scales = np.array([0.,.25,.50,.75,1.,1.25])
    rows = []
    if np.linalg.norm(expected) < .004 or np.linalg.norm(rotation) > .20:
        return dict(status="warp_ill_conditioned",expected_delta_m=expected.tolist(),views=rows)

    for name in CAMERAS:
        raw = before[name+"_depth_m"]
        yy,xx = np.nonzero(raw>.08)
        xyz,color,valid = read_surface(before,name,local,np.c_[xx,yy])
        yes = valid & target_support(model,xyz,color,center,axis,palette,tolerance=.009)
        xyz,color,xx,yy = xyz[yes],color[yes],xx[yes],yy[yes]
        if len(xyz)<24:
            rows.append(dict(camera=name,status="too_few_target_pixels",pixels=len(xyz)))
            continue
        _, keep = np.unique(np.c_[xx//2,yy//2],axis=0,return_index=True)
        xyz,color,xx,yy = xyz[keep],color[keep],xx[keep],yy[keep]
        depth = after[name+"_depth_m"]
        rgb = after[name+"_rgb"]
        pose = local @ after[name+"_world_from_camera_cv"]
        k = after[name+"_intrinsic_cv"]
        source_bins = rgb_bins(color)
        scores, compatible = [], []
        for scale in scales:
            rotated=Rotation.from_rotvec(scale*rotation).apply(xyz-center)+center+scale*expected
            q=(rotated-pose[:3,3])@pose[:3,:3]
            uv=(q@k.T)[:,:2]/np.maximum(q[:,2:3],.08)-.5
            px,py=np.rint(uv).astype(int).T
            inside=(q[:,2]>.08)&(px>=0)&(py>=0)&(px<depth.shape[1])&(py<depth.shape[0])
            px,py=np.clip(px,0,depth.shape[1]-1),np.clip(py,0,depth.shape[0]-1)
            observed=depth[py,px]
            dest_bins=rgb_bins(rgb[py,px])
            hue=np.abs(dest_bins-source_bins)
            diff=observed-q[:,2]
            compatible.append(inside&(observed>.08)&(dest_bins!=12)&(palette[dest_bins]>.075)
                              &(np.minimum(hue,12-hue)<=1)&(diff>=-.010))
            scores.append(np.minimum(abs(diff),.010))
        common=np.all(compatible,axis=0)
        score=np.asarray(scores)[:,common]
        fold=((xx[common]//4+yy[common]//4)&1)==0
        if min(fold.sum(),(~fold).sum())<9 or min(np.ptp(xx[common]),np.ptp(yy[common]))<5:
            rows.append(dict(camera=name,status="too_few_stable_target_pixels",pixels=int(common.sum())))
            continue
        # The same pixels are scored at every scale; missing/occluded data cannot favor a candidate.
        a,b=(np.mean(score[:,f],axis=1) for f in (fold,~fold))
        candidates=np.array([int(np.argmin(a)),int(np.argmin(b))])
        gain=float(min(a[0]-a[candidates[0]],b[0]-b[candidates[1]]))
        if np.all(scales[candidates]>=.75) and np.ptp(scales[candidates])<=.25 and gain>=.00065:
            state="follow_preferred"
        else:
            state="warp_ambiguous"
        rows.append(dict(camera=name,status=state,pixels=int(common.sum()),fitted_scale=scales[candidates].tolist(),
                         heldout_gain_over_static_m=gain,fold_losses_m=[a.tolist(),b.tolist()]))
    agree=[r for r in rows if r["status"]=="follow_preferred"]
    quality="warp_follow_evidence" if agree else "warp_ambiguous"
    return dict(status=quality,expected_delta_m=expected.tolist(),views=rows)


def temporal_motion_feedback(frames, frame, model, endpoint, palette):
    """Check pairwise tracking against a direct first-to-last RGB-D estimate."""
    times = np.asarray([t for t, _ in frames], dtype=float)
    if len(times) < 4 or not np.isfinite(times).all() or np.any(np.diff(times) < .025):
        raise ValueError("temporal follow check needs four or more ordered captures")
    direct = motion_feedback(frames[0][1],frames[-1][1],frame,model,endpoint,palette)
    visits = []
    current = endpoint
    shared_views = None
    for (_, before), (_, after) in zip(frames,frames[1:]):
        step = motion_feedback(before,after,frame,model,current,palette)
        evidence = step["tracking"]
        visits.append(evidence)
        if evidence["status"] != "pair_matched" or not 0. <= evidence["residual_p90_m"] <= .0015:
            break
        available = {v for v,r in evidence["view_support"].items() if r["matched"] >= 6}
        shared_views = available if shared_views is None else shared_views & available
        if not shared_views:
            break
        current = evidence
    detail = dict(status="temporal_track_unresolved",pairs_checked=len(visits),pairs_required=len(times)-1,
                  observations=visits,span_s=float(times[-1]-times[0]),same_views=sorted(shared_views or ()))
    tracked = direct["tracking"]
    if (shared_views and len(visits)==len(times)-1 and current is visits[-1]
            and tracked["status"]=="pair_matched" and 0.<=tracked["residual_p90_m"]<=.0015
            and any(tracked["view_support"].get(v,{}).get("matched",0)>=6 for v in shared_views)):
        center_gap = float(np.linalg.norm(np.asarray(current["center_slot_m"])-tracked["center_slot_m"]))
        axis_gap = float(np.rad2deg(np.arccos(np.clip(
            np.dot(current["signed_axis_slot"],tracked["signed_axis_slot"]),-1.,1.))))
        detail.update(endpoint_disagreement_m=center_gap,axis_disagreement_deg=axis_gap)
        if center_gap <= .002 and axis_gap <= 4.:
            detail["status"]="same_view_temporal_verified"
    direct["temporal_cross_check"]=detail
    return direct


def handle_feedback(decision, *, observe_stationary, retry_checked=None):
    """Dispatch only verified feedback states; the executor supplies guarded actions."""
    action=decision["action"]
    if action=="observe_again":
        report=observe_stationary()
        return dict(status="paused_for_observation",observation=report,retry_executed=False)
    if action=="plan_checked_open_retreat_reacquire":
        if retry_checked is None:
            return dict(status="paused_retry_route_unavailable",retry_executed=False)
        return retry_checked()
    if action=="continue_with_checked_righting":
        return dict(status="feedback_allows_checked_righting",retry_executed=False)
    return dict(status="paused_motion_protection",retry_executed=False)


def confirm_reobserved_follow(decision, closed, recapture, warp_frames, *, jaws=None):
    """Require repeated depth evidence after a successful stationary recapture."""
    if (decision["status"]!="rgbd_occluded_or_ambiguous" or closed["status"]!="bilateral_sustained"
            or (jaws or {}).get("status") != "not_at_empty_closed_limit"
            or recapture.get("status")!="captured_stationary_frames" or len(warp_frames)<3):
        return decision
    witnesses=[]
    for item in warp_frames:
        witnesses.append({row["camera"] for row in item.get("views",[])
                          if row["status"]=="follow_preferred" and row["pixels"]>=24
                          and row["heldout_gain_over_static_m"]>=.00065})
    common=set.intersection(*witnesses)
    if not common:
        return decision
    expected = np.asarray([r["expected_delta_m"] for r in warp_frames],dtype=float)
    drift = np.linalg.norm(expected-expected[0],axis=1)
    if not np.isfinite(expected).all():
        return decision
    if max(drift)>.0015:
        return dict(status="grasp_depth_follow_hand_not_settled",action="observe_again",
                    qualifying_cameras=sorted(common),frames=len(warp_frames),
                    max_camera_motion_change_m=float(max(drift)))
    return dict(status="grasp_follow_confirmed_by_reobserved_depth",action="continue_with_checked_righting",
                qualifying_cameras=sorted(common),frames=len(warp_frames),max_camera_motion_change_m=float(max(drift)),
                expected_gripped_delta_m=np.mean(expected,axis=0).tolist())


def assess_grasp(closed, moved, *, jaws=None, guarded_contact=False):
    """Recommend reobservation or a separately collision-checked retry; never actuate."""
    status = closed["status"]
    if guarded_contact:
        return dict(status="guarded_contact",action="stop_motion_and_check_open_retreat")
    if status=="load_unavailable":
        return dict(status="load_unavailable",action="observe_again")
    visual = moved["tracking"]
    views = sum(r["matched"]>=5 for r in visual.get("view_support",{}).values())
    temporary = moved.get("temporal_cross_check",{}).get("status")=="same_view_temporal_verified"
    if visual["status"]!="pair_matched" or (views<2 and not temporary):
        return dict(status="rgbd_occluded_or_ambiguous",action="observe_again",qualified_views=views,
                    same_view_temporal_verified=temporary)
    expected, measured = [np.asarray(moved[k], dtype=float) for k in ("expected_gripped_delta_m","object_delta_m")]
    if (expected.shape != (3,) or measured.shape != (3,)
            or not np.isfinite(expected).all() or not np.isfinite(measured).all()):
        return dict(status="invalid_visual_motion",action="observe_again",qualified_views=views)
    residual = float(visual["residual_p90_m"])
    if not 0.<=residual<=.003:
        return dict(status="invalid_visual_motion",action="observe_again",qualified_views=views)
    tolerance = max(.002, 2.*residual)
    size = float(np.linalg.norm(expected))
    info = dict(qualified_views=views,same_view_temporal_verified=temporary,expected_motion_m=size,object_motion_m=float(np.linalg.norm(measured)),
                follow_error_m=float(np.linalg.norm(measured-expected)),visual_tolerance_m=tolerance)
    if size < max(.004,2.*tolerance+.001):
        return dict(status="probe_motion_below_observation_resolution",action="observe_again",**info)
    jaw_status = (jaws or {}).get("status", "jaw_readback_unavailable")
    info["jaw_status"] = jaw_status
    if info["object_motion_m"]<=tolerance:
        peaks = np.asarray(closed.get("peak_n", []), dtype=float)
        if (jaw_status == "at_empty_closed_limit" and status == "no_sustained_pair"
                and peaks.shape == (2,) and np.isfinite(peaks).all()
                and np.all(peaks < closed["threshold_n"])):
            return dict(status="miss_object_stayed_still",action="plan_checked_open_retreat_reacquire",**info)
        return dict(status="stationary_target_grasp_unresolved",action="observe_again",**info)
    if (info["follow_error_m"]<=tolerance and status=="bilateral_sustained"
            and jaw_status == "not_at_empty_closed_limit"):
        return dict(status="grasp_follow_confirmed",action="continue_with_checked_righting",**info)
    return dict(status="force_or_follow_inconsistent",action="observe_again",**info)
