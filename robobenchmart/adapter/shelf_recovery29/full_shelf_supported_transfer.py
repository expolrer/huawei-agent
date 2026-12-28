"""Dry-test a visually localized supported bottle's grasp and replacement corridor."""

import argparse
from contextlib import redirect_stdout
from functools import partial
from heapq import heappop, heappush
from itertools import chain, islice, product
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from carry_check import contact_depths, smooth_carry_timing, verify_sweep
from dataset_station import capture
from full_shelf_active_view import entity_names
from full_shelf_contact_release import scene_contacts
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import test_pivot
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import support_only, visual_matrix
from pregrasp_check import round_approaches
from recovery import Rejected
from shared_exit import SharedExitCheck
from shelf_arm_frames import ShelfArmFrames, require_arm_frames


OFFSET_RETREAT_SEARCH_PADDING_M = ((.015, .035, 0.), (.025, 0., .075))


def side_fall_portfolio(axis, *, centered=False, refine=False):
    # A rotation about the bottle axis flips sense when the cap points left.
    if not np.isfinite(axis).all() or abs(axis[0]) < .20:
        raise Rejected("uncertain lateral fall axis")
    sign = np.sign(axis[0])
    if refine and centered=="heel":
        return [(offset,sign*angle,fraction,-8.) for angle in (-62.,-65.,-68.,-71.)
                for fraction in (.88,.95,1.02) for offset in (-.022,-.012)]
    if refine and centered=="level":
        return [(offset,sign*-65.,fraction,tilt)
                for tilt in (0.,-4.,-8.) for fraction in (.83,.81,.85,.79) for offset in (0.,-.006)]
    if refine and centered=="body":
        return [(offset,sign*angle,fraction,tilt)
                for angle,tilt in ((-68.,-8.),(-65.,-8.),(-68.,-4.),(-65.,-4.))
                for fraction in (.83,.85,.87) for offset in (0.,-.006)]
    if refine:
        return [(offset,sign*angle,fraction,-8.) for angle in (-68.,-67.,-69.)
                for fraction in (.81,.83,.85,.87) for offset in (-.012,-.018)]
    if centered:
        # Back away from the cap-side lane boundary before changing wrist inclination.
        return [(offset,sign*angle,fraction,tilt)
                for angle,fraction,tilt in ((-68.,.81,-8.),(-65.,.77,-8.),(-71.,.79,-8.),
                                            (-60.,.8,-6.),(-57.,.8,0.),(-68.,.81,0.))
                for offset in (0.,-.006,-.012,-.018)]
    return [(offset, sign * angle, fraction, tilt) for offset, angle, fraction, tilt in (
        (.012,-68.,.81,-8.),(.010,-68.,.81,-8.),(.012,-71.,.79,-8.),
        (.010,-71.,.79,-8.),(.012,-65.,.77,-8.),(.010,-65.,.77,-8.))]


def heel_band(sites,height,*,mode="1"):
    """Keep the two grasp bands relative to the base on longer containers."""
    if not np.isfinite(height) or height<=0.:
        raise Rejected("invalid heel band height")
    shift=max(0.,height*.5-.060)
    if mode=="witness":
        return [(-.022-shift,np.sign(sites[0][1])*62.,.78,-8.)]
    if mode=="flat":
        sign=np.sign(sites[0][1])
        return [(offset-shift,sign*angle,f,tilt) for tilt in (-4.,0.,-6.)
                for angle in (62.,65.) for offset in (-.022,-.016) for f in (.78,.80)]
    if mode in ("fine","deeper"):
        fractions=(.915,.90,.93,.89,.94,.925) if mode=="fine" else (.80,.82,.84,.86,.78,.76)
        orientations=dict.fromkeys((angle,tilt) for _,angle,_,tilt in sites)
        return [(-.022-shift,angle,f,tilt) for angle,tilt in orientations for f in fractions]
    return [(offset-shift,angle,fraction,tilt) for offset,angle,fraction,tilt in sites]


def level_jaw_sites(sites, model, *, fit_short=False, donor_first=False):
    """Keep the outer barrel band clear of the rear can and reduce vertical jaw loading."""
    if not sites or any(a==0 or not np.isfinite(a) for _,a,_,_ in sites):
        raise Rejected("missing approach direction")
    sign=np.sign(sites[0][1])
    height=float(model.z[-1])
    offsets=[height*s for s in (.27,.28,-.27)]
    out=[]
    if fit_short and .072<height and abs(offsets[0])+.035>=.5*height:
        # Preserve the full pad envelope plus 1 mm at each end, even on short cans.
        edge=.5*height-.036
        offsets=[edge,-edge,edge*.5,-edge*.5,0.]
        if donor_first:
            import os
            if os.getenv("SIM_INSET_DONOR")=="1":
                for _,angle,depth,tilt in sites:
                    for z in (edge*.5,-edge*.5,0.):
                        radius=float(np.interp(.5*height+z,model.z,model.radius))
                        candidate=(z,angle,depth,tilt)
                        if (np.isfinite(candidate).all() and .015<radius<.040
                                and .4<=depth<=.95 and candidate not in out):
                            out.append(candidate)
            for z,angle,depth,tilt in sites:
                radius=float(np.interp(.5*height+z,model.z,model.radius))
                if (np.isfinite([z,angle,depth,tilt]).all() and abs(z)<=edge
                        and .015<radius<.040 and .4<=depth<=.95):
                    out.append((z,angle,depth,tilt))
    for angle in (80.,76.,72.,69.):
        for z in offsets:
            if abs(z)+.035>=.5*height:
                continue
            radius=float(np.interp(.5*height+z,model.z,model.radius))
            if not .015<radius<.040:
                continue
            for depth,tilt in ((.024,-8.),(.024,0.)):
                if .4<=depth/radius<=.95:
                    out.append((z,float(sign*angle),depth/radius,tilt))
    if not out:
        raise Rejected("no outer barrel band")
    return out


def balanced_rest_sites(sites, model):
    """Keep donor angles, moving inwards from the high-leverage end grips."""
    from shape_skill import balance_sites
    _,center=balance_sites(sites,model)
    height=float(model.z[-1])
    # Six axial bands and up to four approach angles, with both jaw orientations.
    poses=list(dict.fromkeys((a,d,t) for _,a,d,t in sites if d<=.85))[:4]
    if not poses:
        raise Rejected("no reviewed mid-body grasp orientation")
    offsets=[center-height/2+height*f for f in (0.,.10,-.10,.18,-.18,.23)]
    return [(x,a,d,t) for x in offsets if abs(x)+.035<height/2 for a,d,t in poses]


def centered_can_sites(sites, height):
    """Sample both ends of a fallen can relative to its midpoint, not its old grasp."""
    if not sites or not np.isfinite(height) or height <= 0:
        raise Rejected("missing centered can geometry")
    candidates = list(sites)
    for _, angle, depth, tilt in sites:
        for fraction in (.27, .20, 0., -.20, -.27):
            candidates.append((height*fraction, angle, depth, tilt))
    return list(dict.fromkeys(candidates))


def lane_wall_sites(sites, origin_x, axis_x, height, cell):
    """Move the axial sampling band toward the base when the midpoint leaves the lane."""
    if (cell is None or not np.isfinite([origin_x,axis_x,height]).all()
            or not .2 <= abs(axis_x) <= 1.000001 or height <= 0):
        raise Rejected("invalid lateral grasp geometry")
    # Start inside the frame boundary. Actual wrist and finger sweeps remain mandatory.
    sign=np.sign(axis_x)
    edge=cell.x_max if sign>0 else cell.x_min
    cap=((edge-origin_x)*sign-cell.margin-.006)/abs(axis_x)
    shift=max(0.,height*.5-cap)
    shift=min(shift,height*.29+min(s[0] for s in sites))
    if shift<=0.:
        return sites
    return [(float(x-shift),angle,fraction,tilt) for x,angle,fraction,tilt in sites]


def inward_grip_sites(sites, mode):
    """Propose shorter levers; FK and swept checks still decide admissibility."""
    if mode not in ("shift","pitch"):
        raise Rejected("unknown inward grasp screen")
    if mode=="shift":
        return [(min(0.,x+.019),angle,fraction,tilt) for x,angle,fraction,tilt in sites]
    return [(min(0.,x+delta),angle+np.sign(angle)*3.,fraction,tilt)
            for delta,tilt in ((.024,-8.),(.016,-6.))
            for x,angle,fraction,_ in sites if fraction in (.81,.83)]


def transferred_lane_sites(sites,origin_x,axis_x,height,cell):
    # Templates store the final offset, not an uncorrected midpoint.
    cap=lane_wall_sites([(0.,0.,0.,0.)],origin_x,axis_x,height,cell)[0][0]
    return [(min(x,cap),angle,fraction,tilt) for x,angle,fraction,tilt in sites]


def righting_depth_extent(axis, height, radius):
    """Bound shelf-depth extent over the shortest rotation to upright."""
    half = height / 2.
    horizontal = np.linalg.norm(axis[:2])
    ymax = abs(axis[1]) if axis[2] >= 0. or horizontal < 1e-9 else abs(axis[1]) / horizontal
    y = min(ymax, half / np.hypot(half, radius))
    return float(half * y + radius * np.sqrt(max(0., 1. - y**2)))


def aisle_waypoints(package, home, front_y, height, radius, *, axis_depth_extent=False, lateral_recenter=False,
                    raise_during_withdrawal=False, left_post_clearance_m=None, aisle_lateral_offset_m=0.):
    """Withdraw the horizontal payload before rotating it back near the deck."""
    half = height / 2.
    old_axes = package[:3, :3]
    axis = old_axes[:, 2]
    center = package[:3, 3] + half * axis
    lift_center = center + [0., 0., .028]
    clear = lift_center.copy()
    if not np.isfinite(aisle_lateral_offset_m) or abs(aisle_lateral_offset_m) > .06:
        raise Rejected("aisle offset exceeds the reviewed 60 mm corridor")
    clear[0] += aisle_lateral_offset_m
    if lateral_recenter:
        clear[0] += float(np.clip(home[0, 3] - clear[0], -.045, .045))
    if left_post_clearance_m is not None:
        lateral_extent = half * abs(axis[0]) + radius * np.sqrt(max(0., 1. - axis[0]**2))
        clear[0] = max(clear[0], left_post_clearance_m + lateral_extent)
        if clear[0] - lift_center[0] > .13:
            raise Rejected("clearance past the left post needs more than 130 mm of in-shelf translation")
    recentered = clear.copy()
    envelope = righting_depth_extent(axis, height, radius) if axis_depth_extent else float(np.hypot(half, radius))
    clear[1] = min(clear[1] - .005, front_y - envelope - .008)
    raise_center = clear.copy()
    raise_center[2] = max(raise_center[2], home[2, 3] + .028 + half)
    if raise_during_withdrawal:
        clear[2] = raise_center[2]
    pivot = np.cross(axis, [0., 0., 1.])
    norm = np.linalg.norm(pivot)
    angle = np.arctan2(norm, axis[2])
    new_axes = (Rotation.from_rotvec(pivot / norm * angle).as_matrix() @ old_axes
                if norm > 1e-8 else home[:3, :3])

    def from_center(c, rotation):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = c - half * rotation[:, 2]
        return pose

    home_center = home[:3, 3] + [0., 0., half]
    stages = [("lift", from_center(lift_center, old_axes))]
    if lateral_recenter and abs(recentered[0] - lift_center[0]) > .001:
        stages.append(("recenter_before_withdraw", from_center(recentered, old_axes)))
    stages.append(("withdraw_while_horizontal", from_center(clear, old_axes)))
    if np.linalg.norm(raise_center - clear) > 1e-6:
        stages.append(("raise_in_aisle", from_center(raise_center, old_axes)))
    return stages + [
        ("right_in_aisle", from_center(raise_center, new_axes)),
        ("reenter_upright", from_center(home_center + [0., 0., .028], new_axes)),
        ("return_hover", from_center(home_center + [0., 0., .004], new_axes)),
    ]


def front_clearance(pose, front_y, height, radius):
    ay = pose[1, 2]
    center_y = pose[1, 3] + height * .5 * ay
    return float(front_y - center_y - height * .5 * abs(ay) - radius * np.sqrt(max(0., 1. - ay**2)))


def yaw_upright(pose, degrees):
    result = pose.copy()
    result[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix() @ pose[:3, :3]
    return result


def centered_payload_segment(start, end, height, radius):
    half = height / 2.
    start_center = start[:3, 3] + half * start[:3, 2]
    end_center = end[:3, 3] + half * end[:3, 2]
    translation = end_center - start_center
    spin = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(spin)
    surface_travel = np.linalg.norm(translation) + angle * np.hypot(half, radius)
    samples = max(3, int(np.ceil(max(surface_travel / .005, angle / .052))))
    for step in range(1, samples + 1):
        t = step / samples
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec(t * spin).as_matrix() @ start[:3, :3]
        pose[:3, 3] = start_center + t * translation - half * pose[:3, 2]
        yield pose


def shape_grid(requested,height):
    """The inclined corridor solver only accepts a 165–240 mm tall payload (lower bound excluded)."""
    if not np.isfinite(height) or height<=0:
        raise Rejected("invalid shape height")
    if requested=="inclined" and not .165<height<=.24:
        return "auto"
    return requested


def tip_geometry(start,end,height):
    return bool(.125<=height<=.165 and np.linalg.norm(np.cross(start[:3,2],[0.,0.,1.]))>=.99
                and np.allclose(start[:3,:3],end[:3,:3],atol=1e-7))


def tip_clearance_path(start,end,height,radius,clear):
    """Reduce the cap's lateral reach on an edge shelf; restore the original aisle pose."""
    axis=start[:3,2]
    pivot=np.cross(axis,[0.,0.,1.])
    if not tip_geometry(start,end,height):
        raise Rejected("expected a short horizontal bottle")
    pivot/=np.linalg.norm(pivot)
    tested=0
    def safe(a,b):
        nonlocal tested
        for pose in centered_payload_segment(a,b,height,radius):
            tested+=1
            if not clear(pose):
                return False
        return True
    for tilt in (30,45,60,75):
        rot=Rotation.from_rotvec(pivot*np.deg2rad(tilt)).as_matrix()@start[:3,:3]
        for outward in (.012,.022,0.):
            origin=start.copy()
            origin[1,3]-=outward
            path=[origin] if outward else []
            for angle in range(5,tilt+1,5):
                node=origin.copy()
                node[:3,:3]=Rotation.from_rotvec(pivot*np.deg2rad(angle)).as_matrix()@start[:3,:3]
                path.append(node)
            if not all(safe(a,b) for a,b in zip([start]+path,path)):
                continue
            for dx in (0.,-.015,-.030):
                curb=path[-1].copy()
                curb[0,3]+=dx
                curb[1,3]=end[1,3]-.012
                aisle=end.copy()
                aisle[:3,:3]=rot
                aisle[1,3]=curb[1,3]
                tail=[curb,aisle,end]
                if all(safe(a,b) for a,b in zip([path[-1]]+tail,tail)):
                    return path+tail,tested
    raise Rejected(f"cap-up withdrawal blocked after {tested} samples")


def long_aisle_path(start,upright,front,height,radius,clear,*,tall_screen=False,split_exit=False,raised_turn=False):
    """Dry sweep: pivot at the heel, leave inclined, finish upright outside the shelf."""
    axis=start[:3,2]
    pivot=np.cross(axis,[0.,0.,1.])
    valid_height=(.24<height<=.32 if tall_screen else .165<height<=.24)
    if (not valid_height or np.linalg.norm(pivot)<.99 or upright[2,2]<.999
            or not np.isfinite([front,radius]).all() or radius<=0):
        raise Rejected("invalid long aisle geometry")
    if raised_turn and not (tall_screen and split_exit):
        raise Rejected("raised turn requires split tall bottle path")
    pivot/=np.linalg.norm(pivot)
    tested=0
    def safe(a,b,*,outside=False):
        nonlocal tested
        for p in centered_payload_segment(a,b,height,radius):
            tested+=1
            if (outside and front_clearance(p,front,height,radius)<.001) or not clear(p):
                return False
        return True
    # Raise the heel before translating a long neck past an end post.
    offsets=((0.,.003),(0.,.008),(.006,.012)) if tall_screen else ((.012,0.),(0.,0.),(.022,0.))
    for outward,rise in offsets:
        origin=start.copy()
        origin[1,3]-=outward
        origin[2,3]+=rise
        if (outward or rise) and not safe(start,origin):
            continue
        path=[origin] if outward or rise else []
        prev=origin
        for deg in range(5,81,5):
            node=origin.copy()
            node[:3,:3]=Rotation.from_rotvec(pivot*np.deg2rad(deg)).as_matrix()@start[:3,:3]
            if not safe(prev,node):
                break
            path.append(node)
            prev=node
            if deg not in ((15,25,35,45,55,65,75) if tall_screen else (45,60,75,80)):
                continue
            for dx in (0.,-.015,-.030,-.045,-.060):
                final=upright.copy()
                final[0,3]+=dx*np.sign(axis[0])
                exit_pose=final.copy()
                exit_pose[:3,:3]=node[:3,:3]
                exit_pose[:3,3]+=.5*height*(final[:3,2]-node[:3,2])
                if front_clearance(exit_pose,front,height,radius)<.001:
                    continue
                if safe(node,exit_pose) and safe(exit_pose,final,outside=True):
                    if split_exit:
                        midpoint=node.copy()
                        midpoint[:3,3]=.5*(node[:3,3]+exit_pose[:3,3])
                        if not safe(node,midpoint) or not safe(midpoint,exit_pose):
                            continue
                        if raised_turn:
                            raised=exit_pose.copy()
                            raised[2,3]+=.015
                            final[2,3]+=.015
                            if not safe(exit_pose,raised,outside=True) or not safe(raised,final,outside=True):
                                continue
                            return path+[midpoint,exit_pose,raised],final,tested
                        return path+[midpoint,exit_pose],final,tested
                    return path+[exit_pose],final,tested
    raise Rejected(f"inclined exit blocked after {tested} samples")


def monotone_retreat(start, end, clear, *, search_padding_m=None, lateral_step_m=None):
    """Search collision-free translations toward the reviewed aisle pose."""
    if not np.allclose(start[:3, :3], end[:3, :3], atol=1e-7):
        raise Rejected("retreat corridor requires a fixed payload orientation")
    delta = end[:3, 3] - start[:3, 3]
    finish = tuple(np.ceil(abs(delta) / .015).astype(int))
    unit = delta / np.maximum(finish, 1)
    root = (0, 0, 0)
    low, high, grid_budget = np.zeros(3, dtype=int), np.asarray(finish), 1000
    directions = (0, 1)
    if lateral_step_m is not None:
        if search_padding_m is None or not .005<=lateral_step_m<=.015:
            raise ValueError("lateral grid requires bounded search")
        # A level endpoint has no X increment, but intermediate poses can move sideways.
        if finish[0]==0:
            unit[0]=lateral_step_m
    if search_padding_m is not None:
        padding = np.asarray(search_padding_m, dtype=float)
        if padding.shape != (2, 3) or not np.isfinite(padding).all() or np.any((padding < 0.) | (padding > .08)):
            raise ValueError("invalid retreat search padding")
        cells = np.floor(np.divide(padding, abs(unit), out=np.zeros_like(padding), where=abs(unit) > 1e-9))
        low -= cells[0].astype(int)
        high = high + cells[1].astype(int)
        directions, grid_budget = (-1, 0, 1), 2500
    if np.prod(high - low + 1) > grid_budget:
        raise Rejected("retreat corridor exceeds the configured grid budget")
    weights = [step for step in product(directions, repeat=3) if any(step)]
    scores, parents = {root: 0.}, {}
    queue = [(float(np.linalg.norm(delta)), 0., root)]
    states = {}
    tested = 0

    def free(position):
        nonlocal tested
        key = tuple(np.round(position, 7))
        if key not in states:
            pose = start.copy()
            pose[:3, 3] = position
            states[key] = bool(clear(pose))
            tested += 1
        return states[key]

    if not free(start[:3, 3]) or not free(end[:3, 3]):
        raise Rejected("retreat corridor has a blocked endpoint")
    while queue:
        _, travel, node = heappop(queue)
        if travel > scores[node] + 1e-12:
            continue
        if node == finish:
            path = []
            while node != root:
                pose = start.copy()
                pose[:3, 3] += np.asarray(node) * unit
                path.append(pose)
                node = parents[node]
            return list(reversed(path)), tested
        for step in weights:
            target = tuple(a + b for a, b in zip(node, step))
            if any(v < lo or v > hi for v, lo, hi in zip(target, low, high)):
                continue
            movement = np.asarray(step) * unit
            edge = float(np.linalg.norm(movement))
            cost = travel + edge
            if cost >= scores.get(target, np.inf) - 1e-12:
                continue
            start_xyz = start[:3, 3] + np.asarray(node) * unit
            splits = max(2, int(np.ceil(edge / .004)))
            if any(not free(start_xyz + movement * (i / splits)) for i in range(1, splits + 1)):
                continue
            scores[target], parents[target] = cost, node
            left = np.linalg.norm((np.asarray(finish) - target) * unit)
            heappush(queue, (cost + left, cost, target))
    mode = "monotone" if search_padding_m is None else "bounded detour"
    raise Rejected(f"no collision-free {mode} retreat corridor after {tested} geometry checks")


def fixed_center_return(start, inboard, final, yaw):
    if not all(np.allclose(p[:3, 2], [0., 0., 1.], atol=1e-6) for p in (start, inboard, final)):
        raise Rejected("yaw bridge requires an upright payload")
    steps = max(1, int(np.ceil(abs(yaw) / 2.)))
    for angle in np.linspace(0., yaw, steps + 1)[1:]:
        yield "yaw", yaw_upright(start, angle)
    for a, b in ((start, inboard), (inboard, final)):
        if not np.allclose(a[:3,:3], b[:3,:3], atol=1e-6):
            raise Rejected("inconsistent return orientation")
        n = max(1, int(np.ceil(np.linalg.norm(b[:3,3]-a[:3,3]) / .004)))
        for u in np.linspace(0., 1., n+1)[1:]:
            pose = yaw_upright(a, yaw)
            pose[:3,3] += u * (b[:3,3]-a[:3,3])
            yield "return", pose


def recovery_yaws(axis_x):
    """Try the mirrored wrist turn first and also test near-neutral entries."""
    if not .2<=abs(axis_x)<=1.000001:
        raise Rejected("ambiguous horizontal direction for yaw search")
    direction=1 if axis_x>0 else -1
    return tuple(direction*angle for angle in (25.,18.,12.,6.,0.,-6.,-12.,-18.))


def lane_return(start,inboard,final,yaw,lean=0.):
    """Translate upright outside the shelf, then orient over the lane before insertion."""
    if (not np.isfinite(lean) or abs(lean)>4.5 or not np.isfinite(yaw)
            or not np.allclose(inboard[:2,3],final[:2,3],atol=1e-6)):
        raise Rejected("invalid lane return")
    aligned=start.copy()
    aligned[0,3]=inboard[0,3]
    count=max(1,int(np.ceil(abs(start[0,3]-aligned[0,3])/.004)))
    for u in np.linspace(0.,1.,count+1)[1:]:
        pose=start.copy()
        pose[0,3]+=u*(aligned[0,3]-start[0,3])
        yield "yaw",pose
    n=max(1,int(np.ceil(abs(yaw)/2.)))
    for i,(stage,pose) in enumerate(fixed_center_return(aligned,inboard,final,yaw),1):
        rot=Rotation.from_euler("y",lean*min(i/n,1.),degrees=True).as_matrix()
        pose[:3,:3]=rot@pose[:3,:3]
        yield stage,pose


def base_first(probe,label,floor):
    pairs=probe.get("pairs",[])
    if probe.get("status")!="first_contact" or not pairs:
        return False
    for pair in pairs:
        if label not in pair["links"] or not any("mixed_shelf" in k for k in pair["links"] if k!=label):
            return False
        if not pair["points"] or not all(abs(pt["shelf_m"][2]-floor)<.001
                                        and abs(pt["normal"][2])>.95 for pt in pair["points"]):
            return False
    return True


def probe_first_touch(checker,arm,hover,target_to_tip):
    """Read-only attached-world descent. Stop at the first contact, including the target."""
    from screen_supported_roll_arm96 import bounded_local_ik
    from mplib.collision_detection.fcl import CollisionRequest
    robot=checker.pp
    frame=checker.scene.plan_from_slot
    inv=np.linalg.inv(frame)
    q=arm.copy()
    def palm(joints):
        robot.pinocchio_model.compute_forward_kinematics(joints)
        return robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    rows=[]
    report=dict(steps=rows,status="no_contact",arm_commands=0)
    for i in range(41):
        dest=hover.copy()
        dest[2,3]-=i*.0001
        nxt,fit=bounded_local_ik(palm,frame@dest@target_to_tip,q.copy(),checker.indices,robot.joint_limits)
        if nxt is None or not np.isfinite(nxt).all() or np.max(abs(nxt-q))>.005:
            return dict(report,status="discontinuous",fit=fit)
        try:
            require_arm_frames(checker,q[checker.indices],nxt[None,checker.indices],{})
        except Rejected as exc:
            return dict(report,status="frame_rejected",reason=str(exc))
        for u in (.5,1.):
            joints=q+u*(nxt-q)
            pose=inv@palm(joints)@np.linalg.inv(target_to_tip)
            checker.world.set_qpos_all(joints[checker.indices])
            pairs=[]
            for hit in checker.world.check_collision(CollisionRequest(num_max_contacts=8,enable_contact=True)):
                pairs.append(dict(links=[hit.link_name1,hit.link_name2],points=[
                    dict(shelf_m=(inv[:3,:3]@np.asarray(c.pos)+inv[:3,3]).tolist(),
                         normal=(inv[:3,:3]@np.asarray(c.normal)).tolist()) for c in hit.res.get_contacts()]))
            rows.append(dict(drop_m=float(hover[2,3]-pose[2,3]),origin=pose[:3,3].tolist()))
            if pairs:
                return dict(report,status="first_contact",pairs=pairs)
        q=nxt
    return report


def reverse_aisle_connection(checker, cursor, start_pose, inboard, final, target_to_tip, mask, aisle, *,
                            yaw_deg=0., try_aisle_seed=False, fixed_center=False, local_return=False):
    """Find a return-side IK branch and join it without carrying across the shelf edge."""
    import mplib

    robot = checker.pp
    indices = checker.indices
    slot_from_plan = np.linalg.inv(checker.scene.plan_from_slot)
    tip_to_package = np.linalg.inv(target_to_tip)

    def goal(pose):
        m = checker.scene.plan_from_slot @ pose @ target_to_tip
        return mplib.Pose(p=m[:3, 3], q=Rotation.from_matrix(m[:3, :3]).as_quat()[[3, 0, 1, 2]])

    if fixed_center:
        arm = cursor.copy()
        path = []
        bridge_count = 0
        report = dict(status="carry_blocked", stage="fixed_center", yaw_deg=yaw_deg)
        import os
        witness={} if os.environ.get("CONTACT_TIP_GRID")=="inclined" else None
        lane=os.environ.get("CONTACT_LANE_RETURN") if witness is not None else None
        route=fixed_center_return(start_pose,inboard,final,yaw_deg)
        if lane in ("upright","lean"):
            lean=4.5*np.sign(start_pose[0,3]-final[0,3]) if lane=="lean" else 0.
            route=lane_return(start_pose,inboard,final,yaw_deg,lean)
            report["lane_lean_deg"]=float(lean)
        try:
            for stage, pose in route:
                state, q = robot.IK(goal(pose), arm.copy(), mask, n_init_qpos=2, return_closest=True)
                if local_return and (state!="Success" or np.max(abs(q[indices]-arm[indices]))>.12):
                    from screen_supported_roll_arm96 import bounded_local_ik
                    def palm(joints):
                        robot.pinocchio_model.compute_forward_kinematics(joints)
                        return robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
                    desired=checker.scene.plan_from_slot @ pose @ target_to_tip
                    q,fit=bounded_local_ik(palm,desired,arm,indices,robot.joint_limits)
                    report.setdefault("continuity_checks",[]).append(dict(stage=stage,index=len(path),fit=fit))
                    if q is None or not np.isfinite(q).all():
                        raise Rejected(stage+": no local IK")
                    state="Success"
                if state != "Success":
                    raise Rejected(stage + ": " + str(state))
                delta = q[indices] - arm[indices]
                if not np.isfinite(delta).all() or np.max(abs(delta)) > .12:
                    raise Rejected(stage + ": joint jump")
                n = max(1, int(np.ceil(np.max(abs(delta)) / .015)))
                for sample in np.linspace(arm[indices], q[indices], n+1)[1:]:
                    if stage == "yaw":
                        for check in ((arm[indices]+sample)*.5, sample):
                            full = arm.copy()
                            full[indices] = check
                            robot.pinocchio_model.compute_forward_kinematics(full)
                            tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
                            if not front_clearance(slot_from_plan @ tip @ tip_to_package, *aisle) >= .001:
                                raise Rejected("yaw violates front clearance")
                        bridge_count += 1
                    path.append(sample.copy())
                    arm[indices] = sample
            joined = np.asarray(path)
            require_arm_frames(checker, cursor[indices], joined, report)
            report["sweep_samples"] = verify_sweep(checker.world, cursor[indices], joined, {},evidence=witness)
        except Rejected as exc:
            if witness and witness.get("failure"):
                from mplib.collision_detection.fcl import CollisionRequest
                report["first_contact"]=witness["failure"]
                report["contact_points"]=[
                    dict(links=[pair.link_name1,pair.link_name2],
                         shelf_m=(slot_from_plan[:3,:3]@np.asarray(hit.pos)+slot_from_plan[:3,3]).tolist(),
                         normal=(slot_from_plan[:3,:3]@np.asarray(hit.normal)).tolist())
                    for pair in checker.world.check_collision(CollisionRequest(num_max_contacts=8,enable_contact=True))
                    for hit in pair.res.get_contacts()]
            return dict(report, reason=str(exc), accepted_ik_samples=len(path))
        if lane in ("upright","lean") and os.environ.get("CONTACT_TOUCH_PROBE") in ("1","seat"):
            report["touch_probe"]=probe_first_touch(checker,arm,pose,target_to_tip)
            if os.environ["CONTACT_TOUCH_PROBE"]=="seat":
                if not base_first(report["touch_probe"],checker.label,final[2,3]-.004):
                    return dict(report,reason="base contact not confirmed")
        return dict(report, status="dry_transfer_to_hover_verified", reason=None,
                    bridge_samples=bridge_count, reverse_samples=len(path)-bridge_count,
                    arm_path_rad=joined.tolist(), hover_pose_shelf=(pose if lane else yaw_upright(final,yaw_deg)).tolist(),
                    independent_standing=False, gripper_release_planned=False)

    seed = cursor.copy()
    seed[indices] = checker.start[indices]
    start_pose, inboard, final = (yaw_upright(p, yaw_deg) for p in (start_pose, inboard, final))
    messages = StringIO()
    with redirect_stdout(messages):
        state, candidates = robot.IK(goal(final), seed, mask, n_init_qpos=24 if yaw_deg == 0. else 12, verbose=True)
        if state != "Success" and try_aisle_seed:
            state, candidates = robot.IK(goal(final), cursor.copy(), mask, n_init_qpos=12, verbose=True)
    pairs = sorted({line.strip() for line in messages.getvalue().splitlines()
                    if line.startswith("Collision between")})
    result = dict(status="carry_blocked", stage="return_branch_connection", terminal_ik=str(state), branches=[],
                  yaw_deg=yaw_deg, terminal_collision_pairs=pairs[:16])
    if state != "Success":
        return dict(result, reason="no inverse solution at the return hover")
    ordered = sorted(candidates, key=lambda q: np.linalg.norm(q[indices] - cursor[indices]))
    for end in ordered[:5]:
        branch = dict()
        result["branches"].append(branch)
        backtrack = [end.copy()]
        current = end.copy()
        for label, left, right in (("from_hover", final, inboard), ("to_aisle", inboard, start_pose)):
            if not np.allclose(left[:3, :3], right[:3, :3], atol=1e-6):
                raise Rejected("reverse return expects an already upright payload")
            n = max(1, int(np.ceil(np.linalg.norm(right[:3, 3] - left[:3, 3]) / .004)))
            for u in np.linspace(0., 1., n + 1)[1:]:
                pose = left.copy()
                pose[:3, 3] += u * (right[:3, 3] - left[:3, 3])
                status, q = robot.IK(goal(pose), current.copy(), mask, n_init_qpos=2, return_closest=True)
                if status != "Success" or np.max(abs(q[indices] - current[indices])) > .12:
                    branch.update(failed_stage=label, reason=str(status) if status != "Success" else "joint jump")
                    break
                current = q
                backtrack.append(current.copy())
            if "reason" in branch:
                break
        if "reason" in branch:
            continue
        arm0 = cursor[indices]
        arm1 = current[indices]
        steps = max(2, int(np.ceil(np.max(abs(arm1 - arm0)) / .015)))
        bridge = np.linspace(arm0, arm1, steps + 1)[1:]
        joined = np.vstack((bridge, np.asarray(backtrack[::-1])[1:, indices]))
        try:
            require_arm_frames(checker, arm0, joined, branch)
            branch["sweep_samples"] = verify_sweep(checker.world, arm0, joined, {})
        except Rejected as exc:
            branch["reason"] = str(exc)
            continue
        minima = []
        previous = np.vstack((arm0, bridge[:-1]))
        for arm in np.stack(((previous + bridge) * .5, bridge), axis=1).reshape(-1, 7):
            q = cursor.copy()
            q[indices] = arm
            robot.pinocchio_model.compute_forward_kinematics(q)
            tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
            minima.append(front_clearance(slot_from_plan @ tip @ tip_to_package, *aisle))
        branch["minimum_aisle_clearance_m"] = min(minima)
        if branch["minimum_aisle_clearance_m"] < .001:
            branch["reason"] = "bridge crosses the shelf front clearance fence"
            continue
        return dict(result, status="dry_transfer_to_hover_verified", reason=None,
                    bridge_samples=len(bridge), reverse_samples=len(backtrack),
                    arm_path_rad=joined.tolist(), hover_pose_shelf=final.tolist(),
                    independent_standing=False, gripper_release_planned=False)
    return dict(result, reason="no continuous sheltered return branch")


def departure_from_clearance(package,exit_pose,distance):
    if distance not in (.02,.04,.06):
        raise Rejected("unsupported shelf departure")
    if not np.isfinite([package,exit_pose]).all() or package[1,3]-exit_pose[1,3]<distance:
        raise Rejected("insufficient horizontal withdrawal")
    pose=package.copy()
    pose[1,3]-=distance
    pose[2,3]+=.002
    return pose


def axial_turn_samples(start, end, height, radius, front, spin):
    """Rotate the grasp about the bottle axis while retaining the original centerline."""
    if not (.24 < height <= .32 and 0 < radius < .1 and abs(spin) <= 60
            and np.isfinite([front,spin]).all() and end[2,2]>.99999):
        raise Rejected("invalid axial turn")
    # Subdivide again for travel of the surface caused by the added spin.
    nodes=list(centered_payload_segment(start,end,height,radius))
    prev=start
    for i,node in enumerate(nodes,1):
        desired=node.copy()
        desired[:3,:3]=node[:3,:3]@Rotation.from_euler("z",spin*i/len(nodes),degrees=True).as_matrix()
        for point in centered_payload_segment(prev,desired,height,radius):
            if not front_clearance(point,front,height,radius)>=.001:
                raise Rejected("axial turn violates front clearance")
            yield point
        prev=desired


def partition_axial_turn(trail, poses, height, corridor):
    """Keep every checked IK knot and its corresponding payload center."""
    if not trail or len(trail)!=len(poses) or np.shape(trail)!=(len(trail),7):
        raise Rejected("unpaired axial path")
    parts=np.array_split(np.arange(len(trail)),(len(trail)+30)//31)
    centers=corridor["payload_centers_shelf_m"]
    for part in parts[:-1]:
        p=poses[part[-1]]
        centers.append((p[:3,3]+.5*height*p[:3,2]).tolist())
    corridor["waypoints"]=len(centers)
    corridor["axial_leg_lengths"]=[len(part) for part in parts]
    return [[trail[i] for i in part] for part in parts]


def screen_axial_turn(checker, cursor, start, end, attachment, aisle, history):
    from screen_supported_roll_arm96 import bounded_local_ik
    robot=checker.pp
    idx=checker.indices
    front,height,radius=aisle
    slot=np.linalg.inv(checker.scene.plan_from_slot)
    inverse=np.linalg.inv(attachment)
    def palm(q):
        robot.pinocchio_model.compute_forward_kinematics(q)
        return robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    for angle in (25.,-25.,45.,-45.,60.,-60.):
        q=cursor.copy()
        trail=[]
        row=dict(spin_deg=angle,stage="right_in_aisle")
        history.append(row)
        try:
            for pose in axial_turn_samples(start,end,height,radius,front,angle):
                if checker.scene.contacts(pose):
                    raise Rejected("axial payload obstruction")
                goal=checker.scene.plan_from_slot@pose@attachment
                nxt,fit=bounded_local_ik(palm,goal,q,idx,robot.joint_limits,reserve_travel=True)
                if nxt is None or not np.isfinite(nxt).all() or np.max(abs(nxt[idx]-q[idx]))>.12:
                    row["fit"]=fit
                    raise Rejected("axial turn IK")
                for check in ((q+nxt)*.5,nxt):
                    if not front_clearance(slot@palm(check)@inverse,*aisle)>=.001:
                        raise Rejected("axial IK violates front clearance")
                q=nxt
                trail.append(q[idx].copy())
            require_arm_frames(checker,cursor[idx],trail,row)
            verify_sweep(checker.world,cursor[idx],np.asarray(trail),{})
        except Rejected as exc:
            row.update(reason=str(exc),accepted=len(trail))
            continue
        row["accepted"]=len(trail)
        return q,trail,pose,angle
    raise Rejected("no collision-free axial turn")


def carry_preview(checker, package, terminal, pads, home, *, height, radius, aisle=None, reverse_return=False,
                  free_return_yaw=False, axis_depth_extent=False, lateral_recenter=False,
                  raise_during_withdrawal=False, left_post_clearance_m=None, search_retreat_corridor=False,
                  aisle_lateral_offset_m=0., local_hover_geometry=False, staged_local_hover=False,
                  fixed_landing=False, fixed_center=False, continuous_ik=False, departure_m=None,
                  reserve_travel=False):
    """Verify the short closed-jaw path; the simulator arm stays at its measured state."""
    import mplib

    robot = checker.pp
    world = checker.world
    closed = terminal.copy()
    if reserve_travel and not continuous_ik:
        raise Rejected("joint reserve requires continuous IK")
    closed[checker.jaws] = pads["jaws_m"]
    scene_support = checker.scene.contacts(package)
    if not support_only(scene_support):
        return dict(status="carry_blocked", reason="unexpected support contact", contacts=scene_support)
    support = {tuple(sorted((checker.label, row["obstacle"]))): row["depth_m"] for row in scene_support}
    checker.place(package, closed, attach=True)
    start_contacts = contact_depths(world)
    if any(pair not in support or depth > support[pair] + .0001 for pair, depth in start_contacts.items()):
        return dict(status="carry_blocked", reason="closed pose conflicts outside the deck",
                    contacts=[dict(pair=pair, depth_m=depth) for pair, depth in start_contacts.items()])
    robot.pinocchio_model.compute_forward_kinematics(closed)
    tip = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    target_to_tip = np.linalg.solve(checker.scene.plan_from_slot @ package, tip)
    motion, arm_evidence = [], []
    mask = np.ones(len(closed), dtype=bool)
    mask[checker.indices] = False
    cursor = closed.copy()
    if staged_local_hover and not local_hover_geometry:
        raise Rejected("staged local hover requires the checked water geometry mode")
    if local_hover_geometry and (aisle is not None or reverse_return or not .229 <= height <= .233):
        raise Rejected("local attached hover is limited to the dry, near-upright water station")
    raise_m = .009 if local_hover_geometry else .028
    lift = package.copy()
    lift[2, 3] += raise_m
    over = home.copy()
    over[2, 3] += raise_m
    release_hover = home.copy()
    release_hover[2, 3] += .004
    goals = (aisle_waypoints(package, home, *aisle, axis_depth_extent=axis_depth_extent,
                            lateral_recenter=lateral_recenter,
                            raise_during_withdrawal=raise_during_withdrawal,
                            left_post_clearance_m=left_post_clearance_m,
                            aisle_lateral_offset_m=aisle_lateral_offset_m) if aisle is not None else
             [("lift", lift), ("reposition_and_right", over), ("return_hover", release_hover)])
    stage_screen = []
    if staged_local_hover:
        chosen = None
        for retreat in (.008, .014, .020):
            for extra_y in ((0.,) if fixed_landing else (0., .0015, .003)):
                start_out = lift.copy()
                start_out[1, 3] -= retreat
                upright_out = over.copy()
                upright_out[:3, 3] = start_out[:3, 3]
                final_over = over.copy()
                final_over[1, 3] -= extra_y
                finish = release_hover.copy()
                finish[1, 3] -= extra_y
                horizontal_out = final_over.copy()
                horizontal_out[1, 3] = start_out[1, 3]
                stages = [("withdraw_for_righting", start_out), ("right_clear_of_stock", upright_out),
                          ("align_laterally_upright", horizontal_out), ("return_upright", final_over),
                          ("return_hover", finish)]
                row = dict(retreat_m=retreat, additional_aisle_offset_m=extra_y, checked=0)
                stage_screen.append(row)
                cursor_payload = lift
                try:
                    for name, last in stages:
                        for point in centered_payload_segment(cursor_payload, last, height, radius):
                            for probe in (point, (cursor_payload + point) / 2.):
                                # Interpolated rotation is orthogonalized before constructing the FCL proxy.
                                probe = probe.copy()
                                probe[:3, :3] = Rotation.from_matrix(probe[:3, :3]).as_matrix()
                                contacts = checker.scene.contacts(probe)
                                if contacts:
                                    row.update(blocked_stage=name, contacts=contacts)
                                    raise Rejected("staged payload conflicts with shelf or stock")
                                row["checked"] += 1
                            cursor_payload = point
                    chosen = [("lift", lift), *stages]
                    break
                except Rejected:
                    continue
            if chosen is not None:
                break
        if chosen is None:
            return dict(status="carry_blocked", stage="staged_payload_screen",
                        reason="no checked retreat, righting and return geometry", staged_payload_screen=stage_screen)
        goals = chosen
    corridor = None
    if search_retreat_corridor:
        if aisle is None or not raise_during_withdrawal:
            raise Rejected("joint retreat search needs a reviewed raised aisle endpoint")
        i = next(i for i, (name, _) in enumerate(goals) if name == "withdraw_while_horizontal")
        if departure_m is not None:
            if start_contacts or scene_support or not continuous_ik:
                raise Rejected("outward departure requires a clear grasp")
            goals[0]=("lift",departure_from_clearance(package,goals[i][1],departure_m))
        padding = OFFSET_RETREAT_SEARCH_PADDING_M if aisle_lateral_offset_m else None
        import os
        endpoint_audit=[]
        grid=os.environ.get("CONTACT_TIP_GRID")
        if os.environ.get("SIM_SHAPE_PROPOSALS")=="1":
            grid=shape_grid(grid,height)
        tall_screen=os.environ.get("SIM_TALL_SCREEN")=="1" and .24<height<=.32
        inclined=((grid=="inclined" or tall_screen) and fixed_center
                  and goals[i+1][0]=="right_in_aisle")
        if os.environ.get("CONTACT_REFINE")=="1":
            # The first lift can swing into the next row. Test a shallow
            # simultaneous lift and outward translation before the full rise.
            for label,pose in (goals[0],goals[i]):
                endpoint_audit.append(dict(stage=label,contacts=checker.scene.contacts(pose)))
            if endpoint_audit[1]["contacts"] and not inclined:
                # Move the horizontal payload toward its home column, never through a post.
                middle=goals[i][1][:3,3]+height*.5*package[:3,2]
                direction=np.sign(home[0,3]-middle[0])
                for step in (.015,.030,.045,.060):
                    shifted=goals[i][1].copy()
                    shifted[0,3]+=direction*step
                    obstacles=checker.scene.contacts(shifted)
                    endpoint_audit.append(dict(stage="inward",dx=float(direction*step),contacts=obstacles))
                    if not obstacles:
                        goals[i]=(goals[i][0],shifted)
                        goals[i+1]=(goals[i+1][0],goals[i+1][1].copy())
                        goals[i+1][1][0,3]+=direction*step
                        break
                else:
                    return dict(status="carry_blocked",reason="aisle endpoint blocked",endpoints=endpoint_audit)
            if endpoint_audit[0]["contacts"]:
                if departure_m is not None:
                    raise Rejected("outward shelf endpoint obstructed")
                for dy in (.002,.004,.008,.012,.016):
                    waypoint=package.copy()
                    waypoint[:3,3]+=[0.,-dy,.004]
                    obstacles=checker.scene.contacts(waypoint)
                    endpoint_audit.append(dict(stage="outward",dy=dy,contacts=obstacles))
                    if not obstacles:
                        goals[0]=("lift",waypoint)
                        break
                else:
                    return dict(status="carry_blocked",reason="no outward endpoint",endpoints=endpoint_audit)
        lateral=None
        if os.environ.get("CONTACT_SIDE_GRID")=="1" and padding is None:
            lateral=.010
            extra_height=.080 if os.environ.get("CONTACT_UPPER_GRID")=="1" else 0.
            padding=((.050,0.,0.),(.010,0.,extra_height))
        blocked={}
        def clear_payload(pose):
            contacts=checker.scene.contacts(pose)
            for hit in contacts:
                item=blocked.setdefault(hit["obstacle"],dict(samples=0,first_xyz_m=pose[:3,3].tolist()))
                item["samples"]+=1
            return not contacts

        try:
            use_tip=grid=="1" or (grid=="auto" and tip_geometry(goals[0][1],goals[i][1],height))
            if inclined:
                nodes,final,tested=long_aisle_path(goals[0][1],goals[i+1][1],aisle[0],
                                                   height,radius,clear_payload,tall_screen=tall_screen,
                                                   split_exit=tall_screen and os.environ.get("SIM_SPLIT_EXIT")=="1",
                                                   raised_turn=tall_screen and os.environ.get("SIM_RAISED_TURN")=="1")
                goals[i+1]=("right_in_aisle",final)
            elif use_tip:
                nodes,tested=tip_clearance_path(goals[0][1],goals[i][1],height,radius,clear_payload)
            else:
                nodes, tested = monotone_retreat(goals[0][1], goals[i][1], clear_payload,
                                                 search_padding_m=padding,lateral_step_m=lateral)
        except Rejected as exc:
            return dict(status="carry_blocked",stage="payload_corridor",reason=str(exc),
                        start=goals[0][1].tolist(),finish=goals[i][1].tolist(),blocked=blocked,
                        endpoints=endpoint_audit)
        corridor = dict(payload_geometry_checks=tested, waypoints=len(nodes),
                        blocked_alternatives=blocked,
                        payload_centers_shelf_m=[(p[:3, 3] + .5 * height * p[:3, 2]).tolist() for p in nodes])
        if inclined:
            corridor["geometry_route"]="tall_heel" if tall_screen else "inclined"
        elif grid=="auto":
            corridor["geometry_route"]="tip" if use_tip else "monotone"
        if endpoint_audit:
            corridor["endpoints"]=endpoint_audit
        goals = goals[:1] + [(f"retreat_corridor_{n + 1:02}", pose) for n, pose in enumerate(nodes)] + goals[i + 1:]
    a = package
    local_steps = 0
    repairs=[]
    spin=0.
    for stage, b in goals:
        if (stage=="right_in_aisle" and reserve_travel and reverse_return and fixed_center
                and corridor is not None and aisle is not None and .24<height<=.32
                and os.environ.get("SIM_AXIAL_TURN")=="1"):
            attempts=corridor["axial_turns"]=[]
            try:
                turn_start=a.copy()
                cursor,trail,a,spin=screen_axial_turn(checker,cursor,a,b,target_to_tip,aisle,attempts)
                poses=list(axial_turn_samples(turn_start,b,height,radius,aisle[0],spin))
                legs=partition_axial_turn(trail,poses,height,corridor)
            except Rejected as exc:
                return dict(status="carry_blocked",stage=stage,reason=str(exc),retreat_corridor=corridor)
            arm_evidence.append(attempts[-1])
            motion.extend(legs)
            continue
        if stage == "reenter_upright" and reverse_return:
            inboard=yaw_upright(b,spin) if spin else b
            hover=yaw_upright(goals[-1][1],spin) if spin else goals[-1][1]
            attempts = []
            angles = (0., -30., 30., -60., 60., -90., 90., 180.) if free_return_yaw else (0.,)
            import os
            local_return=fixed_center and free_return_yaw and os.environ.get("CONTACT_LOCAL_RETURN")=="1"
            if local_return:
                angles=(0.,-6.,6.,-12.,12.,-18.,18.,-24.,24.,*angles[1:])
                if inclined and os.environ.get("CONTACT_LANE_RETURN") in ("upright","lean"):
                    angles=(18.,24.,30.,36.,42.,48.,54.,60.,15.,21.,27.,33.,39.,45.)
                    if os.environ.get("CONTACT_TOUCH_PROBE")=="seat":
                        angles=(25.,26.,25.5,24.5,23.5,23.,22.5,26.5)
                        if os.environ.get("SIM_MIRROR_YAW_SCREEN")=="1":
                            angles=recovery_yaws(package[0,2])
                        elif os.environ.get("SIM_CENTERED_REST_GEOMETRY")=="1":
                            # A centered fallen item may face either way, unlike the impact template.
                            angles=tuple(dict.fromkeys((*recovery_yaws(package[0,2]), *angles)))
            for yaw in angles:
                joined = reverse_aisle_connection(checker, cursor, a, inboard, hover, target_to_tip,
                                                  mask, aisle, yaw_deg=yaw-spin,
                                                  try_aisle_seed=bool(aisle_lateral_offset_m),
                                                  fixed_center=fixed_center,local_return=local_return)
                attempts.append(joined)
                if joined["status"] == "dry_transfer_to_hover_verified":
                    break
            detail = dict(joined, completed_prefix=[label for label, _ in goals[:len(motion)]],
                          shelf_arm_prefix=arm_evidence,
                          tested_return_yaws=[{k: v for k, v in entry.items() if k != "arm_path_rad"}
                                              for entry in attempts])
            if continuous_ik:
                detail["local_repairs"]=repairs
            if corridor is not None:
                detail["retreat_corridor"] = corridor
                if "axial_leg_lengths" in corridor:
                    detail["completed_prefix"]=["lift"]+[
                        f"retreat_corridor_{i+1:02}" for i in range(corridor["waypoints"])
                    ]+["right_in_aisle"]
            if joined["status"] == "dry_transfer_to_hover_verified":
                detail["prefix_arm_paths_rad"] = [np.asarray(stage).tolist() for stage in motion]
                detail["start_closed_jaws_m"] = closed[checker.jaws].tolist()
            return detail
        trail = []
        for desired in centered_payload_segment(a, b, height, radius):
            pose_goal = checker.scene.plan_from_slot @ desired @ target_to_tip
            quat = Rotation.from_matrix(pose_goal[:3, :3]).as_quat()[[3, 0, 1, 2]]
            messages = StringIO()
            with redirect_stdout(messages):
                status, goal = robot.IK(mplib.Pose(p=pose_goal[:3, 3], q=quat), cursor.copy(), mask,
                                        n_init_qpos=10, return_closest=True,
                                        verbose=raise_during_withdrawal or local_hover_geometry)
            pairs = sorted({line for line in messages.getvalue().splitlines() if line.startswith("Collision between")})
            jump=status=="Success" and np.max(np.abs(goal[checker.indices]-cursor[checker.indices]))>.12
            reserve=reserve_travel and (stage.startswith("retreat_corridor_") or stage=="right_in_aisle")
            if (reserve or (status != "Success" and local_hover_geometry and not pairs)
                    or (continuous_ik and (jump or status!="Success"))):
                from screen_supported_roll_arm96 import bounded_local_ik

                def palm(joints):
                    robot.pinocchio_model.compute_forward_kinematics(joints)
                    return robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()

                guess, diagnostic = bounded_local_ik(palm, pose_goal, cursor, checker.indices, robot.joint_limits,
                                                      reserve_travel=reserve)
                if continuous_ik:
                    repairs.append(dict(stage=stage,index=len(trail),jump=bool(jump),fit=diagnostic))
                    if guess is None or not np.isfinite(guess).all():
                        return dict(status="carry_blocked",stage=stage,reason="no continuous IK step",
                                    local_repairs=repairs,accepted_waypoints=len(trail))
                if guess is not None:
                    goal, status = guess, "Success"
                    local_steps += 1
            if status != "Success":
                return dict(status="carry_blocked", stage=stage, reason=str(status),
                            accepted_waypoints=len(trail), completed_prefix=[name for name, _ in goals[:len(motion)]],
                            blocked_pose_shelf=desired.tolist(), retreat_corridor=corridor,
                            ik_collision_pairs=pairs[:16], local_ik_steps=local_steps,
                            staged_payload_screen=stage_screen)
            if np.max(np.abs(goal[checker.indices] - cursor[checker.indices])) > .12:
                return dict(status="carry_blocked", stage=stage, reason="joint branch jump")
            trail.append(goal[checker.indices].copy())
            cursor = goal
        start = motion[-1][-1] if motion else closed[checker.indices]
        evidence = {"stage": stage}
        try:
            require_arm_frames(checker, start, trail, evidence)
            verify_sweep(world, start, np.asarray(trail), start_contacts if stage == "lift" else {})
        except Rejected as exc:
            return dict(status="carry_blocked", stage=stage, reason=str(exc), checked_arm=evidence,
                        local_repairs=repairs,
                        staged_payload_screen=stage_screen)
        if "shelf_arm_frames" in evidence:
            arm_evidence.append(evidence)
        motion.append(trail)
        a = b
    result = dict(status="dry_transfer_to_hover_verified",
                  stages=[stage for stage, _ in goals],
                  joint_waypoints_per_stage=[len(stage) for stage in motion],
                  shelf_arm_prefix=arm_evidence,
                  independent_standing=False, gripper_release_planned=False, local_ik_steps=local_steps,
                  lift_height_m=raise_m)
    if local_hover_geometry:
        result["dry_arm_paths_rad"] = [np.asarray(stage).tolist() for stage in motion]
        result["dry_closed_jaws_m"] = closed[checker.jaws].tolist()
    if staged_local_hover:
        result["staged_payload_screen"] = stage_screen
        result["hover_pose_shelf"] = goals[-1][1].tolist()
    return result


def depth_variants(stances, origin, axis, model, fractions=(.4, .95)):
    for stance in stances:
        direction = np.asarray(stance["basis"])[:, 0]
        height = model.z[-1] / 2. + stance["offset_m"]
        center = origin + height * axis
        radius = float(np.interp(height, model.z, model.radius))
        for ratio in fractions:
            yield dict(stance, grasp_xyz=(center - ratio * radius * direction).tolist(),
                       insertion_radius_fraction=ratio)


def pregrasp_positions(palm, distance):
    steps = max(2, int(np.ceil(distance / .005)))
    return [palm[:3, 3] - d * palm[:3, 2] for d in np.linspace(0., distance, steps + 1)[1:]]


def staged_insertion_paths(checker, pose, terminal, prefix, dt, attempts, *, distances=(.04, .075, .11),
                           prefer_planned_connector=False):
    import mplib

    robot = checker.pp
    joints = checker.indices
    robot.pinocchio_model.compute_forward_kinematics(terminal)
    palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    quat = Rotation.from_matrix(palm[:3, :3]).as_quat()[[3, 0, 1, 2]]
    open_start = checker.start.copy()
    open_start[joints] = prefix[-1]
    mask = np.ones(len(open_start), dtype=bool)
    mask[joints] = False
    if not distances or not all(d in (.04, .075, .11) for d in distances):
        raise ValueError("invalid terminal insertion distance")
    for distance in distances:
        row = dict(axial_insertion_m=distance, attempts=[])
        attempts.append(row)
        checker.place(pose, open_start)
        reverse = [terminal.copy()]
        for point in pregrasp_positions(palm, distance):
            status, q = robot.IK(mplib.Pose(p=point, q=quat), reverse[-1].copy(), mask,
                                 n_init_qpos=5, return_closest=True)
            if status != "Success" or np.max(abs(q[joints] - reverse[-1][joints])) > .12:
                row["reason"] = "no continuous inverse solution on the grasp axis"
                break
            reverse.append(q.copy())
        if "reason" in row:
            row["checked_axis_nodes"] = len(reverse)
            continue
        pregrasp = reverse[-1]
        insertion = np.asarray(reverse[-2::-1])[:, joints]
        methods = ("collision_planner", "joint_waypoint") if prefer_planned_connector else ("joint_waypoint", "collision_planner")
        for method in methods:
            entry = dict(connector=method)
            row["attempts"].append(entry)
            try:
                if method == "joint_waypoint":
                    via = pregrasp[joints][None, :]
                else:
                    checker.place(pose, open_start)
                    route = robot.plan_qpos([pregrasp], open_start.copy(), time_step=dt, planning_time=1.2,
                                            rrt_range=.06, simplify=True)
                    if route["status"] != "Success":
                        raise Rejected(f"connector planner: {route['status']}")
                    via = np.asarray(route["position"], dtype=float)
                    if via.ndim != 2 or via.shape[1] != 7 or not np.isfinite(via).all():
                        raise Rejected("connector planner returned invalid arm positions")
                    if not len(via) or np.max(abs(via[-1] - pregrasp[joints])) > .002:
                        raise Rejected("connector planner did not reach the pregrasp")
                    via = via[::max(1, len(via) // 36)]
                    via = np.vstack((via, pregrasp[joints]))
                connector = smooth_carry_timing(via, prefix[-1], dt, 300 - len(prefix))
                approach = smooth_carry_timing(insertion, pregrasp[joints], dt,
                                               300 - len(prefix) - len(connector))
            except Rejected as exc:
                entry["reason"] = str(exc)
                continue
            entry.update(connector_samples=len(connector), insertion_samples=len(approach))
            yield np.vstack((prefix, connector, approach)), entry


def synchronized_wheat_preview(checker, package, row, proof):
    import hashlib, json
    from full_shelf_recipe_close96 import slow_interpolation, verify_sim_preopen
    from shelf_arm_frames import require_arm_frames
    raw=Path(proof).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!="2e212d4580924b280a820a730e72b310ed6b7c03c1fcfd003f08e737ea09cc98":
        raise Rejected("wheat screening evidence mismatch")
    old=json.loads(raw)
    prior=old["candidates"][9]
    if (old["arm_commands"] or old["closure_commands"] or
            [x["shift_mm"] for x in prior["offset_carries"]]!=[0,1,-1] or
            any(x["preview"]["status"]!="dry_transfer_to_hover_verified" for x in prior["offset_carries"])):
        raise Rejected("unverified three-pose carry")
    start=checker.start[checker.indices]
    path=np.asarray(row["narrowing_preview"]["arm_path_rad"])
    for x,y in [(start,old["arm_seed_measured_rad"]),(checker.start[checker.jaws],old["jaw_seed_measured_m"]),
                (path,prior["narrowing_preview"]["arm_path_rad"]),(row["virtual_open_m"],prior["virtual_open_m"])]:
        if np.shape(x)!=np.shape(y) or not np.allclose(x,y,atol=1e-6,rtol=0):
            raise Rejected("fresh wheat start or approach mismatch")
    route=slow_interpolation(start,path,4)
    evidence=dict(source=digest,commands=0,motion_authorized=False,steps=len(route))
    require_arm_frames(checker,start,route,evidence)
    try:
        drives=verify_sim_preopen(checker,package,route,min(row["virtual_open_m"]))
        evidence.update(status="synchronous_sweep_checked",finger_drives=drives.tolist())
    finally:
        checker.place(package,checker.start)
    return evidence


def aperture_preview(checker, poses, terminal, labels, dt):
    """Diagnostic only: close at the measured station, then test the narrowed approach."""
    from copy import copy
    narrowed=copy(checker)
    narrowed.start=checker.start.copy()
    opening=terminal[checker.jaws]
    if not np.all(np.isfinite(opening) & (opening>0) & (opening<=checker.start[checker.jaws])):
        return dict(status="invalid_opening")
    narrowed.start[checker.jaws]=opening
    try:
        for pose,label in zip(poses,labels,strict=True):
            for i,q in enumerate(np.linspace(checker.start,narrowed.start,33)):
                checker.place(pose,q)
                contacts=contact_depths(checker.world)
                if contacts:
                    return dict(status="narrowing_blocked",sample=i,shift=label,contacts=str(contacts))
        return open_approach_preview(narrowed,poses,terminal,False,dt,pose_labels=labels)
    except Rejected as exc:
        return dict(status="rejected",reason=str(exc))
    finally:
        checker.place(poses[0],checker.start)


def open_approach_preview(checker, poses, terminal, known_palm_contact, dt, *, departure_path=None, pose_labels=None,
                          staged_insertion=False, long_staging=False, far_staging=False):
    """Screen the complete fixed-payload path from the measured open start."""
    start = checker.start[checker.indices]
    goal = terminal[checker.indices]
    result = dict(status="open_approach_rejected", hypotheses=[],
                  max_joint_travel_rad=float(np.max(abs(goal - start))))
    if np.max(abs(terminal[checker.jaws] - checker.start[checker.jaws])) > .0001:
        return dict(result, reason="IK changed the measured open jaw position")
    try:
        if departure_path is not None:
            prefix = np.asarray(departure_path, dtype=float)
            if (prefix.ndim != 2 or prefix.shape[1] != 7 or not 2 <= len(prefix) <= 40
                    or not np.isfinite(prefix).all() or np.max(abs(prefix[0] - start)) > .0001):
                raise Rejected("invalid measured palm separation prefix")
            result["departure_samples"] = len(prefix)
        else:
            prefix = start[None, :]
        if staged_insertion:
            result["staged_attempts"] = []
            distances = (.11,) if far_staging else (.075, .11) if long_staging else (.04, .075, .11)
            paths = staged_insertion_paths(checker, poses[0], terminal, prefix, dt, result["staged_attempts"],
                                           distances=distances, prefer_planned_connector=far_staging)
        else:
            path = smooth_carry_timing(np.asarray([goal]), prefix[-1], dt, 300 - len(prefix))
            paths = [(np.vstack((prefix, path)), {})] if departure_path is not None else [(path, {})]
    except Rejected as exc:
        return dict(result, reason=str(exc))
    palm = tuple(sorted((checker.label, "gripper_link")))
    for path, attempt in paths:
        padded = np.vstack((start, path, path[-1]))
        if (np.max(abs(np.diff(padded, axis=0))) / dt > .9
                or np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2 > 2.5):
            reason = "blended palm separation and approach exceed joint dynamics"
            attempt["reason"] = result["reason"] = reason
            continue
        result["hypotheses"] = attempt["hypotheses"] = []
        try:
            require_arm_frames(checker, start, path, attempt)
        except Rejected as exc:
            attempt["reason"] = result["reason"] = str(exc)
            result["shelf_arm_frames"] = attempt["shelf_arm_frames"]
            continue
        for shift, pose in zip((0, 1, -1) if pose_labels is None else pose_labels, poses, strict=True):
            entry = (dict(pose_shift_xy_m=shift) if isinstance(shift, (list, tuple))
                     else dict(lateral_pose_shift_mm=shift))
            result["hypotheses"].append(entry)
            checker.place(pose, checker.start)
            try:
                initial = contact_depths(checker.world)
                if any(pair != palm or not known_palm_contact or depth > .001
                       for pair, depth in initial.items()):
                    entry["initial_contacts"] = [dict(pair=pair, depth_m=depth) for pair, depth in initial.items()]
                    raise Rejected("initial open arm contact is not the known shallow palm support")
                verify_sweep(checker.world, start, path, initial, strict_departures=initial, evidence=entry)
            except Rejected as exc:
                attempt["reason"] = result["reason"] = str(exc)
                break
        else:
            result.pop("reason", None)
            if "shelf_arm_frames" in attempt:
                result["shelf_arm_frames"] = attempt["shelf_arm_frames"]
            return dict(result, status="open_approach_checked", arm_path_rad=path.tolist(),
                        runtime_pose_recheck_required=True)
    result.setdefault("reason", "no checked staging connector and insertion")
    return result


def center_open_jaw(checker, package, measured_model, seed, target_pose, mask, *, fine_center=False):
    import mplib

    from visual_closure import measure_pad_envelope

    robot = checker.pp
    robot.pinocchio_model.compute_forward_kinematics(seed)
    palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
    palm_from_package = np.linalg.solve(palm, checker.scene.plan_from_slot @ package)
    try:
        envelope = measure_pad_envelope(measured_model.support_points(144), palm_from_package, (0.,))
    except ValueError as exc:
        raise Rejected(str(exc)) from exc
    adjustment = envelope.center_m
    minimum = .00005 if fine_center else .00025
    if not minimum <= abs(adjustment) <= .006:
        raise Rejected(f"estimated jaw offset {adjustment * 1000.:.3f} mm is outside "
                       f"[{minimum * 1000.:g}, 6] mm magnitude")
    checker.place(package, checker.start)
    shifted = np.asarray(target_pose.p) + adjustment * palm[:3, 1]
    status, q = robot.IK(mplib.Pose(p=shifted, q=target_pose.q), seed.copy(), mask,
                         n_init_qpos=12, return_closest=True)
    if status != "Success":
        raise Rejected("centered open pose has no collision-aware IK")
    if np.max(abs(q[checker.indices] - seed[checker.indices])) > .15:
        raise Rejected("jaw centering would switch the arm branch")
    return q, float(adjustment)


def wrist_neighborhood(current, plan_from_slot, package, height, measured, *, fine_depth=False,
                       axial_pad=False):
    """Build nearby open-gripper targets without changing the main arm branch."""
    slot_from_plan = np.linalg.inv(plan_from_slot)
    origin, axis = package[:3, 3], package[:3, 2]
    palm = (slot_from_plan @ current)[:3, 3]
    current_height = float((palm - origin) @ axis)
    sample_heights = ((current_height - .024, current_height - .012, current_height - .006,
                       current_height + .006) if axial_pad else
                      (current_height, current_height - .018, current_height + .012))
    for h in sample_heights:
        if not .045 < h < height - .025:
            continue
        if np.count_nonzero(np.abs((measured - origin) @ axis - h) <= .022) < 12:
            continue
        center = plan_from_slot[:3, :3] @ (origin + h * axis) + plan_from_slot[:3, 3]
        for roll in (0., -12., 12.):
            orientation = current[:3, :3] @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
            depths = ((.0195, .0215, .024) if axial_pad else
                      ((.0195, .0205, .0215, .0225, .024) if fine_depth else (.010, .018, .024, -.005)))
            for optical_depth in depths:
                position = center - optical_depth * orientation[:, 2]
                move = float(np.linalg.norm(position - current[:3, 3]))
                if .0005 <= move <= .045:
                    yield dict(plan_xyz=position, plan_rotation=orientation,
                               offset_m=float(h - height / 2.), angle_deg=roll,
                               jaw_side=1., grasp_depth_m=optical_depth, tcp_travel_m=move,
                               jaw_axis_shelf=slot_from_plan[:3, :3] @ orientation[:, 1])


def rolled_pad_stances(stances, rolls_deg=(-8., -4., 4., 8.)):
    for stance in stances:
        basis = np.asarray(stance["basis"], dtype=float)
        for angle in rolls_deg:
            if not np.isfinite(angle) or abs(angle) > 8.:
                raise ValueError("pad roll comparison exceeds eight degrees")
            axes = Rotation.from_rotvec(np.deg2rad(angle) * basis[:, 0]).as_matrix() @ basis
            yield dict(stance, basis=axes.tolist(), wrist_clock_deg=angle)


def staggered_torque_stances(stances):
    for row in stances:
        basis = np.asarray(row["basis"], dtype=float)
        for degrees in (-28., -14., 14., 28.):
            twist = Rotation.from_rotvec(np.deg2rad(degrees) * basis[:, 0]).as_matrix()
            yield dict(row, basis=(twist @ basis).tolist(), wrist_clock_deg=degrees)


def closure_axis_pad_stances(stances, center_at, tilts_deg=(-8., -4., 4., 8.), *, toward_base=False):
    for stance in stances:
        basis = np.asarray(stance["basis"], dtype=float)
        center = center_at(stance["offset_m"])
        relative_palm = np.asarray(stance["grasp_xyz"]) - center
        for angle in tilts_deg:
            # Reversing the jaw axis must not reverse a requested base-side wrist lean.
            if toward_base:
                angle*=stance["jaw_side"]
            if not np.isfinite(angle) or abs(angle) > 8.:
                raise ValueError("closure-axis comparison exceeds eight degrees")
            tilt = Rotation.from_rotvec(np.deg2rad(angle) * basis[:, 1]).as_matrix()
            yield dict(stance, basis=(tilt @ basis).tolist(),
                       grasp_xyz=(center + tilt @ relative_palm).tolist(), closure_axis_tilt_deg=angle)


def optical_insertion_stances(stances, advances_m=(.0035, .0045, .0055)):
    for stance in stances:
        approach = np.asarray(stance["basis"])[:, 0]
        for advance in advances_m:
            if not 0. < advance <= .006:
                raise ValueError("local optical insertion must stay within six millimetres")
            yield dict(stance, grasp_xyz=(np.asarray(stance["grasp_xyz"]) + advance * approach).tolist(),
                       optical_base_xyz=stance["grasp_xyz"], optical_insertion_m=advance)


def bounded_optical_ik(checker, nominal_pose, seed, translation):
    from scipy.optimize import least_squares

    limits = np.asarray(checker.pp.joint_limits)[checker.indices]
    joints = checker.indices
    start = seed[joints].copy()
    low, high = np.maximum(limits[:, 0], start - .025), np.minimum(limits[:, 1], start + .025)
    if np.any(low >= high) or np.any(start < low) or np.any(start > high):
        return None, dict(reason="reachable nominal pose is outside local limits")
    fk = checker.pp.pinocchio_model

    def pose(arm):
        q = seed.copy()
        q[joints] = arm
        fk.compute_forward_kinematics(q)
        return fk.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()

    origin = pose(start)
    desired = origin[:3, 3] + translation

    def error(arm):
        actual = pose(arm)
        position = actual[:3, 3] - desired
        rotation = Rotation.from_matrix(origin[:3, :3].T @ actual[:3, :3]).as_rotvec()
        return position, rotation

    def residual(arm):
        xyz, twist = error(arm)
        return np.r_[xyz, .10 * twist, .0001 * (arm - start)]

    answer = least_squares(residual, start, bounds=(low, high), max_nfev=48, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    xyz, twist = error(answer.x)
    report = dict(position_error_m=float(np.linalg.norm(xyz)),
                  orientation_error_deg=float(np.rad2deg(np.linalg.norm(twist))), evaluations=int(answer.nfev))
    if report["position_error_m"] > .00008 or report["orientation_error_deg"] > .05:
        return None, dict(report, reason="local optical insert cannot track the requested increment")
    try:
        checker.place(nominal_pose, seed)
        if contact_depths(checker.world):
            return None, dict(report, reason="reachable nominal pose has an existing contact")
        verify_sweep(checker.world, start, np.linspace(start, answer.x, 7)[1:], {}, evidence=report)
    except Rejected as exc:
        return None, dict(report, reason=str(exc))
    q = seed.copy()
    q[joints] = answer.x
    return q, report


def screen_grasps(hold, shelf, target, fit, points, nominal, model, planner_file, *, diagnose=False,
                  check_approach=False, approach_mode="body", recenter=False, aisle_front_y=None,
                  reverse_return=False, free_return_yaw=False, approach_hint=None, axis_depth_extent=False,
                  lateral_recenter=False, departure_path=None, staged_insertion=False, raise_during_withdrawal=False,
                  left_post_clearance_m=None, search_retreat_corridor=False, jaw_sweep_step_m=None,
                  support_jaw_tilt=False, shelf_cell=None, long_staging=False, far_staging=False,
                  aisle_lateral_offset_m=0., return_forward_offset_m=0., supported_probe=None,
                  full_xy_pose_grid=False, candidate_limit=None, local_hover_geometry=False,
                  staged_local_hover=False, landing_grid=None, registered_band=None):
    import mplib

    frame = matrix(shelf)
    package = visual_matrix(fit)
    checker = SharedExitCheck(hold.env, target, frame, planner_file)
    if shelf_cell is not None:
        checker.shelf_arm_frames = ShelfArmFrames(checker, shelf_cell)
    robot = checker.pp
    mask = np.ones(len(checker.start), dtype=bool)
    mask[checker.indices] = False
    home = np.eye(4)
    home[:3, 3] = [
        float(np.mean(nominal[:, 0])), float(np.mean(nominal[:, 1])), nominal[0, 2] + .004,
    ]
    if not np.isfinite(return_forward_offset_m) or not 0. <= return_forward_offset_m <= .006:
        raise ValueError("return offset exceeds the reviewed depth window")
    home[1, 3] -= return_forward_offset_m
    if landing_grid is not None:
        if not (staged_local_hover and full_xy_pose_grid and shelf_cell is not None
                and landing_grid["status"] == "water_landing_geometry_checked"):
            raise Rejected("fixed landing requires fresh staged water clearance")
        from cola_supported_pivot import collision_support_points
        chosen = landing_grid["candidates"][landing_grid["best"]]
        home = np.asarray(chosen["nominal_landing_shelf"], dtype=float)
        dz = shelf_cell.floor - collision_support_points(checker.scene)[:, 2].min()
        if (not chosen["qualified"] or chosen["airborne"]["checked"] != 144
                or chosen["support"]["checked_nodes"] != 1
                or home.shape != (4, 4) or not np.isfinite(home).all()
                or not np.array_equal(home[:, :3], np.eye(4)[:, :3]) or home[3, 3] != 1.
                or abs(home[2, 3] - dz) > 1e-8):
            raise Rejected("incomplete landing grid or invalid seated transform")
        dx, dy = home[:2, 3] - nominal.mean(axis=0)[:2]
        if abs(dx) > .003000001 or not -.006000001 <= dy <= 0.:
            raise Rejected("fixed landing outside local return window")
        return_forward_offset_m = float(-dy)
    result = dict(status="no_admitted_grasp", arm_commands=0, closure_commands=0, candidates=[],
                  home_hypothesis_shelf_m=home[:3, 3].tolist(),
                  return_forward_offset_m=return_forward_offset_m,
                  arm_seed_measured_rad=checker.start[checker.indices].tolist(),
                  jaw_seed_measured_m=checker.start[checker.jaws].tolist())
    model_range = float(model.radius.max())
    roll_modes = ("upper_wrist_roll", "upper_wrist_roll_fine_center", "upper_wrist_roll_alternate_band",
                  "upper_wrist_roll_deeper_pad", "upper_wrist_roll_shift_entry", "upper_closure_axis_tilt",
                  "upper_optical_insertion", "upper_optical_insertion_fine")
    if approach_mode == "shared_fallen_screen":
        import os
        center=os.environ.get("CONTACT_CENTER")
        if center=="geometry":
            from radial_pose import cylindrical_body
            if os.environ.get("CONTACT_REFINE")!="1":
                raise Rejected("geometry screen requires fine jaw sweep")
            center="level" if cylindrical_body(model) else "1"
            result["sidewall_mode"]="cylinder" if center=="level" else "profile"
        if center=="heel":
            if os.environ.get("CONTACT_REFINE")!="1" or shelf_cell is None:
                raise Rejected("heel preview needs measured shelf and fine closure")
            result["shelf_bounds_m"]=vars(shelf_cell)
        wall_sites = side_fall_portfolio(package[:3, 2],centered=center if center in ("1","body","level","heel") else False,
                                         refine=os.environ.get("CONTACT_REFINE")=="1")
        if center=="heel" and os.environ.get("CONTACT_HEEL_BAND") in ("1","fine","deeper","flat","witness"):
            wall_sites=heel_band(wall_sites,model.z[-1],mode=os.environ["CONTACT_HEEL_BAND"])
            result["base_sites_m"]=sorted({float(x+model.z[-1]*.5) for x,_,_,_ in wall_sites})
        shape_screen=os.environ.get("SIM_SHAPE_PROPOSALS")=="1"
        if shape_screen:
            from shape_skill import proposals,library,band_radius
            if center!="heel" or os.environ.get("CONTACT_LANE_FIT")!="1":
                raise Rejected("shape screen requires heel and lane checks")
            height_mm=float(model.z[-1])*1000
            radii_mm=1000*np.interp(np.linspace(0,model.z[-1],65),model.z,model.radius)
            transfer_only=os.environ.get("SIM_RECOVERED_TEMPLATES_ONLY")=="1"
            label,options=proposals(height_mm,radii_mm,library(),float(package[0,2]),transfer_only=transfer_only)
            bridge=os.environ.get("SIM_SHAPE_BRIDGE")=="1"
            if bridge:
                from shape_skill import bridge_sites
                if transfer_only:
                    raise Rejected("bridge requires a separately verified local grip")
                options=bridge_sites(height_mm,radii_mm,library(),float(package[0,2]))
            result["shape_screen"]=dict(family=label,options=options,transfer_only=transfer_only,bridge=bridge)
            wall_sites=[tuple(o["site"]) for o in options]
            if registered_band is not None or os.environ.get("SIM_CENTERED_REST_GEOMETRY")=="1":
                if registered_band is not None:
                    if (not transfer_only or options or label=='can' or not diagnose
                            or not registered_band['mesh_check']['mesh_band_passed']
                            or registered_band['motion_authorized'] is not False):
                        raise Rejected('invalid passive shoulder registration')
                    options=[registered_band]
                    wall_sites=[tuple(registered_band['site'])]
                    result['shape_screen']['registration']=registered_band
                if not transfer_only or not options:
                    raise Rejected("missing recovered template")
                if label=="can":
                    if os.environ.get("SIM_REST_LEVEL")=="1":
                        fit_short=os.environ.get("SIM_SHORT_CAN_SCREEN")=="1"
                        wall_sites=level_jaw_sites(wall_sites,model,fit_short=fit_short,
                            donor_first=os.environ.get("SIM_REST_DONOR_FIRST")=="1")
                        if os.getenv("SIM_DRY_FAN")=="1":
                            if not (diagnose and fit_short and transfer_only):
                                raise Rejected("passive can screen only")
                            # 24 sites x two jaw sides: cover each angle before the 48-pose cap.
                            edge=(float(model.z[-1])*.5-.036)*.5
                            if edge<=0:
                                raise Rejected("no inset band")
                            sign=np.sign(wall_sites[0][1])
                            wall_sites=[(z,float(sign*a),.70,t) for a in (55.,61.,69.,72.)
                                        for z in (0.,edge,-edge) for t in (-8.,0.)]
                            result["shape_screen"]["fan_probe"]=True
                            if os.getenv("SIM_VISIBLE_ENDS")=="1":
                                # End bands seen by the fixed cameras; keep the 36 mm margin.
                                wall_sites=[(z,float(sign*a),.90,t) for a in (55.,61.,69.,72.)
                                            for z in (2*edge,-2*edge) for t in (-8.,0.,8.)]
                                result["shape_screen"]["visible_ends"]=True
                                if os.getenv("SIM_DRY_AISLE")=="1":
                                    # Reduce the jaw span projected toward the second row.
                                    wall_sites=[(z,float(sign*a),ratio,0.) for a in (30.,40.,50.)
                                                for z in (2*edge,-2*edge) for ratio in (.55,.70,.82,.95)]
                                    if os.getenv("SIM_DRY_JAW_PROBE")=="1":
                                        result["virtual_jaw_probe"]=True
                                        angles=(53.,55.,57.,59.) if os.getenv("SIM_MEASURED_APERTURE")=="1" or os.getenv("SIM_APERTURE_SWEEP")=="1" else (41.,43.,45.,47.)
                                        result["measured_aperture_probe"]=os.getenv("SIM_MEASURED_APERTURE")=="1"
                                        wall_sites=[(z,float(sign*a),ratio,0.) for a in angles
                                                    for z in (2*edge,-2*edge) for ratio in (.76,.80,.84)]
                                        if os.getenv("SIM_DRY_COMPACT")=="1":
                                            wall_sites=[(z,float(sign*a),ratio,0.) for a in (46.,48.,50.,52.)
                                                        for z in (2*edge,-2*edge) for ratio in (.89,.93,.97)]
                                        if os.getenv("SIM_DRY_TILT")=="1":
                                            wall_sites=[(z,float(sign*a),.86,t) for a in (48.,50.,52.)
                                                        for z in (2*edge,-2*edge) for t in (-8.,-4.,4.,8.)]
                                        if os.getenv("SIM_INNER_PAD_BAND")=="1":
                                            if not (diagnose and fit_short and transfer_only and os.getenv("SIM_DRY_COMPACT")=="1"):
                                                raise Rejected("inner pad band requires a passive short can probe")
                                            wall_sites=[(z,float(sign*a),ratio,t) for a in (47.,49.)
                                                        for z in (2*edge,-2*edge) for ratio in (.81,.84,.87)
                                                        for t in (-1.5,1.5)]
                                            if os.getenv("SIM_PAD_EDGE48")=="1":
                                                wall_sites=[(z,float(sign*a),ratio,t) for a in (47.75,48.,48.25)
                                                            for z in (2*edge,-2*edge) for ratio in (.90,.915,.925)
                                                            for t in (-3.,3.)]
                                                if os.getenv("SIM_PAD_AXIAL48")=="1":
                                                    if not edge>0. or os.getenv("SIM_DRY_JAW_PROBE")!="1":
                                                        raise Rejected("expected short can aperture preview")
                                                    wall_sites=[(z,float(sign*a),ratio,t) for a in (47.75,48.,48.25)
                                                                for z in (edge,-edge,0.) for ratio in (.90,.925)
                                                                for t in (-3.,3.)]
                                                    result["shape_screen"]["axial_probe"]=True
                                        elif os.getenv("SIM_COMPACT_TILT")=="1":
                                            wall_sites=[(z,float(sign*a),ratio,t) for a in (46.,48.,50.,52.)
                                                        for z in (2*edge,-2*edge) for ratio in (.89,.93,.97)
                                                        for t in (-3.,3.)]
                                    result["shape_screen"]["aisle_probe"]=True
                        if os.getenv("SIM_DRY_PAD_DEPTH")=="1":
                            if not (diagnose and fit_short and transfer_only):
                                raise Rejected("passive can screen only")
                            wall_sites=list(dict.fromkeys(
                                (z,a,ratio,t) for z,a,_,t in wall_sites
                                for ratio in (.55,.70,.90)))
                            result["shape_screen"]["depth_probe"]=True
                        if fit_short:
                            result["shape_screen"]["short_can_screen"]=True
                    elif os.environ.get("SIM_REST_BALANCE")=="1":
                        wall_sites=balanced_rest_sites(wall_sites,model)
                    else:
                        wall_sites=centered_can_sites(wall_sites,model.z[-1])
                    result["shape_screen"]["centered_candidates"]=wall_sites
            if os.environ.get("SIM_CENTROID_BANDS")=="1":
                from shape_skill import balanced_bands
                wall_sites=balanced_bands(wall_sites,model)
                result["shape_screen"]["centroid_candidates"]=wall_sites
            if not wall_sites:
                raise Rejected("no graspable profile band")
        if os.environ.get("CONTACT_LANE_FIT")=="1":
            original=wall_sites
            adjust=transferred_lane_sites if shape_screen else lane_wall_sites
            if shape_screen and (registered_band is not None or os.environ.get("SIM_CENTERED_REST_GEOMETRY")=="1"):
                adjust=lane_wall_sites
            wall_sites=adjust(original,package[0,3],package[0,2],model.z[-1],shelf_cell)
            result["lane_shift_m"]=original[0][0]-wall_sites[0][0]
            if registered_band is not None and abs(result['lane_shift_m'])>1e-9:
                raise Rejected('registered band shifted outside mesh review')
            inward=os.environ.get("CONTACT_INWARD")
            if inward:
                wall_sites=inward_grip_sites(wall_sites,inward)
                result["inward_screen"]=inward
        if shape_screen:
            wall_sites=[s for s in wall_sites if band_radius(height_mm,radii_mm,height_mm/2+1000*s[0]) is not None]
            if os.environ.get("SIM_INNER_PAD_SCREEN")=="1":
                from shape_skill import inner_pad_sites
                wall_sites=inner_pad_sites(wall_sites,model)
                result["shape_screen"]["pad_center_depths_m"]=[.024,.022]
                if os.environ.get("SIM_BALANCE_SCREEN")=="1":
                    from shape_skill import balance_sites
                    wall_sites,center=balance_sites(wall_sites,model)
                    result["shape_screen"]["volume_centroid_m"]=center
                    if os.environ.get("SIM_CAN_VERTICAL")=="1":
                        if label!="can":
                            raise Rejected("vertical pad comparison requires can geometry")
                        # Reduce the projection of gravity on the finger opening axis.
                        wall_sites=list(dict.fromkeys(
                            (z,float(np.copysign(76.,angle)),depth,tilt)
                            for z,angle,depth,tilt in wall_sites if 55.<=abs(angle)<=70.))
                        result["shape_screen"]["can_angle_deg"]=76.
                    reverse_neck=os.environ.get("SIM_NECK_REVERSE")=="1"
                    if os.environ.get("SIM_NECK_60_SCREEN")=="1" or reverse_neck:
                        if result["shape_screen"]["family"]!="long_neck":
                            raise Rejected("angle comparison requires long neck geometry")
                        inclination=70. if reverse_neck else 60.
                        wall_sites=[(z,float(np.copysign(inclination,angle)),depth,tilt)
                                    for z,angle,depth,tilt in wall_sites if abs(angle)==65.]
                        result["shape_screen"]["neck_angle_deg"]=inclination
            if not wall_sites:
                raise Rejected("no graspable band after lane correction")
            result["shape_screen"]["checked_sites"]=wall_sites
            result["base_sites_m"]=sorted({s[0]+model.z[-1]*.5 for s in wall_sites})
        offsets, angles = (tuple(dict.fromkeys(site[i] for site in wall_sites)) for i in (0, 1))
    elif approach_mode == "shoulder":
        offsets, angles = (.085, .095, .105, .072), (0., -18., 18., -33., 33.)
    elif approach_mode == "short_bottle_shoulder":
        offsets = tuple(float((fraction - .5) * model.z[-1]) for fraction in (.72, .76, .80))
        angles = (-60., -64., -67., 60., 64., 67.)
    elif approach_mode == "short_bottle_oblique_leverage":
        if not (supported_probe and check_approach and .125 <= model.z[-1] <= .165):
            raise ValueError("short-bottle oblique contact is a bounded supported geometry probe")
        offsets = tuple(float((fraction - .5) * model.z[-1]) for fraction in (.76, .81, .86))
        angles = (-46., 46., -58., 58., -67., 67.)
    elif approach_mode == "short_bottle_mid_torque":
        if not (supported_probe and check_approach and .125 <= model.z[-1] <= .165):
            raise ValueError("staggered short-bottle contacts must use the dry support-specific screen")
        offsets, angles = (0., .014), (-57., 57., -60., 60.)
    elif approach_mode == "upper":
        offsets, angles = (0., -.019, .019), (-90., 90., -75., 75., -60., 60.)
    elif approach_mode == "upper_refined":
        offsets, angles = (0., -.019), (-60., -57., -63.)
    elif approach_mode == "upper_pad_bracket":
        offsets, angles = (0., -.006, -.013, -.019), (-57., -60.)
    elif approach_mode == "upper_wrist_roll_alternate_band":
        offsets, angles = (.006, .013), (-57.,)
    elif approach_mode == "upper_wrist_roll_shift_entry":
        offsets, angles = (-.006, -.013), (-54., -51., -48.)
    elif approach_mode == "upper_optical_insertion_fine":
        offsets, angles = (-.013,), (-57.,)
    elif approach_mode in roll_modes:
        offsets, angles = (-.006, -.013), (-57.,)
    elif approach_mode == "bottle_front_band":
        offsets, angles = (0.,), (-36., 36., -44., 44., -51., 51.)
    elif approach_mode == "water_front_depth":
        if not (full_xy_pose_grid and check_approach and .229 <= model.z[-1] <= .233):
            raise ValueError("water front-depth search requires the dry bilateral station check")
        offsets, angles = (.02, -.02, .045, 0.), (-12., 12., 0., -24., 24.)
    elif approach_mode == "can_center_oblique":
        offsets, angles = (0., -.004, -.008, -.012), (-69., -71., -73., -75.)
    elif approach_mode == "can_lower_oblique":
        offsets, angles = (-.016, -.012, -.008), (-69., -71., -73., -75.)
    elif approach_mode == "yogurt_gap":
        offsets, angles = (.005,0.,-.005,-.010,-.014,-.017), (-68.,-66.,-70.,-64.,-72.)
    elif approach_mode in ("base_top", "base_oblique"):
        offsets = (0., -.019, .019, -.032)
        angles = (-70., -76., -82., -88., -94., -100.) if approach_mode == "base_top" else (-60., -68., -76.)
    elif approach_mode == "base_shallow":
        offsets, angles = (0., -.019, .019), (-51., 51., -45., 45., -36., 36., -24., 24., 0.)
    elif approach_mode == "base_tilt":
        offsets, angles = (0., -.019, .019), (-57., 57., -51., 51.)
    elif approach_mode in ("pad_depth", "deep_pad"):
        offsets, angles = (0., -.019, .019), (-60., 60., -57., 57., -64., 64.)
    elif approach_mode == "body":
        offsets, angles = (.02, -.02, .055, -.05, -.08), (0., -25., 25., -45., 45.)
    elif approach_mode in ("wrist", "wrist_depth", "wrist_axial"):
        offsets, angles = (), ()
    else:
        raise ValueError("unknown grasp approach mode")
    if support_jaw_tilt:
        if approach_mode != "deep_pad" or approach_hint is None:
            raise ValueError("support wrist tilts require the reviewed deep-pad grasp band")
        angles = (-45., -51.)
        result["support_jaw_tilts_deg"] = list(angles)
    result["approach_mode"] = approach_mode
    result["axis_depth_extent"] = axis_depth_extent
    result["lateral_recenter"] = lateral_recenter
    result["raise_during_withdrawal"] = raise_during_withdrawal
    result["left_post_clearance_m"] = left_post_clearance_m
    result["search_retreat_corridor"] = search_retreat_corridor
    result["aisle_lateral_offset_m"] = aisle_lateral_offset_m
    jaw_sides = (-1.,) if approach_mode == "upper_optical_insertion_fine" else (1., -1.)
    if approach_mode=="shared_fallen_screen" and shape_screen:
        preferred=options[0].get("preferred_jaw")
        if preferred in (-1,1):
            jaw_sides=(float(preferred),float(-preferred))
        if result["shape_screen"].get("neck_angle_deg")==70.:
            jaw_sides=(-1.,)
    if approach_hint is not None:
        offset, side = approach_hint
        local_can_band = approach_mode == "deep_pad" and np.isfinite(offset) and abs(offset) <= .019
        if (offset not in offsets and not local_can_band) or side not in jaw_sides:
            raise ValueError("requested approach hint is outside the reviewed search grid")
        offsets, jaw_sides = (offset,), (side,)
        result["approach_hint"] = dict(axial_offset_m=offset, jaw_side=side)
    catalog = list(islice(round_approaches(
        package[:3, 3], package[:3, 2], model_range, model.z[-1], points,
        offsets=offsets, angles=angles, jaw_sides=jaw_sides,
        axial_end_margin_m=.018 if approach_mode == "short_bottle_oblique_leverage" else .035), 48))
    if approach_mode == "short_bottle_oblique_leverage" or result.get("shape_screen",{}).get("visible_ends"):
        result["requested_axial_sites_m"] = list(offsets)
        result["vision_supported_axial_sites_m"] = sorted({row["offset_m"] for row in catalog})

    def sample_pads(row, pose, q, radius, shift=0):
        def observe(contact):
            depth = contact["depth_m"]
            label = dict(pose_shift_xy_m=shift) if isinstance(shift, (list, tuple)) else dict(lateral_pose_shift_mm=shift)
            info = dict(contact, **label)
            if contact["fingertip"] and (isinstance(depth, str) or not 0. <= depth <= .003):
                row.setdefault("first_rejected_finger_depth", info)
            evidence = row.setdefault("contact_samples", [])
            if len(evidence) < 16:
                evidence.append(info)

        if result.get("shape_screen",{}).get("axial_probe"):
            from axial_pad_trace import trace_call
            return trace_call(row,shift,lambda record: checker.pad_contact(
                pose,q,radius,observe_contact=record,max_jaw_step_m=jaw_sweep_step_m),observe)
        return checker.pad_contact(pose, q, radius, observe_contact=observe if diagnose else None,
                                   max_jaw_step_m=jaw_sweep_step_m)

    current = dict(method="current_arm_pose")
    result["candidates"].append(current)
    try:
        current["pads"] = sample_pads(current, package, checker.start, model_range)
    except Rejected as exc:
        current["reject_reason"] = str(exc)
    alternatives = (s for s in catalog if
                    (s["offset_m"] in (-.05, -.02, .02) and abs(s["angle_deg"]) <= 25.)
                    or approach_mode != "body")
    if approach_mode == "shared_fallen_screen":
        # Spend the dry budget across distinct poses instead of adjacent depth samples.
        def portfolio_for_wall():
            for offset,angle,fraction,tilt in wall_sites:
                matches = [c for c in catalog if c["offset_m"]==offset and c["angle_deg"]==angle]
                yield from closure_axis_pad_stances(
                    depth_variants(matches,package[:3,3],package[:3,2],model,fractions=(fraction,)),
                    lambda x:package[:3,3]+(model.z[-1]/2+x)*package[:3,2],tilts_deg=(tilt,),
                    toward_base=center=="heel")
        candidates = portfolio_for_wall()
    elif approach_mode in roll_modes:
        fractions = {
            "upper_wrist_roll_deeper_pad": (.80, .82, .84, .86),
            "upper_wrist_roll_shift_entry": (.80, .82),
            "upper_closure_axis_tilt": (.80, .82),
            "upper_optical_insertion": (.80,),
            "upper_optical_insertion_fine": (.80,),
        }.get(approach_mode, (.885, .89, .895, .90))
        depths = depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=fractions)
        if approach_mode in ("upper_closure_axis_tilt", "upper_optical_insertion", "upper_optical_insertion_fine"):
            targeted = approach_mode != "upper_closure_axis_tilt"
            fine = approach_mode == "upper_optical_insertion_fine"
            candidates = closure_axis_pad_stances(
                rolled_pad_stances(depths, rolls_deg=(-4.,) if fine else (-4., 4.)),
                lambda offset: package[:3, 3] + (model.z[-1] / 2. + offset) * package[:3, 2],
                tilts_deg=(-6.,) if targeted else (-6., 6.),
            )
            if targeted:
                candidates = optical_insertion_stances(candidates, advances_m=(.0004, .0008, .0012)) if fine else (
                    optical_insertion_stances(candidates))
        else:
            candidates = rolled_pad_stances(depths)
    elif approach_mode == "upper_pad_bracket":
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model,
                                    fractions=(.875, .88, .885, .89, .895, .90))
    elif approach_mode == "upper_refined":
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.82, .87, .92))
    elif approach_mode == "water_front_depth":
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.74, .83, .91))
    elif approach_mode in ("can_lower_oblique", "can_center_oblique"):
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model,
                                    fractions=(.77, .83, .89, .95))
    elif approach_mode == "yogurt_gap":
        candidates = closure_axis_pad_stances(
            depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.73,.75,.77,.79,.81)),
            lambda offset: package[:3, 3] + (model.z[-1] / 2. + offset) * package[:3, 2],
            tilts_deg=(-8.,-6.,-4.))
    elif approach_mode == "base_oblique":
        candidates = closure_axis_pad_stances(
            depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.57,.67,.77)),
            lambda offset: package[:3, 3] + (model.z[-1] / 2. + offset) * package[:3, 2],
            tilts_deg=(-8., 8.))
    elif approach_mode == "base_tilt":
        candidates = closure_axis_pad_stances(
            depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.62,.72)),
            lambda offset: package[:3, 3] + (model.z[-1] / 2. + offset) * package[:3, 2],
            tilts_deg=(-8., 8.))
    elif approach_mode in ("pad_depth", "deep_pad", "bottle_front_band", "base_shallow", "base_top"):
        fractions = (.50, .54, .57) if approach_mode == "deep_pad" else (.62, .67, .72)
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=fractions)
    elif approach_mode == "short_bottle_shoulder":
        candidates = depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.67, .72))
    elif approach_mode == "short_bottle_oblique_leverage":
        candidates = closure_axis_pad_stances(
            depth_variants(catalog, package[:3, 3], package[:3, 2], model, fractions=(.72,)),
            lambda offset: package[:3, 3] + (model.z[-1] / 2. + offset) * package[:3, 2], tilts_deg=(-6., 6.))
    elif approach_mode == "short_bottle_mid_torque":
        candidates = staggered_torque_stances(depth_variants(
            catalog, package[:3, 3], package[:3, 2], model, fractions=(.67,)))
    elif diagnose or check_approach:
        candidates = chain(catalog, depth_variants(alternatives, package[:3, 3], package[:3, 2], model))
    else:
        candidates = iter(catalog)
    known_palm_contact = check_approach and any(
        "gripper_link" in pair and entity_names(target).intersection(pair)
        for pair in scene_contacts(hold.env))
    reverse_attempts = 0
    nearby = ()
    if approach_mode in ("wrist", "wrist_depth", "wrist_axial"):
        robot.pinocchio_model.compute_forward_kinematics(checker.start)
        palm = robot.pinocchio_model.get_link_pose(robot.move_group_link_id).to_transformation_matrix()
        result["palm_in_shelf"] = np.linalg.solve(checker.scene.plan_from_slot, palm).tolist()
        nearby = wrist_neighborhood(palm, checker.scene.plan_from_slot, package, model.z[-1], points,
                                     fine_depth=approach_mode == "wrist_depth", axial_pad=approach_mode == "wrist_axial")
    optical_seed = None
    portfolio = chain(candidates, nearby)
    if candidate_limit is not None:
        if not 1 <= candidate_limit <= 48:
            raise ValueError("candidate limit is outside the bounded dry portfolio")
        portfolio = islice(portfolio, candidate_limit)
    for stance in portfolio:
        if "plan_xyz" in stance:
            quat = Rotation.from_matrix(stance["plan_rotation"]).as_quat()[[3, 0, 1, 2]]
            goal = mplib.Pose(p=stance["plan_xyz"], q=quat)
            jaw_axis_shelf = stance["jaw_axis_shelf"]
        else:
            direction = frame[:3, :3] @ np.asarray(stance["basis"])
            position = frame[:3, :3] @ np.asarray(stance["grasp_xyz"]) + frame[:3, 3]
            grasp = hold.env.agent.build_grasp_pose(direction[:, 0], direction[:, 1], position)
            goal = checker.planner._transform_pose_for_planning(grasp)
            jaw_axis_shelf = np.array(stance["basis"])[:, 1]
        offsets = stance["offset_m"]
        radius = float(np.interp(model.z[-1] / 2. + offsets, model.z, model.radius))
        checker.place(package, checker.start)
        messages = StringIO()
        local_report = None
        with redirect_stdout(messages):
            if approach_mode == "upper_optical_insertion_fine":
                if optical_seed is None:
                    base_world = frame[:3, :3] @ np.asarray(stance["optical_base_xyz"]) + frame[:3, 3]
                    base_grasp = hold.env.agent.build_grasp_pose(direction[:, 0], direction[:, 1], base_world)
                    base = checker.planner._transform_pose_for_planning(base_grasp)
                    seed_status, seed_q = robot.IK(mplib.Pose(p=base.p, q=base.q), checker.start.copy(), mask,
                                                  n_init_qpos=14, return_closest=True, verbose=diagnose)
                    optical_seed = (seed_status, seed_q, np.asarray(base.p))
                seed_status, seed_q, origin = optical_seed
                if seed_status == "Success":
                    q, local_report = bounded_optical_ik(checker, package, seed_q, np.asarray(goal.p) - origin)
                    status = "Success" if q is not None else "Bounded optical step rejected"
                else:
                    status, q = seed_status, None
            else:
                seed=checker.start.copy()
                if result.get("virtual_jaw_probe") and not result.get("measured_aperture_probe"):
                    clearance=.0025 if os.getenv("SIM_DRY_COMPACT")=="1" else .005
                    seed[checker.jaws]=np.minimum(seed[checker.jaws],radius+clearance)
                status, q = robot.IK(mplib.Pose(p=goal.p, q=goal.q), seed, mask,
                                     n_init_qpos=14, return_closest=True, verbose=diagnose)
        row = dict(offset_m=offsets, approach_angle_deg=stance["angle_deg"],
                   jaw_side=stance["jaw_side"], ik=str(status))
        if "insertion_radius_fraction" in stance:
            row["insertion_radius_fraction"] = stance["insertion_radius_fraction"]
        if "wrist_clock_deg" in stance:
            row["wrist_clock_deg"] = stance["wrist_clock_deg"]
        if "closure_axis_tilt_deg" in stance:
            row["closure_axis_tilt_deg"] = stance["closure_axis_tilt_deg"]
        if "optical_insertion_m" in stance:
            row["optical_insertion_m"] = stance["optical_insertion_m"]
        if local_report is not None:
            row["local_optical_ik"] = local_report
        if "plan_xyz" in stance:
            row.update(tcp_travel_m=stance["tcp_travel_m"], grasp_depth_m=stance["grasp_depth_m"],
                       wrist_roll_deg=stance["angle_deg"])
        if diagnose and status != "Success":
            row["ik_collision_pairs"] = sorted({line.strip() for line in messages.getvalue().splitlines()
                                                if line.startswith("Collision between")})[:24]
        result["candidates"].append(row)
        if result.get("virtual_jaw_probe"):
            row["virtual_open_m"]=seed[checker.jaws].tolist()
        if status != "Success":
            continue
        if shelf_cell is not None:
            try:
                endpoint = q[checker.indices]
                require_arm_frames(checker, endpoint, endpoint[None, :], row)
            except Rejected as exc:
                row["reject_reason"] = str(exc)
                continue
        if approach_mode in ("wrist", "wrist_depth", "wrist_axial"):
            row["max_joint_travel_rad"] = float(np.max(abs(q[checker.indices] - checker.start[checker.indices])))
            if row["max_joint_travel_rad"] > .35:
                row["reject_reason"] = "nearby gripper pose would change the arm branch"
                continue
        shifts = list(product((-.001, 0., .001), repeat=2)) if full_xy_pose_grid else []
        trial_poses = [package.copy() for _ in range(3)]
        trial_poses[1][:3, 3] += .001 * jaw_axis_shelf
        trial_poses[2][:3, 3] -= .001 * jaw_axis_shelf
        for dx, dy in shifts:
            if dx or dy:
                variant = package.copy()
                variant[:2, 3] += [dx, dy]
                trial_poses.append(variant)

        pose_labels = [0, 1, -1, *[list(d) for d in shifts if any(d)]]

        def bilateral():
            return [sample_pads(row, p, q, radius, shift) for p, shift in zip(trial_poses, pose_labels, strict=True)]
        try:
            row["bilateral_checks"] = bilateral()
        except Rejected as err:
            row["reject_reason"] = str(err)
            if not recenter:
                continue
            try:
                q, offset = center_open_jaw(checker, package, model, q, goal, mask,
                                            fine_center=approach_mode in roll_modes[1:])
                row["jaw_recenter_m"] = offset
                if shelf_cell is not None:
                    endpoint = q[checker.indices]
                    require_arm_frames(checker, endpoint, endpoint[None, :], row)
                row["bilateral_checks"] = bilateral()
            except Rejected as adjusted_error:
                row["recenter_rejection"] = str(adjusted_error)
                continue
            row["precenter_rejection"] = row.pop("reject_reason")
        if approach_mode == "deep_pad":
            worst = max(abs(depth) for item in row["bilateral_checks"]
                        for pad in item["pad_depths_m"].values() for depth in pad)
            row["furthest_contact_from_pad_midline_m"] = worst
            if worst > .021:
                row["reject_reason"] = "deeper recipe still contacts the outer pad region"
                continue
        row["matched_pads"] = True
        if result.get("virtual_jaw_probe"):
            if os.getenv("SIM_APERTURE_SWEEP")=="1":
                row["narrowing_preview"]=aperture_preview(checker,trial_poses,q,pose_labels,float(hold.env.control_timestep))
                if os.getenv("SIM_SYNC_WHEAT") and len(result["candidates"])==10:
                    try:
                        row["sync_probe"]=synchronized_wheat_preview(checker,package,row,os.environ["SIM_SYNC_WHEAT"])
                    except Rejected as exc:
                        row["sync_probe"]=dict(status="rejected",reason=str(exc))
                if (os.getenv("SIM_NARROW_CARRY")=="1" and
                        row["narrowing_preview"]["status"]=="open_approach_checked"):
                    aisle=((aisle_front_y,model.z[-1],model_range) if aisle_front_y is not None else None)
                    def probe_carry(pose,pads):
                        return carry_preview(
                            checker,pose,q.copy(),pads,home,
                            height=model.z[-1],radius=model_range,aisle=aisle,
                            reverse_return=reverse_return,free_return_yaw=free_return_yaw,
                            axis_depth_extent=axis_depth_extent,lateral_recenter=lateral_recenter,
                            raise_during_withdrawal=raise_during_withdrawal,
                            left_post_clearance_m=left_post_clearance_m,
                            search_retreat_corridor=search_retreat_corridor,
                            aisle_lateral_offset_m=aisle_lateral_offset_m,
                            fixed_center=approach_mode=="shared_fallen_screen")
                    row["offset_carries"]=[]
                    for pose,pads,shift in zip(trial_poses,row["bilateral_checks"],pose_labels,strict=True):
                        try:
                            preview=probe_carry(pose,pads)
                        except Rejected as exc:
                            preview=dict(status="carry_blocked",reason=str(exc))
                        finally:
                            checker.place(package,checker.start)
                        row["offset_carries"].append(dict(shift_mm=shift,preview=preview))
                        if shift==0:
                            row["diagnostic_carry"]=preview
            # A geometric preview never authorizes motion.
            row["reject_reason"]="diagnostic jaw pose only"
            continue
        if check_approach:
            row["approach"] = open_approach_preview(checker, trial_poses, q, known_palm_contact,
                                                    float(hold.env.control_timestep), departure_path=departure_path,
                                                    pose_labels=pose_labels,
                                                    staged_insertion=staged_insertion, long_staging=long_staging,
                                                    far_staging=far_staging)
        if supported_probe is not None:
            if row.get("approach", {}).get("status") != "open_approach_checked":
                continue
            try:
                row["supported_corner"] = supported_probe(checker, package, q, row["bilateral_checks"][0])
            except Rejected as err:
                row["supported_corner"] = dict(status="supported_probe_rejected", reason=str(err))
            if row["supported_corner"]["status"] == "shoulder_supported_prefix_checked":
                result.update(status="shoulder_supported_prefix_checked", selected_candidate=len(result["candidates"]) - 1)
                break
            continue
        try:
            aisle = ((aisle_front_y, model.z[-1], model_range) if aisle_front_y is not None else None)
            if reverse_return:
                if row.get("approach", {}).get("status") != "open_approach_checked":
                    continue
                if reverse_attempts >= (4 if free_return_yaw else 8):
                    result["return_candidate_budget"] = reverse_attempts
                    break
                reverse_attempts += 1
            row["carry_preview"] = carry_preview(checker, package, q, row["bilateral_checks"][0], home,
                                                   height=model.z[-1], radius=model_range,
                                                   aisle=aisle, reverse_return=reverse_return,
                                                   free_return_yaw=free_return_yaw,
                                                   axis_depth_extent=axis_depth_extent,
                                                   lateral_recenter=lateral_recenter,
                                                   raise_during_withdrawal=raise_during_withdrawal,
                                                   left_post_clearance_m=left_post_clearance_m,
                                                   search_retreat_corridor=search_retreat_corridor,
                                                   aisle_lateral_offset_m=aisle_lateral_offset_m,
                                                   local_hover_geometry=local_hover_geometry,
                                                   staged_local_hover=staged_local_hover,
                                                   fixed_landing=landing_grid is not None,
                                                   continuous_ik=(approach_mode=="shared_fallen_screen"
                                                                  and (os.environ.get("SIM_BALANCE_LOCAL_IK")=="1"
                                                                       or os.environ.get("SIM_REST_CONTINUOUS")=="1")),
                                                   reserve_travel=(approach_mode=="shared_fallen_screen"
                                                                   and os.environ.get("SIM_JOINT_RESERVE")=="1"),
                                                   fixed_center=approach_mode=="shared_fallen_screen")
        except Rejected as err:
            row["carry_preview"] = dict(status="carry_blocked", reason=str(err))
        if row["carry_preview"]["status"] == "dry_transfer_to_hover_verified":
            open_ok = check_approach and row["approach"]["status"] == "open_approach_checked"
            result.update(status="grasp_and_hover_geometry_checked",
                          joint_goal_rad=q[checker.indices].tolist(), open_arm_path_checked=open_ok,
                          successful_recovery=False)
            if check_approach and not open_ok:
                result["status"] = "grasp_and_hover_checked_but_open_approach_rejected"
                continue
            if open_ok and reverse_return:
                result["checked_recipe"] = dict(candidate_index=len(result["candidates"]) - 1,
                                                 visual_pose_shelf=package.tolist(),
                                                 measured_start_arm_rad=checker.start[checker.indices].tolist(),
                                                 measured_start_jaws_m=checker.start[checker.jaws].tolist(),
                                                 release_not_checked=True, simulation_commands=0)
            break
    return result


def regrasp_probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner,
                  diagnose=False, check_approach=False):
    support = test_pivot(hold, shelf, target, before, settled, nominal, search, model, out,
                         planner=planner, execute=True, max_corrections=9, align_foot=True)
    if support["status"] != "no_fresh_visual_advance":
        return dict(status="prior_supported_righting_did_not_reach_screen", supported_righting=support)
    obs = hold.env.get_obs()
    capture(obs, out / "before_transfer_screen.npz", include_right_head=True)
    change, _, points = detect(before, sensor_views(obs, np.linalg.inv(matrix(shelf))),
                               nominal, search, model)
    if "catalog_pose" not in change:
        return dict(status="no_fresh_grasp_pose", supported_righting=support, observation=change)
    screen = screen_grasps(hold, shelf, target, change["catalog_pose"], points, nominal, model, planner,
                           diagnose=diagnose, check_approach=check_approach)
    return dict(status=screen["status"], supported_righting=support, regrasp=screen,
                independent_standing=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("assets", "calibration", "out", "planner", "published-shelf", "aligned-stations"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--aligned-stations-sha256", required=True)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--check-approach", action="store_true")
    a = p.parse_args()
    run(a.assets.resolve(strict=True), a.calibration.resolve(strict=True), a.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(regrasp_probe, planner=a.planner.resolve(strict=True), diagnose=a.diagnose,
                     check_approach=a.check_approach),
        published_shelf=a.published_shelf,
        aligned_stations=(a.aligned_stations.resolve(strict=True), a.aligned_stations_sha256))
