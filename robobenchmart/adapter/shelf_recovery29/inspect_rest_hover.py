"""Read-only, offline diagnostics for a synthetic-rest reentry. No motion API."""
import hashlib
import json
from math import isfinite
from pathlib import Path


def inspect_hover(doc):
    return _inspect_return(doc,"yogurt_held_hover")


def _inspect_return(doc,expected_status):
    trial, = doc["trials"]
    view = trial["active_view"]
    audit = view.get("return_preview", {})
    errors = []
    def require(value, name):
        if not value:
            errors.append(name)

    require(doc["loaded_product_actors"] == 108, "incomplete stock")
    require(trial["disturbance_source"] == "centered_rest_fixture"
            and view.get("fixture") == "synthetic_rest", "wrong fixture")
    require(view["status"] == expected_status and audit.get("stage") == "hover",
            "hover not reached")
    verdict = view["contact_verdict"]
    require(all(verdict.get(k) == [] for k in ("initial_collisions", "disturbance_collisions", "collisions"))
            and verdict["surface"]["hits"] == [], "collision history")
    require(verdict["steps"] > 0 and verdict["disturbance_steps"] > 0
            and verdict["surface"]["steps"] == verdict["steps"] + verdict["disturbance_steps"],
            "incomplete contact history")
    expected = 0
    for stage in ("aisle", "hover"):
        pose = audit.get(stage, {})
        require(0 <= pose.get("error_m", float("inf")) <= .005
                and 0 <= pose.get("visual_tilt_deg", float("inf")) <= 8
                and pose.get("refinement", {}).get("status") == "held_profile_consistent",
                stage + ": pose not confirmed")
        data = audit.get("loaded_commands", {}).get(stage, {})
        n = data.get("drive_lane", {}).get("samples", 1) - 1
        require(n > 0 and n % 2 == 0, stage + ": probe count")
        expected += n // 2
        for key in ("drive", "measured"):
            lane = data.get(key + "_lane", {})
            checks = data.get(key, [])
            require(lane.get("status") == "shelf_arm_frames_passed" and lane.get("samples") == n + 1
                    and [r["lateral_mm"] for r in checks] == [0, 1, -1]
                    and all(r["samples"] == n and r["support_contacts"] == [] for r in checks),
                    stage + ": " + key + " sweep")
    trace = view.get("return_trace", [])
    require(len(trace) == expected and expected > 0, "incomplete return")
    for i, row in enumerate(trace):
        if not all(.35 <= row[k]["force_n"] <= 50 for k in ("left", "right")):
            errors.append("force at " + str(i))
            break
        a, b = row["commanded_rad"], row["measured_rad"]
        if len(a) != 7 or len(b) != 7 or not all(isfinite(x-y) and abs(x-y) <= .025 for x,y in zip(a,b)):
            errors.append("tracking at " + str(i))
            break
    return dict(case=trial["case"], status=view["status"], reason=view.get("reason"),
                commands=len(trace), expected=expected, errors=errors)


def trace_delta(prior, current):
    import numpy as np
    if len(prior) != len(current) or len(current)<8:
        raise ValueError("unequal or short return traces")
    def values(rows):
        return np.array([[*r["commanded_rad"], *r["measured_rad"],
                          r["left"]["force_n"], r["right"]["force_n"]] for r in rows],float)
    delta = np.abs(values(prior)-values(current))
    if delta.shape != (len(current),16) or not np.isfinite(delta).all():
        raise ValueError("invalid return measurements")
    return dict(max_command_rad=float(delta[:,:7].max()),max_encoder_rad=float(delta[:,7:14].max()),
                max_force_n=float(delta[:,14:].max()),samples=len(current))


def compare_hover(prior, current, digest):
    from full_shelf_recipe_close96 import paired_hover_bias
    if prior.samefile(current) or prior.parent.samefile(current.parent):
        raise ValueError("independent trial required")
    raw = prior.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("unexpected reference digest")
    new = current.read_bytes()
    a,b = json.loads(raw),json.loads(new)
    for doc in (a,b):
        if inspect_hover(doc)["errors"]:
            raise ValueError("unverified hover")
    old,live = a["trials"][0],b["trials"][0]
    for k in ("case","slot","station","nominal_box_shelf_m","shelf_from_world"):
        if old[k]!=live[k]:
            raise ValueError("different station: "+k)
    ref,run = old["active_view"],live["active_view"]
    for k in ("contact_plan_sha","rest_encoder_pilot_sha","rest_carry_sha","return_sha"):
        if not ref.get(k) or ref[k]!=run[k]:
            raise ValueError("different plan: "+k)
    for k in ("sight_entry","sight_loop","reserved_descent_m"):
        if ref["return_preview"][k]!=run["return_preview"][k]:
            raise ValueError("different hover: "+k)
    first,second = ref["return_trace"],run["return_trace"]
    metrics = trace_delta(first,second)
    return dict(reference=digest,current=hashlib.sha256(new).hexdigest(),motion_authorized=False,
                delta=metrics,plateau_bias_rad=paired_hover_bias(first,second))


def verify_level_sweep(sweep):
    """Check both paths, every midpoint and each jaw-axis perturbation."""
    n = sweep.get("command_count")
    if type(n) is not int or n<=0:
        raise ValueError("missing level samples")
    margins = {}
    for tag in ("drive","measured"):
        lane = sweep.get(tag+"_lane",{})
        if (lane.get("status")!="shelf_arm_frames_passed" or lane.get("samples")!=2*n+1
                or "worst" not in lane or not isinstance(lane.get("entered_frames"),dict)):
            raise ValueError("incomplete level lane: "+tag)
        worst = lane["worst"]
        if worst is not None:
            margin = worst.get("margin_m",-1)
            if not isfinite(margin) or margin<0:
                raise ValueError("invalid shelf clearance: "+tag)
            margins[tag] = margin*1000
        elif lane["entered_frames"]:
            raise ValueError("missing shelf clearance: "+tag)
        checks = sweep.get(tag,[])
        if ([r.get("lateral_mm") for r in checks]!=[0,1,-1] or
                any(r.get("samples")!=2*n or r.get("support_contacts")!=[] for r in checks)):
            raise ValueError("incomplete free sweep: "+tag)
    return dict(commands=n,collision_probes=12*n,lane_margin_mm=margins)


def review_level_preview(doc):
    import numpy as np
    from full_shelf_recipe_close96 import matched_rest_axis,half_level_targets
    result = inspect_hover(doc)
    if result["errors"]:
        raise ValueError("incomplete carried return")
    view = doc["trials"][0]["active_view"]
    record = view["rest_level_preview"]
    if record.get("status")!="first_segment_screened_only" or record.get("motion_authorized") is not False:
        raise ValueError("not a dry leveling run")
    pose = matched_rest_axis(record,view["return_preview"]["hover"])
    goal = list(half_level_targets(pose))[-1]
    sweep = record["sweep"]
    if not np.allclose(goal,sweep["goal"],rtol=0,atol=1e-9):
        raise ValueError("level endpoint differs from half tilt")
    return dict(**verify_level_sweep(sweep),tilt_deg=float(np.rad2deg(np.arccos(goal[2,2]))),
                motion_authorized=False)


def compare_screened_segment(prior,live):
    """Require a new stereo measurement and sweep, not a copied command sequence."""
    import numpy as np
    from full_shelf_recipe_close96 import matched_rest_axis,paired_hover_bias
    for key in ("contact_plan_sha","rest_carry_sha","rest_encoder_pilot_sha","return_sha"):
        if not prior.get(key) or prior[key]!=live.get(key):
            raise ValueError("different transfer source")
    old,new = prior["rest_level_preview"],live["rest_level_preview"]
    if not old.get("reference") or old["reference"]!=new.get("reference"):
        raise ValueError("different loaded reference")
    for report,item in ((prior,old),(live,new)):
        if (item.get("status")!="first_segment_screened_only" or item.get("motion_authorized") is not False
                or report.get("lift_commands")!=145 or len(report["retained_during_lift"])!=145
                or not all(report["retained_during_lift"]) or not report.get("paired_turn_required")
                or not report.get("compound_transfer")):
            raise ValueError("incomplete loaded preview")
        verify_level_sweep(item["sweep"])
        matched_rest_axis(item,report["return_preview"]["hover"])
    if old["sweep"]["command_count"]!=new["sweep"]["command_count"]:
        raise ValueError("different level sample count")
    for key in ("goal","predicted_arm_rad"):
        if not np.allclose(old["sweep"][key],new["sweep"][key],atol=1e-6,rtol=0):
            raise ValueError("different level path endpoint")
    bias = paired_hover_bias(prior["return_trace"],live["return_trace"])
    if not np.allclose(new["load_bias_rad"],bias,atol=1e-7,rtol=0):
        raise ValueError("different encoder plateau")
    return bias


def review_air_trace(stage):
    import numpy as np
    rows = stage["trace"]
    if len(rows)!=stage["command_count"] or not rows:
        raise ValueError("incomplete leveling trace")
    force = np.asarray([[row[k]["force_n"] for k in ("left","right")] for row in rows],float)
    joints = np.asarray([[row[k] for k in ("commanded_rad","measured_rad")] for row in rows],float)
    if not (.35<=force.min() and force.max()<=50):
        raise ValueError("invalid leveling force")
    if joints.shape!=(len(rows),2,7) or not np.isfinite(joints).all():
        raise ValueError("invalid leveling joints")
    peak = float(np.abs(joints[:,0]-joints[:,1]).max())
    if peak>.025:
        raise ValueError("leveling tracking error")
    return dict(peak_tracking_rad=peak,force_range_n=[float(force.min()),float(force.max())])


def review_in_air(doc,prior,prior_sha):
    import numpy as np
    from full_shelf_recipe_close96 import verify_half_level
    result = _inspect_return(doc,"rest_level_held")
    if result["errors"]:
        raise ValueError(result["errors"])
    trial, = doc["trials"]
    ref, = prior["trials"]
    for key in ("case","slot","station","nominal_box_shelf_m","shelf_from_world"):
        if ref[key]!=trial[key]:
            raise ValueError("changed station: "+key)
    view = trial["active_view"]
    run = view["rest_in_air"]
    if (run["status"]!="level_verified" or not run["contact_three_view"]
            or run["digest"]!=prior_sha or run["review"]!=review_level_preview(prior)):
        raise ValueError("unverified in-air witness")
    compare_screened_segment(ref["active_view"],view)
    for name,key in (("half_level","verified_pose"),("level","final_visual_pose")):
        stage = run[name]
        checks = verify_level_sweep(stage)
        if (checks!=stage["audit_summary"] or stage["right_hw"]!=[512,512]
                or stage["wrist_hw"]!=[256,256]):
            raise ValueError("incomplete observations: "+name)
        pose = np.asarray((stage if name=="half_level" else run)[key],float)
        goal = np.asarray(stage["goal"],float)
        if pose.shape!=(4,4) or not np.isfinite(pose).all():
            raise ValueError("invalid visual pose")
        if name=="half_level":
            verify_half_level(pose,goal)
            preview=view["rest_level_preview"]["sweep"]
            if checks["commands"]!=preview["command_count"] or not np.allclose(
                    goal,preview["goal"],rtol=0,atol=1e-9):
                raise ValueError("changed first segment")
        error = float(np.linalg.norm(pose[:3,3]-goal[:3,3]))
        tilt = float(np.degrees(np.arccos(np.clip(pose[2,2],-1,1))))
        if not error<=.001 or (name=="level" and tilt>.25):
            raise ValueError("failed leveling endpoint")
        result[name]=dict(**checks,**review_air_trace(stage),tilt_deg=tilt,error_mm=1000*error)
    return dict(result,motion_authorized=False)


def deck_clearance_review(trial, geometry):
    """Post-run only: lower bound over all tilt directions at each planned base."""
    import numpy as np

    audit = trial["active_view"]["return_preview"]
    xyz = np.asarray(audit["projected_bases_m"], float)
    tilts = np.asarray(audit["tilts_deg"], float)
    box = np.asarray(trial["nominal_box_shelf_m"], float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or box.shape != (2, 3)
            or tilts.shape != (len(xyz),) or not np.isfinite(xyz).all()
            or not np.isfinite(box).all() or not np.all(box[1] > box[0])
            or not np.all((tilts >= 0) & (tilts <= 90))):
        raise ValueError("incomplete return preview")
    parts = [np.asarray(part, float) for part in geometry["parts"]]
    if not parts or any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 4
                        or not np.isfinite(p).all() for p in parts):
        raise ValueError("invalid collision geometry")
    vertices = np.vstack(parts)
    if abs(vertices[:,2].min()) > .0001:
        raise ValueError("unexpected package origin")
    radial = np.linalg.norm(vertices[:,:2], axis=1)
    deck = box[0,2] + .004
    bounds = []
    for pos, tilt in zip(xyz[-2:], np.deg2rad(tilts[-2:])):
        bottom = np.min(vertices[:,2]*np.cos(tilt) - radial*np.sin(tilt))
        bounds.append(float(1000*(pos[2]-deck+bottom)))
    return dict(case=trial["case"], vertices=len(vertices), last_two_lower_bounds_mm=bounds,
                vertical_step_mm=float(1000*(xyz[-2,2]-xyz[-1,2])),
                lateral_step_mm=float(1000*np.linalg.norm(xyz[-2,:2]-xyz[-1,:2])),
                motion_authorized=False)


def profile_projection(pose, height_mm, radii_mm, rear_y_mm, deck_mm):
    """Offline ring projections only, never a collision or execution verdict."""
    from math import sqrt
    axis = [pose[i][2] for i in range(3)]
    if (len(radii_mm) < 2 or not all(isfinite(x) and x > 0 for x in [height_mm, *radii_mm])
            or not abs(sum(x*x for x in axis)-1) < 1e-5 or axis[2] <= 0
            or not all(isfinite(v) for v in [rear_y_mm, deck_mm, *(pose[i][3] for i in range(3))])):
        raise ValueError("invalid upright profile or pose")
    y,z = (pose[i][3]*1000 for i in (1,2))
    yr,zr = (sqrt(max(0., 1-axis[i]**2)) for i in (1,2))
    heights = [height_mm*i/(len(radii_mm)-1) for i in range(len(radii_mm))]
    back = max(y+h*axis[1]+r*yr for h,r in zip(heights,radii_mm))
    low = min(z+h*axis[2]-r*zr for h,r in zip(heights,radii_mm))
    return dict(top_shift_xy_mm=[height_mm*v for v in axis[:2]],
                rear_projected_gap_mm=rear_y_mm-max(radii_mm)-back,
                lowest_sample_above_deck_mm=low-deck_mm)


if __name__ == "__main__":
    import sys
    raw = Path(sys.argv[1]).read_bytes()
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(), **inspect_hover(json.loads(raw)))))
