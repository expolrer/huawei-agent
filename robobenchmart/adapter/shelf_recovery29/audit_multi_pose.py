"""Offline fixture diagnostics only. Never exports a recovery pass."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

from audit_shape_falls import inspect_trial
from multi_pose_survey import CASES, FIXTURES, CAN_CASES, MORE_CANS
COUPLE_BUNDLE = "92be65d5921fecf7859464e813bf88308d60bb33491b5693bd28df6df5b86461"
CAN_COUPLE_BUNDLE = "53a40fce5fe82cef66c6c8c84a881fe13c3f0b9691532180726964e7d40ac41c"
MORE_BUNDLE = "a586f5c62b563355a9b115ef7d34f077948316a67c382d48fa50426ab51142ec"
CAN_BUNDLE = "02733c68dfbdb330a0504b562f7d0d50d1046b96ef926e6d7c19e10dbfec51fd"

BUNDLE = "0a49b3a05c7a0a37ab8ee8e50470ca43dafc5aac9b639e61efd7bdc15a7523e5"
BASE = "2e9ce1ffc2ff8deb4eab46e3b9027644c59271586df55b7106ec18b4bad8d8f1"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(str(path))
    return data


def sources(job, bundle=BUNDLE):
    for line in checked(job/"source.sha256", bundle).decode().splitlines():
        digest, name = line.split(maxsplit=1)
        checked(job/name, digest)
    packet = checked(job.parent/"shapeFallSurvey29.I5ymGFX3/vision/full_shelf_visual_readback.json", BASE)
    return json.loads(packet)


def angle(a, b):
    return math.degrees(2*math.asin(min(1., math.dist(a,b)/2)))


def check_pair(event, box, sign, inward, counter=False):
    lower = event["opposite"]
    if event.get("fixture") != ("counter_v1" if counter else "external_couple_v1"):
        raise ValueError("missing couple label")
    lo, hi = box
    radius = (hi[0]-lo[0])*.5-.004
    for e, direction, height in ((event,1,.84),(lower,-1,.22)):
        x,y,z = e["impulse_shelf_ns"]
        norm = math.hypot(sign,inward)
        point = [(lo[k]+hi[k])*.5 - direction*radius*d/norm
                 for k,d in enumerate((sign,inward))]
        point.append(lo[2]+.004+height*(hi[2]-lo[2]-.008))
        scale = (1.2 if direction==1 else 1.7) if counter else 1.6
        if not (e["tick"] == 1 and e["calibrated_speed_scale"] == scale
                and e["impact_height_fraction"] == height and z == 0
                and math.isfinite(x) and x*sign*direction > 0
                and math.isclose(y/abs(x), direction*inward)
                and math.dist(e["contact_position_shelf_m"],point) < 1e-8):
            raise ValueError("invalid couple geometry")
    if counter:
        if not all(math.isclose(a*1.7,-b*1.2,rel_tol=1e-12)
                   for a,b in zip(event["impulse_shelf_ns"],lower["impulse_shelf_ns"])):
            raise ValueError("counter impulse ratio")
    elif event["impulse_shelf_ns"] != [-v for v in lower["impulse_shelf_ns"]]:
        raise ValueError("unbalanced couple")


def measure(t, ref, i, vision, paired=False, counter=False, delayed=False, outward=False, trim=False):
    f, s, h = t["fixture_audit_only"], t["station"], t["hold"]
    dx, sign, inward = FIXTURES[i]
    if delayed:
        event,pulse=t["imposed_disturbance"]
        magnitude=math.hypot(*event["impulse_shelf_ns"])/1.6
        scale,dy,label=(1.6,-.25,"delayed_out_v2") if outward else (1.,0.,"delayed_com_v1")
        if trim:
            scale,dy,label=1.6,-.12,"delayed_trim_v3"
        lateral=magnitude*scale/math.hypot(1.,dy)
        if not (paired and not counter and pulse["tick"]==3 and pulse["fixture"]==label
                and pulse["point"]=="center_of_mass" and pulse["calibrated_speed_scale"]==scale
                and math.dist(pulse["impulse_shelf_ns"],[-sign*lateral,dy*lateral,0.])<1e-8
                and len(f["early"])==4 and all(len(m)==4 and all(len(a)==4 and
                    all(math.isfinite(x) for x in a) for a in m) for m in f["early"])):
            raise ValueError("invalid delayed impulse")
    else:
        event, = t["imposed_disturbance"]
    if paired:
        box = [[x+f["dx_m"],y,z] for x,y,z in t["nominal_box_shelf_m"]]
        check_pair(event,box,sign,inward,counter)
    elif "opposite" in event:
        raise ValueError("unexpected paired impact")
    x,y,z = event["impulse_shelf_ns"]
    last = t["samples"][-1]
    u,v = f["upright"], f["settled"]
    axis = [row[2] for row in v[:3]]
    pos = [row[3] for row in v[:3]]
    neighbors = t["neighbor_audit"]
    err = s["max_readback_errors"]
    if not (t["case"] == ref["case"] and t["slot"] == ref["slot"]
            and t["disturbance_source"] == "external_impulse" and t["impulse"] == "tip"
            and f["index"] == i and f["dx_m"] == dx*.001
            and event["tick"] == 1 and x*sign > 0 and z == 0
            and math.isclose(y/abs(x), inward) and event["calibrated_speed_scale"] == (1.2 if counter else 1.6 if paired else 1)
            and event["impact_height_fraction"] == .84
            and all(s[k] == ref["station"][k] for k in ref["station"] if k != "max_readback_errors")
            and 0 <= err["base_translation_m"] <= 1e-5 and 0 <= err["base_rotation_deg"] <= .002
            and 0 <= err["joint_max_abs"] <= 1e-5 and h["physics_steps"] == 160
            and 0 <= h["base_max_m"] <= .00025 and 0 <= h["base_max_deg"] <= .03
            and 0 <= h["arm_tracking_max_rad"] <= .015 and 0 <= h["station_joint_max_abs"] <= .00025
            and t["active_view"]["arm_commands"] == 0 and neighbors["used_for_control"] is False
            and neighbors["target"] == ref["neighbor_audit"]["target"]
            and last["tick"] == 100 and u[2][2] >= math.cos(math.radians(8))
            and math.isfinite(u[0][3]) and math.dist(pos,last["target_root_shelf_m"]) < 1e-7
            and abs(math.hypot(*axis)-1) < 1e-5
            and abs(math.degrees(math.acos(max(-1,min(1,axis[2]))))-last["tilt_deg"]) < .001):
        raise ValueError((t["case"],i,"fixture evidence"))
    pose = last.get("catalog_pose")
    if pose is not None and (last["status"] != "candidate_observed"
                             or "catalog_pose_rejection" in last):
        raise ValueError((t["case"], i, "inconsistent visual record"))
    # Posthoc exclusion only: being above the original deck does not prove support.
    deck=t["nominal_box_shelf_m"][0][2]+.004
    if not math.isfinite(deck) or not math.isfinite(pos[2]):
        raise ValueError("invalid deck or root height")
    return dict(index=i, requested_mm=dx, upright_x_mm=u[0][3]*1000,
                final_root_z_mm=1000*pos[2], root_relative_deck_mm=1000*(pos[2]-deck),
                root_below_deck=bool(pos[2]<deck),
                root_slide_xy_mm=[1000*(pos[k]-u[k][3]) for k in range(2)],
                catalog_fit=pose is not None, rejection=last.get("catalog_pose_rejection"),
                selected_points=last.get("selected_points"),
                origin_error_mm=1000*math.dist(pose["origin_m"],pos) if pose else None,
                axis_error_deg=angle(pose["upright"],axis) if pose else None,
                final_xy_mm=[1000*a for a in pos[:2]], axis=axis, tilt_deg=last["tilt_deg"],
                contact=inspect_trial(t,vision), visual=last["status"],
                watched_neighbor_max_mm=max(1000*a["disturbance_displacement_m"]
                    for a in neighbors["items"] if a["name"] != neighbors["target"]))


def finished_groups(log):
    # The vision JSON is rewritten per SKU. Only the parent records child exit.
    lines = log.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    if len(lines) > len(FIXTURES) or any(line.strip() != f"{i} 0" for i,line in enumerate(lines)):
        raise ValueError(("unexpected fixture exit", lines))
    return len(lines)


def audit(job, *, completed_only=False):
    counter = job.name == "counterFall29.RFJcKdSi"
    outward = job.name == "outPulse29.VPjx29Mc"
    trim = job.name == "trimPulse29.hh5FhcUY"
    delayed = trim or outward or job.name == "delayFall29.oqBpe3R5"
    paired = delayed or counter or job.name == "coupleFall29.8dOkpVIB"
    cans = job.name == "canPoses29.mjScBIzb"
    cases, bundle = (CAN_CASES,CAN_BUNDLE) if cans else (CASES,BUNDLE)
    if job.name == "moreCans29.GpfXuWh6":
        cases, bundle = MORE_CANS, MORE_BUNDLE
    if paired:
        cases, bundle = ("AmberLagerBottle","PearCiderBottle","SakeBottle"), COUPLE_BUNDLE
    if counter:
        bundle = "35217675f04be84708d1fd53a6243556214272ea8667b01f280a9f515b37755b"
    if delayed:
        bundle = "2a7aa57a72b2566062a9b6c2a7bbc8691539cf57ff83d4fbc9c19700a3d8638b"
    if outward:
        bundle = "33798c85d3b0ad84e5ec8c6a747016d4a8189817ce21015f83ee16e76b856c97"
    if trim:
        bundle = "8d942628582dd4ffcc5fef7b9ce4b5bac452c1ff99742272a21bd37e6f5af005"
    if job.name == "canCouple29.V4nIPzT1":
        paired = True
        cases, bundle = MORE_CANS + CAN_CASES, CAN_COUPLE_BUNDLE
    base = sources(job,bundle)
    protocol = json.loads((job/"protocol.json").read_bytes())
    expected = dict(fixtures=list(map(list,FIXTURES)),cases=list(cases),
                    source="external_impulse",arm_commands=0,bundle=bundle)
    if trim:
        expected.update(mode="delayed_trim_v3",scale=1.6,heights=[.84,.22],pulse_tick=3,pulse_scale=1.6,outward=.12)
    elif outward:
        expected.update(mode="delayed_out_v2",scale=1.6,heights=[.84,.22],pulse_tick=3,pulse_scale=1.6,outward=.25)
    elif delayed:
        expected.update(mode="delayed_com_v1",scale=1.6,heights=[.84,.22],pulse_tick=3,pulse_scale=1.)
    elif counter:
        expected.update(mode="counter_v1",scale=[1.2,1.7],heights=[.84,.22])
    elif paired:
        expected.update(mode="external_couple_v1",scale=1.6,heights=[.84,.22])
    if protocol != expected:
        raise ValueError("protocol")
    refs = {t["case"]:t for t in base["trials"]}
    groups = {k:[] for k in cases}
    count = finished_groups((job/"batch.log").read_text()) if completed_only else len(FIXTURES)
    for i in range(count):
        vision = job/f"fixture_{i}"/"vision"
        data = json.loads((vision/"full_shelf_visual_readback.json").read_bytes())
        if not (data["aligned_stations_sha256"] == base["aligned_stations_sha256"]
                and data["loaded_product_actors"] == 108 and data["row_gap3"]["counts"] == [36]*3
                and sorted(t["case"] for t in data["trials"]) == sorted(cases)):
            raise ValueError(("scene or case mismatch",i))
        for t in data["trials"]:
            groups[t["case"]].append(measure(t,refs[t["case"]],i,vision,paired,counter,delayed,outward,trim))
    for key, rows in groups.items():
        if completed_only:
            yield dict(case=key, trials=rows, missing=sorted(set(range(len(FIXTURES))) -
                       {r["index"] for r in rows}), arm_commands=0, motion_authorized=False)
            continue
        pairs = list(itertools.combinations(rows,2))
        for r in rows:
            r["actual_dx_mm"] = r["upright_x_mm"] - rows[0]["upright_x_mm"]
        yield dict(case=key, trials=rows,
                   min_initial_mm=min(abs(a["actual_dx_mm"]-b["actual_dx_mm"]) for a,b in pairs),
                   min_xy_mm=min(math.dist(a["final_xy_mm"],b["final_xy_mm"]) for a,b in pairs),
                   min_axis_deg=min(angle(a["axis"],b["axis"]) for a,b in pairs))


if __name__ == "__main__":
    print(json.dumps(list(audit(Path(sys.argv[1]))),allow_nan=False))
