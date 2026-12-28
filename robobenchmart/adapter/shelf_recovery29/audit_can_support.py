"""Compare final upright unloading with the same measured pre-opening history."""
from collections import deque
import gzip
import hashlib
import json
from math import dist, hypot, isfinite
from pathlib import Path
from statistics import fmean


def measure(row):
    hz = row["hz"]
    if not isfinite(hz) or hz <= 0:
        raise ValueError("invalid sample frequency")
    result = {}
    for name, key in (("deck","deck"),("l_gripper_finger_link","left"),
                      ("r_gripper_finger_link","right")):
        points = [(v, p) for n,v,_,p in row["points"] if n == name]
        if not all(len(v)==len(p)==3 and all(map(isfinite,v+p)) for v,p in points):
            raise ValueError("invalid contact vector")
        norms = [hypot(*v) for v,_ in points]
        resultant = [sum(x) for x in zip(*(v for v,_ in points))]
        result[key] = dict(count=len(points),peak_ns=max(norms,default=0.),
                           force_n=hypot(*resultant)*hz,
                           vertical_n=resultant[2]*hz if resultant else 0.,
                           peak_height_mm=1000*(points[norms.index(max(norms))][1][2]-
                                                 row["position"][2]) if norms else None)
    return result


def summarize(history, release):
    if len(history)!=40 or not release or any(x["phase"]!="lower" for x in history):
        raise ValueError("missing seated baseline or release")
    if any(x["phase"]!="release" for x in release):
        raise ValueError("non-release sample")
    anchor = history[-1]
    if any((r["hz"],r["mass"],r["gravity"])!=(anchor["hz"],anchor["mass"],anchor["gravity"])
           for r in history+release):
        raise ValueError("physical settings changed")
    weight = -anchor["mass"]*anchor["gravity"]
    if not isfinite(weight) or weight<=0:
        raise ValueError("invalid weight")
    before = list(map(measure,history))
    data = list(map(measure,release))
    def support(seq):
        return fmean(x["deck"]["vertical_n"] for x in seq)/weight
    result = dict(samples=len(data),weight_n=weight,baseline_z_fraction=support(before),
                  first_z_fraction=support(data[:40]),last_z_fraction=support(data[-40:]),
                  peak_deck_ns=max(x["deck"]["peak_ns"] for x in data),
                  peak_translation_mm=1000*max(dist(r["position"],anchor["position"]) for r in release))
    for side in ("left","right"):
        seq = [r[side] for r in before[-1:]+data]
        low = peak = start = end = 0
        for i,x in enumerate(seq):
            if x["peak_ns"] < seq[low]["peak_ns"]:
                low = i
            rise = x["peak_ns"]-seq[low]["peak_ns"]
            if rise > peak:
                peak,start,end = rise,low,i
        result[side] = dict(rise_ns=peak,interval=[start,end],low=seq[start],high=seq[end])
    return result


def upright_reference(document):
    """Characterize quiet support without counting solver sleep or startup impact."""
    rows = document["rows"]
    hz = document["sim_hz"]
    static = -document["mass"]*document["gravity_z"]/hz
    if (document["protocol"]!="upright_stand_no_disturbance_no_grasp" or
            hz!=100 or not static>0 or len(rows)!=500 or any(r["other_contacts"] for r in rows)):
        raise ValueError("invalid isolated upright reference")
    quiet = [r for r in rows[10:] if not r["sleeping"]]
    if len(quiet)<20 or not all(abs(r["vz"])<=.001 and r["upright"]>=.9999 and
            r["max_ns"]==max(r["impulses_ns"],default=0.) and r["max_ns"]>0 and
            all(isfinite(v) and v>=0 for v in r["impulses_ns"]) for r in quiet):
        raise ValueError("unverified quiet window")
    totals = [sum(r["impulses_ns"]) for r in quiet]
    return dict(case=document["case"],samples=len(quiet),static_ns=static,
                mean_total_ns=fmean(totals),peak_total_excess_ns=max(0.,max(totals)-static),
                over_point=sum(r["max_ns"]>.015 for r in quiet),
                peak_point_ns=max(r["max_ns"] for r in quiet),
                peak_fraction=max(r["max_ns"]/s for r,s in zip(quiet,totals,strict=True)))


def audit(root, digest):
    file = root/"full_shelf_visual_readback.json"
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("receipt digest mismatch")
    trial, = json.loads(raw)["trials"]
    view = trial["active_view"]
    folder = root/(trial["case"]+"_tip")
    evidence = folder/"second_grasp_substeps.jsonl.gz"
    if hashlib.sha256(evidence.read_bytes()).hexdigest()!=view["release_evidence"]["sha256"]:
        raise ValueError("substep digest mismatch")
    history = deque(maxlen=40)
    release = []
    with (folder/"center_load.jsonl").open() as stream:
        for row in map(json.loads,stream):
            if row["phase"]=="lower":
                if release:
                    raise ValueError("multiple release episodes")
                history.append(row)
            elif row["phase"]=="release" and history:
                release.append(row)
    with gzip.open(evidence,"rt") as stream:
        stages = [r for r in map(json.loads,stream) if r["phase"]=="release"]
    if len(stages)!=len(release):
        raise ValueError("unequal release lengths")
    for r,t in zip(release,stages):
        if max(abs(x-y) for x,y in zip(r["pads"],t["jaws_m_audit_only"],strict=True))>1e-7:
            raise ValueError("misaligned jaw sample")
    return dict(case=trial["case"],receipt=digest,status=view["status"],reason=view.get("reason"),
                supported_ticks=sum(t["on_deck_support"] for t in stages),
                **summarize(list(history),release))


if __name__=="__main__":
    import sys
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2]),allow_nan=False))
