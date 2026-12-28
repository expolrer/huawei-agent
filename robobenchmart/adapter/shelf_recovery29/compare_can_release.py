"""Compare two full, unmodified BlackCoffeeCan traces up to their common release tick."""
from pathlib import Path
import gzip
import hashlib
import json
import sys


def read(root):
    report = json.loads((root/"full_shelf_visual_readback.json").read_bytes())
    trial, = report["trials"]
    if not report["row_gap3"] or trial["case"] != "BlackCoffeeCan" or trial["slot"] != [3,7,1]:
        raise ValueError("wrong case or shelf")
    r = trial["active_view"]["physical"]
    ev = r["release_evidence"]
    trace, = root.glob("*/"+ev["path"])
    blob = trace.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ev["sha256"]:
        raise ValueError("trace hash mismatch")
    rows = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if len(rows)!=ev["count"] or any(t["tick"]!=i for i,t in enumerate(rows)):
        raise ValueError("incomplete trace")
    release = [t for t in rows if t["phase"]=="release"]
    if not release:
        raise ValueError("release not executed: "+str(r.get("reason")))
    return report["aligned_stations_sha256"],r,rows[:release[0]["tick"]],release


def measure(r, rows):
    origin = rows[0]["actor_pose_slot"]
    bounds = r["unload"]["bounds"]
    xyz = [[(t["actor_pose_slot"][k][3]-origin[k][3])*1000 for k in range(3)] for t in rows]
    outside = [i+1 for i,t in enumerate(rows) if not all(
        lo<=t["actor_pose_slot"][k][3]<=hi for k,(lo,hi) in enumerate(bounds))]
    return dict(n=len(rows), end_mm=xyz[-1], peak_mm=[max(map(abs,v)) for v in zip(*xyz)],
                first_out=next(iter(outside),None), outside_steps=len(outside),
                first_no_support=next((i+1 for i,t in enumerate(rows) if not t["on_deck_support"]),None),
                max_gap_mm=max(t["hull_gap_m_audit_only"] for t in rows)*1000)


def drive_match(a,b):
    """Compare completed commands, never the interrupted last drive."""
    original = a["unload"]["trace"]
    current = b["unload"]["trace"]
    index = {round(t["grip"],12):i for i,t in enumerate(current)}
    pairs = []
    for i,t in enumerate(original):
        j = index.get(round(t["grip"],12))
        if j is None or (pairs and j<=pairs[-1][1]):
            break
        if max(abs(x-y) for x,y in zip(t["command_rad"], current[j]["command_rad"],strict=True))>1e-9:
            raise ValueError("arm path changed at the same gripper command")
        pairs.append((i,j))
    if not pairs:
        raise ValueError("no matching completed drive")
    i,j = pairs[-1]
    def describe(t):
        return dict(force_n=[t[s]["force_n"] for s in ("left","right")],
                    jaws_mm=[v*1000 for v in t["jaws_m"]])
    return dict(matched=len(pairs), original_step=i+1, current_step=j+1,
                drive_mm=20+30*original[i]["grip"], original=describe(original[i]),
                current=describe(current[j]))


def compare(left,right):
    station,r0,prefix0,t0 = read(left)
    other,r1,prefix1,t1 = read(right)
    if station!=other or prefix0!=prefix1 or r0["unload"]["bounds"]!=r1["unload"]["bounds"]:
        raise ValueError("station, pre-release motion or acceptance bounds changed")
    if r1["unload"].get("slow_unload") and not r0["unload"].get("slow_unload"):
        return dict(matched_prefix=len(prefix0), at_common_drive=drive_match(r0,r1),
                    baseline=measure(r0,t0),slow=measure(r1,t1))
    n = min(len(t0),len(t1))
    return dict(matched_prefix=len(prefix0),baseline=measure(r0,t0[:n]),
                compensated=measure(r1,t1[:n]),entire_release=measure(r1,t1))


if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2]))))
