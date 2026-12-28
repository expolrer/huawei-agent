"""Compare a BlackCoffeeCan release to the archived uninterrupted approach."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

BASE = "8c79ebf3e8e90f9494b450a9a2b958d34f26414b4368aa3edbe85bc7070b2379"


def read(root):
    raw = (root/"full_shelf_visual_readback.json").read_bytes()
    data = json.loads(raw)
    trial, = data["trials"]
    report = trial["active_view"]["physical"]
    ev = report["release_evidence"]
    if Path(ev["path"]).name != ev["path"]:
        raise ValueError("unexpected evidence filename")
    path, = root.glob("*/"+ev["path"])
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ev["sha256"]:
        raise ValueError("corrupt contact evidence")
    ticks = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if len(ticks) != ev["count"] or any(t["tick"] != i for i,t in enumerate(ticks)):
        raise ValueError("incomplete evidence")
    identity = (data["aligned_stations_sha256"],data["row_gap3"],trial["case"],trial["slot"])
    return hashlib.sha256(raw).hexdigest(),identity,report,ticks


def compare(base, new):
    sha,station,ref,old = read(base)
    digest,case,report,ticks = read(new)
    if sha != BASE or case != station or report["unload"]["bounds"] != ref["unload"]["bounds"]:
        raise ValueError("not a matched release comparison")
    start = next(i for i,t in enumerate(old) if t["phase"]=="release")
    if ticks[:start] != old[:start] or ticks[start]["phase"] != "release":
        raise ValueError("different pre-release state")
    bounds = ref["unload"]["bounds"]
    result = dict(sha256=digest,matched_prefix=start,status=report["status"],
                  reason=report.get("reason"),collisions=sum(bool(t["new_product_contacts"]
                  or t["non_target_arm_contacts"] or t["target_neighbor_contact"]) for t in ticks))
    for phase in ("release","withdraw","standing"):
        rows = [t for t in ticks if t["phase"] == phase]
        if rows:
            result[phase] = dict(count=len(rows),held=sum(t["held"] for t in rows),
                first_off_deck=next((i for i,t in enumerate(rows,1) if not t["on_deck_support"]),None),
                arm_support=sum(t["arm_supporting"] for t in rows),
                outside=sum(any(not lo<=t["actor_pose_slot"][k][3]<=hi
                                for k,(lo,hi) in enumerate(bounds)) for t in rows))
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
