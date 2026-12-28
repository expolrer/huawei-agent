"""Read-only terminal load audit. Raw contact samples are 1-based, ticks 0-based."""
from pathlib import Path
import gzip
import hashlib
import json
import sys


def audit(root):
    trial, = json.loads((root / "full_shelf_visual_readback.json").read_bytes())["trials"]
    r = trial["active_view"]["physical"]
    proof = r["release_evidence"]
    log, = root.glob("*/" + proof["path"])
    blob = log.read_bytes()
    if hashlib.sha256(blob).hexdigest() != proof["sha256"]:
        raise ValueError("unmatched physical trace")
    ticks = [json.loads(s) for s in gzip.decompress(blob).splitlines()]
    if len(ticks) != proof["count"] or any(i != t["tick"] for i, t in enumerate(ticks)):
        raise ValueError("non-contiguous trace")
    samples = r["neighbor_substep_audit"]["samples"]
    if samples[-1]["substep"] != len(ticks):
        raise ValueError("incomplete raw tail")
    rows = []
    for sample in samples:
        i = sample["substep"] - 1
        t = ticks[i]
        if t["phase"] not in ("release", "withdraw", "standing"):
            continue
        points = [c for c in sample["raw_neighbor_contact"]
                  if any(x.endswith("BlackCoffeeCan:0:2:6:0") for x in c["pair"])
                  and any("mixed_shelf" in x for x in c["pair"])]
        ns = sum(p["sum_impulse_ns"] for p in points)
        sep = min((p["minimum_separation_m"] for p in points), default=None)
        if t["deck_ns_audit_only"] > ns + 1e-8:
            raise ValueError("wrong contact pair or misaligned samples")
        rows.append(dict(step=i+1, command=sample["command"], phase=t["phase"],
                         filtered_ns=t["deck_ns_audit_only"], raw_ns=ns,
                         gap_m=t["hull_gap_m_audit_only"], separation_m=sep,
                         center_z_m=t["actor_pose_slot"][2][3], jaws_m=t["jaws_m_audit_only"]))
    if not rows:
        raise ValueError("no unloading data")
    return dict(sha256=proof["sha256"], count=len(ticks), status=r["status"],
                reason=r.get("reason"), tail=rows)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]))))
