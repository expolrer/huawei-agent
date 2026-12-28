"""Read only: verify final support and contact evidence from an archived simulation."""
import gzip
import hashlib
import json
import math
from collections import deque
from pathlib import Path


def review(job, sku):
    d = Path(job) / "vision"
    trials = json.loads((d / "full_shelf_visual_readback.json").read_bytes())["trials"]
    trial, = [r for r in trials if r["case"] == sku]
    v = trial["active_view"]
    proof = v["release_evidence"]
    p = d / (sku + "_tip") / proof["path"]
    if p.name != proof["path"] or hashlib.sha256(p.read_bytes()).hexdigest() != proof["sha256"]:
        raise ValueError("unexpected evidence path or hash")
    end = deque(maxlen=101)
    streak = count = hits = withdrawn_streak = 0
    lo, hi = trial["nominal_box_shelf_m"]
    nominal = [(lo[j]+hi[j])*.5 for j in range(2)]
    fields = ["new_product_contacts", "target_neighbor_contact", "non_target_arm_contacts", "neighbor_disturbed"]
    with gzip.open(p) as f:
        for line in f:
            r = json.loads(line)
            if r["tick"] != count:
                raise ValueError("tick gap")
            count += 1
            pose = r["actor_pose_slot"]
            if not all(math.isfinite(x) for row in pose for x in row) or abs(pose[2][2]) > 1.00001:
                raise ValueError("invalid pose")
            tilt = math.degrees(math.acos(min(1., max(-1., pose[2][2]))))
            hits += any(r[k] for k in fields)
            if r["on_deck_support"] and not r["held"] and not r["arm_supporting"] and tilt <= 5:
                streak += 1
                withdrawn_streak = withdrawn_streak+1 if r["hand_withdrawn"] else 0
                end.append([pose[j][3] for j in range(3)])
            else:
                streak = 0
                withdrawn_streak = 0
                end.clear()
    if not count or count != proof["count"] or count != v["contact_verdict"]["steps"]:
        raise ValueError("incomplete substeps")
    hz = v["contact_verdict"]["hz"]
    if hz <= 0 or not math.isfinite(hz):
        raise ValueError("missing physics frequency")
    return dict(sku=sku, status=v["status"], steps=count, contact_or_disturbance_ticks=hits,
                withdrawn_free_seconds=withdrawn_streak/hz,
                final_root_error_xy_mm=[1000*(pose[j][3]-nominal[j]) for j in range(2)],
                free_support_ticks=streak, withdrawn=r["hand_withdrawn"], tilt_deg=tilt,
                last_101_drift_mm=max(math.dist(a,end[0]) for a in end)*1000 if len(end)==101 else None)


if __name__ == "__main__":
    import sys
    for job, sku in json.loads(sys.argv[1]):
        print(json.dumps(review(job, sku)))
