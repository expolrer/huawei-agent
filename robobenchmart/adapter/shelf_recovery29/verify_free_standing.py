"""Read-only, standalone evidence check from a trial's vision directory."""
import gzip
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    readback = root / "full_shelf_visual_readback.json"
    trial, = json.loads(readback.read_bytes())["trials"]
    view = trial["active_view"]
    audit_path, = root.glob("*_tip/recovery_contacts.json")
    audit = json.loads(audit_path.read_bytes())
    evidence = audit_path.with_name("release_substeps.jsonl.gz")
    if digest(evidence) != view["release_evidence"]["sha256"]:
        raise ValueError("substep evidence hash mismatch")
    count = free = 0
    with gzip.open(evidence) as stream:
        for line in stream:
            row = json.loads(line)
            if row["tick"] != count:
                raise ValueError("non-contiguous substeps")
            count += 1
            cosine = float(row["actor_pose_slot"][2][2])
            upright = math.isfinite(cosine) and cosine >= math.cos(math.radians(5))
            independent = (row.get("physical_support") is True and row.get("physical_pads") == []
                           and not row["held"] and not row["arm_supporting"])
            free = free + 1 if upright and independent else 0
    if not count or count != audit["steps"] or audit["hz"] <= 0:
        raise ValueError("incomplete contact coverage")
    forbidden = [hit for hit in audit["hits"]
                 if hit["kind"] in ("target_stock", "arm_stock", "arm_shelf")]
    initial = audit.get("initial_collisions")
    passed = (audit["initial_deg"] > 5 and free >= audit["hz"] and not forbidden and not initial
              and any(hit["kind"] == "arm_target" for hit in audit["hits"]))
    return dict(case=audit_path.parent.name, run=root.resolve().parent.name,
                steps=count, initial_collisions=initial, forbidden=forbidden, independent_seconds=free / audit["hz"],
                start_deg=audit["initial_deg"], end_deg=audit["final_deg"], passed=passed,
                agrees=passed == audit["passed"] == view["task_success"],
                controller=view["status"], diagnostic=view.get("reason"),
                sha256={p.name:digest(p) for p in (readback, audit_path, evidence)})


if __name__ == "__main__":
    print(json.dumps(verify(Path.cwd()), ensure_ascii=True))
