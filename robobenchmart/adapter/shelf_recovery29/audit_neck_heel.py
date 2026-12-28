"""Compare each blind fallback with the matching frozen no-fallback run, offline."""
import hashlib
import json
import os
from pathlib import Path
import sys


PAIRS = (
    ("neckPlane29.H4etOTxK", "neckHeel29.GmTaDZSs",
     "7d36ca5fc5bc0808b997f614c426edbec7fe865e32579d12de06e42207b86b19"),
    ("neckCrossPlane29.lyvFUgKB", "neckCrossHeel29.K8ssoxz4",
     "8c9b68a643e9e554e37b3ea5ce970128673b0c29b1019065e8d1913e39b816e6"),
)
CODE = "1a3d816cbba6f379a9e78487eb70fbcfb8e8ca9f21e2a6b02d07cdbc070a9a54"
EVALUATOR = "d37d597e3293301f30e426acacd6ed36436aa3d9ef401676076a28aaa0dd8c85"
BACKUP = [60, 59, -2, 24.5, 0]


def decode(data):
    lines = data.splitlines()
    if not lines or lines[-1] != b"complete":
        raise ValueError("unfinished screen")
    rows = [json.loads(line) for line in lines[:-1]]
    json.dumps(rows, allow_nan=False)
    return rows


def paired(baseline, actual, cross):
    expected = dict(baseline[1], code=CODE, evaluator=EVALUATOR, cross=cross, fallback=True)
    if actual[:2] != [baseline[0], expected]:
        raise ValueError("schedule or evaluator mismatch")
    fixed = [r for r in actual[2:] if r.get("params") != BACKUP]
    if fixed != baseline[2:]:
        raise ValueError("changed original attempt, holdout, or exclusion")
    i = 2
    alternatives = []
    selected = []
    skipped = []
    for old in baseline[2:]:
        if actual[i] != old:
            raise ValueError("misplaced fallback")
        i += 1
        if old.get("precheck") is False:
            skipped.append(old)
        if "injected_mm" in old:
            injection = old
        if "params" not in old:
            continue
        if old["visual_choice"]:
            selected.append(old)
        if old["params"] != [60, 57, -2, 22.5, 0] or old["visual_ok"]:
            continue
        if old["depth_mm"] >= -3 or old["visual_choice"] or i >= len(actual):
            raise ValueError("missing or ineligible alternative")
        new = actual[i]
        i += 1
        for k in ("case", "index", "delta_mm", "yaw_deg", "depth_mm", "fit_error_mm", "motion_authorized"):
            if old[k] != new[k]:
                raise ValueError("unpaired " + k)
        if new["params"] != BACKUP or new["visual_choice"] != new["visual_ok"]:
            raise ValueError("unexpected fallback or posthoc choice")
        rejected = [(sign, pad) for sign, _, _, pads in old["visual"]
                    for pad in pads if pad["status"] != "bilateral"]
        alternatives.append(dict(fixture=injection["fixture"], drift=injection["injected_mm"],
                                 mount=injection["mount_mm"], yaw=old["yaw_deg"],
                                 failed_pads=rejected, selected=new["visual_choice"]))
        if new["visual_choice"]:
            selected.append(new)
    if i != len(actual) or len(skipped) != 4 or len(alternatives) != 1:
        raise ValueError("unexpected coverage")
    return selected, alternatives, skipped


def review(base, cross):
    before, after, sha = PAIRS[int(cross)]
    folder = base/after
    baseline = decode(checked(base/before/"screen.log", sha))
    checked(folder/"neck_temporal.py", CODE)
    checked(folder/"neck_midbin.py", EVALUATOR)
    checked(folder/"neck_access_arm.py", "86c079994db133dafb2ffdb9d1dd2fe43fd80784be2c055bb507d7d214f3a611")
    raw = (folder/"screen.log").read_bytes()
    selected, alternatives, skipped = paired(baseline, decode(raw), cross)
    passed, margins, failures = 0, [], []
    for row in selected:
        if row["motion_authorized"] is not False or not bilateral(row["visual"]):
            raise ValueError("invalid selected path")
        result = {str(k): v for k, v in sides(row).items()}
        good = bilateral(row["hull"]) and len(result) == 2 and all(v["clear"] for v in result.values())
        if result != row["sides"] or good != row["geometry_only"] or bilateral(row["hull"]) != row["hull_ok"]:
            raise ValueError("inconsistent archived geometry")
        if not good:
            failures.append([row["case"], row["index"], row["yaw_deg"], result])
            continue
        passed += 1
        margins.extend(result.values())
    return dict(run=after, sha=hashlib.sha256(raw).hexdigest(), alternatives=alternatives,
                excluded=skipped, selected=len(selected), geometry_only=passed, expected=24,
                failures=failures, motion_authorized=False,
                min_mm={k: min(v[k] for v in margins) for k in ("arm_mm", "payload_mm", "exit_mm")})


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(sys.argv) == 1
    base = Path.cwd()
    src = base/"longSplitPlan29.tvwEx5OA"
    sys.path.insert(0, str(src))
    from audit_multi_pose import checked, sources
    sources(src, "699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4")
    from long_tilt_screen import bilateral
    from audit_long_bands import sides
    for cross in (False, True):
        print(json.dumps(review(base, cross), allow_nan=False), flush=True)
    print("complete")
