"""Join fixed external-fall screens by case, fixture and grasp side, not by order."""
import ast
import hashlib
import json
from pathlib import Path


def read(path, expected=None):
    data = Path(path).read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(path)
    if not expected and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n")+1]
    rows = [json.loads(line) for line in data.splitlines()]
    keyed = {(r["case"], r["index"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("duplicate fixture")
    return keyed


def sides(rows):
    result = {row[0]: row for row in rows}
    if len(result) != len(rows) or set(result) != {-1, 1}:
        raise ValueError("invalid directions")
    return result


def review():
    visual = read("canVisual29.fBwzVgeL/visual.jsonl",
                  "d127efba9ff16f7aec82b8e855d50555dacb635678e4013ac2eab461f84aa6b1")
    entry = read("canAudit29.SOO6eC8t/audit.log",
                 "4ead5af45c67b47a384ff198e39ab63e3ba6f70b0ae00e52f27cec01ed12f6de")
    withdrawal = read("canExitTransfer29.J7WY9rHE/exit.jsonl")
    if not (withdrawal.keys() <= visual.keys() == entry.keys()):
        raise ValueError("unmatched fixture")
    for key, v in sorted(visual.items()):
        e, w = entry[key], withdrawal.get(key)
        if v["disturbance"] != e["disturbance"] or (w and w["disturbance"] != v["disturbance"]):
            raise ValueError(key)
        if v["disturbance"] != "clear" or not v.get("geometry"):
            print(*key, "disturbance" if v["disturbance"] != "clear" else "vision")
            continue
        if not w or "error" in w:
            print(*key, "pending" if not w else "error")
            continue
        fixture, sku, _, _, raw = e["screen"].split(" ", 4)
        if fixture != f"fixture_{key[1]}" or sku != key[0]:
            raise ValueError(key)
        ins = sides(ast.literal_eval(raw)[3])
        lift = sides(w["geometry"])
        for sign, pads in sides(v["geometry"]).items():
            a, b = ins[sign], lift[sign]
            if any(len(x) != 4 or list(x[1:3]) != [24, 0] for x in (pads, a, b)):
                print(*key, sign, "IK")
                continue
            m = b[3]
            checks = dict(
                pads=sign in w["eligible"] and sorted(p["offset_mm"] for p in pads[3]) == [-1,0,1]
                     and all(p["status"] == "bilateral" for p in pads[3]),
                entry=len(a[3]) == 2 and all(d[0] > 0 and not hits for d, hits in a[3]),
                arm=m["arm"][0][0] > 0 and not m["arm"][1],
                payload=m["payload_start"][1] == "shelf" and m["payload_min_after_1mm"][0] > 0
                        and m["withdraw_min"][0] > 0 and m["exit_mm"] >= 2,
                lane=m["lane"][0] == "shelf_arm_frames_passed" and m["lane"][1] > 0,
                exit=m["arm_exit"][0] is True and m["arm_exit"][2] >= 2)
            print(*key, sign, ",".join(k for k, ok in checks.items() if not ok) or "geometry_only",
                  a[3][1][0][0], m["arm"][0][0], m["withdraw_min"][0], m["exit_mm"])


if __name__ == "__main__":
    review()
