"""Compare the order and the independently configured pose controls."""
from pathlib import Path
from hashlib import sha256
import json, sys

def read(path):
    return json.loads(path.read_bytes())

def audit(run):
    root = run.resolve().parent
    ref = root / "dispatch01"
    controls = read(ref / "routes.json")
    order = run / "order"
    plan = read(order / "tasks.json")
    msgs = read(order / "input.json")
    if len(msgs) != 2 or msgs[-1] != {"role":"user", "content":"我要两罐黑咖啡和一个梅酒瓶"}:
        raise ValueError("unexpected prompt")
    hashes = {}
    for name in ("input.json", "decoded.txt", "tasks.json"):
        data = (order / name).read_bytes()
        if data != (ref / "order" / name).read_bytes():
            raise ValueError(name + " differs from control")
        hashes[name] = sha256(data).hexdigest()
    if hashes["tasks.json"] != controls["plan_sha256"]:
        raise ValueError("plan identity")
    db = read(root / "inventory.json")
    if len(db) != 108 or len({v["actor"] for v in db.values()}) != 108:
        raise ValueError("inventory")
    if [t["slot"] for t in plan] != ["3-7-1", "3-7-2", "4-8-1"]:
        raise ValueError("requested goods")
    for t in plan:
        slot = db[t["slot"]]
        if t["sku"] != slot["sku"] or t["station"] != slot["station"]:
            raise ValueError("bad station")
    for state, skill in [("upright","depth_pick"), ("fallen","recover_and_carry")]:
        record = read(ref / state / "decision.json")
        if record != controls["first_slot_routes"][state] or record["count"] != 108:
            raise ValueError("different control")
        if record["skill"] != skill or plan[0]["routes"][state] != skill:
            raise ValueError("route")
        if any(record["views"][c]["decision"] != state for c in ("head","wrist")):
            raise ValueError("camera disagreement")
    current = read(run / "episode" / "decision.json")
    if current["observed"] != "fallen" or current["skill"] != plan[0]["routes"]["fallen"]:
        raise ValueError("live routing")
    if (order / "tasks.json").stat().st_mtime_ns >= (run / "episode" / "decision.json").stat().st_mtime_ns:
        raise ValueError("plan written after detection")
    return dict(order_sha256=hashes, controls=controls["first_slot_routes"], actual=current)

if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
