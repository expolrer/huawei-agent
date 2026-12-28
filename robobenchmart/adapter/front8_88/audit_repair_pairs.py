from pathlib import Path
import json, sys, numpy as np

sys.path.insert(0, "code.etov5bYk")
from paired_holdout import review, offset_review, sha

base = Path("front400_v2")
for name, i in [("lime_transfer01", 2), ("fanta_full01", 10), ("fanta_extend01", 10), ("fanta_retreat01", 10), ("fanta_retreat02", 10)]:
    out = base / name
    if not (out / "results.json").exists():
        continue
    p = json.loads((out / "protocol.json").read_bytes())
    assert (
        sha(base / "train_dwell01/best.pt")
        == p["checkpoint"]
        == "dd9a59f3b582be831c5b9eec12307a19e4e70b1035bc90cdec079b7645c3e060"
    )
    for scale, c in enumerate(p["conditions"], 1):
        rel = Path(c) / "lift8" / f"{i:03}"
        d = out / rel
        assert (
            sha(d / "station.json")
            == sha(base / "transfer_dev01" / rel / "station.json")
            == p["stations"][c]
        )
        j = p["rows"][i]
        r = review(d, j)
        samples = list(map(json.loads, open(d / "mask_audit.jsonl")))
        r.update(
            mask_steps=len(samples), mask_misses=sum(s["hit"] == 0 for s in samples)
        )
        offset_review(d, j, scale, r)
        assert r == json.loads((out / "results.json").read_bytes())[c]
        with np.load(d / "movie.npz") as m:
            if i == 10:
                with np.load(base / "fanta_lateral01" / rel / "movie.npz") as old:
                    n = len(old["action"])
                    for k in ("action", "state", "held", "clearance"):
                        np.testing.assert_array_equal(m[k][:n], old[k])
            print(
                name,
                c,
                r["held6"],
                r["clear17mm6"],
                r["handoff"],
                r["reason"],
                r.get("end_deg"),
                m["clearance"][-6:].min(),
            )
    print(sha(out / "results.json"))
