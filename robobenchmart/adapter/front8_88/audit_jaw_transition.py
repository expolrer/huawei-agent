"""Inspect actual jaw commands and contact timing without changing the controller."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, "code.pYLPT2lE")
from paired_holdout import data, sha


def training_reference():
    assert sha(data/"planned.csv") == "6818e1e2a66b8ab41100517454138d219f0faab3a2078dee4c9b51abcfa1da68"
    assert sha(data/"gate.json") == "61d36fe4f38dd194c3f741a8dd3b5a6fb23dd790359a3f1da4bceb0fdf1a5033"
    manifest = json.loads((data/"gate.json").read_bytes())["manifest"]
    traces = []
    for i, row in enumerate(csv.DictReader((data/"planned.csv").open())):
        if row["split"] != "train":
            continue
        key = f"accepted/{i:03}/ep.npz"
        assert sha(data/key) == manifest[key]
        with np.load(data/key) as episode:
            traces.append(episode["action"][:, 7])
    assert np.shape(traces) == (320, 179)
    closed, opened = np.unique(traces)
    assert closed < 0 < opened
    np.testing.assert_array_equal(traces, np.tile(np.r_[np.full(109, opened), np.full(70, closed)], (320, 1)))
    return float(opened), float(closed)


def inspect(folder):
    result = json.loads((folder/"result.json").read_bytes())
    if not (folder/"start.json").exists():
        assert not result["passed"]
        return "preparation_rejected", None
    with np.load(folder/"movie.npz") as movie:
        jaw = movie["action"][86:, 7]
        hits = np.flatnonzero(movie["held"][86:])
    assert np.isfinite(jaw).all()
    if not len(hits):
        assert not result["passed"]
        return "no_hold", None
    t = int(hits[0])
    closes = np.flatnonzero(jaw < 0)
    first = int(closes[0]) if len(closes) else None
    evidence = dict(first_hold=t, first_close=first, jaw=float(jaw[t]), passed=result["passed"])
    if jaw[t] >= 0:
        return "hold_on_open_command", evidence
    return "closed_before_or_at_hold", evidence


if __name__ == "__main__":
    from collections import Counter
    if "--train" in sys.argv:
        print("training", training_reference())
    for name, digest in [
        ("repair_fresh01", "29298b49a50d0e6c8acd3e8737fff2075966914e0ed609ee33ecc3a8aca671f3"),
        ("fleet36_v01", "0fc7daeda6c9250fe2e7cb00902477e555c622eff9890b1958d4956ec1659e5e"),
    ]:
        root = data/name
        assert sha(root/"protocol.json") == digest
        p = json.loads((root/"protocol.json").read_bytes())
        counts = Counter()
        for c in p["conditions"]:
            for j in p["rows"]:
                folder = root/c/"lift8"/f"{j['id']:03}"
                if not (folder/"result.json").exists():
                    continue
                category, details = inspect(folder)
                counts[category] += 1
                if category != "closed_before_or_at_hold":
                    print(c, j["sku"], j["id"], category, details)
        print(name, counts)
