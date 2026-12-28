"""Verify preparation and measured approach, never score a partial trial as handoff."""

from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, "code.52WcoPan")
from lift_path import kinematics
from paired_holdout import review, sha

data = Path("front400_v2")
base = data / "transfer_dev01"
assert (
    sha(base / "protocol.json")
    == "d284830755b3c263ece413c392aa30ee8db699831ca622bc45e02c32b41099fa"
)
parent = json.loads((base / "protocol.json").read_bytes())
fk, _ = kinematics(Path.cwd())
for tag, digest in [
    (
        "fanta_prefix02",
        "56640ee64501c79844ec023ddf0664609146b92e6dddb195d464d72e20142e2f",
    ),
    (
        "fanta_lateral01",
        "73df151595cfd9bd56a3d04272b075837c7ed14a836acd8c59ac89fc914cf5eb",
    ),
]:
    out = data / tag
    if not (out / "results.json").exists():
        print(tag, "pending")
        continue
    p = json.loads((out / "protocol.json").read_bytes())
    assert p["worker"] == digest and p["only_ids"] == [10]
    assert all(
        p[k] == parent[k]
        for k in ["checkpoint", "frontend", "lift", "rows", "conditions"]
    )
    if tag == "fanta_lateral01":
        assert (
            p["lateral"]
            == sha(Path("code.52WcoPan/lateral_rgbd.py"))
            == "4c5d80be779a223188559feecc6687851fa8b8406145fa857aed4a082ba32a16"
        )
    results = json.loads((out / "results.json").read_bytes())
    for c in parent["conditions"]:
        old = base / c / "lift8/010"
        new = out / c / "lift8/010"
        record = review(new, p["rows"][10])
        assert record == results[c] and not record["handoff"]
        for name in ("station.json", "start.json", "alignment.json"):
            assert sha(new / name) == sha(old / name)
        with np.load(new / "initial.npz") as z, np.load(old / "initial.npz") as ref:
            assert set(z.files) == set(ref.files)
            for k in z.files:
                np.testing.assert_array_equal(z[k], ref[k])
        with np.load(new / "movie.npz") as z, np.load(
            old / "movie.npz"
        ) as ref, np.load(new / "post_step.npz") as post:
            n = len(post["after"])
            np.testing.assert_array_equal(z["action"][:86], ref["action"][:86])
            np.testing.assert_array_equal(z["state"][:87], ref["state"][:87])
            np.testing.assert_allclose(
                post["after"][: len(z["state"]) - 1, :8],
                z["state"][1:],
                atol=1e-6,
                rtol=0,
            )
            assert (z["action"][86:, 7] >= 0).all()
            mount = np.array(json.loads((new / "start.json").read_bytes())["mount"])
            xyz = np.array(
                [(mount @ np.r_[fk(q[:7])[0], 1])[:3] * 1000 for q in post["after"]]
            )
            print(
                tag,
                c,
                n,
                record["reason"],
                xyz[-1].round(3),
                "x_peak_166_plus",
                abs(xyz[165:, 0]).max() if n > 165 else None,
            )
    print(tag, sha(out / "results.json"))
