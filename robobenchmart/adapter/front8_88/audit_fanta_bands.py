"""Development-only contour residuals. Never bypass the deployed fit guard."""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

code = Path("code.pYLPT2lE").resolve()
sys.path.insert(0, str(code))
from lateral_rgbd import estimate
from rgbd_segment import Segment, sha


def measure(folder, seg):
    with np.load(folder / "initial.npz") as obs:
        rgb, depth, K, C = (obs["head_" + k] for k in
                            ("rgb", "depth_raw_mm", "intrinsic_cv", "cam2world_gl"))
    fit = estimate(rgb, depth, K, C, seg)
    if fit is None:
        return None
    center, ratio, radius = fit
    _, labels, stats, _ = cv2.connectedComponentsWithStats(seg(rgb, depth))
    j, i = np.where(labels == 1 + stats[1:, 4].argmax())
    pixels = np.stack([i + .5, j + .5, np.ones(len(i))])
    points = np.linalg.solve(K, pixels) * depth[j, i] * np.array([[1], [-1], [-1]])
    world = (C[:3, :3] @ points).T
    radii = np.linalg.norm(world[:, :2] + C[:2, 3].astype(float)*1000 - center, axis=1)
    bands = np.array_split(np.argsort(world[:, 2]), 12)
    assert np.isfinite(radii).all()
    if min(map(len, bands)) < 8:
        return None
    return center, ratio, radius, [radii[b] for b in bands]


def contour(radius, bands, template):
    if len(bands)!=12 or not np.isfinite(radius) or abs(radius-42)>3:
        return "radius_reject", 0.
    err = np.concatenate([b-r for b, r in zip(bands, template, strict=True)])
    ratio = np.mean(abs(err)<2)
    waist, body, shoulder = (np.median(np.concatenate(bands[a:b]))
                             for a,b in ((2,5),(6,9),(10,12)))
    if not np.isfinite(err).all() or ratio < .5:
        return "shape_reject", ratio
    if not (body-waist >= 2 and body-shoulder >= 4 and abs(body-radius)<2):
        return "profile_reject", ratio
    return "match", ratio


def cylinder_controls(template):
    rng = np.random.default_rng(20261222)
    for noise in (0., .5, 1., 2.):
        total = raw = accepted = 0
        for radius in np.arange(39,45.1,.25):
            for _ in range(1 if noise==0 else 40):
                bands = rng.normal(radius, noise, (12,13))
                status, ratio = contour(radius, bands, template)
                total += 1
                raw += int(ratio >= .5)
                accepted += int(status=="match")
        print("synthetic cylinder noise/total/raw/profile", noise,total,raw,accepted)


def audit_negatives(base, seg, template, modes):
    rows = json.loads((base / "protocol.json").read_bytes())["rows"]
    assert len({r["id"] for r in rows}) == len(rows)
    counts = Counter()
    for row in rows:
        if row["sku"] == "FantaSaborNaranja2L":
            continue
        for mode in modes:
            folder = base / mode / "lift8" / f"{row['id']:03}"
            if not (folder / "initial.npz").is_file():
                counts["missing"] += 1
                continue
            job = json.loads((folder / "station.json").read_bytes())["job"]
            assert all(job[k] == row[k] for k in ("seed", "actor", "id", "sku", "level", "column", "row"))
            if (folder / "variation.json").exists():
                assert json.loads((folder / "variation.json").read_bytes())["seed"] == row["seed"]
            if (folder / "start.json").exists():
                start = json.loads((folder / "start.json").read_bytes())
                aliases = {"CocaColaPETProxy": "cola", "LitEnergyDrinkClassic": "lit"}
                assert start["actor"] == job["actor"]
                assert start["case"] in (row["sku"], aliases.get(row["sku"], row["sku"]))
            fit = measure(folder, seg)
            if fit is None:
                counts["insufficient"] += 1
                continue
            _, _, radius, bands = fit
            status,ratio = contour(radius,bands,template)
            counts[status] += 1
            if status=="match":
                print("false_match", mode, row["id"], row["sku"], radius, ratio)
    print(base.name, sum(counts.values()), dict(counts))


if __name__ == "__main__":
    root = Path("front400_v2")
    model = root / "rgbd_front01"
    assert sha(model / "model.json") == "4a62464a409b7111ec892f2c9007a801edcf90dbb893243ae16fdcdbdc3089b1"
    assert sha(code / "rgbd_segment.py") == json.loads((model / "model.json").read_bytes())["source"]
    seg = Segment(model)
    modes = ("transfer_nominal", "transfer_double")
    refs = []
    for mode in modes:
        bands = measure(root / "fanta_lateral01" / mode / "lift8/010", seg)[3]
        refs.append([np.median(b) for b in bands])
    template = np.mean(refs, axis=0)
    cylinder_controls(template)
    for tag in ("transfer_dev01", "fleet36_v01"):
        audit_negatives(root / tag, seg, template, modes)
    for eid in range(14, 180, 36):
        for mode in modes:
            folder = root / "fleet36_v01" / mode / "lift8" / f"{eid:03}"
            center, ratio, radius, bands = measure(folder, seg)
            status,ratio_profile = contour(radius,bands,template)
            # The simulated foot center is only used for post-hoc scoring.
            start = json.loads((folder / "start.json").read_bytes())
            assert start["case"] == "FantaSaborNaranja2L" and start["start"] == 86
            delta = center - np.array(start["foot"][:2])*1000
            print(eid, mode, status, round(ratio, 4), round(ratio_profile, 4),
                  "center_error_xy_mm", delta.round(3), "radius_mm", round(radius, 3))
