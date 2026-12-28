"""Validate the front-eight simulation dataset before training."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np

T = 179
FIELDS = "sku level column row actor width_mm height_mm seed split status".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["sku"]].append(i)
    rng = np.random.default_rng(881040)
    return [int(i) for sku in sorted(groups)
            for i in rng.choice(sorted(groups[sku]), size=5, replace=False)]


def plan(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    require(set(FIELDS) <= set(reader.fieldnames or []), "missing planned.csv fields")
    rows = list(reader)
    require(len(rows) == 400, "expected 400 planned rows")
    for i, r in enumerate(rows):
        require(all(r[k] and r[k].strip() for k in FIELDS if k != "status"),
                f"row {i}: incomplete plan")
        for k in ("level", "column", "row", "seed"):
            int(r[k])
        for k in ("width_mm", "height_mm"):
            require(0 < float(r[k]) < math.inf, f"row {i}: invalid {k}")
    skus = Counter(r["sku"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    require(len(skus) == 8 and set(skus.values()) == {50}, "expected 8 x 50")
    require(set(splits) == {"train", "val", "test"}, "invalid splits")
    require(len(set(r['seed'] for r in rows))==400,'duplicate seed')
    for sku in skus:
        require(Counter(r['split'] for r in rows if r['sku']==sku)==dict(train=40,val=5,test=5),'split per SKU')
    return rows, skus, splits


def array(ep, key, shape=None):
    a = ep[key]
    require(a.dtype.kind in "buif" and np.isfinite(a).all(), f"{key}: invalid values")
    if shape is not None:
        require(a.shape == shape, f"{key}: got {a.shape}, expected {shape}")
    return a


def plane(ep, key, shape=None, binary=False):
    a = array(ep, key)
    if a.ndim == 4 and a.shape[-1] == 1:
        a = a[..., 0]
    require(a.ndim == 3 and a.shape[0] == T and a.size and
            (shape is None or shape == a.shape), f"{key}: bad shape {a.shape}")
    if binary:
        require(((a == 0) | (a == 1)).all(), f"{key}: not binary")
    return a


def sensors(ep, camera):
    depth = plane(ep, camera + "_depth_fused_mm")
    shape = depth.shape
    raw = plane(ep, camera + "_valid_raw", shape, True)
    fused = plane(ep, camera + "_valid_fused", shape, True)
    require(depth.min() >= 0 and np.array_equal(depth > 0, fused),
            f"{camera}: fused depth/validity mismatch")
    require(not (raw > fused).any(), f"{camera}: lost raw validity")
    require(fused.any(axis=(1, 2)).all(), f"{camera}: empty depth frame")
    require((depth[1:] != depth[0]).any(), f"{camera}: frozen depth")
    key = camera + "_depth_raw_mm"
    if key in ep.files:
        source = plane(ep, key, shape)
        lo,hi=(200,3500) if camera=="head" else (20,1800)
        require(source.min() >= 0 and np.array_equal((source>=lo)&(source<=hi), raw),
                f"{camera}: raw depth/validity mismatch")
    if camera == "head":
        mask = plane(ep, "head_mask", shape, True)
        require(mask[0].any(), "target missing at pregrasp")
    return shape[1:]


def episode(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        require(digest.hexdigest() == expected, "ep.npz sha256 mismatch")
        f.seek(0)
        with np.load(f, allow_pickle=False) as ep:
            if "stamp_s" in ep.files:
                stamps = array(ep, "stamp_s", (T,))
                require(np.allclose(stamps, np.arange(T) / 20, rtol=0, atol=1e-6),
                        "expected 20 Hz timestamps from pregrasp")
            if "held" in ep.files:
                held = array(ep, "held", (T,))
                require(np.isin(held, [0, 1]).all() and held[-1] == 1,
                        "invalid hold or lost object before handoff")
            if "handoff_state" in ep.files:
                array(ep, "handoff_state", (8,))
            if "clearance_m" in ep.files:
                array(ep, "clearance_m", (T,))
            phase = array(ep, "phase", (T,))
            require(np.array_equal(phase,np.repeat([0,1,2,3],[109,14,50,6])), "phase timing")
            require(np.allclose(array(ep,"stamp_s",(T,)),np.arange(T)/20), "not 20Hz")
            require(array(ep,"held",(T,))[117:].all(), "grasp lost")
            require(array(ep,"clearance_m",(T,))[-6:].min()>=.017, "not clear")
            for camera in ("head","wrist"):
                rgb=array(ep,camera+"_rgb")
                require(rgb.shape[:3]==ep[camera+"_mask"].shape and rgb.shape[-1]==3, "image alignment")
            changes = np.r_[True, phase[1:] != phase[:-1]]
            require(np.array_equal(phase[changes], [0, 1, 2, 3]), "invalid phase sequence")
            for key in ("state", "action"):
                a = array(ep, key, (T, 8)).astype(float)
                require(np.ptp(a[:, :7], axis=0).max() > 1e-5 and
                        np.ptp(a[:, 7]) > 1e-5, f"{key}: static arm or jaw")
                if key == "action":
                    require(abs(np.diff(a[:,:7],axis=0)).max()*20<=.90001 and
                            abs(np.diff(a[:,:7],axis=0,n=2)).max()*400<=2.50001,"dynamics")
                    require(np.abs(a[:, 7]).max() <= 1, "invalid grip command")
                else:
                    require(-.001 <= a[:, 7].min() and a[:, 7].max() <= .2,
                            "invalid jaw measurement (m)")
            return tuple(sensors(ep, c) for c in ("head", "wrist"))


def result(root, folder, i, manifest):
    key = f"{folder}/{i:03d}/result.json"
    data = (root / key).read_bytes()
    manifest[key] = hashlib.sha256(data).hexdigest()
    r = json.loads(data)
    require(type(r["id"]) is int and r["id"] == i and r["passed"] is True,
            f"{folder}: wrong id or not passed")
    return r


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def audit(root):
    root = Path(root)
    gate = root / "gate.json"
    gate.unlink(missing_ok=True)
    data = (root / "planned.csv").read_bytes()
    rows, skus, splits = plan(data)
    manifest = {"planned.csv": hashlib.sha256(data).hexdigest()}
    ids = sample(rows)
    offsets = defaultdict(set)
    realized = defaultdict(list)
    trajectories = defaultdict(set)
    shapes = None
    for i, row in enumerate(rows):
        try:
            r = result(root, "accepted", i, manifest)
            require(type(r["seed"]) is int and r["seed"] == int(row["seed"]) and
                    all(r[k] == row[k] for k in ("sku", "actor")), "plan mismatch")
            xy = r["offset_m"]
            require(isinstance(xy, list) and len(xy) == 2 and all(map(number, xy)),
                    "invalid offset_m")
            offsets[row["sku"]].add(tuple(xy))
            realized[row['sku']].append(r['relative_delta'])
            require(max(r['max_errors_deg'])<=.5 and r['offset']<=.1,'pose')
            with np.load(root/'accepted'/f'{i:03d}'/'ep.npz') as z:
                signature=hashlib.sha256(z['action'].tobytes()).hexdigest()
                require(signature==r['sha'],'command hash')
                trajectories[row['sku']].add(signature)
            for k in ("max_base_drift_m", "max_lift_drift_m"):
                require(number(r[k]) and 0 <= r[k] <= .001, k)
            require(number(r["clearance_m"]) and r["clearance_m"] >= .017, "clearance_m")
            key = f"accepted/{i:03d}/ep.npz"
            current = episode(root / key, r["sha256"])
            require(shapes is None or current == shapes, "sensor resolution changed")
            shapes = current
            manifest[key] = r["sha256"]
            if i in ids:
                replay = result(root, "replay", i, manifest)
                require(replay["exact"] is True and replay["source_sha256"] == r["sha256"],
                        "replay mismatch")
        except Exception as exc:
            raise ValueError(f"id {i:03d}: {exc}") from exc
    for sku, values in offsets.items():
        require(len(values)==len(trajectories[sku])==50, f"{sku}: duplicate placements or actions")
        require(np.all(np.ptp(realized[sku],axis=0)[:2]>[.001,.004]),'insufficient position range')
    report = dict(passed=True, accepted=len(rows), replayed=len(ids), replay_ids=ids,
                  ticks=len(rows) * T, by_sku=skus, by_split=splits)
    with tempfile.NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        json.dump(dict(report, manifest=manifest), f, sort_keys=True, indent=2)
    tmp.replace(gate)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(audit(parser.parse_args().dataset), sort_keys=True))
