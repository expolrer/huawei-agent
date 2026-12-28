"""CPU-only placement preflight. Bounds screen, not a physics result."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def broad_side(item, rng):
    lo, hi = np.asarray(item['bounds'])
    sx, sy, h = hi - lo
    width, thickness = max(sx, sy), min(sx, sy)
    yaw = rng.uniform(-.015, .015)
    rot = Rotation.from_euler('ZXZ', [yaw, -np.pi/2, np.pi/2 if sx < sy else 0])
    middle = np.array([.465 + rng.uniform(-.001, .001),
                       item['xyz'][1] + rng.uniform(-.005, .005),
                       .18 + item['level']*.4 + thickness/2 + .002])
    pose = np.r_[middle - rot.apply((lo+hi)/2), rot.as_quat()[[3,0,1,2]]]
    return pose, width, thickness


def box(item, pose):
    lo, hi = np.asarray(item['bounds'])
    r = Rotation.from_quat(np.asarray(pose)[[4,5,6,3]]).as_matrix()
    center = pose[:3] + r @ ((lo+hi)/2)
    half = abs(r) @ ((hi-lo)/2)
    return center-half, center+half


def screen(items, k):
    i = k*3
    fixed = [box(o, np.r_[o['xyz'], o['q']]) for j,o in enumerate(items) if j != i]
    low, high = np.asarray(fixed).transpose(1,0,2)
    gaps = []
    for seed in range(26700000,26700036):
        pose, w, t = broad_side(items[i], np.random.default_rng(seed))
        a,b = box(items[i], pose)
        assert abs(b[2]-a[2]-t)<1e-8
        gaps.append(np.maximum(low-b,a-high).max(axis=1).min())
    return min(gaps)*1000


if __name__ == '__main__':
    items = json.loads(Path('work/portable/yam108/manifest.json').read_bytes())['items']
    for k in (31,32):
        print(k, screen(items,k))
