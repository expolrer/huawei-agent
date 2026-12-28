"""Offline pad diagnostics. Score fixed vision-only plans against archived hulls."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np

here = Path(__file__).resolve().parent
parent = here.parent
src = parent / "longSplitPlan29.tvwEx5OA"
sys.path.insert(0, str(src))
from audit_multi_pose import checked, sources
from audit_can_pads import closure_screen
from audit_can_reach import reach
from can_visual_closure import hand_mesh
from long_tilt_screen import inputs, schedule, bilateral
from payload_geometry import visual_matrix
from recovery import Rejected


def grid(case):
    if case == "AmberLagerBottle":
        return [(60, 56.5, -6, 25, 0)]
    return [(60, 56, -5, 25.125, 0)] + [
        (h, 56, -5, depth, roll)
        for h in (60, 62, 64) for depth in (24.25, 24.75) for roll in (0, -1, 1)
    ]


def plan(folder, t, observation, params):
    fit, cloud, model = observation
    height, angle, tilt, depth, roll = params
    height *= .001
    radius = float(np.interp(height, model.z, model.radius))
    assert .028 <= radius <= .034
    pts = model.support_points(128)
    pts[:, :2] /= np.cos(np.pi/128)
    shape = dict(target="fit", poses={"fit": visual_matrix(fit)}, parts=[pts],
                 hand=hand_mesh(folder.parent/"fetch_basket_lift800.urdf"))
    ends = []

    def score(fk, joints, q, path, jaw):
        palm = fk(path[-1])
        ends.append(palm.copy())
        return closure_screen(shape, palm[:3, 3], palm[:3, :3], radius, dense=True)

    trial = {k: t[k] for k in ("case", "station", "shelf_from_world")}
    paths = reach(folder, trial, fit, cloud, model, angle, height-model.z[-1]/2,
                  reverse=True, tilt=tilt, roll=roll, setback=depth*.001, score=score)
    return paths, ends, radius


def assess(row):
    folder, _, t, obs = inputs(parent, row)
    pending = []
    for params in grid(t["case"]):
        result = dict(case=t["case"], index=row["index"], params=params, motion_authorized=False)
        try:
            paths, ends, radius = plan(folder, t, obs, params)
            result.update(visual=paths, visual_both=bilateral(paths))
            pending.append((result, ends, radius))
        except Rejected as exc:
            pending.append((dict(result, rejection=str(exc)), [], None))
    # No archived poses enter the visual plans. Retain failed hypotheses too.
    packet = (folder/"posthoc_geometry.json").read_bytes()
    archive = json.loads(packet)
    assert len(archive["poses"]) == 108 and archive["target"] == t["neighbor_audit"]["target"]
    for result, ends, radius in pending:
        result["archive_sha"] = hashlib.sha256(packet).hexdigest()
        if ends:
            tests = iter(ends)
            actual = []
            for path in result["visual"]:
                if path[1:3] != (24, 0):
                    continue
                m = next(tests)
                pads = closure_screen(archive, m[:3, 3], m[:3, :3], radius, dense=True)
                actual.append([path[0], 24, 0, pads])
            assert next(tests, None) is None
            result.update(posthoc=actual, hull_both=bilateral(actual))
        print(json.dumps(result, allow_nan=False), flush=True)


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and Path.cwd() == here
    assert Path(reach.__code__.co_filename).resolve().parent == src
    sources(src, "699e5b7b83852ecdb57a52f3aeda19e550318e1a57fee63813096142c6e890f4")
    ref = checked(parent/"sakeTransition29.AAGsIU3B/screen.log",
                  "3329949753d92d6f160309db64512a48d47b25bae89e22b26e87a33b5b747c3f")
    assert len(ref.splitlines()) == 21 and ref.splitlines()[-1] == b"complete"
    rows = schedule(parent)
    assert len(rows) == 15
    selected = [r for r in rows if r["eligible"] and r["case"] in ("SakeBottle","AmberLagerBottle")]
    assert sorted(r["index"] for r in selected if r["case"] == "SakeBottle") == [0, 1, 3]
    assert sorted(r["index"] for r in selected if r["case"] == "AmberLagerBottle") == [1, 3, 4]
    print(json.dumps(dict(conditions=[(r["case"], r["index"], r["eligible"]) for r in rows],
                          grid={r["case"]:grid(r["case"]) for r in selected}, motion_authorized=False)), flush=True)
    if sys.argv[1:] == ["--check"]:
        return
    assert sys.argv[1:] == ["--offline"]
    for r in sorted(selected, key=lambda r: (r["index"] != 1, r["case"])):
        assess(r)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
