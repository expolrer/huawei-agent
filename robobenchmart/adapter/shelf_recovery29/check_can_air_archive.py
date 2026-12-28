"""Offline three-view regression. Arguments: centerAir recovery directory and original GLB."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import trimesh

from can_axis_sequence import paired_hover_witness
from full_shelf_temporal_track import refine_sim_landing, ring_profile
from full_shelf_visual_probe import points_and_pixels
from recovery import Rejected
from short_bottle_upright_audit import read_views


def replay(root, asset):
    blob = (root/"full_shelf_visual_readback.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != "55c46ef67beeab73d252f0a737aaaf7f71e1cb40369cc42133206ea1865ad154":
        raise ValueError("wrong airborne archive")
    trial, = json.loads(blob)["trials"]
    frame = np.asarray(trial["shelf_from_world"])
    before = read_views(next(root.glob("*/upright.npz")),frame)
    views = read_views(next(root.glob("*/recipe_air_trim.npz")),frame)
    _,colors,_ = points_and_pixels(before,np.asarray(trial["nominal_box_shelf_m"]))
    mesh = trimesh.load(asset,force="scene").to_mesh()
    profile = ring_profile(mesh.vertices)
    r = trial["active_view"]["physical"]
    initial = np.asarray(r["level"]["landing_fit"]["pose"])
    preview = r["return_preview"]
    trim = r["air_trim"]
    motion = np.array(trim["trace"][-1]["jaws_m"])-preview["hover"]["measured_jaws_m"]
    delta = views["wrist"][3][:3,:3].T @ np.asarray(trim["axis_slot"])*(motion @ [.5,-.5])

    def check(v, offset):
        fit = refine_sim_landing(v["wrist"],initial,mesh,colors,fixed=v)
        if not fit.get("tilt_deg",999)<=.25:
            raise Rejected("tilt")
        return fit["tilt_deg"],paired_hover_witness(
            np.asarray(preview["aisle_camera"]),preview["aisle"]["refinement"],v,fit,profile,
            shift_wrist=offset)

    print(check(views,delta))
    for key in ("head","right_head","duplicate","offset","empty","sign"):
        v,off = views.copy(),delta.copy()
        if key=="duplicate":
            v["right_head"] = v["head"]
        elif key=="offset":
            off *= 2
        elif key=="sign":
            off *= -1
        else:
            which = "head" if key=="empty" else key
            z,*rest = v[which]
            v[which] = (np.zeros_like(z) if key=="empty" else z+.006,*rest)
        try:
            check(v,off)
        except Rejected as exc:
            print(key,exc)
        else:
            raise AssertionError(key)


if __name__=="__main__":
    replay(Path(sys.argv[1]),Path(sys.argv[2]))
