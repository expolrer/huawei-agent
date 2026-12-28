"""Audit archived wine departure poses against the verified shelf deck."""

import argparse
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from full_shelf_recovery_probe import checked
from full_shelf_visual_probe import VIEWS, detect
from payload_geometry import visual_matrix
from radial_pose import RadialProfile
from shelf_arm_frames import cell_from_verified_shelf
from wine_deck_support29 import footprint


def archived_views(path, digest, shelf_from_world):
    data = checked(path, digest)
    with np.load(BytesIO(data), allow_pickle=False) as images:
        result = {}
        for key in VIEWS:
            intrinsic = images[key + "_intrinsic_cv"].astype(float)
            intrinsic[:2, 2] -= .5
            depth = np.rint(images[key + "_depth_m"].astype(float) * 1000.) * .001
            result[key] = (depth, images[key + "_rgb"], intrinsic,
                           shelf_from_world @ images[key + "_world_from_camera_cv"])
        return result


def support_gate(mesh, pose, cell):
    centers = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * mesh.bounds[1, 2]]
    bands = [dict(band_m=band, **footprint(mesh, pose, cell.front, cell.floor, band, centers))
             for band in (.0006, .001, .0015)]
    return dict(bands=bands, robust_deck_footprint=bool(all(
        abs(row.get("lowest_deck_relative_m", np.inf)) <= .0015
        and bool(row.get("com_margin_m"))
        and all(m is not None and m >= .002 for m in row["com_margin_m"]) for row in bands)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "captures", "shelf", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("report", "asset", "upright", "disturbed", "endpoint"):
        p.add_argument("--" + key + "-sha256", required=True)
    a = p.parse_args()
    source = json.loads(checked(a.report, a.report_sha256))
    trial, = source["trials"]
    motion = trial["active_view"]["departure"]
    if (trial["case"], trial["slot"], trial["impulse"], motion["status"]) != (
            "GenericRedWineBottle", [4, 1, 1], "nudge", "guarded_stop"):
        p.error("expected the measured 29 red wine departure")
    asset = Path(source["catalog_source"]["path"])
    checked(asset, a.asset_sha256)
    profile = RadialProfile.from_glb(asset)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    search = np.asarray(trial["search_box_shelf_m"])
    cell = cell_from_verified_shelf(a.shelf, nominal)
    frame = np.asarray(trial["shelf_from_world"])
    reference = archived_views(a.captures / "upright.npz", a.upright_sha256, frame)
    report = dict(source_sha256=a.report_sha256, executed_commands=0, physical_termination=motion["detail"],
                  still_touching=motion["still_touching"], clear_substeps=motion["latest_clear_substeps"],
                  physical_target_delta_m=motion["target_translation_m"],
                  deck_front_m=cell.front, deck_floor_m=cell.floor, measurements={})
    endpoint = None
    for label, name, digest in (
        ("before", "disturbed_080.npz", a.disturbed_sha256),
        ("endpoint", "wine_after_guarded_separation.npz", a.endpoint_sha256),
    ):
        views = archived_views(a.captures / name, digest, frame)
        observation, _, _ = detect(reference, views, nominal, search, profile)
        row = report["measurements"][label] = dict(status=observation["status"], capture_sha256=digest)
        if "catalog_pose" in observation:
            pose = visual_matrix(observation["catalog_pose"])
            row.update(tilt_deg=float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))),
                       base_shelf_m=pose[:3, 3].tolist(), **support_gate(mesh, pose, cell))
            if label == "endpoint":
                endpoint = pose
    report["hypothetical_support"] = []
    if endpoint is not None:
        for tilt, shift in product((0., 2., 4., 6., 8.), (0., .006, .012, .018, .024, .030)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("x", -tilt, degrees=True).as_matrix()
            pose[:3, 3] = endpoint[:3, 3] + [0., shift, 0.]
            pose[2, 3] += cell.floor - (mesh.vertices @ pose[2, :3] + pose[2, 3]).min()
            if support_gate(mesh, pose, cell)["robust_deck_footprint"]:
                report["hypothetical_support"].append(dict(inward_tilt_deg=tilt, inward_shift_m=shift))
    report["status"] = "archived_deck_support_audited" if endpoint is not None else "endpoint_rgbd_pose_unresolved"
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
