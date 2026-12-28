"""Audit deck support for archived RGB-D wine poses with original physics COM."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import run
from payload_geometry import visual_matrix
from shelf_arm_frames import cell_from_verified_shelf
from wine_deck_support29 import footprint
from wine_initial_support29 import ALIGNMENT_SHA256


def assessment(mesh, com, fit, front, floor):
    p = visual_matrix(fit)
    cases = []
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        q = p.copy()
        q[:2, 3] += [dx, dy]
        r = footprint(mesh, q, front, floor, .001, com[None, :])
        cases.append(dict(shift_xy_m=[dx, dy], **r))
    robust = all(r["status"] == "support_projected" and r["com_margin_m"][0] is not None
                 and r["com_margin_m"][0] >= .002
                 and abs(r["lowest_deck_relative_m"]) <= .002 for r in cases)
    tilt = float(np.rad2deg(np.arccos(np.clip(p[2, 2], -1., 1.))))
    return dict(cases=cases, model_all_margins_passed=robust, rgbd_tilt_deg=tilt)


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, archive, published):
    import trimesh
    from sapien.physx import PhysxRigidDynamicComponent

    body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    parts = []
    for shape in body.collision_shapes:
        local = shape.local_pose.to_transformation_matrix()
        raw = np.asarray(shape.vertices) * np.asarray(shape.scale)
        parts.append(raw @ local[:3, :3].T + local[:3, 3])
    hull = trimesh.points.PointCloud(np.vstack(parts)).convex_hull
    # The RGB-D catalog transform is based at the lowest axial surface.
    base = float(hull.bounds[0, 2])
    hull.apply_translation([0., 0., -base])
    com = np.asarray(body.cmass_local_pose.p, dtype=float) - [0., 0., base]
    cell = cell_from_verified_shelf(published, nominal)
    source_steps = archive["inward_roll_steps"]
    rows = [dict(old_step=r["step"], **assessment(hull, com, r["observation"]["catalog_pose"], cell.front, cell.floor))
            for r in source_steps]
    return dict(status="archived_support_com_audited", actor="GenericRedWineBottle", offline_only=True,
                original_COM_local_m=com.tolist(), collision_base_offset_m=base,
                shelf_world=matrix(shelf).tolist(), rows=rows, new_arm_commands=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "aligned-stations", "report", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--report-sha256", required=True)
    a = p.parse_args()
    checked(a.aligned_stations, ALIGNMENT_SHA256)
    document = json.loads(checked(a.report, a.report_sha256))
    t, = document["trials"]
    if (t["case"], t["slot"], t["impulse"], document["aligned_stations_sha256"]) != (
            "GenericRedWineBottle", [4, 1, 1], "nudge", ALIGNMENT_SHA256):
        p.error("expected the measured original red wine inward-roll experiment")
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, archive=t["active_view"], published=published),
        published_shelf=published, aligned_stations=(a.aligned_stations, ALIGNMENT_SHA256),
        disturbance=lambda *_: None)
