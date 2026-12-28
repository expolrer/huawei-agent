"""Recompute bottle separation in shelf coordinates from archived awake poses."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from full_shelf_recovery_probe import checked, matrix
from full_shelf_visual_probe import run
from grounded_release_fixture29 import COLA_STATION_SHA


def support_gap(a, b, directions):
    """A positive projection gap proves that these exact shape vertices are separated."""
    axes = np.asarray(directions, dtype=float)
    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    a_proj, b_proj = a @ axes.T, b @ axes.T
    values = np.maximum(b_proj.min(axis=0) - a_proj.max(axis=0), a_proj.min(axis=0) - b_proj.max(axis=0))
    best = int(np.argmax(values))
    return float(values[best]), axes[best].tolist()


def vertices(actor):
    from sapien.physx import PhysxRigidDynamicComponent

    body = actor._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    chunks = []
    for shape in body.collision_shapes:
        local = shape.local_pose.to_transformation_matrix()
        raw = np.asarray(shape.vertices) * np.asarray(shape.scale)
        chunks.append(raw @ local[:3, :3].T + local[:3, 3])
    return np.vstack(chunks)


def analyze_rows(archive, front, second):
    local_a = ConvexHull(front).equations[:, :3]
    local_b = ConvexHull(second).equations[:, :3]
    output = []
    for row in (archive["rows"][0], archive["rows"][-1]):
        m, n = (np.asarray(row["bottle_pose_shelf"][name]) for name in ("front", "second"))
        a, b = front @ m[:3, :3].T + m[:3, 3], second @ n[:3, :3].T + n[:3, 3]
        # Shelf axes and both measured face-normal sets, never the simulator's contact offsets.
        directions = np.vstack((np.eye(3), local_a @ m[:3, :3].T, local_b @ n[:3, :3].T))
        best_m, axis = support_gap(a, b, directions)
        recorded_gap = row.get("shape_gaps", {}).get("front_to_second")
        output.append(dict(substep=row["substep"], command=row["command"],
                           measured_centers_shelf_m=[m[:3, 3].tolist(), n[:3, 3].tolist()],
                           depth_gap_m=support_gap(a, b, [[0., 1., 0.]])[0],
                           best_face_axis_gap_m=best_m, axis_shelf=axis,
                           reported_fcl=recorded_gap))
    return output


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, archived):
    products = hold.env.actors["products"]
    front, = [key for key, actor in products.items() if actor is target
              and key.endswith("CocaColaPETProxy:0:1:0:0")]
    a, b = vertices(target), vertices(products[front[:-1] + "1"])
    sources = []
    for name, evidence in archived:
        if evidence["errors"] or not evidence["rows"]:
            raise ValueError("missing archived substep poses")
        sources.append(dict(name=name, comparisons=analyze_rows(evidence, a, b)))
    return dict(status="archived_awake_clearances_recomputed", offline_only=True,
                no_new_robot_actions=True, shelf_pose_world=matrix(shelf).tolist(), sources=sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "aligned-stations", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--archived", nargs=3, metavar=("LABEL", "REPORT", "SHA256"), action="append", required=True)
    a = p.parse_args()
    archives = [(name, json.loads(checked(Path(file), digest))) for name, file, digest in a.archived]
    checked(a.aligned_stations, COLA_STATION_SHA)
    root = a.root.resolve(strict=True)
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "cola", True, "nudge", scan=partial(probe, archived=archives),
        published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
        aligned_stations=(a.aligned_stations, COLA_STATION_SHA), disturbance=lambda *_: None)
