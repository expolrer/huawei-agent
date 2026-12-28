"""Evaluate a tilted bottle's deck support from RGB-D poses and catalog geometry."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from full_shelf_recovery_probe import checked
from payload_geometry import visual_matrix


def inside_deck_vertices(vertices, edges, front_y):
    inside = vertices[:, 1] >= front_y
    segment = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
    if not len(segment):
        return vertices[inside]
    start, end = vertices[segment[:, 0]], vertices[segment[:, 1]]
    t = (front_y - start[:, 1]) / (end[:, 1] - start[:, 1])
    return np.vstack((vertices[inside], start + t[:, None] * (end - start)))


def support_region(vertices, edges, front_y, band_m):
    over_deck = inside_deck_vertices(vertices, edges, front_y)
    if not len(over_deck):
        return None, np.empty((0, 2))
    lowest = float(over_deck[:, 2].min())
    cutoff = lowest + band_m
    # Intersect the edges with the contact-height plane as well as the deck edge.
    # Including the front-edge intersections alone can underestimate the contact strip.
    zlo = vertices[edges[:, 0], 2] - cutoff
    zhi = vertices[edges[:, 1], 2] - cutoff
    boundary = edges[(zlo < 0.) != (zhi < 0.)]
    start, end = vertices[boundary[:, 0]], vertices[boundary[:, 1]]
    t = (cutoff - start[:, 2]) / (end[:, 2] - start[:, 2])
    crossed = start + t[:, None] * (end - start)
    mask = crossed[:, 1] >= front_y
    floor_points = np.vstack((over_deck[over_deck[:, 2] <= cutoff], crossed[mask]))
    return lowest, np.unique(floor_points[:, :2], axis=0)


def polygon_margin(points, xy):
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-9) < 2:
        return None
    halfplanes = ConvexHull(points).equations
    return float(np.min(-(halfplanes[:, :2] @ xy + halfplanes[:, 2])))


def footprint(mesh, pose, front_y, deck_z, band, mass_points):
    vertices = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    low, xy = support_region(vertices, mesh.edges_unique, front_y, band)
    if low is None:
        return dict(status="no_material_above_deck")
    centers = mass_points @ pose[:3, :3].T + pose[:3, 3]
    return dict(status="support_projected", lowest_deck_relative_m=low - deck_z, support_vertices=len(xy),
                support_y_min_m=float(xy[:, 1].min()), support_y_max_m=float(xy[:, 1].max()),
                com_margin_m=[polygon_margin(xy, c[:2]) for c in centers],
                com_y_m=centers[:, 1].tolist())


def scan(mesh, trials, front_y, deck_z, nominal):
    height = float(mesh.bounds[1][2])
    mass_points = np.c_[np.zeros((5, 2)), np.linspace(.28, .60, 5) * height]
    rows = []
    for step, observation in trials:
        pose = visual_matrix(observation)
        result = dict(step=step, base_shelf_m=pose[:3, 3].tolist(),
                      tilt_deg=float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))),
                      contact_bands=[])
        for band in (.0006, .001, .0015):
            result["contact_bands"].append(dict(band_m=band,
                **footprint(mesh, pose, front_y, deck_z, band, mass_points)))
        rows.append(result)
    final = visual_matrix(trials[-1][1])
    home_y = float(np.mean(nominal[:, 1]))
    rest_sweep = []
    for tilt, shift in product((0., 2., 4., 6., 8., 10.), (.0, .006, .012, .016, .020, .025, .032)):
        up = [0., np.sin(np.deg2rad(tilt)), np.cos(np.deg2rad(tilt))]
        hypothetical = visual_matrix(dict(origin_m=final[:3, 3], upright=up))
        hypothetical[1, 3] += shift
        check = footprint(mesh, hypothetical, front_y, deck_z, .001, mass_points)
        margins = check.get("com_margin_m", [])
        if margins and all(m is not None and m >= .002 for m in margins):
            rest_sweep.append(dict(tilt_deg=tilt, inward_shift_m=shift, home_y_difference_m=hypothetical[1, 3]-home_y,
                                   minimum_margin_m=min(margins)))
    return dict(status="visual_support_geometry_audited", body_height_m=height,
                com_hypothesis_heights_m=mass_points[:, 2].tolist(),
                com_model="axial range for diagnostic sensitivity, not an observed mass center",
                board_edge_y_m=front_y, nominal_home_y_m=home_y, trials=rows, allowable_landing_sweep=rest_sweep,
                arm_commands=0, closure_commands=0)


def main():
    import trimesh

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--report-sha256", required=True)
    p.add_argument("--asset-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    source = json.loads(checked(a.report, a.report_sha256))
    trial, = source["trials"]
    if trial["case"] != "GenericRedWineBottle" or trial["slot"] != [4, 1, 1] or trial["impulse"] != "nudge":
        p.error("not the original supported wine-bottle experiment")
    asset = Path(source["catalog_source"]["path"])
    checked(asset, a.asset_sha256)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    active = trial["active_view"]
    rows = [(row["step"], row["observation"]["catalog_pose"]) for row in active["inward_roll_steps"]]
    nominal = np.asarray(trial["nominal_box_shelf_m"])
    result = scan(mesh, rows, float(active["support_screen"]["deck_front_y_m"]), nominal[0, 2] + .004, nominal)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
