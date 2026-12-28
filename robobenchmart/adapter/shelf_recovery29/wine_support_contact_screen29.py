"""Screen compression-only deck-supported contacts from a measured wine pose."""

import argparse
import json
from pathlib import Path

import numpy as np

from full_shelf_recovery_probe import checked
from full_shelf_supported_departure import front_support_margin
from payload_geometry import visual_matrix
from radial_pose import RadialProfile
from verified_shelf_variant import SHA, WIDE_MESH_NAME
from wine_deck_support29 import support_region


def support_load(pivot, com, point, normal, mass, force_limit):
    """Bound the normal force needed to counter gravity about the front contact line."""
    weight = mass * 9.81
    gravity = np.cross(com - pivot, [0., 0., -weight])
    lever = np.cross(point - pivot, normal)
    if lever[0] >= -1.e-6 or normal[1] <= .2:
        return None
    force = 1.15 * max(0., gravity[0]) / -lever[0]
    deck_n = weight - force * normal[2]
    lateral = abs(gravity[1] + force * lever[1])
    if (force > force_limit or deck_n < .5 * weight
            or lateral > abs(gravity[1]) + .25 * max(0., gravity[0]) + 1e-9):
        return None
    return dict(normal_force_n=float(force), deck_vertical_n=float(deck_n),
                deck_traction_ratio=float(force * np.linalg.norm(normal[:2]) / deck_n),
                lateral_moment_nm=float(lateral), return_lever_m=float(-lever[0]))


def near_front_support(mesh, pose, edge):
    vertices = mesh.vertices @ pose[:3, :3].T + pose[:3, 3]
    height, xy = support_region(vertices, mesh.edges_unique, edge, .001)
    if height is None or len(xy) < 3:
        raise ValueError("no credible support polygon on the frozen deck")
    floor_y = float(xy[:, 1].min())
    band = xy[xy[:, 1] <= floor_y + .001]
    return np.r_[np.mean(band[:, 0]), floor_y, height]


def guide_surface(profile, height, azimuth):
    radius = np.interp(height, profile.z, profile.radius)
    slope = (np.interp(height + .0015, profile.z, profile.radius)
             - np.interp(height - .0015, profile.z, profile.radius)) / .003
    radial = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
    inward = -radial + np.array([0., 0., slope])
    return radius * radial + [0., 0., height], inward / np.linalg.norm(inward)


def rank_contacts(mesh, profile, pose, edge, mass):
    height = float(profile.z[-1])
    variations = []
    for dx, dy in ((0., 0.), (-.001, 0.), (.001, 0.), (0., -.001), (0., .001)):
        p = pose.copy()
        p[:2, 3] += [dx, dy]
        variations.append((p, near_front_support(mesh, p, edge)))
    # The simulator's original 45 mN*s palm limit is 4.5 N at 100 Hz.
    # Reserve 20% for dynamic and contact-location uncertainty.
    cap = 3.6
    no_lever, tested, valid = 0, 0, []
    for h in np.linspace(.060, .86 * height, 39):
        for theta in np.linspace(0., 2 * np.pi, 72, endpoint=False):
            site, inward = guide_surface(profile, h, theta)
            normal = pose[:3, :3] @ inward
            if normal[1] <= .2:
                continue
            tested += 1
            local = []
            for p, support in variations:
                point = p[:3, :3] @ site + p[:3, 3]
                direction = p[:3, :3] @ inward
                if point[2] < support[2] + .015:
                    break
                for center in np.linspace(.28, .60, 5) * height:
                    com = p[:3, 3] + center * p[:3, 2]
                    result = support_load(support, com, point, direction, mass, cap)
                    if result is None:
                        break
                    local.append(result)
                else:
                    continue
                break
            if len(local) != 5 * len(variations) or not any(r["normal_force_n"] > 0. for r in local):
                no_lever += 1
                continue
            valid.append(dict(axial_height_m=float(h), azimuth_deg=float(np.rad2deg(theta)),
                              point_shelf_m=(pose[:3, :3] @ site + pose[:3, 3]).tolist(),
                              inward_shelf=normal.tolist(), worst_force_n=max(r["normal_force_n"] for r in local),
                              required_deck_traction=max(r["deck_traction_ratio"] for r in local),
                              max_lateral_moment_nm=max(r["lateral_moment_nm"] for r in local),
                              evaluated_cases=len(local)))
    lower = sorted((row for row in valid if row["axial_height_m"] <= .70 * height),
                   key=lambda row: (row["axial_height_m"], row["worst_force_n"], row["required_deck_traction"]))
    return dict(tested_aisle_facing=tested, failed_force_or_side_limit=no_lever,
                accepted_all_bands=len(valid), accepted_low_band=len(lower), low_candidates=lower,
                peak_force_budget_n=cap, nominal_pivot_shelf_m=variations[0][1].tolist())


def main():
    import trimesh

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "mass-receipt", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("report-sha256", "mass-sha256", "asset-sha256"):
        p.add_argument("--" + key, required=True)
    a = p.parse_args()
    report = json.loads(checked(a.report, a.report_sha256))
    mass = json.loads(checked(a.mass_receipt, a.mass_sha256))["target"]
    trial, = report["trials"]
    if ((trial["case"], trial["slot"], trial["impulse"]) != ("GenericRedWineBottle", [4, 1, 1], "nudge")
            or not mass["actor"].endswith("GenericRedWineBottle:0:3:0:0")):
        p.error("expected matching red wine bottle and original nudge")
    mass_kg = float(mass["mass_kg"])
    asset = Path(report["catalog_source"]["path"])
    checked(asset, a.asset_sha256)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    profile = RadialProfile.from_glb(asset)
    active = trial["active_view"]
    deck = Path(report["published_shelf"]) / "scene" / WIDE_MESH_NAME
    checked(deck, SHA["scene/" + WIDE_MESH_NAME])
    nominal_z = float(trial["nominal_box_shelf_m"][0][2]) + .004
    stages = {"disturbed": active["prior"]["steps"][0]["observation"]["catalog_pose"],
              "inward_with_existing_support": active["inward_roll_steps"][-1]["observation"]["catalog_pose"]}
    edge = float(front_support_margin(deck, nominal_z, stages["inward_with_existing_support"])["deck_front_y_m"])
    result = dict(analysis="normal-only contact screen from archived RGB-D pose and catalog geometry",
                  mass_kg=mass_kg, deck_edge_m=edge, no_arm_commands=True,
                  notes="A survivor still needs observed grip clearance, full-arm IK and dynamic verification.",
                  states={})
    for name, fit in stages.items():
        pose = visual_matrix(fit)
        result["states"][name] = dict(tilt_deg=float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.)))),
                                      rgbd_origin_shelf_m=pose[:3, 3].tolist(),
                                      **rank_contacts(mesh, profile, pose, edge, mass_kg))
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
