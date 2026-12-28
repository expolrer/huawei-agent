"""Compare the archived visual pose family against fresh standoff RGB-D rays."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from cherry_end_depth_guard import CHERRY_ASSET_SHA, SHELF_ASSET_SHA
from cherry_supported_workspace import observation_family
from full_shelf_recovery_probe import checked
from metric_depth_refit import camera_ray_lengths
from payload_geometry import visual_matrix
from radial_pose import RadialProfile


CAMERAS = ("head", "right_head", "wrist")


def rays_for_view(image, camera, slot_from_world):
    depth = image[f"{camera}_depth_m"]
    t = slot_from_world @ image[f"{camera}_world_from_camera_cv"]
    k = image[f"{camera}_intrinsic_cv"]
    y, x = np.where(np.isfinite(depth) & (depth > .08) & (depth < 1.5))
    rays = np.linalg.solve(k, np.stack((x + .5, y + .5, np.ones(len(x))))).T @ t[:3, :3].T
    norms = np.linalg.norm(rays, axis=1)
    return t[:3, 3], rays, norms, depth[y, x], x, y


def shelf_bias(measured, prediction, near):
    delta = prediction - measured
    selected = near & np.isfinite(delta) & (abs(delta) <= .006)
    values = delta[selected]
    if len(values) < 50:
        return dict(calibrated=False, rays=len(values), reason="insufficient visible deck geometry")
    low, center, high = np.quantile(values, [.10, .50, .90])
    return dict(calibrated=bool(-.0004 <= low and .00015 <= center <= .00085 and high <= .0014),
                rays=len(values), bias_m=float(center), q10_m=float(low), q90_m=float(high))


def ray_score(errors, mask):
    values = errors[mask]
    valid = np.isfinite(values)
    if valid.sum() < 7 or valid.sum() < .95 * len(values):
        return dict(rays=len(values), matched=int(valid.sum()), eligible=False)
    lo, center, hi = np.quantile(values[valid], [.10, .50, .90])
    p90 = float(np.quantile(abs(values[valid]), .90))
    return dict(rays=len(values), matched=int(valid.sum()), median_m=float(center),
                q10_m=float(lo), q90_m=float(hi), p90_abs_m=p90,
                eligible=bool(abs(center) <= .0008 and p90 <= .0015))


def translated_pose(pose, shift):
    out = pose.copy()
    out[:3, 3] += shift
    return out


def angle_at(point, first_eye, second_eye):
    a, b = point - first_eye, point - second_eye
    cosine = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))


def signed_exclusion(scores):
    fit, check = (scores.get(k, {}) for k in ("fit", "holdout"))
    if any(v.get("matched", 0) < .95 * v.get("rays", 0) or v.get("matched", 0) < 7
           or "median_m" not in v for v in (fit, check)):
        return 0
    values = (fit["median_m"], check["median_m"])
    if min(values) >= .0012 and min(fit["q10_m"], check["q10_m"]) > .0005:
        return 1
    if max(values) <= -.0012 and max(fit["q90_m"], check["q90_m"]) < -.0005:
        return -1
    return 0


def compare(image, shelf_from_world, pose, family, model, intersector, shelf, deck_z, aim, *, recenter=False):
    camera_inputs, optics = {}, {}
    for camera in CAMERAS:
        eye, rays, norms, measured, x, y = rays_for_view(image, camera, shelf_from_world)
        unit_rays = rays / norms[:, None]
        use = (x % 3 == 0) & (y % 3 == 0)
        surface = camera_ray_lengths(shelf, eye, unit_rays[use], np.eye(4)) / norms[use]
        world = eye + rays[use] * surface[:, None]
        near = (abs(world[:, 2] - deck_z) <= .006) & (abs(world[:, 1] - aim[1]) <= .28)
        calibration = shelf_bias(measured[use], surface, near)
        correction = calibration.get("bias_m", .0005) if calibration["calibrated"] else .0005
        points = eye + rays * (measured + correction)[:, None]
        coords = (points - pose[:3, 3]) @ pose[:3, :3]
        radius = np.linalg.norm(coords[:, :2], axis=1)
        delta = abs(radius - np.interp(coords[:, 2], model.z, model.radius))
        selected = ((coords[:, 2] >= .012) & (coords[:, 2] <= model.z[-1] - .012)
                    & (delta <= .003) & (np.linalg.norm(points - aim, axis=1) <= .100))
        # Neighbouring pixels on the same row are not independent held-out evidence.
        validation = (x[selected] // 3 + y[selected] // 3) % 3 == 0
        local = np.linalg.norm(points[selected] - aim, axis=1) <= .028
        optics[camera] = dict(calibration=calibration, body_rays=int(selected.sum()),
                              contact_band_rays=int(local.sum()))
        if selected.sum() >= 18 and validation.sum() >= 7 and (~validation).sum() >= 7:
            camera_inputs[camera] = eye, unit_rays[selected], norms[selected], measured[selected] + correction, validation, local
    def score(candidate, cameras):
        scores = {}
        for camera in cameras:
            eye, unit, norms, measured, split, near = camera_inputs[camera]
            err = camera_ray_lengths(intersector, eye, unit, candidate) / norms - measured
            scores[camera] = dict(fit=ray_score(err, ~split), holdout=ray_score(err, split), band=ray_score(err, near))
        return scores

    rows = [dict(index=i, scores=score(candidate, camera_inputs)) for i, candidate in enumerate(family)]
    # This report is diagnostic until deck calibration and both pixel splits pass
    # independently. Never replace the previous pose family from an unqualified view.
    calibrated = [c for c in camera_inputs if optics[c]["calibration"]["calibrated"]]
    supported = [r["index"] for r in rows if len(calibrated) >= 2 and "wrist" in calibrated and all(
        r["scores"][c][split]["eligible"] for c in calibrated for split in ("fit", "holdout"))
        and r["scores"]["wrist"]["band"]["eligible"]]
    report = dict(status="visual_body_family_compared", original_hypotheses=len(family),
                  calibrated_views=calibrated, independently_supported_hypotheses=supported,
                  retained_hypotheses=list(range(len(family))), camera_evidence=optics, candidates=rows)
    if recenter and len(calibrated) >= 2 and "wrist" in calibrated:
        report["recenter"] = recenter_from_training(pose, model, deck_z, calibrated, score)
        if report["recenter"]["status"] == "visual_center_confirmed":
            shift = np.asarray(report["recenter"]["shift_shelf_m"])
            shifted = [dict(index=i, scores=score(translated_pose(candidate, shift), calibrated))
                       for i, candidate in enumerate(family)]
            confirmed = [row["index"] for row in shifted if all(row["scores"][camera][part]["eligible"]
                         for camera in calibrated for part in ("fit", "holdout"))
                         and row["scores"]["wrist"]["band"]["eligible"]]
            report["recentered_candidates"] = shifted
            report["recentered_two_view_support"] = confirmed
    return report


def recenter_from_training(pose, model, deck_z, cameras, score):
    surface = model.support_points(96)
    nominal_low = float(np.min(surface @ pose[2, :3] + pose[2, 3]))
    viable = []
    tested = 0
    for offset in product(np.arange(-3., 3.1, .5), np.arange(-3., 3.1, .5), (-1., -.5, 0., .5, 1.)):
        shift = np.asarray(offset) * .001
        if abs(nominal_low + shift[2] - deck_z) > .0008:
            continue
        moved = translated_pose(pose, shift)
        rows = score(moved, cameras)
        tested += 1
        if all(x["fit"]["eligible"] for x in rows.values()):
            loss = float(np.mean([x["fit"]["p90_abs_m"] + abs(x["fit"]["median_m"]) for x in rows.values()]))
            viable.append((loss, tuple(shift), rows))
    if not viable:
        return dict(status="no_deck_consistent_training_pose", tested=tested)
    # Select once on training pixels. A failed holdout does not trigger another selection.
    _, shift, scores = min(viable, key=lambda row: (row[0], row[1]))
    confirmed = all(v["holdout"]["eligible"] for v in scores.values()) and scores["wrist"]["band"]["eligible"]
    best = translated_pose(pose, shift)
    at_boundary = bool(max(abs(shift[0]), abs(shift[1])) >= .003 - 1e-9)
    return dict(status="visual_center_confirmed" if confirmed and not at_boundary else "visual_center_not_confirmed",
                tested=tested, training_candidates=len(viable), at_xy_search_boundary=at_boundary,
                shift_shelf_m=list(shift), pose_shelf=best.tolist(), scores=scores,
                support_offset_m=nominal_low + shift[2] - deck_z,
                uses_only_depth_cad=True, trajectory_recheck_required=True)


def main():
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    p = argparse.ArgumentParser(description=__doc__)
    for item in ("report", "evidence", "image", "manifest", "out"):
        p.add_argument("--" + item, type=Path, required=True)
    for item in ("report-sha", "evidence-sha", "image-sha", "manifest-sha"):
        p.add_argument("--" + item, required=True)
    p.add_argument("--recenter", action="store_true")
    p.add_argument("--additional-wrist", nargs=2, action="append", metavar=("IMAGE", "SHA256"), default=[])
    a = p.parse_args()
    report = json.loads(checked(a.report, a.report_sha))
    evidence = json.loads(checked(a.evidence, a.evidence_sha))
    receipt = json.loads(checked(a.manifest, a.manifest_sha))
    checked(a.image, a.image_sha)
    trial, = report["trials"]
    if trial["case"] != "CherrySodaCan" or trial["slot"] != [2, 9, 1] or receipt["pose_hypotheses"] != 114:
        p.error("input is not the certified Cherry station")
    matching, = [row for c in receipt["candidates"] for row in [c] if any(
        b["stage"] == "pose_family" for b in c["branches"])]
    asset = Path(report["catalog_source"]["path"])
    shelf_asset = Path(report["published_shelf"]) / "scene/shelf_metal_lateral_gap2.glb"
    checked(asset, CHERRY_ASSET_SHA)
    checked(shelf_asset, SHELF_ASSET_SHA)
    profile = RadialProfile.from_glb(asset)
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    deck = trimesh.load(shelf_asset, force="scene").to_mesh()
    pose = visual_matrix(trial["active_view"]["end_refined_pose"])
    family, _ = observation_family(pose, float(profile.z[-1]), evidence)
    shelf_from_world = np.asarray(trial["shelf_from_world"])
    aim = np.asarray(matching["aim"])
    can_rays, shelf_rays = RayMeshIntersector(mesh), RayMeshIntersector(deck)
    deck_z = float(trial["nominal_box_shelf_m"][0][2]) + .004
    with np.load(a.image, allow_pickle=False) as image:
        primary_eye = (shelf_from_world @ image["wrist_world_from_camera_cv"])[:3, 3]
        result = compare(image, np.asarray(trial["shelf_from_world"]), pose, family, profile,
                         can_rays, shelf_rays, deck_z, aim,
                         recenter=a.recenter)
    if a.additional_wrist:
        recenter = result.get("recenter", {})
        if recenter.get("status") != "visual_center_confirmed":
            p.error("additional views require a fixed validated primary center")
        shift = np.asarray(recenter["shift_shelf_m"])
        moved = np.asarray(recenter["pose_shelf"])
        updated = family.copy()
        updated[:, :3, 3] += shift
        result["additional_wrist_views"] = []
        signatures = {}
        for filename, digest in a.additional_wrist:
            path = Path(filename)
            checked(path, digest)
            with np.load(path, allow_pickle=False) as image:
                eye = (shelf_from_world @ image["wrist_world_from_camera_cv"])[:3, 3]
                view = compare(image, shelf_from_world, moved, updated, profile, can_rays, shelf_rays, deck_z, aim)
            angle = angle_at(aim, primary_eye, eye)
            calibration = view["camera_evidence"]["wrist"]["calibration"]
            independently_calibrated = angle >= 25. and calibration["calibrated"]
            rows = [dict(index=r["index"], scores=r["scores"].get("wrist", {})) for r in view["candidates"]]
            for row in rows:
                i = row["index"]
                flag = signed_exclusion(row["scores"]) if independently_calibrated else 0
                if flag:
                    signatures.setdefault(i, []).append(dict(image_sha256=digest, direction=flag))
                row["signed_exclusion"] = flag
            result["additional_wrist_views"].append(dict(image_sha256=digest, angle_from_primary_deg=angle,
                    evidence=view["camera_evidence"]["wrist"], independently_calibrated=independently_calibrated,
                    hypotheses=rows))
        result["additional_wrist_contradictions"] = signatures
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
