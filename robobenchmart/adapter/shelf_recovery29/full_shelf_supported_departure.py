"""Try a guarded unloading prefix after supported righting, then refit RGB-D."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from dataset_station import capture
from full_shelf_active_view import audit_start, entity_names, stock_contact_gate
from full_shelf_contact_release import execute_departure, plan_departure, planner_contacts, sweep_departure
from full_shelf_recovery_probe import matrix
from full_shelf_supported_pivot import test_pivot
from full_shelf_supported_transfer import screen_grasps
from full_shelf_visual_probe import detect, run, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shared_exit import SharedExitCheck


def front_support_margin(mesh_file, deck_height, fit):
    import trimesh

    mesh = trimesh.load(mesh_file, force="scene").to_mesh()
    triangles = mesh.triangles
    deck = ((np.abs(triangles.mean(axis=1)[:, 2] - deck_height) < .003)
            & (mesh.face_normals[:, 2] > .99) & (mesh.area_faces > .10))
    if np.count_nonzero(deck) < 2:
        raise Rejected("published shelf has no verified flat support plane at the target row")
    low = triangles[deck, :, :2].min(axis=(0, 1))
    high = triangles[deck, :, :2].max(axis=(0, 1))
    if not np.isclose(np.sum(mesh.area_faces[deck]), np.prod(high - low), rtol=.005):
        raise Rejected("support face is not the reviewed rectangular deck")
    x, y, _ = fit["origin_m"]
    if not low[0] < x < high[0]:
        raise Rejected("RGB-D center outside the support plane laterally")
    return dict(deck_front_y_m=float(low[1]), base_y_m=float(y),
                inward_margin_m=float(y - low[1]), minimum_inward_margin_m=.002)


def visual_departure_check(hold, frame, target, fit, path, planner):
    checker = SharedExitCheck(hold.env, target, frame, planner)
    expected = tuple(sorted((checker.label, "gripper_link")))
    report = []
    start = checker.start[checker.indices]
    previous = np.vstack((start, path[:-1]))
    samples = np.stack(((previous + path) / 2., path), axis=1).reshape(-1, 7)
    for shift in (0, 1, -1):
        pose = visual_matrix(fit)
        pose[0, 3] += shift * .001
        checker.place(pose, checker.start)
        state = planner_contacts(checker.world)
        history = []
        for command in samples:
            checker.world.set_qpos_all(command)
            history.append(planner_contacts(checker.world))
        ok, reason = sweep_departure(state, history, expected)
        report.append(dict(shift_mm=shift, passed=ok, reason=reason,
                           initial=[dict(pair=pair, depth_m=depth) for pair, depth in state.items()],
                           probes=len(history)))
        if not ok:
            break
    return report


def probe(hold, shelf, target, before, settled, nominal, search, model, out, *, planner,
          precise_righting=False, upright_motion=False, frontward=False, deck_mesh=None,
          shoulder_preview=False, wrist_preview=False):
    result = dict(status="righting_did_not_reach_departure_window", independent_standing=False,
                  closure_commands=0)
    result["righting"] = test_pivot(
        hold, shelf, target, before, settled, nominal, search, model, out,
        planner=planner, execute=True, max_corrections=14 if precise_righting else 9,
        align_foot=True, precise_righting=precise_righting)
    ready = ("visual_upright_candidate_requires_supported_release" if precise_righting
             else "no_fresh_visual_advance")
    if result["righting"]["status"] != ready:
        return result
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    obs = hold.env.get_obs()
    if precise_righting:
        from full_shelf_temporal_track import observe_with_prior

        last_known = result["righting"]["steps"][-1]["observation"]["catalog_pose"]
        change, _, points = observe_with_prior(before, sensor_views(obs, inverse), nominal, search, model, last_known)
    else:
        change, _, points = detect(before, sensor_views(obs, inverse), nominal, search, model)
    camera_fit = change.get("catalog_pose")
    if not camera_fit:
        return dict(result, status="no_departure_visual_pose", observation=change)
    if deck_mesh is not None:
        try:
            margin = front_support_margin(deck_mesh, nominal[0, 2] + .004, camera_fit)
        except Rejected as exc:
            return dict(result, status="support_plane_unverified", reason=str(exc))
        result["support_plane"] = margin
        if margin["inward_margin_m"] < margin["minimum_inward_margin_m"]:
            if shoulder_preview or wrist_preview:
                result["wrist_screen" if wrist_preview else "shoulder_screen"] = screen_grasps(
                    hold, shelf, target, camera_fit, points, nominal, model, planner,
                    diagnose=True, check_approach=True, approach_mode="wrist" if wrist_preview else "shoulder")
            return dict(result, status="return_inside_deck_required", release_commands=0)
    products = hold.env.actors["products"]
    obstacles = entity_names(shelf) | {name for actor in products.values() for name in entity_names(actor)}
    contacts = stock_contact_gate(audit_start(hold.env, planner=planner), obstacles)
    if (len(contacts) != 1 or "gripper_link" not in contacts[0]["pair"]
            or not entity_names(target).intersection(contacts[0]["pair"])):
        return dict(result, status="no_known_single_palm_support", initial_contacts=contacts)
    result.update(status="no_verified_departure", initial_contacts=contacts, candidates=[])
    for span in (.002, .004, .006):
        row = dict(span_m=span)
        result["candidates"].append(row)
        try:
            plan = plan_departure(hold.env, shelf, target, points, planner, spans=(span,), frontward=frontward)
            row["plan"] = plan
            if plan["status"] != "departure_path_checked":
                continue
            path = np.asarray(plan["arm_path"])
            row["depth_hypotheses"] = visual_departure_check(hold, frame, target, camera_fit, path, planner)
            if not all(h["passed"] for h in row["depth_hypotheses"]):
                continue
        except Rejected as exc:
            row["reason"] = str(exc)
            continue
        measured = execute_departure(hold, shelf, target, path, upright_motion=upright_motion)
        after = hold.env.get_obs()
        capture(after, out / "after_supported_departure.npz", include_right_head=True)
        if precise_righting:
            fresh, _, points = observe_with_prior(before, sensor_views(after, inverse), nominal, search,
                                                 model, camera_fit)
        else:
            fresh, _, points = detect(before, sensor_views(after, inverse), nominal, search, model)
        result.update(status=measured["status"], departure=measured, fresh_observation=fresh)
        result["independent_standing"] = measured.get("independent_standing", False)
        if measured["status"] == "contact_released_and_stock_stable" and "catalog_pose" in fresh:
            result["regrasp"] = screen_grasps(
                hold, shelf, target, fresh["catalog_pose"], points, nominal, model, planner, check_approach=True)
        return result
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "calibration", "out", "planner", "published-shelf", "aligned-stations"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--aligned-stations-sha256", required=True)
    parser.add_argument("--precise-righting", action="store_true")
    parser.add_argument("--upright-motion", action="store_true")
    parser.add_argument("--frontward", action="store_true")
    parser.add_argument("--require-deck-margin", action="store_true")
    parser.add_argument("--shoulder-preview", action="store_true")
    parser.add_argument("--wrist-preview", action="store_true")
    args = parser.parse_args()
    run(args.assets.resolve(strict=True), args.calibration.resolve(strict=True), args.out.resolve(),
        "cuda:0", "GenericRedWineBottle", True, "nudge",
        scan=partial(probe, planner=args.planner.resolve(strict=True), precise_righting=args.precise_righting,
                     upright_motion=args.upright_motion, frontward=args.frontward,
                     shoulder_preview=args.shoulder_preview, wrist_preview=args.wrist_preview,
                     deck_mesh=(args.published_shelf / "scene/shelf_metal_lateral_gap2.glb").resolve(strict=True)
                     if args.require_deck_margin else None),
        published_shelf=args.published_shelf,
        aligned_stations=(args.aligned_stations.resolve(strict=True), args.aligned_stations_sha256))
