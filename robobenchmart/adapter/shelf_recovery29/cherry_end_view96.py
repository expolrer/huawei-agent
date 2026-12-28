"""Observe the occluded can end and rescreen an end-biased grasp."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from active_view import choose_view, end_depth_support
from dataset_station import capture
from full_shelf_active_view import audit_start, entity_names, guarded_observe, stock_contact_gate
from full_shelf_contact_bump96 import bump, detect_grasp_target
from full_shelf_pose_replay import pick_seeded_surface
from full_shelf_recovery_probe import matrix
from full_shelf_supported_transfer import screen_grasps
from full_shelf_visual_probe import IMPULSES, fixed_view_pairs, points_and_pixels, run, sensor_views
from radial_pose import DepthView, estimate
from recovery import Rejected


def axial_support(points, center, axis, offset=.019):
    projection = (points - center) @ axis
    return int(np.count_nonzero(abs(projection - offset) < .022))


def choose_supported_band(bands, *, opposite=False):
    qualified = [(offset, count) for offset, count in bands if count >= 12]
    if not qualified:
        return None
    reference = qualified[0][0]
    if not opposite:
        return reference
    other_side = [(offset, count) for offset, count in qualified if reference * offset < 0.]
    return max(other_side, key=lambda band: (band[1], abs(band[0])))[0] if other_side else None


def write_workspace_progress(out, report):
    path = out / "deck_workspace_progress.json"
    pending = path.with_suffix(".json.pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def scan(hold, shelf, target, before, settled_obs, nominal, search, model, out, *, planner, quiet_first=False,
         paired_ends=False, roll_screen_mesh=None, paired_planes=False, roll_probe=False, roll_contact_audit=False,
         roll_pad_interior=False, wrist_open_center=False, measured_contact_witness=False, support_jaw_tilt=False,
         support_rise_probe=False, coupled_support_rise=False, end_depth_asset=None, support_wrist_follow=False,
         opposite_support_band=False, support_comparison_angle=None, checked_closure_frames=False,
         acquire_head_views=False, rank_head_views=False, deck_workspace_evidence=None, deck_workspace_home=None,
         deck_workspace_payload_only=False, deck_workspace_upright_slide=False, deck_workspace_upright_detour=False,
         deck_workspace_arm_receipt=None, deck_workspace_arm_resume=None, deck_workspace_physical_slide=False,
         deck_workspace_slide_depth_views=False, deck_workspace_side_grasp_reference=None,
         deck_workspace_side_grasp_width_bracket=False, deck_workspace_stationary_trim=False,
         deck_workspace_stationary_trim_measured_family=False, axial_pusher_screen=False, axial_pusher_front_arc=False,
         axial_pusher_staged_connector=False, axial_pusher_rolled_connector=False, axial_pusher_rolled_clearance=False,
         axial_pusher_clearance_recheck=None, axial_pusher_compare_raw_rrt=False, axial_pusher_dense_connector=False,
         axial_pusher_replay_standoff=False, axial_pusher_visual_retarget=False, axial_pusher_aisle_wrist=False,
         axial_pusher_aisle_global_branch=False, axial_pusher_oblique=False):
    frame = matrix(shelf)
    inverse = np.linalg.inv(frame)
    settled = sensor_views(settled_obs, inverse)
    observed, _, seeds = detect_grasp_target(before, settled, nominal, search, model)
    report = dict(status="no_checked_end_view", observation=observed, attempts=[], closure_commands=0)
    fit = observed.get("catalog_pose")
    if fit is None or seeds is None:
        return report
    axis = np.asarray(fit["upright"])
    center = np.asarray(fit["origin_m"]) + .5 * model.z[-1] * axis
    end_axis = center, axis, float(model.z[-1])
    report["reference_end_support"] = axial_support(seeds, center, axis)
    audit = audit_start(hold.env, planner=planner)
    products = hold.env.actors["products"]
    obstacles = entity_names(shelf) | {name for actor in products.values() for name in entity_names(actor)}
    if audit["planning_contacts"] or stock_contact_gate(audit, obstacles):
        return dict(report, status="end_view_start_in_collision", start_audit=audit)
    if quiet_first:
        standing_arm = hold.joints_now()[4:11]
        anchors = {name: matrix(actor)[:3, 3].copy() for name, actor in products.items()}
        _, quiet = guarded_observe(hold, hold.env, shelf, np.repeat(standing_arm[None], 32, axis=0))
        report["quiet_reference_motion"] = quiet
        if quiet["status"] != "observation_completed":
            return dict(report, status="quiet_reference_guarded_stop")
        cumulative_bound = quiet["stock_max_motion_m"]
        settled_obs = hold.env.get_obs()
        capture(settled_obs, out / "cherry_quiet_reference.npz", include_right_head=True)
        settled = sensor_views(settled_obs, inverse)
        fresh, quiet_pixels, seeds = detect_grasp_target(before, settled, nominal, search, model)
        report["quiet_reference_observation"] = fresh
        quiet_pose = fresh.get("catalog_pose")
        if quiet_pose is None or seeds is None:
            return dict(report, status="quiet_reference_target_not_identified")
        old_center, old_axis = center, axis
        axis = np.asarray(quiet_pose["upright"])
        center = np.asarray(quiet_pose["origin_m"]) + .5 * model.z[-1] * axis
        shift = float(np.linalg.norm(center - old_center))
        angle = float(np.rad2deg(np.arccos(np.clip(axis @ old_axis, -1., 1.))))
        report["quiet_target_change"] = dict(center_m=shift, axis_deg=angle)
        if shift > .0015 or angle > 2.:
            return dict(report, status="quiet_reference_target_changed")
        end_axis = center, axis, float(model.z[-1])
        fit = quiet_pose
        audit = audit_start(hold.env, planner=planner)
        if audit["planning_contacts"] or stock_contact_gate(audit, obstacles):
            return dict(report, status="quiet_end_view_start_in_collision", start_audit=audit)
        camera = frame @ settled["wrist"][3]
        report["reference_end_support"] = axial_support(seeds, center, axis)
    end_paths = {}
    camera = frame @ settled["wrist"][3]
    for side in (1, -1):
        try:
            view = choose_view(hold.env, frame, seeds, camera, planner, side, end_axis=end_axis, max_path_commands=25)
        except Rejected as exc:
            report["attempts"].append(dict(side=side, reason=str(exc)))
            break
        row = {k: v for k, v in view.items() if k != "arm_path"}
        report["attempts"].append(row)
        if view["status"] != "view_path_verified":
            continue
        obs, motion = guarded_observe(hold, hold.env, shelf, view["arm_path"])
        row["motion"] = motion
        if obs is None:
            return dict(report, status="end_view_motion_guarded")
        if quiet_first:
            total = max(float(np.linalg.norm(matrix(actor)[:3, 3] - anchors[name]))
                        for name, actor in products.items())
            row["total_stock_m_since_quiet_entry"] = total
            # The stationary and viewing phases may have different maxima; keep the cumulative guard too.
            cumulative_bound += motion["stock_max_motion_m"]
            row["cumulative_stock_bound_m"] = cumulative_bound
            if max(total, cumulative_bound) > .0015:
                return dict(report, status="end_view_cumulative_stock_motion_guarded")
        filename = f"cherry_end_view_{side:+d}.npz"
        capture(obs, out / filename, include_right_head=True)
        row["capture"] = filename
        row["end_pixel_support"] = end_depth_support(out, frame, filename, end_axis, float(model.radius.max()))
        if motion.get("stock_max_motion_m", 1.) > .0005:
            row["capture_diagnostic_only"] = True
            return dict(report, status="end_view_motion_guarded")
        if paired_ends:
            from paired_cherry_end_fit import verify_fixed_return

            end_paths[side] = out / filename
            returned = sensor_views(hold.env.get_obs(), inverse)
            consistent = verify_fixed_return(settled, returned, quiet_pixels)
            row["returned_target_consistency"] = consistent
            if consistent["status"] != "fixed_return_depth_confirmed":
                return dict(report, status="paired_end_returned_target_not_confirmed")
            camera = frame @ returned["wrist"][3]
            continue
        at_capture = sensor_views(obs, inverse)
        _, fixed, _ = fixed_view_pairs(before, at_capture)
        views = {**fixed, "wrist": at_capture["wrist"]}
        crop = search.copy()
        crop[0, 2] = nominal[0, 2] + .012
        crop[1, 1] = nominal[1, 1] - .007
        try:
            merged, _, _ = points_and_pixels(views, crop)
            points, surface = pick_seeded_surface(merged, seeds)
            row["surface"] = surface
            depth_views = [DepthView.measured(d, k, np.linalg.inv(t)) for d, _, k, t in views.values()]
            origins = [t[:3, 3] for _, _, _, t in views.values()]
            root, current_axis, fitted = estimate(points, model, origins, views=depth_views)
            row["fit"] = fitted
            if current_axis @ axis < .985 or np.linalg.norm(root + .5 * model.z[-1] * current_axis - center) > .004:
                raise Rejected("active view does not preserve the observed can end or center")
            count = axial_support(points, root + .5 * model.z[-1] * current_axis, current_axis)
            row["new_end_support"] = count
            if count < 12:
                raise Rejected("insufficient measured points on the end-biased grasp band")
            returned = sensor_views(hold.env.get_obs(), inverse)
            _, returned_fixed, _ = fixed_view_pairs(before, returned)
            back, _, _ = detect_grasp_target(before, returned_fixed, nominal, search, model)
            returned_fit = back.get("catalog_pose")
            if returned_fit is None:
                raise Rejected("could not verify can identity and pose after returning the arm")
            back_axis = np.asarray(returned_fit["upright"])
            back_center = np.asarray(returned_fit["origin_m"]) + .5 * model.z[-1] * back_axis
            change = float(np.linalg.norm(back_center - (root + .5 * model.z[-1] * current_axis)))
            theta = float(np.rad2deg(np.arccos(np.clip(back_axis @ current_axis, -1., 1.))))
            row["returned_target_consistency"] = dict(center_error_m=change, axis_error_deg=theta)
            if change > .00075 or theta > 1.:
                raise Rejected("can pose does not match the synchronous grasp-view record after the arm returned")
            checked = screen_grasps(hold, shelf, target, fitted, points, nominal, model, planner, diagnose=True,
                                    check_approach=True, approach_mode="deep_pad", recenter=True,
                                    approach_hint=(.019, -1.))
            row["grasp_screen"] = checked
            open_candidates = [i for i, item in enumerate(checked["candidates"]) if item.get("matched_pads")
                               and item.get("approach", {}).get("status") == "open_approach_checked"]
            row["checked_open_candidates"] = open_candidates
            if open_candidates:
                return dict(report, status="end_biased_approach_geometry_checked")
            report["status"] = "end_visible_no_checked_approach"
        except Rejected as exc:
            row["reason"] = str(exc)
            report["status"] = "end_view_captured_not_admitted"
        camera = frame @ sensor_views(hold.env.get_obs(), inverse)["wrist"][3]
    if paired_ends:
        from paired_cherry_end_fit import paired_refit, paired_wrist_body_points

        try:
            fit = paired_refit(fit, model, end_paths, inverse, refine_axis=paired_planes)
        except Rejected as exc:
            return dict(report, status="paired_end_fit_rejected", reason=str(exc))
        report["end_refined_pose"] = fit
        if deck_workspace_arm_receipt is not None:
            write_workspace_progress(out, dict(stage="paired_pose_ready", closure_commands=0, righting_commands=0))
        if axial_pusher_screen:
            from cherry_axial_pusher29 import dense_standoff_route, screen_axial_pusher
            from cherry_supported_workspace import observation_family
            from payload_geometry import visual_matrix
            from shared_exit import SharedExitCheck

            try:
                if np.linalg.norm(deck_workspace_home - np.mean(nominal[:, :2], axis=0)) > .003:
                    raise Rejected("visual home does not match the current slot")
                initial = visual_matrix(fit)
                height = float(model.z[-1])
                family, _ = observation_family(initial, height, deck_workspace_evidence)
                screen = screen_axial_pusher(SharedExitCheck(hold.env, target, frame, planner), initial, family,
                                             height, deck_workspace_home, float(hold.env.control_timestep),
                                             front_arc=axial_pusher_front_arc,
                                             staged_connector=axial_pusher_staged_connector,
                                             rolled_connector=axial_pusher_rolled_connector,
                                             rolled_clearance=axial_pusher_rolled_clearance,
                                             clearance_recheck=axial_pusher_clearance_recheck,
                                             compare_raw_rrt=axial_pusher_compare_raw_rrt,
                                             dense_connector=axial_pusher_dense_connector,
                                             progress=partial(write_workspace_progress, out))
            except Rejected as exc:
                return dict(report, status="axial_pusher_screen_rejected", reason=str(exc))
            if axial_pusher_replay_standoff:
                filename = "cherry_dense_standoff_rgbd.npz"

                def visual_retarget(obs):
                    from cherry_visual_retarget29 import screen_visual_touch

                    capture(obs, out / filename, include_right_head=True)
                    side = 1 if np.asarray(screen["outward"]) @ initial[:3, 2] > 0. else -1

                    def checkpoint(value):
                        screen["visual_touch"] = value
                        write_workspace_progress(out, screen)

                    try:
                        approach = SharedExitCheck(hold.env, target, frame, planner)
                        receipt = screen_visual_touch(approach, initial, family, out / filename, inverse,
                                                      height, float(model.radius.max()), side,
                                                      aisle_wrist=axial_pusher_aisle_wrist,
                                                      aisle_global_branch=axial_pusher_aisle_global_branch,
                                                      oblique=axial_pusher_oblique,
                                                      progress=checkpoint)
                    except Rejected as exc:
                        receipt = dict(status="visual_touch_not_admitted", reason=str(exc), contact_commands=0)
                    checkpoint(receipt)

                try:
                    path = dense_standoff_route(screen)
                    obs, replay = guarded_observe(hold, hold.env, shelf, path,
                                                  at_view=visual_retarget if axial_pusher_visual_retarget else None)
                    if obs is not None:
                        if not axial_pusher_visual_retarget:
                            capture(obs, out / filename, include_right_head=True)
                        replay["capture"] = filename
                except Rejected as exc:
                    replay = dict(status="standoff_replay_not_admitted", reason=str(exc), arm_commands=0)
                screen["standoff_replay"] = replay
                write_workspace_progress(out, screen)
            return dict(report, status=screen["status"], axial_pusher_screen=screen)
        if deck_workspace_arm_resume is not None and not deck_workspace_physical_slide:
            from cherry_supported_workspace import resume_recorded_arm_route
            from payload_geometry import visual_matrix
            from shared_exit import SharedExitCheck

            saved = deck_workspace_arm_receipt
            if (not np.allclose(saved["shelf_from_world"], inverse, atol=1e-7, rtol=0.)
                    or not np.allclose(saved["nominal_box_shelf_m"], nominal, atol=1e-7, rtol=0.)):
                return dict(report, status="deck_workspace_home_mismatch")
            try:
                screen = resume_recorded_arm_route(SharedExitCheck(hold.env, target, frame, planner),
                                                    visual_matrix(fit), model, nominal, roll_screen_mesh,
                                                    deck_workspace_evidence, home=deck_workspace_home,
                                                    recorded=saved["active_view"]["deck_workspace"],
                                                    progress=partial(write_workspace_progress, out),
                                                    **deck_workspace_arm_resume)
            except Rejected as exc:
                return dict(report, status="arm_checkpoint_rejected", reason=str(exc))
            return dict(report, status=screen["status"], arm_route=screen)
        if deck_workspace_payload_only:
            from cherry_supported_workspace import screen_supported_workspace
            from payload_geometry import visual_matrix
            from shared_exit import SharedExitCheck

            if np.linalg.norm(deck_workspace_home - np.mean(nominal[:, :2], axis=0)) > .003:
                return dict(report, status="deck_workspace_home_mismatch")
            try:
                screen = screen_supported_workspace(SharedExitCheck(hold.env, target, frame, planner),
                                                    visual_matrix(fit), model, nominal, roll_screen_mesh,
                                                    deck_workspace_evidence, (), home=deck_workspace_home,
                                                    payload_only=True, progress=partial(write_workspace_progress, out),
                                                    upright_slide=deck_workspace_upright_slide,
                                                    upright_detour=deck_workspace_upright_detour)
            except Rejected as exc:
                return dict(report, status="deck_workspace_rejected", reason=str(exc))
            return dict(report, status=screen["status"], deck_workspace=screen)
        points, offset = seeds, .016
        if paired_planes:
            _, colors, _ = points_and_pixels(before, nominal)
            points, counts = paired_wrist_body_points(fit, model, end_paths, inverse, seeds, colors)
            axis = np.asarray(fit["upright"])
            center = np.asarray(fit["origin_m"]) + .5 * model.z[-1] * axis
            bands = [(candidate, axial_support(points, center, axis, candidate))
                     for candidate in (.016, .013, .010, .007, -.016, -.013, -.010, -.007)]
            report["paired_wrist_body_support"] = dict(wrist_added_before_voxel=counts, total_points=len(points),
                                                       bands=bands)
            offset = choose_supported_band(bands, opposite=opposite_support_band)
            if offset is None:
                return dict(report, status="paired_planes_no_visible_grasp_band")
            report["paired_wrist_body_support"]["chosen_offset_m"] = offset
            report["paired_wrist_body_support"]["opposite_support_band"] = opposite_support_band
        if deck_workspace_side_grasp_reference is not None:
            from cherry_supported_roll29 import measured_axial_family, tracked_package
            from cherry_supported_workspace import checked_arm_route, observation_family, rank_side_grasp_endpoints
            from payload_geometry import visual_matrix
            from shared_exit import SharedExitCheck

            ref = deck_workspace_side_grasp_reference
            saved = deck_workspace_arm_receipt
            initial = visual_matrix(fit)
            family, _ = observation_family(initial, float(model.z[-1]), deck_workspace_evidence)
            try:
                checked_arm_route(saved["active_view"]["deck_workspace"], initial, family, float(model.z[-1]),
                                  deck_workspace_home)
                held = tracked_package(ref["supported_roll_closure_track"], model.z[-1])
                poses = measured_axial_family(held, np.linalg.solve(initial, family), float(model.z[-1]),
                                             ref["supported_roll"]["slide_axial_depth"]["interval_m"])
            except Rejected as exc:
                return dict(report, status="side_grasp_rank_input_rejected", reason=str(exc))
            scores = dict(stage="side_grasp_rank_started", status="no_full_family_grasp_endpoint", bands=[],
                          arm_commands=0, closure_commands=0)
            eligible = dict(bands)
            for band in (.016, -.016, .010):
                if eligible.get(band, 0) < 12:
                    continue
                row = dict(offset_m=band)
                scores["bands"].append(row)
                write_workspace_progress(out, scores)
                screened = screen_grasps(hold, shelf, target, fit, points, nominal, model, planner, diagnose=True,
                                         check_approach=True, approach_mode="deep_pad", recenter=True,
                                         approach_hint=(band, -1.))
                valid = [(i, c) for i, c in enumerate(screened["candidates"]) if c.get("matched_pads")
                         and c.get("approach", {}).get("status") == "open_approach_checked"]
                row["attempted"] = len(screened["candidates"])
                row["vetted_open_candidates"] = len(valid)
                checker = SharedExitCheck(hold.env, target, frame, planner)

                def checkpoint(value):
                    row["measured_width_forecast"] = value
                    write_workspace_progress(out, scores)

                ranked = rank_side_grasp_endpoints(checker, held, poses, ref["measured_jaws_m"], valid,
                                                   progress=checkpoint)
                row["measured_width_forecast"] = ranked
                if deck_workspace_side_grasp_width_bracket:
                    # This is a static aperture comparison, not an executable closure or pressure command.
                    row["hypothetical_width_forecast"] = []
                    unresolved = [(i, c) for i, c in valid if i not in ranked["accepted"]]
                    for inset in (.00015, .00030, .00045, .00060):
                        if not unresolved:
                            break
                        comparison = rank_side_grasp_endpoints(checker, held, poses, ref["measured_jaws_m"],
                                                               unresolved, hypothetical_inset_m=inset)
                        row["hypothetical_width_forecast"].append(comparison)
                        unresolved = [(i, c) for i, c in unresolved if i not in comparison["accepted"]]
                        write_workspace_progress(out, scores)
                row["grasp_screen"] = screened
                if ranked["accepted"]:
                    scores["status"] = ranked["status"]
                write_workspace_progress(out, scores)
            scores["stage"] = "side_grasp_rank_finished"
            write_workspace_progress(out, scores)
            return dict(report, status=scores["status"], side_grasp_ranking=scores)
        checked = screen_grasps(hold, shelf, target, fit, points, nominal, model, planner, diagnose=True,
                                check_approach=True, approach_mode="deep_pad", recenter=True,
                                approach_hint=(offset, -1.), support_jaw_tilt=support_jaw_tilt,
                                jaw_sweep_step_m=.00015 if support_jaw_tilt else None)
        report["grasp_screen"] = checked
        if roll_screen_mesh is not None:
            from cherry_supported_roll29 import pad_interior_margin, screen_end_refined_rolls, select_end_roll_candidate
            from full_shelf_recipe_close96 import run_close
            from payload_geometry import visual_matrix
            from shared_exit import SharedExitCheck

            valid = [(i, row) for i, row in enumerate(checked["candidates"]) if row.get("matched_pads")
                     and len(row.get("bilateral_checks", [])) == 3
                     and row.get("approach", {}).get("status") == "open_approach_checked"]
            if not valid:
                return dict(report, status="paired_end_no_checked_open_approach")
            if deck_workspace_evidence is not None:
                from cherry_supported_workspace import screen_recorded_arm_route, screen_supported_workspace

                def size_key(pair):
                    angle = pair[1]["approach_angle_deg"]
                    order = {-57.: 0, -60.: 1}.get(angle, 2) if deck_workspace_arm_receipt is not None else 0
                    return order, len(pair[1]["approach"]["arm_path_rad"]), pair[0]

                reviewed = sorted(valid if deck_workspace_home is not None else
                                  [(i, item) for i, item in valid if item["approach_angle_deg"] == -60.], key=size_key)
                if not reviewed:
                    return dict(report, status="deck_workspace_grasp_unavailable")
                if deck_workspace_home is not None and np.linalg.norm(deck_workspace_home - np.mean(nominal[:, :2], axis=0)) > .003:
                    return dict(report, status="deck_workspace_home_mismatch")
                try:
                    checker = SharedExitCheck(hold.env, target, frame, planner)
                    if deck_workspace_arm_receipt is not None:
                        saved = deck_workspace_arm_receipt
                        if (not np.allclose(saved["shelf_from_world"], inverse, atol=1e-7, rtol=0.)
                                or not np.allclose(saved["nominal_box_shelf_m"], nominal, atol=1e-7, rtol=0.)):
                            raise Rejected("saved payload route is from a different shelf frame or slot")
                        if deck_workspace_physical_slide:
                            from cherry_supported_workspace import observation_family, recorded_side_probe

                            initial = visual_matrix(fit)
                            family, _ = observation_family(initial, float(model.z[-1]), deck_workspace_evidence)
                            index, grip_arm, jaws, slide = recorded_side_probe(
                                saved["active_view"]["deck_workspace"], deck_workspace_arm_resume["saved"],
                                deck_workspace_arm_resume["receipt_sha"], initial, family, float(model.z[-1]),
                                deck_workspace_home)
                            candidate = dict(reviewed).get(index)
                            if (candidate is None or candidate["approach_angle_deg"] != -57.
                                    or not np.allclose(candidate["approach"]["arm_path_rad"][-1], grip_arm,
                                                       atol=1e-5, rtol=0.)):
                                raise Rejected("the fresh approach does not reproduce the audited -57 degree grasp")
                            recipe = dict(visual_pose_shelf=initial.tolist(),
                                          measured_start_arm_rad=checked["arm_seed_measured_rad"],
                                          measured_start_jaws_m=checked["jaw_seed_measured_m"],
                                          supported_roll_virtual_jaws_m=jaws.tolist(),
                                          min_jaw_command_m=float(np.max(jaws)))
                            if deck_workspace_slide_depth_views:
                                recipe["end_depth_asset"] = end_depth_asset
                            motion = run_close(hold, shelf, target, before, hold.env.get_obs(), nominal, search, model, out,
                                               recipe=recipe, candidate=candidate, planner=planner, slowdown=3,
                                               verify_occluded=True, trace_contacts=True, supported_roll_mesh=roll_screen_mesh,
                                               end_view_reference=(fit, settled, quiet_pixels),
                                               stock_reference=anchors, wrist_open_center=True, measured_contact_witness=True,
                                               side_slide_m=None if deck_workspace_slide_depth_views or deck_workspace_stationary_trim else slide,
                                               slide_pose_offsets=np.linalg.solve(initial, family),
                                               slide_depth_asset=end_depth_asset, slide_depth_views=deck_workspace_slide_depth_views,
                                               acquire_head_views=deck_workspace_slide_depth_views,
                                               rank_head_views=deck_workspace_slide_depth_views,
                                               stationary_trim_only=deck_workspace_stationary_trim,
                                               stationary_trim_measured_family=deck_workspace_stationary_trim_measured_family)
                            return dict(report, status=motion["status"], physical_side_slide=motion,
                                        closure_commands=motion["closure_commands"])
                        screen = screen_recorded_arm_route(checker, visual_matrix(fit), model, nominal,
                                                           roll_screen_mesh, deck_workspace_evidence, reviewed,
                                                           home=deck_workspace_home,
                                                           recorded=saved["active_view"]["deck_workspace"],
                                                           progress=partial(write_workspace_progress, out))
                        return dict(report, status=screen["status"], arm_route=screen)
                    screen = screen_supported_workspace(checker,
                                                        visual_matrix(fit), model, nominal, roll_screen_mesh,
                                                        deck_workspace_evidence,
                                                        reviewed if deck_workspace_home is not None else reviewed[:1],
                                                        home=deck_workspace_home)
                except Rejected as exc:
                    return dict(report, status="deck_workspace_rejected", reason=str(exc))
                return dict(report, status=screen["status"], reviewed_grasp_indices=[i for i, _ in reviewed],
                            deck_workspace=screen)
            try:
                checker = SharedExitCheck(hold.env, target, frame, planner)
                report["supported_roll_screen"] = screen_end_refined_rolls(
                    checker, visual_matrix(fit), model, nominal, roll_screen_mesh, valid, extend=not roll_probe)
            except Rejected as exc:
                return dict(report, status="paired_end_roll_screen_rejected", reason=str(exc))
            if roll_probe and report["supported_roll_screen"]["status"] == "end_refined_roll_prefix_checked":
                try:
                    index, candidate = select_end_roll_candidate(report["supported_roll_screen"], valid,
                                                                 prefer_pad_interior=roll_pad_interior,
                                                                 prefer_support_tilt=support_jaw_tilt,
                                                                 comparison_angle=support_comparison_angle)
                except Rejected as exc:
                    return dict(report, status="no_checked_roll_probe_candidate", reason=str(exc),
                                comparison_angle_deg=support_comparison_angle)
                planned = next(row for row in report["supported_roll_screen"]["candidates"]
                               if row["candidate_index"] == index)
                recipe = dict(visual_pose_shelf=visual_matrix(fit).tolist(),
                              measured_start_arm_rad=checked["arm_seed_measured_rad"],
                              measured_start_jaws_m=checked["jaw_seed_measured_m"],
                              supported_roll_virtual_jaws_m=planned["common_closure"]["chosen_jaws_m"])
                if support_jaw_tilt or support_comparison_angle is not None:
                    # Hold the comparison to the original -57 degree closure command.
                    recipe["min_jaw_command_m"] = .031946919941729025
                if end_depth_asset is not None:
                    recipe["end_depth_asset"] = end_depth_asset
                report["roll_probe_candidate_index"] = index
                report["roll_probe_candidate_angle_deg"] = candidate["approach_angle_deg"]
                report["roll_probe_candidate_pad_margin_m"] = pad_interior_margin(candidate)
                motion = run_close(hold, shelf, target, before, hold.env.get_obs(), nominal, search, model, out,
                                   recipe=recipe, candidate=candidate, planner=planner, slowdown=3,
                                   verify_occluded=True, trace_contacts=True, balance_jaw=True,
                                   supported_roll_mesh=roll_screen_mesh, end_view_reference=(fit, settled, quiet_pixels),
                                   stock_reference=anchors, audit_roll_contacts=roll_contact_audit,
                                   wrist_open_center=wrist_open_center, measured_contact_witness=measured_contact_witness,
                                   support_rise_probe=support_rise_probe, coupled_support_rise=coupled_support_rise,
                                   support_wrist_follow=support_wrist_follow, checked_closure_frames=checked_closure_frames,
                                   acquire_head_views=acquire_head_views, rank_head_views=rank_head_views)
                return dict(report, status=motion["status"], roll_probe_result=motion,
                            closure_commands=motion["closure_commands"])
            return dict(report, status=report["supported_roll_screen"]["status"])
        return dict(report, status="paired_end_pose_with_dry_grasp_screen")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--quiet-first", action="store_true")
    p.add_argument("--paired-ends", action="store_true")
    p.add_argument("--roll-screen", action="store_true")
    p.add_argument("--paired-planes", action="store_true")
    p.add_argument("--roll-probe", action="store_true")
    p.add_argument("--roll-contact-audit", action="store_true")
    p.add_argument("--roll-pad-interior", action="store_true")
    p.add_argument("--wrist-open-center", action="store_true")
    p.add_argument("--measured-contact-witness", action="store_true")
    p.add_argument("--support-jaw-tilt", action="store_true")
    p.add_argument("--support-rise-probe", action="store_true")
    p.add_argument("--coupled-support-rise", action="store_true")
    p.add_argument("--live-end-depth-guard", action="store_true")
    p.add_argument("--support-wrist-follow", action="store_true")
    p.add_argument("--opposite-support-band", action="store_true")
    p.add_argument("--support-comparison-angle", type=float, choices=(-60.,))
    p.add_argument("--checked-closure-frames", action="store_true")
    p.add_argument("--acquire-head-views", action="store_true")
    p.add_argument("--rank-head-views", action="store_true")
    p.add_argument("--deck-workspace-evidence", type=Path)
    p.add_argument("--deck-workspace-evidence-sha256")
    p.add_argument("--deck-workspace-home", type=Path)
    p.add_argument("--deck-workspace-home-sha256")
    p.add_argument("--deck-workspace-payload-only", action="store_true")
    p.add_argument("--deck-workspace-arm-receipt", type=Path)
    p.add_argument("--deck-workspace-arm-receipt-sha256")
    p.add_argument("--deck-workspace-arm-checkpoint", type=Path)
    p.add_argument("--deck-workspace-arm-checkpoint-sha256")
    p.add_argument("--deck-workspace-arm-batch", type=int, default=40)
    p.add_argument("--deck-workspace-arm-retry-support-ik", action="store_true")
    p.add_argument("--deck-workspace-arm-release-preview", action="store_true")
    p.add_argument("--deck-workspace-arm-outward-detour-mm", type=int, choices=(1, 2, 3))
    p.add_argument("--deck-workspace-arm-side-clearance-mm", type=int, choices=(30, 40, 45, 50))
    p.add_argument("--deck-workspace-arm-late-side-inset-mm", type=int, choices=(-12, -8, -4, 4, 8, 12))
    p.add_argument("--deck-workspace-arm-local-ik", action="store_true")
    p.add_argument("--deck-workspace-arm-pose-feasibility", action="store_true")
    p.add_argument("--deck-workspace-physical-slide", action="store_true")
    p.add_argument("--deck-workspace-slide-depth-views", action="store_true")
    p.add_argument("--deck-workspace-stationary-trim", action="store_true")
    p.add_argument("--deck-workspace-stationary-trim-measured-family", action="store_true")
    p.add_argument("--axial-pusher-screen", action="store_true")
    p.add_argument("--axial-pusher-front-arc", action="store_true")
    p.add_argument("--axial-pusher-staged-connector", action="store_true")
    p.add_argument("--axial-pusher-rolled-connector", action="store_true")
    p.add_argument("--axial-pusher-rolled-clearance", action="store_true")
    p.add_argument("--axial-pusher-clearance-recheck", type=int, choices=range(4))
    p.add_argument("--axial-pusher-compare-raw-rrt", action="store_true")
    p.add_argument("--axial-pusher-dense-connector", action="store_true")
    p.add_argument("--axial-pusher-replay-standoff", action="store_true")
    p.add_argument("--axial-pusher-visual-retarget", action="store_true")
    p.add_argument("--axial-pusher-aisle-wrist", action="store_true")
    p.add_argument("--axial-pusher-aisle-global-branch", action="store_true")
    p.add_argument("--axial-pusher-oblique", action="store_true")
    p.add_argument("--deck-workspace-side-grasp-reference", type=Path)
    p.add_argument("--deck-workspace-side-grasp-reference-sha256")
    p.add_argument("--deck-workspace-side-grasp-width-bracket", action="store_true")
    upright_mode = p.add_mutually_exclusive_group()
    upright_mode.add_argument("--deck-workspace-upright-slide", action="store_true")
    upright_mode.add_argument("--deck-workspace-upright-detour", action="store_true")
    a = p.parse_args()
    if a.deck_workspace_slide_depth_views and not a.deck_workspace_physical_slide:
        p.error("slide depth views require the certified physical slide grasp, with lateral movement disabled")
    if a.deck_workspace_stationary_trim and (not a.deck_workspace_physical_slide or a.deck_workspace_slide_depth_views):
        p.error("stationary trim requires the certified grasp and excludes head or lateral motion")
    if a.deck_workspace_stationary_trim_measured_family and not a.deck_workspace_stationary_trim:
        p.error("stationary trim measured family requires the stationary probe mode")
    if a.deck_workspace_side_grasp_width_bracket and a.deck_workspace_side_grasp_reference is None:
        p.error("hypothetical aperture checks require a measured grasp reference")
    if a.paired_ends and not a.quiet_first:
        p.error("paired ends require the newly measured quiet reference")
    if a.roll_screen and not a.paired_ends:
        p.error("supported roll screening requires fresh paired ends")
    if a.paired_planes and not a.paired_ends:
        p.error("axis refinement requires independent end planes")
    if a.roll_probe and not (a.roll_screen and a.paired_planes):
        p.error("physical roll probe requires a fresh paired plane fit and supported geometry")
    if a.roll_contact_audit and not a.roll_probe:
        p.error("contact audit requires the checked physical approach and stops after closure")
    if a.roll_pad_interior and not a.roll_probe:
        p.error("pad margin selection requires the physical roll probe")
    if a.wrist_open_center and not a.roll_probe:
        p.error("wrist open centering requires the guarded physical recipe")
    if a.measured_contact_witness and (not a.wrist_open_center or a.roll_contact_audit):
        p.error("measured contact witness requires the physical centered first roll")
    if a.support_jaw_tilt and not a.measured_contact_witness:
        p.error("support jaw tilt comparison requires the same guarded roll recipe")
    if a.support_rise_probe and (not a.measured_contact_witness or a.support_jaw_tilt or a.roll_pad_interior):
        p.error("support rise isolates vertical motion with the original measured grasp")
    if a.coupled_support_rise and not a.support_rise_probe:
        p.error("coupled support rise requires the small guarded rise probe")
    if a.live_end_depth_guard and not a.coupled_support_rise:
        p.error("the end depth guard is restricted to the coupled support comparison")
    if a.support_wrist_follow and not a.live_end_depth_guard:
        p.error("wrist follow requires the guarded coupled rise and live depth bounds")
    if a.opposite_support_band and not (a.paired_planes and a.roll_probe and a.live_end_depth_guard):
        p.error("opposite support band requires the same paired views and guarded rise checks")
    if a.support_comparison_angle is not None and (not a.support_wrist_follow or a.opposite_support_band):
        p.error("comparison angle requires wrist follow with the original grasp band")
    if a.checked_closure_frames and a.support_comparison_angle is None:
        p.error("checked closure frames require the fixed alternate-wrist comparison")
    if a.acquire_head_views and (a.support_comparison_angle is None or a.checked_closure_frames):
        p.error("head acquisition is a measurement-only run with the fixed alternate wrist")
    if a.rank_head_views and not a.acquire_head_views:
        p.error("ranking is only used for the measurement-only head acquisition")
    root, stations = a.root.resolve(strict=True), a.aligned_stations.resolve(strict=True)
    deck_evidence = None
    deck_home = None
    if a.deck_workspace_evidence is not None:
        path = a.deck_workspace_evidence.resolve(strict=True)
        if (a.roll_probe or not a.roll_screen or not a.paired_planes or not a.deck_workspace_evidence_sha256
                or not path.is_relative_to(root / "audits/recovery_v02")):
            p.error("deck workspace requires fresh paired views and checksum-verified evidence, with no roll execution")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != a.deck_workspace_evidence_sha256:
            p.error("deck workspace evidence checksum mismatch")
        deck_evidence = json.loads(blob)
    if a.deck_workspace_home is not None:
        path = a.deck_workspace_home.resolve(strict=True)
        blob = path.read_bytes()
        if (deck_evidence is None or not path.is_relative_to(root / "audits/recovery_v02")
                or hashlib.sha256(blob).hexdigest() != a.deck_workspace_home_sha256):
            p.error("late home correction requires a checksum-verified RGB-D home receipt in the project")
        home = json.loads(blob)["upright_visual_home"]
        deck_home = np.asarray(home["center_slot_m"], dtype=float)[:2]
        if not np.isfinite(deck_home).all() or not home["tilt_within_prior"] or home["holdout_p90_m"] > .0015:
            p.error("the original standing RGB-D fit is not qualified")
    if a.deck_workspace_payload_only and (deck_home is None or not a.paired_ends or not a.quiet_first):
        p.error("payload-only screening requires an observed home and fresh paired end views")
    if a.axial_pusher_screen and (deck_home is None or a.deck_workspace_payload_only
                                 or a.deck_workspace_arm_receipt is not None or a.deck_workspace_physical_slide):
        p.error("geometry-only axial pusher requires qualified paired views and the recorded slot home")
    if a.axial_pusher_front_arc and not a.axial_pusher_screen:
        p.error("front arc is a geometry-only axial pusher comparison")
    if a.axial_pusher_staged_connector and not a.axial_pusher_front_arc:
        p.error("staged connector is limited to the two measured front-arc stand-offs")
    if a.axial_pusher_rolled_connector and (not a.axial_pusher_front_arc or a.axial_pusher_staged_connector):
        p.error("rolled connector requires the front arc and its own connector comparison")
    if a.axial_pusher_rolled_clearance and not a.axial_pusher_rolled_connector:
        p.error("rolled clearance is limited to the measured wrist-roll contact comparison")
    if a.axial_pusher_clearance_recheck is not None and not a.axial_pusher_rolled_clearance:
        p.error("clearance recheck requires a reviewed right-finger clearance stand-off")
    if a.axial_pusher_compare_raw_rrt and a.axial_pusher_clearance_recheck is None:
        p.error("raw planning comparison requires one reviewed clearance stand-off")
    if a.axial_pusher_dense_connector and (a.axial_pusher_clearance_recheck is None or a.axial_pusher_compare_raw_rrt):
        p.error("edge-checked search requires one reviewed clearance stand-off and its own comparison")
    if a.axial_pusher_replay_standoff and not a.axial_pusher_dense_connector:
        p.error("stand-off replay requires dense verification in the current simulation")
    if a.axial_pusher_visual_retarget and not a.axial_pusher_replay_standoff:
        p.error("visual retarget must run at a freshly verified stand-off")
    if a.axial_pusher_aisle_wrist and not a.axial_pusher_visual_retarget:
        p.error("aisle wrist rotation requires the live wrist plane retarget")
    if a.axial_pusher_aisle_global_branch and not a.axial_pusher_aisle_wrist:
        p.error("alternate branch planning requires the measured aisle wrist targets")
    if a.axial_pusher_oblique and (not a.axial_pusher_aisle_wrist or a.axial_pusher_aisle_global_branch):
        p.error("oblique contact-first search requires its own measured aisle wrist comparison")
    if (a.deck_workspace_upright_slide or a.deck_workspace_upright_detour) and not a.deck_workspace_payload_only:
        p.error("upright translation is a payload-only comparison")
    profile = "cherry_pivot_threshold"
    shelf = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    deck_arm_receipt = None
    deck_arm_resume = None
    side_grasp_reference = None
    station_sha = hashlib.sha256(stations.read_bytes()).hexdigest()
    if a.deck_workspace_arm_receipt is not None:
        path = a.deck_workspace_arm_receipt.resolve(strict=True)
        if (deck_home is None or a.deck_workspace_payload_only or not a.quiet_first or not a.paired_ends
                or path.name != "full_shelf_visual_readback.json"
                or not path.is_relative_to(root / "audits/recovery_v02")):
            p.error("recorded arm screening requires an observed home and a committed payload report")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != a.deck_workspace_arm_receipt_sha256:
            p.error("saved payload report checksum mismatch")
        saved = json.loads(blob)
        trials = saved.get("trials", [])
        if (saved.get("published_shelf") != str(shelf.resolve()) or saved.get("aligned_stations_sha256") != station_sha
                or len(trials) != 1 or trials[0].get("slot") != [2, 9, 1]
                or "deck_workspace" not in trials[0].get("active_view", {})):
            p.error("saved payload route does not match the published shelf, calibration and Cherry slot")
        deck_arm_receipt = trials[0]
    if a.deck_workspace_arm_checkpoint is not None:
        path = a.deck_workspace_arm_checkpoint.resolve(strict=True)
        if (deck_arm_receipt is None or not path.is_relative_to(root / "audits/recovery_v02")
                or path.name != "deck_workspace_progress.json" or not 1 <= a.deck_workspace_arm_batch <= 96
                or (a.deck_workspace_arm_release_preview and a.deck_workspace_arm_retry_support_ik)
                or (a.deck_workspace_physical_slide and (a.deck_workspace_arm_release_preview or a.roll_probe))
                or (a.deck_workspace_arm_pose_feasibility and not a.deck_workspace_arm_local_ik)
                or (a.deck_workspace_arm_late_side_inset_mm is not None and a.deck_workspace_arm_side_clearance_mm is None)
                or (a.deck_workspace_arm_side_clearance_mm is not None and a.deck_workspace_arm_outward_detour_mm is None)):
            p.error("arm continuation requires a committed same-project progress file and a bounded batch")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != a.deck_workspace_arm_checkpoint_sha256:
            p.error("arm checkpoint checksum mismatch")
        deck_arm_resume = dict(saved=json.loads(blob), receipt_sha=a.deck_workspace_arm_receipt_sha256,
                               batch=a.deck_workspace_arm_batch, retry_support_ik=a.deck_workspace_arm_retry_support_ik,
                               release_preview_only=a.deck_workspace_arm_release_preview,
                               outward_detour_m=a.deck_workspace_arm_outward_detour_mm / 1000.
                               if a.deck_workspace_arm_outward_detour_mm is not None else None,
                               side_clearance_m=a.deck_workspace_arm_side_clearance_mm / 1000.
                               if a.deck_workspace_arm_side_clearance_mm is not None else None,
                               late_side_inset_m=a.deck_workspace_arm_late_side_inset_mm / 1000.
                               if a.deck_workspace_arm_late_side_inset_mm is not None else None,
                               local_ik=a.deck_workspace_arm_local_ik,
                               pose_feasibility=a.deck_workspace_arm_pose_feasibility)
    elif (a.deck_workspace_arm_retry_support_ik or a.deck_workspace_arm_release_preview
          or a.deck_workspace_arm_outward_detour_mm or a.deck_workspace_arm_side_clearance_mm
          or a.deck_workspace_arm_local_ik or a.deck_workspace_arm_late_side_inset_mm or a.deck_workspace_arm_pose_feasibility
          or a.deck_workspace_physical_slide):
        p.error("support IK retry, release preview and outward detour each require an arm checkpoint")
    if a.deck_workspace_side_grasp_reference is not None:
        path = a.deck_workspace_side_grasp_reference.resolve(strict=True)
        if (deck_arm_receipt is None or deck_arm_resume is not None or a.deck_workspace_physical_slide
                or not path.is_relative_to(root / "audits/recovery_v02") or path.name != "full_shelf_visual_readback.json"):
            p.error("side grasp ranking requires the committed same-project grasp and payload reports")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != a.deck_workspace_side_grasp_reference_sha256:
            p.error("measured grasp reference checksum mismatch")
        prior = json.loads(blob)
        trials = prior.get("trials", [])
        if (prior.get("published_shelf") != str(shelf.resolve()) or prior.get("aligned_stations_sha256") != station_sha
                or len(trials) != 1 or trials[0].get("slot") != [2, 9, 1]):
            p.error("measured grasp reference must use the same shelf, stations and item slot")
        side_grasp_reference = trials[0]["active_view"].get("physical_side_slide", {})
        depth = side_grasp_reference.get("supported_roll", {}).get("slide_axial_depth", {})
        if side_grasp_reference.get("held_tail") != [True] * 8 or depth.get("status") != "live_depth_samples":
            p.error("ranking requires verified bilateral load and a qualified axial depth interval")
    IMPULSES[profile] = 0., 0.
    run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
        a.out.resolve(), "cuda:0", "CherrySodaCan", True, selected_impulse=profile,
        scan=partial(scan, planner=root / "recovery_full_shelf.Je35cnRJ/frozen_fixture/frame_consistent_planner.py",
                     quiet_first=a.quiet_first, paired_ends=a.paired_ends,
                     paired_planes=a.paired_planes, roll_probe=a.roll_probe, roll_contact_audit=a.roll_contact_audit,
                     roll_pad_interior=a.roll_pad_interior,
                     wrist_open_center=a.wrist_open_center,
                     measured_contact_witness=a.measured_contact_witness,
                     support_jaw_tilt=a.support_jaw_tilt,
                     support_rise_probe=a.support_rise_probe,
                     coupled_support_rise=a.coupled_support_rise,
                     support_wrist_follow=a.support_wrist_follow,
                     opposite_support_band=a.opposite_support_band,
                     support_comparison_angle=a.support_comparison_angle,
                     checked_closure_frames=a.checked_closure_frames,
                     acquire_head_views=a.acquire_head_views,
                     rank_head_views=a.rank_head_views,
                     deck_workspace_evidence=deck_evidence,
                     deck_workspace_home=deck_home,
                     deck_workspace_payload_only=a.deck_workspace_payload_only,
                     deck_workspace_upright_slide=a.deck_workspace_upright_slide,
                     deck_workspace_upright_detour=a.deck_workspace_upright_detour,
                     deck_workspace_arm_receipt=deck_arm_receipt,
                     deck_workspace_arm_resume=deck_arm_resume,
                     deck_workspace_physical_slide=a.deck_workspace_physical_slide,
                     deck_workspace_slide_depth_views=a.deck_workspace_slide_depth_views,
                     deck_workspace_side_grasp_reference=side_grasp_reference,
                     deck_workspace_side_grasp_width_bracket=a.deck_workspace_side_grasp_width_bracket,
                     deck_workspace_stationary_trim=a.deck_workspace_stationary_trim,
                     deck_workspace_stationary_trim_measured_family=a.deck_workspace_stationary_trim_measured_family,
                     axial_pusher_screen=a.axial_pusher_screen,
                     axial_pusher_front_arc=a.axial_pusher_front_arc,
                     axial_pusher_staged_connector=a.axial_pusher_staged_connector,
                     axial_pusher_rolled_connector=a.axial_pusher_rolled_connector,
                     axial_pusher_rolled_clearance=a.axial_pusher_rolled_clearance,
                     axial_pusher_clearance_recheck=a.axial_pusher_clearance_recheck,
                     axial_pusher_compare_raw_rrt=a.axial_pusher_compare_raw_rrt,
                     axial_pusher_dense_connector=a.axial_pusher_dense_connector,
                     axial_pusher_replay_standoff=a.axial_pusher_replay_standoff,
                     axial_pusher_visual_retarget=a.axial_pusher_visual_retarget,
                     axial_pusher_aisle_wrist=a.axial_pusher_aisle_wrist,
                     axial_pusher_aisle_global_branch=a.axial_pusher_aisle_global_branch,
                     axial_pusher_oblique=a.axial_pusher_oblique,
                     end_depth_asset=root / "shelf_recovery_assets_v01/shelf/scene/bottles/CherrySodaCan.glb"
                     if a.live_end_depth_guard or a.deck_workspace_physical_slide else None,
                     roll_screen_mesh=shelf / "scene/shelf_metal_lateral_gap2.glb" if a.roll_screen else None),
        published_shelf=shelf, aligned_stations=(stations, station_sha),
        disturbance=partial(bump, speed_budget=None))
