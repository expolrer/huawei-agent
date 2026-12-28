"""Use the verified station to test a short bottle after a physical shoulder impulse."""

import argparse
import hashlib
from functools import partial
import importlib
import json
from pathlib import Path

import numpy as np

from bottle_inboard_recovery import disturb, try_recovery
from dataset_station import as_array
from depth_target_component import extend_lateral_bounds, refit
from full_shelf_active_view import entity_names
from full_shelf_contact_bump96 import dry_grasp
from full_shelf_contact_release import scene_contacts
from full_shelf_recipe_close96 import run_close
from full_shelf_recovery_probe import PREVIEWS, checked, matrix
from full_shelf_visual_probe import IMPULSES, detect, fixed_view_pairs, run, score_pixels, sensor_views
from payload_geometry import visual_matrix
from recovery import Rejected
from shelf_arm_frames import cell_from_verified_shelf


STATION96 = "f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878"
STATION29 = "4bef99886be2139fe8dbe443a95de5589760b7403783f66fe59ce13ad9e46df9"


WATER_ENTRY_SHA = {
    "29": "4c7e1ca450fe84e1b4c9e52dcfb718ec1a5e8b40bb98f91ccb02204faed3e8be",
    "96": "887274bd324f61973cb8ecb7351b22f57cfcc1fd62873b9a17d0121bd244aa61",
}


def gap_retreat_continuous(motion):
    """Require every five-tick command from lift through the seven screened legs."""
    legs = motion["retreat"]
    if [leg["leg"] for leg in legs] != list(range(1,8)):
        return False
    tick = motion["lift_last_substep"]["substep"]
    clear = motion["lift_last_substep"]["continuous_clear_substeps"]
    if clear < 40:
        return False
    for leg, count in zip(legs, (112,112,72,112,72,72,72)):
        if not len(leg["trace"]) == leg["commands"] == count:
            return False
        for step in leg["trace"]:
            tick += 5
            clear += 5
            m = step["motion"]
            if (m["touching_deck"] or m["substep"] != tick or m["continuous_clear_substeps"] != clear
                    or not 0 <= m["slip_m"] <= .003 or not 0 <= m["tilt_change_deg"] <= 3.
                    or any(not step[k]["passes_grasp_check"] or not .35 <= step[k]["force_n"] <= 50.
                           for k in ("left", "right"))):
                return False
    return True


def verified_water_entry(document, station, source_digest):
    trial, = document["trials"]
    active = trial["active_view"]
    replay = active["open_replay"]
    if (document["aligned_stations_sha256"] != station or document["loaded_product_actors"] != 108
            or trial["case"] != "MineralWater" or trial["slot"] != [2, 6, 1]
            or active["source_sha256"] != source_digest or active["screen"]["status"] != "dry_water_exit_checked"
            or replay["status"] != "open_approach_and_pad_geometry_verified"
            or replay["approach_commands"] != 532 or replay["closure_commands"] != 0
            or not replay["continuous_water"] or replay["open_speed_divisor"] != 4
            or len(replay["preclose_pad_geometry"]) != 3
            or [(v["offset_mm"], v["status"]) for v in replay["reviewed_open_pad_sweep"]]
            != [(i, "bilateral_pads") for i in (0, 1, -1)]
            or [v["command"] for v in replay["visual_checkpoints"]
                if v["status"] == "visible_target_pose_confirmed"] != [251, 366]
            or replay["fixed_height_witness"]["status"] != "water_height_confirmed"
            or replay.get("target_motion_stop") or replay.get("shelf_arm_stop")):
        raise ValueError("water closure requires a matching full-shelf entry and bilateral proof")
    return replay


def compare_water_pads(previous, live):
    def jaws(rows):
        return np.asarray([row["jaws_m"] for row in rows], dtype=float)
    old, new = jaws(previous), jaws(live)
    if old.shape != (3, 2) or new.shape != (3, 2) or not np.allclose(old, new, atol=.00015, rtol=0):
        raise Rejected("fresh water pad positions differ from the reviewed sweep")
    return float(np.max(abs(old - new)))


CASE = "YogurtDrinkBottle"
FANTA_CASE = "FantaSaborNaranja2L"
PILOT_ITEMS = (CASE, FANTA_CASE, "AmberLagerBottle", "KombuchaBottle", "CoconutWaterPET", "AppleJuicePET",
               "OrangeJuicePET", "LemonTeaPET", "MineralWater", "BlackCoffeeCan")
LANDING_SOURCE_SHA256 = {
    "253f56d4d5d022b89d8580a86545bdaaacf4af011c5674c9886bc96190fb98ae":
        "3c68bfd50bf41fff8719e5fdc21ad808fc57172ef7b09b8e7e25816e0a14a3d0",
    "1311dfd21a8de8fefd19d08113a4703c02446772cb2a21fb78e50fe519d4b2a0":
        "7b61f98ba6eed1ae75132b388402d05373ab6b44e6253083dac72fe98a041a64",
}


def load_lateral_entry_receipt(document, sha256):
    trial, = document["trials"]
    active = trial["active_view"]
    raw, = trial["imposed_disturbance"]
    impulse = np.asarray(raw["impulse_shelf_ns"], dtype=float)
    if (document["aligned_stations_sha256"] != STATION96 or document.get("loaded_product_actors") != 108
            or trial["case"] != CASE or trial["slot"] != [4, 12, 1]
            or trial["impulse"] != "yogurt_side_impulse_1.00" or raw["impact_height_fraction"] != .22
            or raw["calibrated_speed_scale"] != .75 or impulse.shape != (3,) or not np.isfinite(impulse).all()
            or impulse[0] <= 0 or not np.allclose(impulse[1:], [-.4 * impulse[0], 0.], rtol=0., atol=1.e-8)
            or active["status"] != "upright_lateral_first_stroke_geometry_checked"
            or active["selected_phase"] != "lateral_prefix_only" or active["commands"] != 0
            or active["motion_authorized"] is not False):
        raise ValueError("receipt does not identify the matching 96 dry lateral recovery fixture")
    candidate = active["lateral_stroke_candidates"][-1]
    contact = candidate["contact"]
    follow, = candidate["follow_checks"]
    if (contact["hypotheses"] != 9 or contact["finger"] != "r_gripper_finger_link"
            or contact["yaw_deg"] != 12. or contact["roll_deg"] != 4. or candidate["branch"] != 1
            or not np.allclose(contact["direction_shelf"], [-.9781476007338056, .20791169081775931, 0.],
                               rtol=0., atol=1.e-7)
            or follow["motion_authorized"] is not False or follow["status"] != "dry_sample_and_midpoint_geometry_checked"
            or follow["distance_m"] != .00025 or follow["tested"] != 189
            or not 0. <= follow["peak_pad_depth_m"] <= .00065):
        raise ValueError("receipt lacks the reviewed nine-pose first-stroke geometry")
    choice = dict(contact_height_fraction=.22, yaw_deg=12., finger="r_gripper_finger_link",
                  contact_from_aisle_deg=12., finger_roll_deg=4.)
    row, = [r for r in active["candidates"] if all(r.get(k) == v for k, v in choice.items())]
    branch, = [r for r in row["branches"] if r["branch"] == candidate["branch"]]
    nodes = np.asarray(branch["nodes_rad"], dtype=float)
    pair = active["weak_front_scan"]["paired_rgbd_gap"]
    poses = {k: np.asarray(pair["shelf_pose_rgbd"][k], dtype=float) for k in ("front", "second")}
    if (branch["shelf_arm_frames"]["status"] != "shelf_arm_frames_passed"
            or pair["status"] != "paired_collision_geometry_audited"
            or any(pair["swept"][stage]["independent"]["unsafe"] for stage in ("at_rest", "lateral_025"))
            or nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) < 2 or not np.isfinite(nodes).all()
            or any(t.shape != (4, 4) or not np.isfinite(t).all() for t in poses.values())):
        raise ValueError("receipt lacks verified connector and paired stock")
    return dict(sha256=sha256, candidate=choice, endpoint_rad=nodes[-1].tolist(),
                shelf_poses={k: v.tolist() for k, v in poses.items()})


def load_followup_receipt(document, *, sha256, station, lift_receipt, for_third=False):
    trial, = document["trials"]
    physical = trial["active_view"]["physical"]
    pivot = physical["cola_supported_pivot"]
    follow = pivot.get("replanned_followup", {})
    measured = np.asarray(pivot.get("visual_target_translation_m"), dtype=float)
    expected = "two_inboard_advances_confirmed" if for_third else "inboard_measured_advance_confirmed"
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or physical["closure_admission"]["dry_recovery_geometry_sha256"] != lift_receipt
            or pivot["mode"] != "inboard-2mm-feedback" or pivot["status"] != expected
            or not follow.get("geometry_checked") or follow.get("commands") != 0
            or measured.shape != (3,) or not np.isfinite(measured).all()
            or not .0004 <= pivot["inboard_sign"] * measured[0] <= .00225
            or not pivot["last_support_substep"]["touching_deck"] or pivot["release_commands"]):
        raise ValueError("follow-up receipt does not prove a held first segment and matching second sweep")
    result = dict(sha256=sha256, translation_m=measured.tolist())
    second = follow.get("physical", {})
    if for_third:
        further = np.asarray(second.get("visual_target_translation_m"), dtype=float)
        if (second.get("status") != "inboard_measured_advance_confirmed" or not second.get("arm_commands")
                or second["release_commands"] or not second["last_support_substep"]["touching_deck"]
                or further.shape != (3,) or not np.isfinite(further).all()
                or not .0004 <= pivot["inboard_sign"] * further[0] <= .00225):
            raise ValueError("third segment requires two independently verified supported advances")
        result["second_translation_m"] = further.tolist()
    elif second:
        raise ValueError("the first-slide receipt must not include a second physical segment")
    return result


def load_righting_receipt(document, *, sha256, station, lift_receipt, replay_sha256):
    trial, = document["trials"]
    physical = trial["active_view"]["physical"]
    pivot = physical["cola_supported_pivot"]
    third = pivot["reviewed_third_stage"]
    advanced = third["physical"]
    dry = pivot["dry_from_third"]
    candidate, = [row for row in dry["candidates"] if row["yaw_deg"] == 0.]
    arm = candidate["arm"]
    advance = np.asarray(advanced["visual_target_translation_m"], dtype=float)
    pose = np.asarray(advanced["reached_pose_shelf"], dtype=float)
    joints = np.asarray(arm["arm_path_rad"], dtype=float)
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or physical["closure_admission"]["dry_recovery_geometry_sha256"] != lift_receipt
            or pivot["replanned_followup"]["prior_stage_sha256"] != replay_sha256
            or pivot["mode"] != "inboard-2mm-feedback" or pivot["status"] != "three_inboard_advances_confirmed"
            or not third["geometry_checked"] or not advanced["arm_commands"]
            or advanced["status"] != "inboard_measured_advance_confirmed"
            or advanced["release_commands"] or not advanced["last_support_substep"]["touching_deck"]
            or advance.shape != (3,) or not np.isfinite(advance).all()
            or not .0004 <= pivot["inboard_sign"] * advance[0] <= .00325
            or pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], (0., 0., 0., 1.))
            or dry["status"] != "dry_local_righting_paths_checked" or dry["arm_commands"]
            or not candidate["geometry_checked"] or arm["status"] != "roll_arm_geometry_checked"
            or arm["proxy_samples"] or arm["checked_waypoints"] != 4
            or not 2.8 <= candidate["pitch_change_deg"] <= 3.01
            or joints.shape != (4, 7) or not np.isfinite(joints).all()):
        raise ValueError("righting receipt must prove this exact three-segment replay and strict pure-pitch sweep")
    return dict(sha256=sha256, advance_m=advance.tolist(), pose_shelf=pose.tolist(), first_two_arms=joints[:2].tolist())


def load_relocation_receipt(document, *, sha256, station, lift_receipt, replay_sha256):
    trial, = document["trials"]
    physical = trial["active_view"]["physical"]
    pivot = physical["cola_supported_pivot"]
    third = pivot["reviewed_third_stage"]
    moved = third["physical"]
    pulse = pivot["first_righting_pulse"]
    advance = np.asarray(moved["visual_target_translation_m"], dtype=float)
    pose = np.asarray(moved["reached_pose_shelf"], dtype=float)
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or pivot["mode"] != "inboard-2mm-feedback" or pivot["status"] != "three_inboard_advances_confirmed"
            or physical["closure_admission"]["dry_recovery_geometry_sha256"] != lift_receipt
            or pivot["replanned_followup"]["prior_stage_sha256"] != replay_sha256
            or not third["geometry_checked"] or moved["status"] != "inboard_measured_advance_confirmed"
            or not moved["arm_commands"] or moved["release_commands"] or not moved["last_support_substep"]["touching_deck"]
            or advance.shape != (3,) or not np.isfinite(advance).all()
            or not .0004 <= pivot["inboard_sign"] * advance[0] <= .00325
            or pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], (0., 0., 0., 1.))
            or pulse["status"] != "first_righting_visual_follow_not_confirmed" or not pulse["arm_commands"]
            or pulse["release_commands"] or not pulse["last_support_substep"]["touching_deck"]
            or not .6 <= pulse["measured_wrist_rotation_deg"] <= 1.25 or not -.12 <= pulse["visual_righting_deg"] < .12):
        raise ValueError("relocation requires the matching supported three-segment replay and non-following righting record")
    return dict(sha256=sha256, advance_m=advance.tolist(), pose_shelf=pose.tolist())


def load_tangent_relocation_receipt(document, *, sha256, station, failed_pulse_sha256):
    trial, = document["trials"]
    pivot = trial["active_view"]["physical"]["cola_supported_pivot"]
    moved = pivot["first_aisle_relocation"]
    forces = moved["force_samples"]
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or pivot["status"] != "three_inboard_advances_confirmed" or moved["prior_physical_sha256"] != failed_pulse_sha256
            or moved["status"] != "pivot_prefix_guarded_stop" or moved["release_commands"]
            or moved["selected"] != 0 or not moved["candidates"][0]["geometry_checked"]
            or moved["candidates"][0]["goal_shelf_m"] != [0., -.002, 0.]
            or not moved["last_support_substep"]["touching_deck"] or not 2 <= len(forces) == moved["arm_commands"]
            or not all(f["passes_grasp_check"] for f in forces[0].values())
            or forces[-1]["left"]["passes_grasp_check"] or not forces[-1]["right"]["passes_grasp_check"]
            or not .35 <= forces[-1]["left"]["force_n"] < .5
            or not forces[0]["right"]["force_n"] < forces[-1]["right"]["force_n"] <= 1.5):
        raise ValueError("jaw-tangent relocation requires the matching guarded straight-slide unloading record")
    return sha256


def load_staged_relocation_receipt(document, *, sha256, station, tangent_source_sha256):
    trial, = document["trials"]
    pivot = trial["active_view"]["physical"]["cola_supported_pivot"]
    phase = pivot["first_aisle_relocation"]
    tracker = phase["wrist_tracking"]
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or pivot["status"] != "three_inboard_advances_confirmed" or phase["release_commands"]
            or phase["tangent_source_sha256"] != tangent_source_sha256 or phase.get("staged_source_sha256")
            or phase["reason"] != "measured wrist left the checked slide corridor"
            or phase["status"] != "pivot_prefix_guarded_stop" or phase["arm_commands"] <= 0
            or not phase["last_support_substep"]["touching_deck"] or tracker["endpoint_reached"]
            or tracker["samples"][-1]["cross_track_m"] <= .00025
            or len(phase["force_samples"]) != phase["arm_commands"]
            or not all(.5 <= f["force_n"] <= 1.5 and f["passes_grasp_check"]
                       for step in phase["force_samples"] for f in step.values())):
        raise ValueError("staged relocation requires the matching diagonal tracking stop under bilateral load")
    return sha256


def load_rebased_relocation_receipt(document, *, sha256, station, staged_source_sha256):
    trial, = document["trials"]
    pivot = trial["active_view"]["physical"]["cola_supported_pivot"]
    phase = pivot["first_aisle_relocation"]
    tracker = phase["wrist_tracking"]
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or pivot["status"] != "three_inboard_advances_confirmed" or phase["release_commands"]
            or phase["staged_source_sha256"] != staged_source_sha256
            or phase["status"] != "pivot_prefix_guarded_stop"
            or phase["reason"] != "measured wrist left the checked lead-then-aisle corridor"
            or phase["arm_commands"] <= 0 or not phase["last_support_substep"]["touching_deck"]
            or not tracker["lead_reached"] or tracker["endpoint_reached"]
            or tracker["samples"][-1]["cross_track_m"] <= .00025
            or len(phase["force_samples"]) != phase["arm_commands"]
            or not all(.5 <= f["force_n"] <= 1.5 and f["passes_grasp_check"]
                       for step in phase["force_samples"] for f in step.values())):
        raise ValueError("rebasing requires the supported two-axis tracking stop, not a lost grasp")
    return sha256


def load_cap_contacts(document, station):
    trial, = document["trials"]
    view = trial["active_view"]
    audit = view["one_pad_moment"]
    chosen = []
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or audit["status"] != "offline_one_pad_torque_envelope" or audit["arm_commands"]
            or audit["force_cap_n"] != 1.5 or not audit["geometry_bound_only"]):
        raise ValueError("cap screening requires the matching one-pad moment audit")
    for row in audit["best_normal"][:5]:
        frac, radial = row["fraction"], row["radial_deg"]
        if not (.95 <= frac <= .98 and abs(radial) <= 15. and row["normal_slack_nm"] > 0.):
            continue
        chosen.append(dict(fraction=frac, radial_deg=radial))
    if not chosen:
        raise ValueError("moment audit does not provide a positive direct-force cap candidate")
    return chosen


def load_overhead_pair(document, *, station, sha256):
    trial, = document["trials"]
    view = trial["active_view"]
    audit = view["overhead_pair_moment"]
    selected = audit["strongest"][1]
    points = np.asarray(selected["points_shelf_m"], dtype=float)
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or audit["status"] != "offline_above_deck_pair_envelope" or audit["arm_commands"]
            or audit["force_cap_per_finger_n"] != 1.5 or audit["optimistic_friction"][1] != .5
            or not audit["geometry_bound_only"] or selected["slack_nm"] <= .010
            or points.shape != (2, 3) or not np.isfinite(points).all()
            or not .018 <= np.linalg.norm(points[1] - points[0]) <= .10 or abs(np.diff(points[:, 2])[0]) > .008):
        raise ValueError("overhead geometry requires a positive moderate-friction pair from the matching dry audit")
    return dict(sha256=sha256, pair_shelf_m=points.tolist(),
                visual_pose_shelf=visual_matrix(view["observation"]["catalog_pose"]).tolist())


def load_rebase_command_audit(document, *, station, sha256):
    trial, = document["trials"]
    phase = trial["active_view"]["physical"]["cola_supported_pivot"]["first_aisle_relocation"]
    lead = phase["lateral_lead"]
    a, b = lead["arm"], phase["arm_geometry"]
    q0, q1 = (np.asarray(r["arm_path_rad"], dtype=float) for r in (a, b))
    jaws = np.asarray(b["jaw_m"], dtype=float)
    observed = np.asarray(lead["reached_pose_shelf"], dtype=float)
    displacement = np.asarray(phase["wrist_tracking"]["samples"][-1]["displacement_m"], dtype=float)
    stop = phase["arm_commands"]
    if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
            or trial["slot"] != [4, 12, 1] or trial["impulse"] != "yogurt_side_impulse_1.00"
            or phase["status"] != "pivot_prefix_guarded_stop" or phase["reason"] != "measured wrist left the checked slide corridor"
            or lead["status"] != "lateral_lead_confirmed" or lead["release_commands"] or phase["release_commands"]
            or not phase["last_support_substep"]["touching_deck"] or not lead["last_support_substep"]["touching_deck"]
            or a["status"] != "roll_arm_geometry_checked" or b["status"] != "roll_arm_geometry_checked"
            or a["proxy_samples"] or b["proxy_samples"] or q0.shape != (5, 7) or q1.shape != (5, 7)
            or jaws.shape != (2,) or observed.shape != (4, 4) or displacement.shape != (3,)
            or not all(np.isfinite(s).all() for s in (q0, q1, jaws, observed, displacement))
            or not 1 <= stop <= 64 or len(phase["wrist_tracking"]["samples"]) != stop):
        raise ValueError("command audit requires the exact completed lead and failed strict second-phase readback")
    return dict(sha256=sha256, lead_path=q0.tolist(), second_path=q1.tolist(), measured_jaws_m=jaws.tolist(),
                observed_pose_shelf=observed.tolist(), stop_displacement_m=displacement.tolist(), stop_command=stop)


def outward_refit(before, settled_views, nominal, search, model):
    change, selected, points = detect(before, settled_views, nominal, search, model)
    if "catalog_pose" in change or change["status"] != "candidate_observed" or not len(points):
        return change, selected, search
    # Adjacent stock remains outside the original left boundary.
    preview = extend_lateral_bounds(search, points, float(model.z[-1]))
    original = np.asarray(search, dtype=float)
    if preview[1, 0] <= original[1, 0]:
        return change, selected, search
    expanded = original.copy()
    expanded[1, 0] = preview[1, 0]
    b, s, _ = fixed_view_pairs(before, settled_views)
    evidence, pixels, _ = refit(b, s, expanded, nominal[0, 2] + .004, selected, model)
    change["outward_connected_refit"] = evidence
    if "catalog_pose" in evidence:
        change["catalog_pose"] = evidence["catalog_pose"]
        return change, pixels, expanded
    return change, selected, expanded


def screen_landing(hold, shelf, target, cell, model, planner, asset, observed, archived, audit_landed=None,
                   jaw_refine_m=0., supported_nominal=None, supported_deck_mesh=None,
                   support_return_forward_m=0., placement_screen=False, inboard_screen=False, aisle_yaw_screen=False,
                   standing_candidate=None, local_torque_screen=False, paired_release_check=False):
    import trimesh
    from full_shelf_recipe_close96 import pose_distance
    from recovery import Rejected
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames
    from wine_landing29 import dry_landing

    recipe = archived["checked_recipe"]
    candidate = archived["candidates"][recipe["candidate_index"]]
    carry = candidate["carry_preview"]
    fitted = np.asarray(recipe["visual_pose_shelf"])
    shift, angle = pose_distance(fitted, visual_matrix(observed))
    if shift > .001 or angle > 1.5:
        return dict(status="landing_source_rgbd_changed", shift_m=shift, angle_deg=angle)
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    if np.max(abs(checker.start[checker.indices] - recipe["measured_start_arm_rad"])) > .00015:
        return dict(status="landing_source_arm_changed")
    closed, hover = checker.start.copy(), checker.start.copy()
    closed[checker.jaws] = hover[checker.jaws] = carry["start_closed_jaws_m"]
    closed[checker.indices] = candidate["approach"]["arm_path_rad"][-1]
    hover[checker.indices] = carry["arm_path_rad"][-1]
    if supported_nominal is not None:
        from short_bottle_supported import screen_supported_turn

        try:
            if local_torque_screen:
                from short_bottle_leverage import screen_local_torque

                return screen_local_torque(checker, fitted, closed, model, cell, float(hold.env.control_timestep))
            if standing_candidate is not None:
                from short_bottle_supported import screen_standing_join

                return screen_standing_join(checker, fitted, closed, model, cell, deck_mesh=supported_deck_mesh,
                                            asset=asset, candidate=standing_candidate)
            if aisle_yaw_screen:
                from short_bottle_leverage import screen_yaw_toward_aisle

                return screen_yaw_toward_aisle(checker, fitted, closed, model, cell, deck_mesh=supported_deck_mesh)
            if inboard_screen:
                from short_bottle_leverage import screen_inboard_slide

                return screen_inboard_slide(checker, fitted, closed, model, cell, deck_mesh=supported_deck_mesh)
            if placement_screen:
                from short_bottle_placement import screen_upright_positions

                return screen_upright_positions(checker, fitted, model, cell, supported_nominal,
                                               deck_mesh=supported_deck_mesh, asset=asset,
                                               clipped_probe=placement_screen == "clipped-placement")
            return screen_supported_turn(checker, fitted, closed, model, cell, supported_nominal,
                                         deck_mesh=supported_deck_mesh, forward_offset_m=support_return_forward_m)
        except Rejected as exc:
            return dict(status="supported_roll_geometry_rejected", reason=str(exc))
    if audit_landed is not None:
        from short_bottle_pad_audit import archived_pad_check

        return archived_pad_check(checker, fitted, closed, carry, audit_landed)
    refinement = {}
    if jaw_refine_m:
        from short_bottle_pad_audit import check_narrower_carry

        refinement = check_narrower_carry(checker, fitted, closed, carry, jaw_refine_m)
        if refinement["status"] != "narrowed_carry_geometry_checked":
            return dict(refinement, status="refined_landing_carry_rejected")
        closed[checker.jaws] = hover[checker.jaws] = refinement["closed_jaws_m"]
    mesh = trimesh.load(asset, force="scene").to_mesh()
    mesh.apply_translation([0., 0., -mesh.bounds[0, 2]])
    try:
        result = dry_landing(checker, fitted, closed, np.asarray(carry["hover_pose_shelf"]), hover,
                             model, mesh, cell.floor, cell.front, diagonal_retreat=True,
                             contact_conditioned=paired_release_check)
        if paired_release_check:
            result["diagnostic_only"] = "contact-follow and fixed-offset clearance"
        if refinement:
            result["carry_rechecked_at_landing_jaw_width"] = refinement
        return result
    except Rejected as exc:
        return dict(status="landing_geometry_rejected", reason=str(exc))


def reobserve_and_grasp(hold, shelf, target, before, settled, nominal, search, model, out, *, planner, published,
                        observe_only=False, raised_withdrawal=False, search_retreat_corridor=False,
                        audit_exit_only=False, aisle_lateral_offset_m=0., grasp_screen_only=False,
                        recovery_band="pad_depth",
                        oblique_close_mode="trim",
                        oblique_proof=None,
                        paired_release_check=False, support_snapshot=None,
                        return_forward_offset_m=0., landing_recipe=None, asset=None, audit_landed=None,
                        jaw_refine_m=0., live_lift_receipt=None, carry_recipe_sha256=None, supported_roll=None,
                        shoulder_screen=False, shoulder_slide=None, one_pad_screen=False, standing_candidate=None,
                        oblique_shoulder_screen=False, head_shoulder_visibility_only=False,
                        fused_shoulder_screen=False, underbody_tip_screen=False, raised_tip_screen=False,
                        aisle_tip_approach=False, stage_aisle_tip_yaw=False, followup_receipt=None,
                        staggered_torque_screen=False, stage_aisle_tip_pull=False, opposite_tip_flank=False,
                        clearance_tip_wrist=False, exterior_tip_palm=False, exterior_tip_posts=False, park_tip_finger=False,
                        compare_tip_apertures=False,
                        one_pad_moment_only=False, cap_contacts=None,
                        overhead_pair_moment=False, overhead_geometry_proof=None, command_rebase_proof=None,
                        overhead_pair_portfolio=False,
                        cap_relocation_grid=False, cap_post_bypass=False, audit_held_depth_truth=False,
                        yogurt_load=False, yogurt_lift_sha=None, yogurt_retreat_sha=None, righting_sha=None,
                        return_sha=None, bridge_snapshot=None, bridge_sha=None, pad_snapshot=None, lower_sha=None,
                        home_sha=None, release_at_home=False, can_axis_mesh=None, can_close=None,
                        can_stationary=False, can_load_sha=None, can_exit_sha=None, can_snapshot=None,
                        can_return_proofs=None, can_home_screen=None, can_preload_n=12, can_land_sha=None):
    views = sensor_views(settled, np.linalg.inv(matrix(shelf)))
    observed, pixels, expanded = outward_refit(before, views, nominal, search, model)
    outcome = dict(status="no_verified_grasp_pose", observation=observed, independent_standing=False,
                   approach_commands=0, closure_commands=0)
    if can_axis_mesh is not None:
        from can_axis_sequence import track, upright_can_reference
        from full_shelf_temporal_track import ring_profile
        from short_bottle_upright_audit import read_views
        from full_shelf_visual_probe import points_and_pixels
        import trimesh
        if not grasp_screen_only and can_close is None:
            raise ValueError("unreviewed can closure")
        inv = np.linalg.inv(matrix(shelf))
        frames = {4: read_views(out/"early_004.npz",inv)} if (out/"early_004.npz").exists() else {}
        ticks = (5,10,20,40,60,80,100) if frames else (5,10,20,40,60,80)
        frames.update({i: read_views(out / f"disturbed_{i:03}.npz", inv) for i in ticks})
        profile = ring_profile(trimesh.load(can_axis_mesh, force="scene").to_mesh().vertices)
        sequence = outcome["axis_sequence"] = track(before, frames, nominal, search, model, profile)
        observed = dict(observed, catalog_pose=sequence["frames"][-1]["fit"])
        tracked_points, _, pixels = points_and_pixels(views, search, previous=before)
    fit = observed.get("catalog_pose")
    if fit is None:
        return outcome
    actor_id = int(as_array(target.per_scene_id).reshape(-1)[0])
    outcome["offline_pixel_audit"] = score_pixels(settled, pixels, actor_id)
    cell = cell_from_verified_shelf(published, nominal)
    x, y, z = fit["origin_m"]
    tilt = float(np.rad2deg(np.arccos(np.clip(fit["upright"][2], -1., 1.))))
    outcome["measured_tilt_deg"] = tilt
    if not (8. < tilt < 100. and cell.x_min <= x <= cell.x_max and cell.front <= y <= cell.back
            and cell.floor - .008 <= z <= cell.floor + .041):
        return dict(outcome, status="observed_bottle_outside_supported_lateral_trial")
    body, deck = entity_names(target), entity_names(shelf)
    contacts = [pair for pair in scene_contacts(hold.env) if body.intersection(pair)]
    outcome["starting_contact_pairs"] = contacts
    pose = visual_matrix(fit)
    surface = model.support_points(96) @ pose[:3, :3].T + pose[:3, 3]
    keep = ((cell.x_min <= surface[:, 0]) & (surface[:, 0] <= cell.x_max)
            & (cell.front <= surface[:, 1]) & (surface[:, 1] <= cell.back))
    visible_model_over_deck = surface[keep]
    margin = float(visible_model_over_deck[:, 2].min() - cell.floor) if len(visible_model_over_deck) else None
    outcome["rgbd_model_deck_gap_m"] = margin
    if (margin is None or abs(margin) > .0025 or any(not deck.intersection(pair) for pair in contacts)):
        return dict(outcome, status="not_independently_supported_by_deck")
    if observe_only:
        return dict(outcome, status="live_rgbd_deck_pose_confirmed")
    if command_rebase_proof:
        from cola_supported_slide import screen_rebased_command_jump

        report = screen_rebased_command_jump(hold, shelf, target, planner, cell, command_rebase_proof,
                                             trim_screen=command_rebase_proof.get("trim_screen", False),
                                             depth_grid=command_rebase_proof.get("depth_grid", False),
                                             angle_grid=command_rebase_proof.get("angle_grid", False))
        return dict(outcome, status=report["status"], command_rebase_audit=report)
    if overhead_geometry_proof:
        from short_bottle_leverage import screen_overhead_pair_geometry

        report = screen_overhead_pair_geometry(hold, shelf, target, pose, model, cell, planner=planner,
                                                 proof=overhead_geometry_proof)
        return dict(outcome, status=report["status"], overhead_geometry=report)
    if one_pad_moment_only or overhead_pair_moment:
        from short_bottle_leverage import audit_one_pad_moment

        report = audit_one_pad_moment(hold, shelf, target, pose, model, cell, planner=planner,
                                      overhead_pair=overhead_pair_moment, portfolio=overhead_pair_portfolio)
        key = ("overhead_pair_portfolio" if overhead_pair_portfolio else
               "overhead_pair_moment" if overhead_pair_moment else "one_pad_moment")
        return dict(outcome, status=report["status"], **{key: report})
    if underbody_tip_screen:
        from cola_underbody_support import scan as underbody_screen

        screen = underbody_screen(hold, shelf, target, before, settled, nominal, expanded, model, out,
                                  planner=planner, published=published, band="cap" if cap_contacts else "shoulder",
                                  free_wrist=True, cap_contacts=cap_contacts,
                                  virtual_slide=shoulder_slide, raised_palm=raised_tip_screen,
                                  approach_from_aisle=aisle_tip_approach, stage_aisle_yaw=stage_aisle_tip_yaw,
                                  stage_aisle_pull=stage_aisle_tip_pull, opposite_flank=opposite_tip_flank,
                                  clearance_wrist=clearance_tip_wrist or bool(cap_contacts), exterior_palm=exterior_tip_palm,
                                  exterior_post_clearance=exterior_tip_posts, park_idle_finger=park_tip_finger,
                                  compare_apertures=compare_tip_apertures,
                                  cap_relocation_grid=cap_relocation_grid, cap_post_bypass=cap_post_bypass)
        return dict(outcome, status=screen["status"], underbody_tip_screen=screen)
    if one_pad_screen:
        from full_shelf_contact_bump96 import detect_grasp_target
        from short_bottle_leverage import screen_one_finger_shoulder

        change, _, points = detect_grasp_target(before, views, nominal, expanded, model, connected_depth_refit=True)
        if not change.get("catalog_pose"):
            return dict(outcome, status="one_pad_pose_not_verified")
        result = screen_one_finger_shoulder(hold, shelf, target, visual_matrix(change["catalog_pose"]),
                                           model, cell, planner=planner)
        return dict(outcome, status=result["status"], one_pad_screen=result)
    if shoulder_screen:
        from full_shelf_contact_bump96 import detect_grasp_target
        from short_bottle_leverage import screen_shoulders

        fresh, sighted, points = detect_grasp_target(before, views, nominal, expanded, model, connected_depth_refit=True)
        fitted = fresh.get("catalog_pose")
        if fitted is None or points is None or not len(points):
            return dict(outcome, status="shoulder_source_grasp_refit_missing")
        if fused_shoulder_screen:
            from close_refit import rgb_bins
            from short_bottle_leverage import head_fused_shoulder

            labels = rgb_bins(np.asarray([views[cam][1][y, x] for cam, y, x in sighted]))
            result = head_fused_shoulder(hold, shelf, target, fitted, points, labels, nominal, model, expanded,
                                         cell, out, planner=planner)
            return dict(outcome, status=result["status"], fused_shoulder=result)
        if head_shoulder_visibility_only:
            from short_bottle_leverage import head_shoulder_visibility

            result = head_shoulder_visibility(hold, shelf, target, fitted, points, model, expanded, out,
                                              planner=planner)
            return dict(outcome, status=result["status"], head_shoulder=result)
        if shoulder_slide is not None:
            pose = visual_matrix(fitted)
            proposed = np.asarray(shoulder_slide["terminal_shelf_pose"], dtype=float)
            displacement = proposed[:3, 3] - pose[:3, 3]
            if (not np.allclose(proposed[:3, :3], pose[:3, :3], atol=1e-6)
                    or np.linalg.norm(displacement[1:]) > .0005
                    or abs(abs(displacement[0]) - shoulder_slide["supported_slide_m"]) > .0005):
                return dict(outcome, status="shoulder_slide_source_pose_changed")
            fitted = dict(fitted, origin_m=proposed[:3, 3].tolist())
            points = points + displacement
        result = screen_shoulders(hold, shelf, target, fitted, points, nominal, model, cell, planner=planner,
                                  oblique=oblique_shoulder_screen, staggered=staggered_torque_screen)
        return dict(outcome, status=result["status"], shoulder_screen=result,
                    hypothetical_slide_m=shoulder_slide["supported_slide_m"] if shoulder_slide else None)
    if landing_recipe is not None:
        if support_snapshot is not None:
            return supported_snapshot_audit(hold, shelf, target, planner, cell, nominal, support_snapshot)
        from full_shelf_contact_bump96 import detect_grasp_target

        fresh, fresh_pixels, _ = detect_grasp_target(before, views, nominal, expanded, model, connected_depth_refit=True)
        fitted = fresh.get("catalog_pose")
        if fitted is None:
            return dict(outcome, status="landing_source_grasp_refit_missing")
        if live_lift_receipt is not None:
            from full_shelf_recipe_close96 import pose_distance

            recipe = landing_recipe["checked_recipe"]
            candidate = landing_recipe["candidates"][recipe["candidate_index"]]
            shift, angle = pose_distance(np.asarray(recipe["visual_pose_shelf"]), visual_matrix(fitted))
            if shift > .001 or angle > 1.5:
                return dict(outcome, status="lift_source_rgbd_changed", shift_m=shift, angle_deg=angle)
            if pad_snapshot is not None:
                from shared_exit import SharedExitCheck
                import trimesh
                from shelf_arm_frames import ShelfArmFrames
                from wine_landing29 import pad_snapshot_scan, pad_follow_scan, dry_landing
                checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
                audit = pad_snapshot_scan(checker, pad_snapshot)
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                if pad_snapshot.get("oblique_pad_audit"):
                    if pad_snapshot.get("slot_check"):
                        from wine_landing29 import home_from_views, home_scan, home_drive_check
                        from shelf_base_repair import support_mesh
                        from recovery import Rejected as SlotRejected
                        q = checker.start.copy()
                        q[checker.indices] = pad_snapshot["live_hover_arm_rad"]
                        q[checker.jaws] = pad_snapshot["live_hover_jaws_m"]
                        pose = np.asarray(pad_snapshot["level"]["landing_fit"]["pose"])
                        home = home_from_views(before, nominal, model)
                        audit.update(home=home.tolist(), bounds=home_from_views(before, nominal, model, return_bounds=True),
                                     start=pose[:2,3].tolist(),routes=[])
                        if pad_snapshot["staging"]:
                            home = home - np.array([0., .002])
                            audit["temporary_xy"] = home.tolist()
                        for yaw in ((0,) if pad_snapshot["pad_boundary"] else (8,0,-8,4,-4)):
                            route = {"yaw":yaw}
                            audit["routes"].append(route)
                            try:
                                end, terminal = home_scan(checker,q,pose,home,yaw,route)
                                last = np.asarray(pad_snapshot["level"]["trace"][-1]["commanded_rad"])
                                home_drive_check(checker,q,pose,last,route,float(hold.env.control_timestep))
                            except (ValueError, SlotRejected) as exc:
                                route.update(status="rejected", reason=str(exc))
                                continue
                            route["landing"] = dry_landing(
                                checker,end,terminal,end,terminal,model,support_mesh(target),
                                float(nominal[0,2]+.004),-.25117233395576477,
                                audit_pad_envelope=pad_snapshot["pad_boundary"],
                                open_reference=recipe["measured_start_jaws_m"],contact_conditioned=True,seek_support=True)
                            if route["landing"]["status"] == "wine_landing_and_open_retreat_geometry_checked":
                                break
                        return dict(outcome,status="oblique_slot_geometry_only",physical=audit)
                    from wine_landing29 import inspect_hover_contacts
                    from shelf_base_repair import support_mesh
                    audit["hover_contacts"] = inspect_hover_contacts(checker, pad_snapshot)
                    q = checker.start.copy()
                    q[checker.indices] = pad_snapshot["live_hover_arm_rad"]
                    q[checker.jaws] = pad_snapshot["live_hover_jaws_m"]
                    pose = np.asarray(pad_snapshot["level"]["landing_fit"]["pose"])
                    audit["paired"] = dry_landing(
                        checker, pose, q, pose, q, model, support_mesh(target),
                        float(nominal[0,2]+.004), -.25117233395576477,
                        open_reference=recipe["measured_start_jaws_m"], contact_conditioned=True, seek_support=True)
                    virtual = q.copy()
                    virtual[checker.jaws] -= .00025
                    audit["virtual_025"] = dry_landing(
                        checker, pose, virtual, pose, virtual, model, support_mesh(target),
                        float(nominal[0,2]+.004), -.25117233395576477,
                        open_reference=recipe["measured_start_jaws_m"], contact_conditioned=True, seek_support=True)
                    return dict(outcome, status=audit["status"], physical=audit)
                hover = np.asarray(pad_snapshot["level"]["fit"]["pose"])
                mesh = trimesh.load(asset, force="scene").to_mesh()
                common = set.intersection(*({s["inward_mm"] for s in v["samples"] if s["bilateral"]}
                                            for v in audit["variants"]))
                from full_shelf_temporal_track import refine_sim_landing
                from short_bottle_upright_audit import read_views
                depth_path = pad_snapshot["depth_path"]
                colors = np.asarray([views[k][1][y,x] for k,y,x in fresh_pixels])
                wrist = read_views(depth_path, np.asarray(pad_snapshot["shelf_from_world"]))["wrist"]
                precise = audit["cad_fit"] = refine_sim_landing(wrist, hover, mesh, colors)
                if precise["status"] == "held_profile_consistent" and precise["tilt_deg"] <= .25:
                    fixed = checker.start.copy()
                    fixed[checker.indices] = pad_snapshot["live_hover_arm_rad"]
                    fixed[checker.jaws] = pad_snapshot["live_hover_jaws_m"]
                    measured_pose = np.asarray(precise["pose"])
                    if pad_snapshot.get("home_probe"):
                        from wine_landing29 import home_scan, home_from_views, home_drive_check
                        from recovery import Rejected as HomeRejected
                        home = home_from_views(before, nominal, model)
                        if pad_snapshot.get("rear_audit"):
                            from rear_snapshot_audit import replay
                            audit["rear_audit_only"] = replay(checker.scene, measured_pose, nominal, home,
                                                             pad_snapshot.get("pitch_probe"))
                            return dict(outcome, status="offline_rear_clearance_only", physical=audit)
                        audit.update(home_xy=home.tolist(), routes=[])
                        for yaw in (8, 6, 10, 12, 4, 14, 0):
                            route = {}
                            audit["routes"].append(route)
                            try:
                                end, terminal = home_scan(checker, fixed, measured_pose, home, yaw, route)
                                last = np.asarray(pad_snapshot["level"]["trace"][-1]["commanded_rad"])
                                home_drive_check(checker, fixed, measured_pose, last, route,
                                                 float(hold.env.control_timestep))
                            except (ValueError, HomeRejected) as exc:
                                route.update(status="rejected",reason=str(exc))
                                continue
                            route["landing"] = dry_landing(
                                checker, end, terminal, end, terminal, model, mesh,
                                float(nominal[0,2]+.004), -.25117233395576477,
                                open_reference=recipe["measured_start_jaws_m"], contact_conditioned=True, seek_support=True)
                            if route["landing"]["status"] == "wine_landing_and_open_retreat_geometry_checked":
                                break
                        return dict(outcome, status=audit["status"], physical=audit)
                    audit["cad_landing"] = dry_landing(
                        checker, measured_pose, fixed, measured_pose, fixed, model, mesh,
                        float(nominal[0,2]+.004), -.25117233395576477,
                        open_reference=recipe["measured_start_jaws_m"], contact_conditioned=True, seek_support=True)
                    return dict(outcome, status=audit["status"], physical=audit)
                audit["common_mm"] = sorted(common)
                audit["follow"] = pad_follow_scan(checker, pad_snapshot, model, mesh, float(nominal[0,2]+.004),
                                                  recipe["measured_start_jaws_m"])
                if common:
                    inward = sorted(common)[(len(common)-1)//2]
                    q = checker.start.copy()
                    q[checker.indices] = pad_snapshot["live_hover_arm_rad"]
                    q[checker.jaws] = np.asarray(pad_snapshot["live_hover_jaws_m"]) - inward / 1000
                    audit["virtual_inward_mm"] = inward
                    audit["virtual_landing"] = dry_landing(
                        checker, hover, q, hover, q, model, mesh, float(nominal[0,2]+.004),
                        -.25117233395576477, open_reference=recipe["measured_start_jaws_m"])
                return dict(outcome, status=audit["status"], physical=audit)
            if bridge_snapshot is not None:
                from full_shelf_recipe_close96 import return_preview, return_commands, SharedExitCheck
                from shelf_arm_frames import ShelfArmFrames
                from recovery import Rejected as PreviewRejected
                prior = bridge_snapshot
                if prior.get("gap_landing_only"):
                    from shelf_base_repair import support_mesh
                    from full_shelf_recipe_close96 import gap_landing_preview
                    checker = SharedExitCheck(hold.env,target,matrix(shelf),planner)
                    checker.shelf_arm_frames = ShelfArmFrames(checker,cell)
                    audit = dict(status="gap_landing_rejected", simulated_commands=0, task_success=False)
                    try:
                        if "payload_snapshot" in prior:
                            from full_shelf_recipe_close96 import (LOAD_RAMP_SOURCE, checked_landing_row,
                                release_envelope, centered_unload_path)
                            snap = prior["payload_snapshot"]
                            end = snap["descent"]["settled_state"]
                            checker.start[checker.indices] = end["arm_rad"]
                            checker.start[checker.jaws] = end["jaws_m"]
                            dt = float(hold.env.control_timestep)
                            row = checked_landing_row(snap["live_landing"])
                            archived = np.asarray(row["release"]["opening_jaws_m"])
                            ref = np.repeat(archived.mean(axis=1,keepdims=True),2,axis=1)
                            audit.update(status="payload_rejected",source=LOAD_RAMP_SOURCE)
                            drives,_,_ = release_envelope(end["grip"],end["jaws_m"],ref,dt,delayed=True)
                            centered_unload_path(checker,np.asarray(snap["descent"]["supported_fit"]["pose"]),
                                drives,dt,np.asarray(snap["descent"]["trace"][-1]["commanded_rad"]),
                                audit,load_ramp=True)
                            audit["status"]="payload_geometry_checked"
                            return dict(outcome,status=audit["status"],physical=audit)
                        if "home_trim_snapshot" in prior:
                            from full_shelf_recipe_close96 import plan_home_trim, HOME_TRIM_SOURCE
                            snap = prior["home_trim_snapshot"]
                            checker.start[checker.indices] = snap["live_hover_arm_rad"]
                            checker.start[checker.jaws] = snap["live_hover_jaws_m"]
                            audit.update(status="home_trim_rejected",source=HOME_TRIM_SOURCE)
                            plan_home_trim(checker,np.asarray(snap["home"]["joint_home_fit"]["pose"]),
                                           snap["preload_trace"],snap["yogurt_trim"]["trace"][-1]["grip"],
                                           np.asarray(snap["home"]["trace"][-1]["commanded_rad"]),
                                           float(hold.env.control_timestep),audit)
                            audit["status"]="home_trim_geometry_checked"
                            return dict(outcome,status=audit["status"],physical=audit)
                        if "trim_snapshot" in prior:
                            from full_shelf_recipe_close96 import plan_yogurt_trim, YOGURT_TRIM_SOURCE
                            snap = prior["trim_snapshot"]
                            end = snap["level"]["trace"][-1]
                            checker.start[checker.indices] = end["measured_rad"]
                            tick = end["motion"]["substep"]
                            pad = snap["pad_follow_audit_only"]["rows"][tick-1]
                            if pad[0]!=tick or not pad[-1]:
                                raise PreviewRejected("missing bilateral encoder sample at leveling")
                            checker.start[checker.jaws] = pad[1:3]
                            audit.update(status="trim_rejected",source=YOGURT_TRIM_SOURCE)
                            plan_yogurt_trim(checker,np.asarray(snap["level"]["landing_fit"]["pose"]),
                                             snap["preload_trace"],snap["preload_trace"][-1]["grip"],
                                             np.asarray(end["commanded_rad"]),float(hold.env.control_timestep),audit)
                            audit["status"]="trim_geometry_checked"
                            return dict(outcome,status=audit["status"],physical=audit)
                        gap_landing_preview(checker,prior,before,nominal,model,support_mesh(target),recipe,
                                            float(hold.env.control_timestep),audit)
                    except PreviewRejected as exc:
                        audit["reason"] = str(exc)
                    return dict(outcome,status=audit["status"],physical=audit)
                turn = prior["retreat"][-1]
                last = np.asarray(turn["trace"][-1]["commanded_rad"])
                actual = np.asarray(turn["trace"][-1]["measured_rad"])
                checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
                checker.start[checker.indices] = actual
                checker.start[checker.jaws] = prior["preload_trace"][-1]["measured_m"]
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                audit = dict(jaw_source="preload", arm_source="held_turn", simulated_commands=0)
                plan = dict(candidate["carry_preview"], front_offset_m=.008,
                            upright_dimensions=(float(model.z[-1]),float(model.radius.max())))
                if prior.get("oblique_snapshot"):
                    plan["early_hover"] = True
                    if prior.get("gap_yogurt"):
                        if (plan["bridge_samples"],plan["reverse_samples"]) != (148,31):
                            raise PreviewRejected("unexpected gap snapshot route")
                        plan["gap_yogurt"] = True
                        from full_shelf_temporal_track import bounded_wrist_refit
                        from short_bottle_upright_audit import read_views
                        archived = read_views(prior["turn_frame"],np.asarray(prior["shelf_from_world"]))
                        colors = np.asarray([views[k][1][y,x] for k,y,x in fresh_pixels])
                        audit["wrist_refit"] = bounded_wrist_refit(
                            archived["wrist"],visual_matrix(turn["end"]),model,colors)
                    checker.start[checker.jaws] = prior["measured_jaws_m"]
                    audit["jaw_source"] = "held_turn"
                try:
                    return_preview(checker, checker, visual_matrix(turn["end"]), last, actual, plan, audit)
                    nodes = np.asarray(audit["shifted_route_rad"]) + (last-plan["prefix_arm_paths_rad"][-1][-1])
                    cut = plan["bridge_samples"]
                    for origin, segment in ((last,nodes[:cut]), (nodes[cut-1],nodes[cut:])):
                        return_commands(origin,segment,float(hold.env.control_timestep))
                    audit["status"] = "snapshot_geometry_only"
                except PreviewRejected as exc:
                    audit.update(status="snapshot_rejected",reason=str(exc))
                return dict(outcome,status=audit["status"],physical=dict(status=audit["status"],
                            reason=audit.get("reason"),return_preview=audit,task_success=False))

            def closure_admission(guard):
                return dict(dry_recovery_geometry_sha256=live_lift_receipt,
                            live_arm_basis="checked approach and fresh RGB-D pad bracket")

            supported = None
            if supported_roll == "first-segment":
                from cola_supported_pivot import supported_pivot

                supported = partial(supported_pivot, planner=planner, published=published,
                                    mode="first-segment", collision_surface=True)
            elif supported_roll == "held-views":
                from short_bottle_supported import acquire_held_depth

                supported = partial(acquire_held_depth, planner=planner)
            elif supported_roll in ("fused-first", "inboard-nudge", "inboard-feedback", "inboard-2mm-feedback"):
                from short_bottle_supported import supported_first_from_fused_depth

                supported = partial(supported_first_from_fused_depth, planner=planner, asset=asset,
                                    published=published, followup_receipt=followup_receipt,
                                    truth_audit=audit_held_depth_truth, mode=(
                                        supported_roll if supported_roll != "fused-first" else "first-segment"))
            motion = run_close(hold, shelf, target, before, settled, nominal, expanded, model, out,
                               recipe=recipe, candidate=candidate, planner=planner, slowdown=4,
                               verify_occluded=True, trace_contacts=True, connected_refit=True,
                               lift_proof=supported_roll is None, after_guarded_grasp=supported,
                               yogurt_load=yogurt_load, yogurt_lift_sha=yogurt_lift_sha,
                               yogurt_retreat_sha=yogurt_retreat_sha,
                               righting_sha=righting_sha,
                               return_sha=return_sha, landing_asset=asset if return_sha else None, bridge_sha=bridge_sha,
                               lower_sha=lower_sha, home_sha=home_sha, release_at_home=release_at_home,
                               shelf_cell_root=published, admit_closure=closure_admission, encoder_closure=True)
            return dict(outcome, status=motion["status"], physical=motion,
                        approach_commands=motion["approach_commands"], closure_commands=motion["closure_commands"])
        result = screen_landing(hold, shelf, target, cell, model, planner, asset, fitted, landing_recipe,
                                audit_landed=audit_landed, jaw_refine_m=jaw_refine_m,
                                paired_release_check=paired_release_check,
                                supported_nominal=nominal if supported_roll in (
                                    "geometry", "placement", "clipped-placement", "inboard-slide", "aisle-yaw",
                                    "verified-endpoint", "local-torque") else None,
                                supported_deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb",
                                support_return_forward_m=return_forward_offset_m,
                                placement_screen=supported_roll if supported_roll in (
                                    "placement", "clipped-placement") else None,
                                inboard_screen=supported_roll == "inboard-slide",
                                aisle_yaw_screen=supported_roll == "aisle-yaw", standing_candidate=standing_candidate,
                                local_torque_screen=supported_roll == "local-torque")
        result["carry_recipe_sha256"] = carry_recipe_sha256
        return dict(outcome, status=result["status"], landing=result)
    if audit_exit_only:
        from full_shelf_contact_bump96 import detect_grasp_target
        from full_shelf_supported_departure import front_support_margin
        from shared_exit import SharedExitCheck
        from short_bottle_exit_probe import audit_exit

        fresh, _, _ = detect_grasp_target(before, views, nominal, expanded, model, connected_depth_refit=True)
        fitted = fresh.get("catalog_pose")
        if fitted is None:
            return dict(outcome, status="no_verified_grasp_pose", grasp_refit=fresh)
        btm = nominal[0, 2] + .004
        front = front_support_margin(published / "scene/shelf_metal_lateral_gap2.glb", btm, fitted)["deck_front_y_m"]
        home = np.eye(4)
        home[:3, 3] = [np.mean(nominal[:, 0]), np.mean(nominal[:, 1]), btm]
        checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
        geometry = audit_exit(checker.scene, visual_matrix(fitted), home, front,
                              float(model.z[-1]), float(model.radius.max()))
        return dict(outcome, status=geometry["status"], grasp_refit=fitted, payload_exit_geometry=geometry)
    if can_axis_mesh is not None:
        from full_shelf_supported_transfer import screen_grasps
        if can_close is not None:
            recipe = can_close["checked_recipe"]
            candidate = can_close["candidates"][recipe["candidate_index"]]
            if 4 in frames and can_exit_sha:
                from full_shelf_supported_transfer import aisle_waypoints
                preview = candidate["carry_preview"]
                home = np.eye(4)
                home[:3,3] = [*nominal[:,:2].mean(0),nominal[0,2]+.004]
                stages = aisle_waypoints(np.asarray(recipe["visual_pose_shelf"]),home,cell.front,
                                         model.z[-1],float(model.radius.max()),axis_depth_extent=True)
                if [name for name,_ in stages[:4]] != preview["completed_prefix"]:
                    raise ValueError("coffee aisle plan mismatch")
                centers = [(t[:3,3]+.5*model.z[-1]*t[:3,2]).tolist() for _,t in stages[1:3]]
                candidate = dict(candidate,carry_preview=dict(preview,gap_center=True,
                    retreat_corridor=dict(waypoints=2,payload_centers_shelf_m=centers)))
            if can_home_screen is not None:
                from full_shelf_recipe_close96 import SharedExitCheck
                from shelf_arm_frames import ShelfArmFrames
                from wine_landing29 import home_scan, home_drive_check
                from recovery import Rejected as StopScreen
                preview = can_home_screen["return_preview"]
                if "unload_archive" in can_home_screen:
                    from full_shelf_recipe_close96 import checked_landing_row, centered_unload_path, release_envelope
                    source = can_home_screen["unload_archive"]
                    state = source["descent"]["settled_state"]
                    checker = SharedExitCheck(hold.env,target,matrix(shelf),planner)
                    checker.start[checker.indices] = state["arm_rad"]
                    checker.start[checker.jaws] = state["jaws_m"]
                    checker.shelf_arm_frames = ShelfArmFrames(checker,cell)
                    pose = np.asarray(source["descent"]["supported_fit"]["pose"])
                    last = np.asarray(source["descent"]["trace"][-1]["commanded_rad"])
                    dt = float(hold.env.control_timestep)
                    audit = dict(status="unload_geometry_rejected",simulated_commands=0,task_success=False)
                    if source.get("unload",{}).get("trace"):
                        fk = checker.pp.pinocchio_model
                        links = [fk.get_link_names().index(side+"_gripper_finger_link") for side in ("l","r")]
                        slot = np.linalg.inv(checker.scene.plan_from_slot)
                        # Fixed finger witnesses at the nominal grasp height, not contact sensors.
                        axis = np.asarray(source["unload"]["centering"]["axis_slot"])
                        center = pose[:3,3]+model.z[-1]*.77*pose[:3,2]
                        points = np.array([np.r_[center+s*axis*model.radius.max(),1.] for s in (1,-1)])
                        records = audit["finger_motion_um"] = []
                        for i,t in enumerate([state]+source["unload"]["trace"]):
                            sample = checker.start.copy()
                            sample[checker.indices] = t["arm_rad"]
                            sample[checker.jaws] = t["jaws_m"]
                            fk.compute_forward_kinematics(sample)
                            frames = np.array([slot@fk.get_link_pose(l).to_transformation_matrix() for l in links])
                            if i==0:
                                local = np.linalg.inv(frames)@points[:,:,None]
                            delta = ((frames@local)[:,:,0]-points)[:,:3]
                            if not np.isfinite(delta).all():
                                raise ValueError("invalid pad motion")
                            records.append((delta*1e6).tolist())
                    try:
                        row = checked_landing_row(source["live_landing"])
                        jaws = np.asarray(row["release"]["opening_jaws_m"])
                        reference = np.repeat(jaws.mean(axis=1,keepdims=True),2,axis=1)
                        drives,_,_ = release_envelope(state["grip"],state["jaws_m"],reference,dt,slow_unload=True)
                        from carry_check import contact_depths
                        audit["bias_scan"] = []
                        for fraction in np.linspace(0,1,21):
                            sample = checker.start.copy()
                            sample[checker.indices] += fraction*(last-sample[checker.indices])
                            checker.place(pose,sample)
                            hits = contact_depths(checker.world)
                            audit["bias_scan"].append(dict(fraction=float(fraction),
                                contacts=[[*pair,float(depth)] for pair,depth in hits.items()]))
                        route = centered_unload_path(checker,pose,drives,dt,last,audit)
                        audit.update(status="unload_geometry_checked",samples=len(route))
                    except StopScreen as exc:
                        audit["reason"] = str(exc)
                    return dict(outcome,status=audit["status"],physical=audit)
                leveled = can_home_screen.get("level_screen",False)
                if 4 in frames:
                    from can_axis_sequence import paired_hover_witness
                    folder = Path(can_home_screen["archive"])
                    old = read_views(folder/"recipe_return_aisle.npz",inv)
                    current = read_views(folder/("recipe_level.npz" if leveled else "recipe_return_hover.npz"),inv)
                    fit = can_home_screen["level"]["landing_fit"] if leveled else preview["profile_checks"][-1]
                    witness = paired_hover_witness(old["wrist"][3],preview["aisle"]["refinement"],
                                                   current,fit,profile)
                    archived = dict(refinement=fit,measured_jaws_m=can_home_screen["measured_jaws_m"])
                else:
                    archived = preview["hover"]
                pose = np.asarray(archived["refinement"]["pose"])
                tip = (can_home_screen["level"]["trace"] if leveled else can_home_screen["return_trace"])[-1]
                checker = SharedExitCheck(hold.env,target,matrix(shelf),planner)
                checker.start[checker.indices] = tip["measured_rad"]
                checker.start[checker.jaws] = archived["measured_jaws_m"]
                checker.shelf_arm_frames = ShelfArmFrames(checker,cell)
                audit = dict(status="coffee_home_rejected",simulated_commands=0,task_success=False)
                try:
                    ref = audit["reference"] = upright_can_reference(before,nominal,profile)
                    center = nominal[:,0].mean()
                    depth = ref["depth_span_m"][0]
                    home = np.array([np.median(np.asarray(ref["xy_m"])[:,0]),depth])
                    audit["home_m"] = home.tolist()
                    if 4 in frames:
                        from shelf_base_repair import support_mesh
                        audit["paired_witness"] = witness
                        from full_shelf_recipe_close96 import coffee_level_plan
                        from wine_landing29 import dry_landing
                        mesh = support_mesh(target)
                        deck = float(nominal[0,2]+.004)
                        audit["level"] = {}
                        home[1] = np.mean(ref["depth_span_m"])
                        audit["home_m"] = home.tolist()
                        start = checker.start.copy()
                        if leveled:
                            goal = np.asarray(can_home_screen["level"]["goal"])
                            if not (fit["tilt_deg"]<=.25 and np.linalg.norm(pose[:3,3]-goal[:3,3])<=.001):
                                raise StopScreen("level pose outside target")
                            end,desired = start.copy(),pose.copy()
                        else:
                            path, end, desired = coffee_level_plan(checker,pose,np.asarray(tip["commanded_rad"]),
                                home,deck,mesh,float(hold.env.control_timestep),audit["level"])
                        plan = audit["landing"] = dry_landing(checker,pose,start,desired,end,model,mesh,
                            deck,cell.front,open_reference=recipe["measured_start_jaws_m"],
                            contact_conditioned=True,seek_support=True)
                        audit.update(status=plan["status"],reason=plan.get("reason"))
                        return dict(outcome,status=audit["status"],physical=audit)
                    audit["grid"] = offline_slot_envelope(checker.scene,pose,center,depth,"BlackCoffeeCan:0:2:6:1")
                    q0 = checker.start.copy()
                    home_scan(checker,q0,pose,home,0,audit)
                    commands = home_drive_check(checker,q0,pose,np.asarray(tip["commanded_rad"]),
                                                audit,float(hold.env.control_timestep))
                    audit.update(status="coffee_home_geometry_only",checked_commands=len(commands))
                except StopScreen as exc:
                    audit["reason"] = str(exc)
                return dict(outcome,status=audit["status"],physical=audit)
            if can_snapshot is not None:
                from full_shelf_recipe_close96 import return_preview, return_commands, SharedExitCheck
                from shelf_arm_frames import ShelfArmFrames
                turn = can_snapshot["retreat"][-1]
                last = np.asarray(turn["trace"][-1]["commanded_rad"])
                actual = np.asarray(turn["trace"][-1]["measured_rad"])
                checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
                checker.start[checker.indices] = actual
                checker.start[checker.jaws] = can_snapshot["preload_trace"][-1]["measured_m"]
                checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
                audit = dict(jaw_source="preload", simulated_commands=0)
                plan = dict(candidate["carry_preview"], coffee=True, front_offset_m=.008,
                            upright_dimensions=(float(model.z[-1]),float(model.radius.max())))
                if plan.get("gap_center"):
                    checker.start[checker.jaws] = can_snapshot["measured_jaws_m"]
                    audit.update(jaw_source="held_turn",reference=upright_can_reference(before,nominal,profile))
                    plan["front_offset_m"] = 0.
                try:
                    return_preview(checker, checker, visual_matrix(turn["end"]), last, actual, plan, audit)
                    if plan.get("gap_center"):
                        xy = np.asarray(audit["reference"]["xy_m"])
                        projected = np.asarray(audit["projected_bases_m"][-1])
                        audit["delta_from_reference_mm"] = ((projected[:2]-np.median(xy,axis=0))*1000).tolist()
                        if not (audit["peak_deg"] <= 8 and np.linalg.norm(audit["hover_error_m"]) <= .005):
                            raise Rejected("unconfirmed centered return geometry")
                    nodes = np.asarray(audit["shifted_route_rad"]) + (last-plan["prefix_arm_paths_rad"][-1][-1])
                    cut = plan["bridge_samples"]
                    for origin, segment in ((last,nodes[:cut]), (nodes[cut-1],nodes[cut:])):
                        return_commands(origin,segment,float(hold.env.control_timestep))
                    audit["status"] = "snapshot_geometry_only"
                except Rejected as exc:
                    audit.update(status="snapshot_rejected",reason=str(exc))
                return dict(outcome,status=audit["status"],physical=dict(status=audit["status"],
                            reason=audit.get("reason"),return_preview=audit,task_success=False))
            def admission(guard):
                return dict(basis="verified coffee can axis and bilateral opening", lift=bool(can_load_sha))
            motion = run_close(hold,shelf,target,before,settled,nominal,search,model,out,
                               recipe=recipe,candidate=candidate,planner=planner,slowdown=3,
                               verify_occluded=True,trace_contacts=True,admit_closure=admission,
                               encoder_closure=True,shelf_cell_root=published,
                               trace_neighbor_id="FantaSaborNaranja2L:0:2:2:1",
                               observe_station_only=can_stationary,matched_observation_control=can_stationary,
                               can_reference=(fit,frames[ticks[-1]],pixels,sequence,can_axis_mesh),
                               can_load_sha=can_load_sha, can_exit_sha=can_exit_sha, can_return_proofs=can_return_proofs,
                               can_preload_n=can_preload_n,can_land_sha=can_land_sha)
            return dict(outcome,status=motion["status"],physical=motion)
        result = screen_grasps(hold,shelf,target,fit,tracked_points,nominal,model,planner,
                               check_approach=True,diagnose=True,
                               approach_mode="can_center_oblique" if 4 in frames else "can_lower_oblique",
                               recenter=True,aisle_front_y=cell.front,reverse_return=True,
                               free_return_yaw=True,axis_depth_extent=True,staged_insertion=True,
                               raise_during_withdrawal=raised_withdrawal,
                               search_retreat_corridor=search_retreat_corridor,
                               aisle_lateral_offset_m=aisle_lateral_offset_m,shelf_cell=cell)
        return dict(outcome,status=result["status"],screen=dict(grasp_screen=result))
    if oblique_proof is not None:
        check = oblique_proof["screen"]
        outcome["oblique_proof_sha256"] = oblique_proof["sha"]
    else:
        check = dry_grasp(hold, shelf, target, before, settled, nominal, expanded, model, out, planner=planner,
                      approach_mode=recovery_band, recenter=True, reverse_return=True, free_return_yaw=True,
                      deck_mesh=published / "scene/shelf_metal_lateral_gap2.glb",
                      connected_depth_refit=True, axis_depth_extent=True, staged_insertion=True,
                      raise_during_withdrawal=raised_withdrawal,
                      search_retreat_corridor=search_retreat_corridor,
                      aisle_lateral_offset_m=aisle_lateral_offset_m,
                      return_forward_offset_m=return_forward_offset_m,
                      shelf_cell_root=published)
    outcome["screen"] = check
    if check["status"] != "grasp_and_hover_geometry_checked":
        return dict(outcome, status=check["status"])
    if grasp_screen_only:
        return dict(outcome, status="grasp_and_hover_geometry_checked")
    screen = check["grasp_screen"]
    recipe = screen["checked_recipe"]
    candidate = screen["candidates"][recipe["candidate_index"]]
    if recovery_band != "pad_depth":
        keys = ("offset_m", "approach_angle_deg", "jaw_side", "insertion_radius_fraction", "closure_axis_tilt_deg")
        approved = {"base_oblique":(-.019,-68.,1.,.67,-8.), "yogurt_gap":(-.010,-68.,1.,.81,-8.)}
        if (tuple(candidate.get(k) for k in keys) != approved.get(recovery_band)
                or not candidate.get("matched_pads") or candidate["approach"]["status"] != "open_approach_checked"
                or candidate["carry_preview"]["status"] != "dry_transfer_to_hover_verified"):
            return dict(outcome, status="unreviewed_oblique_grasp")
        recipe = dict(recipe, oblique_bounded_trim=True)
        if recovery_band=="yogurt_gap" and oblique_proof is not None:
            candidate = dict(candidate,approach_mode_gap_lift=True)
    def admit_oblique(guard):
        return dict(basis="same-run RGB-D oblique grasp and checked hover",
                    candidate_index=recipe["candidate_index"])
    encoder = oblique_close_mode == "encoder"
    motion = run_close(hold, shelf, target, before, settled, nominal, expanded, model, out,
                       recipe=recipe, candidate=candidate, planner=planner, slowdown=3,
                       verify_occluded=True, trace_contacts=True, connected_refit=True,
                       small_increment=recovery_band == "base_oblique" and oblique_close_mode == "trim",
                       balance_jaw=oblique_close_mode == "balance", encoder_closure=encoder,
                       admit_closure=admit_oblique if encoder else None,
                       lift_proof=oblique_proof is not None,
                       yogurt_lift_sha=oblique_proof.get("lift") if oblique_proof else None,
                       yogurt_retreat_sha=oblique_proof.get("retreat") if oblique_proof else None,
                       righting_sha=oblique_proof.get("turn") if oblique_proof else None,
                       return_sha=oblique_proof.get("return") if oblique_proof else None,
                       bridge_sha=oblique_proof.get("bridge") if oblique_proof else None,
                       landing_asset=oblique_proof.get("level_asset") if oblique_proof else None,
                       home_sha=oblique_proof.get("gap_landing") if oblique_proof else None,
                       yogurt_trim_sha=oblique_proof.get("yogurt_trim") if oblique_proof else None,
                       home_trim_sha=oblique_proof.get("home_trim") if oblique_proof else None,
                       payload_sha=oblique_proof.get("payload") if oblique_proof else None,
                       lower_sha=oblique_proof.get("gap_landing") if oblique_proof else None,
                       release_at_home=bool(oblique_proof and oblique_proof.get("gap_landing")),
                       stage_sha=oblique_proof.get("stage") if oblique_proof else None,
                       live_stage=bool(oblique_proof and oblique_proof.get("live_stage")),
                       yogurt_load=encoder and oblique_proof is not None, shelf_cell_root=published)
    return dict(outcome, status=motion["status"], physical=motion,
                approach_commands=motion["approach_commands"], closure_commands=motion["closure_commands"])


def offline_slot_envelope(scene, hover, center, depth, rear_name):
    """Record vetoes for a fixed grid; never return poses to a controller."""
    from scipy.spatial.transform import Rotation
    rows = []
    for dx in (-2., -1., 0., 1., 2.):
        counts = dict(nominal_clear=0, inward_clear=0, rear_hit=0)
        for yaw in np.linspace(-30., 30., 241):
            candidate = hover.copy()
            candidate[:3,:3] = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ hover[:3,:3]
            candidate[0,3] = center + dx*.001
            candidate[1,3] = depth
            hits = scene.contacts(candidate)
            if not hits:
                counts["nominal_clear"] += 1
            candidate[1,3] += .001
            inward = scene.contacts(candidate)
            if not inward:
                counts["inward_clear"] += 1
            if rear_name in str(inward):
                counts["rear_hit"] += 1
        rows.append(dict(dx_mm=dx, **counts))
    return rows


def offline_withdrawal(checker, q, pose, support, deck, physical, dt):
    from carry_check import verify_sweep
    from recovery import Rejected
    from full_shelf_recipe_close96 import return_commands
    from screen_roll_release96 import near_upright_settling_samples, outward_retreat_ik
    from wine_landing29 import contact_conditioned_screen
    audit = dict(status="withdrawal_rejected", executed=0, lanes=[])
    try:
        opened = q.copy()
        opened[checker.jaws] = physical["stage_open_stop_m"]
        checker.place(pose, opened)
        retreat = outward_retreat_ik(checker, pose, opened, distance_m=.025)
        start = q[checker.indices]
        last = np.asarray(physical["descent"]["trace"][-1]["commanded_rad"])
        bias = last-start
        if not np.max(abs(bias)) <= .005:
            raise Rejected("unsettled arm")
        commands = return_commands(last, retreat+bias, dt)
        limits = np.asarray(checker.pp.joint_limits)[checker.indices]
        paths = []
        for dx, dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
            candidate = pose.copy()
            candidate[:2,3] += np.array([dx,dy])*.001
            paths.append(near_upright_settling_samples(candidate,support.vertices))
        for origin, route in ((start,commands-bias),(last,commands)):
            lane = checker.shelf_arm_frames.audit(origin,route)
            if lane["status"] != "shelf_arm_frames_passed" or not np.all((route>=limits[:,0]) & (route<=limits[:,1])):
                raise Rejected("withdrawal outside arm envelope")
            for poses in paths:
                for variant in poses:
                    checker.place(variant,opened)
                    verify_sweep(checker.world,origin,route,{})
            audit["lanes"].append(dict(samples=len(route), variants=25))
        result = contact_conditioned_screen(checker,q,paths,opened[checker.jaws],retreat,support,
                                             -.25117233395576477,deck,audit_pad_envelope=True)
        audit["geometry"] = result
        if result["status"] == "pad_envelope_audit_passed" and len(result["variants"]) == 10:
            audit["status"] = "offline_withdrawal_clear"
    except Rejected as exc:
        audit["reason"] = str(exc)
    finally:
        checker.place(pose,q)
    return audit


def supported_snapshot_audit(hold, shelf, target, planner, cell, nominal, snapshot):
    from shared_exit import SharedExitCheck
    from shelf_arm_frames import ShelfArmFrames
    from shelf_base_repair import support_mesh
    from short_bottle_upright_audit import read_views
    from wine_landing29 import measured_deck, release_floor_gate, audit_coupled_opening
    source, folder = snapshot
    r = source["active_view"]["physical"]
    state = r["descent"]["settled_state"]
    views = read_views(folder / "recipe_lower.npz", np.asarray(source["shelf_from_world"]))
    fit = r["descent"]["supported_fit"]
    pose = np.asarray(fit["pose"])
    deck = float(nominal[0,2] + .004)
    planes = measured_deck(views, pose[:2,3], deck)
    support = support_mesh(target)
    result = dict(status="offline_supported_geometry", planes=planes)
    # Audit-only convex hull, never supply the back bottle's simulator pose to control.
    result["support_vertices_m"] = support.vertices.tolist()
    result["slot_center_x_m"] = float(nominal[:,0].mean())
    from full_shelf_recipe_close96 import stage_contact_check
    home = read_views(folder / "recipe_home.npz", np.asarray(source["shelf_from_world"]))
    estimate = views["wrist"][3] @ np.linalg.solve(home["wrist"][3], r["home"]["fit"]["pose"])
    result["hold_support_ticks"] = r["descent"]["hold_support_ticks"]
    stage_contact_check(views, fit, estimate, support, deck, result)
    result["footprints"] = [release_floor_gate(pose, support, -.25117233395576477, z)
                            for z in [deck] + [row["z_m"] for row in planes]]
    checker = SharedExitCheck(hold.env, target, matrix(shelf), planner)
    checker.shelf_arm_frames = ShelfArmFrames(checker, cell)
    q = checker.start.copy()
    q[checker.indices] = state["arm_rad"]
    q[checker.jaws] = state["jaws_m"]
    result["opening"] = audit_coupled_opening(checker, pose, q, state["grip"], r["stage_open_stop_m"],
                                              float(hold.env.control_timestep))
    result["slot_envelope_audit_only"] = offline_slot_envelope(
        checker.scene, np.asarray(r["home"]["fit"]["pose"]), result["slot_center_x_m"],
        r["home"]["home_xy"][1]+.002, "YogurtDrinkBottle:0:3:11:1")
    result["withdrawal"] = offline_withdrawal(checker, q, pose, support, deck, r, float(hold.env.control_timestep))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "aligned-stations", "planner", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--level", type=float, choices=(1., 1.19), required=True)
    p.add_argument("--side-bottle", choices=PILOT_ITEMS, default=CASE)
    p.add_argument("--can-axis-screen", action="store_true")
    p.add_argument("--can-axis-close", type=Path)
    p.add_argument("--can-stationary", action="store_true")
    p.add_argument("--can-quiet", action="store_true")
    p.add_argument("--can-load-proof", type=Path)
    p.add_argument("--can-exit-proof", type=Path)
    p.add_argument("--can-snapshot", type=Path)
    p.add_argument("--can-return-proof", type=Path)
    p.add_argument("--can-home-screen", type=Path)
    p.add_argument("--can-level-screen",action="store_true")
    p.add_argument("--can-unload-screen",type=Path)
    p.add_argument("--trimmed-archive",action="store_true")
    p.add_argument("--release-archive",action="store_true")
    p.add_argument("--can-land-proof",type=Path)
    p.add_argument("--can-support-proof",type=Path)
    p.add_argument("--row-gap3", action="store_true")
    p.add_argument("--gap-force-pair",type=Path)
    p.add_argument("--gap-center",action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--live-outward-refit", action="store_true")
    modes.add_argument("--outward-observe-only", action="store_true")
    modes.add_argument("--audit-exit-only", action="store_true")
    modes.add_argument("--shoulder-screen", action="store_true")
    p.add_argument("--oblique-shoulder-screen", action="store_true")
    p.add_argument("--staggered-torque-screen", action="store_true")
    p.add_argument("--head-shoulder-visibility-only", action="store_true")
    p.add_argument("--fused-shoulder-screen", action="store_true")
    p.add_argument("--opposite-side-bump", action="store_true")
    p.add_argument("--minor-bump-strength", type=float, choices=(.25, .5, .75), default=None)
    p.add_argument("--minor-bump-direction", choices=("side", "aisle", "side-outward", "side-away", "side-away-more"),
                   default="side")
    p.add_argument("--low-bump", action="store_true")
    p.add_argument("--upright-push-screen", action="store_true")
    p.add_argument("--upright-rolled-pad", action="store_true")
    p.add_argument("--upright-mesh-pad", action="store_true")
    p.add_argument("--upright-entry-receipt", type=Path)
    p.add_argument("--upright-entry-sha256")
    p.add_argument("--upright-entry-slow", action="store_true")
    p.add_argument("--upright-return-2d", action="store_true")
    p.add_argument("--upright-return-contact", action="store_true")
    p.add_argument("--upright-return-follow", action="store_true")
    p.add_argument("--upright-hold-receipt", type=Path)
    p.add_argument("--upright-hold-sha256")
    p.add_argument("--upright-trace-receipt", type=Path)
    p.add_argument("--upright-trace-sha256")
    p.add_argument("--upright-stock-wake-control", choices=("front", "second", "all", "staged"))
    p.add_argument("--upright-prequiet-receipt", type=Path)
    p.add_argument("--upright-prequiet-sha256")
    p.add_argument("--upright-prequiet-mode", choices=("all", "front"), default="all")
    p.add_argument("--upright-gap-audit", action="store_true")
    p.add_argument("--upright-rear-head-scan", action="store_true")
    p.add_argument("--upright-rear-head-baseline", action="store_true")
    p.add_argument("--upright-outward-lane-study", action="store_true")
    p.add_argument("--upright-weak-head-audit", choices=("level", "raised"))
    p.add_argument("--upright-weak-head-first-touch", action="store_true")
    p.add_argument("--upright-lateral-empty-receipt", type=Path)
    p.add_argument("--upright-lateral-empty-sha256")
    p.add_argument("--upright-lateral-wake-study", choices=("front", "all"))
    p.add_argument("--water-upright-geometry", action="store_true")
    modes.add_argument("--water-open-receipt", type=Path)
    p.add_argument("--water-clamp-proof", type=Path)
    p.add_argument("--water-lift-proof", type=Path)
    p.add_argument("--water-target-n", type=int, choices=(12, 38))
    p.add_argument("--water-trim-gain", type=float, choices=(.6, .9))
    p.add_argument("--water-withdraw-proof", type=Path)
    p.add_argument("--water-load-cap", type=int, choices=(5, 10, 15, 20, 50),
                   help="Per-finger simulation ceiling in N (default 50 for a reviewed water lift)")
    p.add_argument("--water-station-control", action="store_true")
    p.add_argument("--water-wake-front", action="store_true")
    p.add_argument("--water-awake-settle", action="store_true")
    p.add_argument("--water-rewake-series", action="store_true")
    p.add_argument("--water-prewake", action="store_true")
    p.add_argument("--water-continuous", action="store_true")
    p.add_argument("--water-bilateral-geometry",
                   choices=("body", "pad_depth", "water_front_depth", "water_local_hover", "body_local_hover",
                            "water_staged_hover", "water_landing_grid", "water_setdown", "water_release_exit"))
    modes.add_argument("--one-pad-screen", action="store_true")
    modes.add_argument("--one-pad-moment-only", action="store_true")
    modes.add_argument("--overhead-pair-moment", action="store_true")
    p.add_argument("--overhead-pair-portfolio", action="store_true")
    modes.add_argument("--overhead-geometry-proof", type=Path)
    modes.add_argument("--rebase-command-audit", type=Path)
    p.add_argument("--rebase-command-sha256")
    p.add_argument("--rebase-hold-trim-screen", action="store_true")
    p.add_argument("--rebase-contact-depth-grid", action="store_true")
    p.add_argument("--rebase-pad-angle-grid", action="store_true")
    p.add_argument("--audit-held-camera-offsets", action="store_true")
    p.add_argument("--overhead-geometry-sha256")
    p.add_argument("--overhead-free-approach", action="store_true")
    p.add_argument("--cap-moment-proof", type=Path)
    p.add_argument("--cap-moment-sha256")
    p.add_argument("--cap-relocation-grid", action="store_true")
    p.add_argument("--cap-post-bypass", action="store_true")
    modes.add_argument("--underbody-tip-screen", action="store_true")
    p.add_argument("--raised-tip-screen", action="store_true")
    p.add_argument("--aisle-tip-approach", action="store_true")
    p.add_argument("--stage-aisle-tip-yaw", action="store_true")
    p.add_argument("--stage-aisle-tip-pull", action="store_true")
    p.add_argument("--opposite-tip-flank", action="store_true")
    p.add_argument("--clearance-tip-wrist", action="store_true")
    p.add_argument("--exterior-tip-palm", action="store_true")
    p.add_argument("--exterior-tip-posts", action="store_true")
    p.add_argument("--park-tip-finger", action="store_true")
    p.add_argument("--compare-tip-apertures", action="store_true")
    modes.add_argument("--inventory-audit", action="store_true")
    modes.add_argument("--active-end-view", action="store_true")
    p.add_argument("--active-end-view-await-quiet", action="store_true")
    modes.add_argument("--fixture-placement", type=Path)
    p.add_argument("--fixture-placement-sha256")
    p.add_argument("--fixture-candidate-index", type=int, choices=(0, 1, 7, 8), default=0)
    p.add_argument("--fixture-passive-control", action="store_true")
    p.add_argument("--fixture-await-quiet", action="store_true")
    p.add_argument("--fixture-passive-reference", type=Path)
    p.add_argument("--fixture-passive-reference-sha256")
    p.add_argument("--shoulder-slide-proof", type=Path)
    p.add_argument("--shoulder-slide-proof-sha256")
    modes.add_argument("--landing-recipe", type=Path)
    p.add_argument("--landing-recipe-sha256")
    p.add_argument("--verified-standing-receipt", type=Path)
    p.add_argument("--verified-standing-sha256")
    p.add_argument("--audit-landing-contact", type=Path)
    p.add_argument("--audit-landing-contact-sha256")
    p.add_argument("--jaw-refine-mm", type=float, choices=(0., .25), default=0.)
    p.add_argument("--live-lift-proof", type=Path)
    p.add_argument("--yogurt-load", action="store_true")
    p.add_argument("--yogurt-lift-receipt", type=Path)
    p.add_argument("--yogurt-retreat-proof", type=Path)
    p.add_argument("--yogurt-righting-proof", type=Path)
    p.add_argument("--yogurt-return-proof", type=Path)
    p.add_argument("--bridge-snapshot-only", action="store_true")
    p.add_argument("--gap-landing-check", action="store_true")
    p.add_argument("--gap-depth-reference", type=Path)
    p.add_argument("--gap-trim-preview", type=Path)
    p.add_argument("--home-trim-preview", type=Path)
    p.add_argument("--payload-preview", type=Path)
    p.add_argument("--payload-proof", type=Path)
    p.add_argument("--home-trim-proof", type=Path)
    p.add_argument("--gap-trim-proof", type=Path)
    p.add_argument("--gap-landing-proof", type=Path)
    p.add_argument("--pad-snapshot", type=Path)
    p.add_argument("--home-probe", action="store_true")
    p.add_argument("--rear-audit", action="store_true")
    p.add_argument("--pitch-probe", choices=["pitch", "faces", "base"])
    p.add_argument("--rear-passive", choices=["baseline","impact"])
    p.add_argument("--flat-passive", action="store_true")
    p.add_argument("--shelf-bases", choices=["reference", "passive", "recovery", "clearance"])
    p.add_argument("--recovery-band", choices=["base_shallow", "base_tilt", "base_top", "base_oblique","yogurt_gap"])
    p.add_argument("--oblique-close-mode", choices=["trim", "encoder", "balance"])
    p.add_argument("--oblique-hold-proof", type=Path)
    p.add_argument("--oblique-lift-proof", type=Path)
    p.add_argument("--oblique-retreat-proof", type=Path)
    p.add_argument("--oblique-turn-proof", type=Path)
    p.add_argument("--oblique-turn-sha256")
    p.add_argument("--paired-release-check", action="store_true")
    p.add_argument("--oblique-bridge-check", action="store_true")
    p.add_argument("--oblique-pad-audit", action="store_true")
    p.add_argument("--oblique-slot-check", action="store_true")
    p.add_argument("--oblique-stage-check", action="store_true")
    p.add_argument("--stage-pad-boundary", action="store_true")
    p.add_argument("--oblique-return-proof", type=Path)
    p.add_argument("--oblique-bridge-proof", type=Path)
    p.add_argument("--oblique-hover-proof", type=Path)
    p.add_argument("--oblique-stage-proof", type=Path)
    p.add_argument("--live-stage96", action="store_true")
    p.add_argument("--flat-screen", action="store_true")
    p.add_argument("--home-proof", type=Path)
    p.add_argument("--release-at-home", action="store_true")
    p.add_argument("--lower-proof", type=Path)
    p.add_argument("--bridge-proof", type=Path)
    p.add_argument("--live-lift-proof-sha256")
    p.add_argument("--first-slide-receipt", type=Path)
    p.add_argument("--first-slide-sha256")
    p.add_argument("--reviewed-third-stage", action="store_true")
    p.add_argument("--righting-receipt", type=Path)
    p.add_argument("--righting-receipt-sha256")
    p.add_argument("--relocation-receipt", type=Path)
    p.add_argument("--relocation-receipt-sha256")
    p.add_argument("--tangent-relocation-receipt", type=Path)
    p.add_argument("--tangent-relocation-receipt-sha256")
    p.add_argument("--staged-relocation-receipt", type=Path)
    p.add_argument("--staged-relocation-receipt-sha256")
    p.add_argument("--rebased-relocation-receipt", type=Path)
    p.add_argument("--rebased-relocation-receipt-sha256")
    p.add_argument("--audit-held-depth-truth", action="store_true")
    p.add_argument("--supported-roll", choices=("geometry", "placement", "clipped-placement", "inboard-slide", "verified-endpoint",
                                               "aisle-yaw", "first-segment",
                                               "held-views", "fused-first", "inboard-nudge", "inboard-feedback",
                                               "inboard-2mm-feedback", "local-torque"))
    p.add_argument("--raised-withdrawal", action="store_true")
    p.add_argument("--search-retreat-corridor", action="store_true")
    p.add_argument("--aisle-lateral-offset-m", type=float, choices=(-.05, 0.), default=0.)
    p.add_argument("--grasp-screen-only", action="store_true")
    p.add_argument("--arm-bump-preview", action="store_true")
    p.add_argument("--arm-empty-proof", type=Path)
    p.add_argument("--arm-touch-proof", type=Path)
    p.add_argument("--arm-pivot-screen", type=Path)
    p.add_argument("--return-forward-mm", type=int, choices=(0, 2), default=0)
    p.add_argument("--host", choices=("29", "96"), default="96")
    a = p.parse_args()
    if a.oblique_shoulder_screen and (not a.shoulder_screen or a.shoulder_slide_proof or a.side_bottle != CASE):
        p.error("oblique shoulder screening requires the directly observed original short bottle")
    if a.staggered_torque_screen and (not a.shoulder_screen or a.oblique_shoulder_screen
                                      or a.head_shoulder_visibility_only or a.side_bottle != CASE):
        p.error("staggered torque screening requires a dedicated dry short-bottle trial")
    if a.head_shoulder_visibility_only and (not a.shoulder_screen or a.shoulder_slide_proof or a.side_bottle != CASE):
        p.error("head shoulder observation requires the directly observed original short bottle")
    if a.fused_shoulder_screen and (not a.oblique_shoulder_screen or a.head_shoulder_visibility_only):
        p.error("live depth fusion is only used for the dry oblique shoulder screen")
    if a.opposite_side_bump and (not a.oblique_shoulder_screen or a.fused_shoulder_screen):
        p.error("opposite disturbance is only used for the fixed-camera dry oblique comparison")
    if a.raised_tip_screen and not a.underbody_tip_screen:
        p.error("raised fingertip poses require the dry underbody support screen")
    if a.aisle_tip_approach and not a.raised_tip_screen:
        p.error("an aisleward fingertip stand-off requires the raised dry support comparison")
    if a.stage_aisle_tip_yaw and not (a.aisle_tip_approach and a.shoulder_slide_proof):
        p.error("virtual tip yaw needs the verified inboard stage and dry aisle support comparison")
    if a.stage_aisle_tip_pull and not a.stage_aisle_tip_yaw:
        p.error("the virtual aisle pull is only used before the dry raised-tip yaw comparison")
    if a.opposite_tip_flank and not (a.raised_tip_screen and not a.aisle_tip_approach):
        p.error("opposite flank is only available in the separate dry raised fingertip comparison")
    if a.clearance_tip_wrist and not a.opposite_tip_flank:
        p.error("clearance wrist is limited to the dry opposite flank comparison")
    if a.exterior_tip_palm and not (a.host == "96" and a.clearance_tip_wrist and a.side_bottle == CASE):
        p.error("exterior palm is limited to the original dry 96 underside trial")
    if a.exterior_tip_posts and not a.exterior_tip_palm:
        p.error("fixture box diagnostic requires the exterior palm constraints")
    if a.park_tip_finger and not a.exterior_tip_posts:
        p.error("idle finger screening requires the original exterior fixture diagnostic")
    if a.compare_tip_apertures and not a.park_tip_finger:
        p.error("aperture screening requires the exterior idle-finger diagnostic")
    if bool(a.cap_moment_proof) != bool(a.cap_moment_sha256) or (a.cap_moment_proof and not (
            a.underbody_tip_screen and a.host == "96" and a.level == 1. and not a.raised_tip_screen
            and not a.shoulder_slide_proof and a.side_bottle == CASE)):
        p.error("cap geometry requires the matching dry 96 moment proof and original pose")
    if a.cap_relocation_grid and not a.cap_moment_proof:
        p.error("the geometry-only position grid requires the SHA-pinned cap moment candidates")
    if a.cap_post_bypass and not a.cap_relocation_grid:
        p.error("the lateral-first post bypass is available only in the geometry-only position grid")
    if bool(a.overhead_geometry_proof) != bool(a.overhead_geometry_sha256) or (a.overhead_geometry_proof and not (
            a.host == "96" and a.level == 1. and a.side_bottle == CASE)):
        p.error("upper pinch screening requires the pinned moment proof from the original 96 case")
    if a.overhead_free_approach and not a.overhead_geometry_proof:
        p.error("free approach angle is limited to the dry pinned upper pinch candidate")
    if a.overhead_pair_portfolio and not (a.overhead_pair_moment and a.host == "96" and a.level == 1.
                                          and a.side_bottle == CASE):
        p.error("overhead pair portfolio is limited to the dry 96 side-fall torque envelope")
    if bool(a.rebase_command_audit) != bool(a.rebase_command_sha256) or (a.rebase_command_audit and not (
            a.host == "29" and a.level == 1. and a.side_bottle == CASE)):
        p.error("command audit requires the verified 29 original station and pinned rebase report")
    if a.rebase_hold_trim_screen and not a.rebase_command_audit:
        p.error("stationary trim endpoints require a pinned dry rebase audit")
    if a.rebase_contact_depth_grid and not a.rebase_hold_trim_screen:
        p.error("contact depth window is limited to stationary trim endpoint diagnosis")
    if a.rebase_pad_angle_grid and not a.rebase_contact_depth_grid:
        p.error("pad angle diagnosis requires the full stationary depth grid")
    if a.active_end_view_await_quiet and not a.active_end_view:
        p.error("quiet waiting is only enabled for the observation-only arm path")
    if a.water_withdraw_proof:
        if not (a.host == "29" and a.water_lift_proof and a.water_target_n == 12
                and a.water_trim_gain == .9 and a.water_load_cap == 50):
            p.error("water withdrawal requires the reviewed 29 lift profile")
        proof_sha = "3430e94f94763b5cdc4ebe7f1733c380d7b13738d7c4dadae2111f180cde9c8e"
        lifted = json.loads(checked(a.water_withdraw_proof, proof_sha))["trials"][0]["active_view"]["open_replay"]
        if lifted["status"] != "trial_lift_verified" or not lifted["lifted"]:
            p.error("water withdrawal needs a verified physical lift")
    if a.water_load_cap and not a.water_lift_proof:
        p.error("load trial requires the matching grip receipt")
    if a.water_lift_proof and a.water_load_cap is None:
        a.water_load_cap = 50
    if a.water_target_n and a.water_load_cap != 50:
        p.error("preload comparison requires the 50 N simulation tier")
    if a.water_lift_proof and not (a.water_clamp_proof and (a.host == "29" or a.water_load_cap)):
        p.error("water lift requires entry and clamp receipts")
    if a.water_clamp_proof and not (a.water_open_receipt and a.water_continuous):
        p.error("water clamp requires continuous water entry with matching geometry")
    if a.water_open_receipt and not (
            (a.host == "29" or (a.host == "96" and a.water_continuous))
            and a.side_bottle == "MineralWater" and a.upright_push_screen
            and a.low_bump and a.minor_bump_direction == "side-outward" and a.minor_bump_strength == .75
            and not (a.water_upright_geometry or a.upright_entry_receipt or a.outward_observe_only)):
        p.error("open-only replay requires the pinned water station and impact")
    if a.minor_bump_strength is not None and (not (a.outward_observe_only or a.upright_entry_receipt or a.water_open_receipt) or a.level != 1.):
        p.error("minor bump requires the observation mode or pinned empty-entry comparison")
    if a.low_bump and a.minor_bump_strength is None:
        p.error("low impact is only available for comparative low-amplitude observation")
    if a.upright_push_screen and not a.low_bump:
        p.error("upright push screen is only used in the low-impact observation fixture")
    if a.upright_rolled_pad and not (a.host == "29" and a.upright_push_screen
                                    and a.minor_bump_direction == "side-away-more"):
        p.error("rolled pad experiment requires the 29 upright footprint diagnostic")
    if a.upright_mesh_pad and not a.upright_rolled_pad:
        p.error("mesh pad anchor requires the pinned 29 rolled comparison")
    if bool(a.upright_entry_receipt) != bool(a.upright_entry_sha256) or (a.upright_entry_receipt and not (
            a.upright_mesh_pad and not a.outward_observe_only and a.side_bottle == CASE
            and a.minor_bump_strength == .75)):
        p.error("empty entry requires the exact 29 mesh-pad case and a SHA-pinned dry first-touch receipt")
    if a.upright_entry_slow and not a.upright_entry_receipt:
        p.error("slow entry requires the pinned empty-entry comparison")
    if a.upright_return_2d and not (a.host == "96" and a.side_bottle == CASE and a.upright_push_screen
                                   and a.outward_observe_only and a.minor_bump_direction == "side-away-more"
                                   and a.minor_bump_strength == .75):
        p.error("two-axis return is a dry 96 comparison of the matched mild short-bottle disturbance")
    if a.upright_return_contact and not a.upright_return_2d:
        p.error("two-axis contact requires the full dry two-axis support comparison")
    if a.upright_return_follow and not a.upright_return_contact:
        p.error("two-axis follow requires the nine-pose dry first-touch comparison")
    if bool(a.upright_hold_receipt) != bool(a.upright_hold_sha256) or (a.upright_hold_receipt and not (
            a.host == "29" and a.side_bottle == CASE and a.upright_push_screen and a.outward_observe_only
            and a.minor_bump_direction == "side-away-more" and a.minor_bump_strength == .75
            and not a.upright_entry_receipt)):
        p.error("matched hold needs a pinned 29 half-speed neighbor-stop report and the original mild disturbance")
    if bool(a.upright_trace_receipt) != bool(a.upright_trace_sha256) or (a.upright_trace_receipt
            and not (a.upright_entry_slow and not a.upright_hold_receipt and not a.upright_return_2d)):
        p.error("neighbor tracing requires the original pinned half-speed empty entry")
    if a.upright_stock_wake_control and not (a.upright_return_2d and not a.upright_return_contact):
        p.error("stock wake control requires the pinned no-motion 96 case")
    if bool(a.upright_prequiet_receipt) != bool(a.upright_prequiet_sha256) or (a.upright_prequiet_receipt and not (
            a.upright_entry_slow and not a.upright_hold_receipt and not a.upright_trace_receipt
            and not a.upright_return_2d and a.host == "29")):
        p.error("prequiet comparison needs the original 29 half-speed entry and matched stop evidence")
    if a.upright_prequiet_mode != "all" and not (a.upright_prequiet_receipt or a.upright_gap_audit):
        p.error("front-only quiet comparison requires the same SHA-pinned entry and contact-stop receipts")
    if a.upright_outward_lane_study and not (
            a.side_bottle == CASE and a.host in ("29", "96") and a.upright_push_screen
            and a.outward_observe_only and a.low_bump and a.minor_bump_direction == "side-outward"
            and a.minor_bump_strength in (.5, .75) and a.upright_gap_audit
            and a.upright_rear_head_scan and a.upright_prequiet_mode == "front"
            and not (a.upright_entry_receipt or a.upright_prequiet_receipt or a.upright_return_2d
                     or a.upright_stock_wake_control or a.upright_hold_receipt)):
        p.error("outward lane study observes the original shelf without arm commands")
    if a.upright_weak_head_audit and not (a.upright_outward_lane_study and a.minor_bump_strength == .75):
        p.error("weak head audit only observes the original 0.75 outward comparison")
    if a.upright_weak_head_first_touch and (not a.upright_weak_head_audit or not a.outward_observe_only):
        p.error("weak head first touch requires matched active observations")
    if bool(a.upright_lateral_empty_receipt) != bool(a.upright_lateral_empty_sha256) or (
            a.upright_lateral_empty_receipt and not (
                a.host == "29" and a.upright_weak_head_first_touch and a.upright_weak_head_audit == "raised"
                and a.upright_outward_lane_study and a.outward_observe_only)):
        p.error("lateral empty round trip requires the SHA-pinned 96 stroke receipt and matching 29 observation")
    if a.upright_lateral_wake_study and not (
            a.host == "96" and a.upright_outward_lane_study and a.upright_weak_head_audit == "level"
            and not a.upright_weak_head_first_touch):
        p.error("lateral wake study is a stationary control for the newer 96 disturbance")
    if a.water_upright_geometry and not (
            a.host in ("29", "96") and a.side_bottle == "MineralWater" and a.outward_observe_only
            and a.upright_push_screen and a.low_bump and a.minor_bump_direction == "side-outward"
            and a.minor_bump_strength == .75 and not (a.upright_gap_audit or a.upright_entry_receipt)):
        p.error("mineral-water lateral geometry is a dry-only pilot on its original shelf station")
    if a.water_bilateral_geometry and not a.water_upright_geometry:
        p.error("water bilateral geometry requires the stationary dry mineral-water fixture")
    if a.water_station_control and a.water_bilateral_geometry != "water_landing_grid":
        p.error("station control requires the no-motion water landing screen")
    if a.water_wake_front and not (a.water_station_control and a.host == "96"):
        p.error("wake comparison is restricted to the stationary water fixture on 96")
    if a.water_rewake_series and not a.water_awake_settle:
        p.error("rewake observation requires the stationary water fixture")
    if a.water_continuous and (not (a.water_open_receipt or a.water_station_control)
                               or a.water_wake_front or a.water_prewake):
        p.error("continuous water dynamics requires the original open or stationary comparison")
    if a.water_prewake and (a.water_awake_settle or a.water_bilateral_geometry not in
                            ("water_landing_grid", "water_release_exit")):
        p.error("prewake is restricted to the stationary water geometry comparisons")
    if a.water_awake_settle and not (a.host == "96" and a.water_bilateral_geometry == "water_landing_grid"
                                    and not a.water_station_control):
        p.error("awake-settle is a 96 stationary RGB-D observation only")
    if a.upright_gap_audit and not (a.upright_prequiet_mode == "front" and
            (a.upright_outward_lane_study or
            (a.upright_prequiet_receipt or (a.upright_return_2d and not a.upright_stock_wake_control
                                           and not a.upright_return_contact)))):
        p.error("gap audit only observes the original front-only prequiet comparison")
    if a.upright_rear_head_scan and not a.upright_gap_audit:
        p.error("rear head scan requires the staged observation-only gap audit")
    if a.upright_rear_head_baseline and not (a.upright_rear_head_scan and
            (a.upright_outward_lane_study or (a.host == "29" and a.upright_prequiet_receipt))):
        p.error("rear baseline scan is limited to the matched 29 prequiet comparison")
    extra_bottle_dry = (a.outward_observe_only or a.one_pad_screen or a.audit_exit_only or a.active_end_view
                        or (a.live_outward_refit and a.grasp_screen_only)
                        or (a.landing_recipe and not a.live_lift_proof))
    if a.side_bottle != CASE and not (extra_bottle_dry or a.water_open_receipt or a.can_axis_close):
        p.error("additional bottles require independently verified geometry before any live recipe")
    if a.raised_withdrawal and not a.live_outward_refit:
        p.error("--raised-withdrawal requires --live-outward-refit")
    if a.search_retreat_corridor and not a.raised_withdrawal:
        p.error("--search-retreat-corridor requires --raised-withdrawal")
    # The offsets affect the dry carry preview only. run_close stops before lifting.
    gap_close = (a.recovery_band=="yogurt_gap" and a.row_gap3 and a.host=="29"
                 and a.oblique_close_mode=="encoder"
                 and not a.oblique_stage_proof and not a.live_stage96
                 and not a.landing_recipe and a.level==1. and not a.minor_bump_strength
                 and not a.opposite_side_bump and a.raised_withdrawal and a.search_retreat_corridor)
    oblique_close = ((a.recovery_band == "base_oblique" or gap_close) and a.shelf_bases == "recovery"
                     and a.live_outward_refit and a.aisle_lateral_offset_m == -.05
                     and a.return_forward_mm == 2 and a.side_bottle == CASE)
    if a.aisle_lateral_offset_m and not (a.search_retreat_corridor and (a.grasp_screen_only or oblique_close)):
        p.error("the offset is diagnostic-only and requires a checked retreat corridor")
    if a.return_forward_mm and not (a.aisle_lateral_offset_m or a.supported_roll == "geometry"
                                    or (a.live_outward_refit and a.grasp_screen_only)):
        p.error("the return offset requires the reviewed aisle or supported geometry check")
    if a.audit_landing_contact and not a.landing_recipe:
        p.error("the contact audit requires the frozen carry recipe")
    if a.shoulder_slide_proof and not (a.shoulder_screen or a.underbody_tip_screen):
        p.error("the slide proof is only used for a hypothetical shoulder screen")
    if a.fixture_passive_control and not a.fixture_placement:
        p.error("passive comparison requires the original fixture source")
    if a.fixture_await_quiet and (not a.fixture_placement or a.fixture_passive_control):
        p.error("quiet settling only precedes a fixture comparison")
    if a.fixture_passive_reference and not a.fixture_await_quiet:
        p.error("a passive reference is only used for matched settling before a fixture comparison")
    if a.jaw_refine_mm and (not a.landing_recipe or a.audit_landing_contact):
        p.error("jaw refinement is available only for the dry landing screen")
    if a.live_lift_proof and (not a.landing_recipe or a.audit_landing_contact or a.jaw_refine_mm):
        p.error("the guarded lift needs separate frozen carry and successful landing receipts")
    if a.supported_roll and (not a.landing_recipe or a.audit_landing_contact or a.jaw_refine_mm
                             or bool(a.live_lift_proof) != (a.supported_roll in (
                                 "first-segment", "held-views", "fused-first", "inboard-nudge", "inboard-feedback",
                                 "inboard-2mm-feedback"))):
        p.error("supported checks require a frozen grasp; only a guarded first segment uses the live receipt")
    if bool(a.verified_standing_receipt) != (a.supported_roll == "verified-endpoint"):
        p.error("endpoint-join screening requires a matching SHA-pinned verified standing fixture")
    if a.first_slide_receipt and not (a.host == "29" and a.level == 1. and a.side_bottle == CASE
                                      and a.supported_roll == "inboard-2mm-feedback" and a.first_slide_sha256):
        p.error("physical continuation requires the matched, SHA-pinned 29 first-slide comparison")
    if a.reviewed_third_stage and not a.first_slide_receipt:
        p.error("the third inboard comparison requires a SHA-pinned two-segment replay")
    if bool(a.righting_receipt) != bool(a.righting_receipt_sha256) or (
            a.righting_receipt and not a.reviewed_third_stage):
        p.error("a physical righting pulse requires the SHA-pinned three-segment geometry receipt")
    if bool(a.relocation_receipt) != bool(a.relocation_receipt_sha256) or (a.relocation_receipt and (
            not a.reviewed_third_stage or a.righting_receipt)):
        p.error("the relocation requires an exclusive SHA-pinned record of the previously failed righting pulse")
    if bool(a.tangent_relocation_receipt) != bool(a.tangent_relocation_receipt_sha256) or (
            a.tangent_relocation_receipt and not a.relocation_receipt):
        p.error("jaw-tangent relocation requires the original pulse and the guarded straight-slide record")
    if bool(a.staged_relocation_receipt) != bool(a.staged_relocation_receipt_sha256) or (
            a.staged_relocation_receipt and not a.tangent_relocation_receipt):
        p.error("lead-then-aisle relocation requires the matching diagonal tracking-stop report")
    if bool(a.rebased_relocation_receipt) != bool(a.rebased_relocation_receipt_sha256) or (
            a.rebased_relocation_receipt and not a.staged_relocation_receipt):
        p.error("rebased relocation requires the matching lead-then-aisle tracking-stop report")
    if a.audit_held_depth_truth and not (
            a.side_bottle == CASE and a.level == 1. and a.live_lift_proof
            and ((a.host == "29" and a.supported_roll == "inboard-2mm-feedback" and a.rebased_relocation_receipt)
                 or (a.host == "96" and a.supported_roll == "inboard-feedback" and not a.first_slide_receipt))):
        p.error("absolute depth logging is limited to the approved stationary two-host replays")
    if a.audit_held_camera_offsets and not (a.host == "96" and a.audit_held_depth_truth):
        p.error("camera offset render audit requires the pinned stationary 96 replay")
    if a.supported_roll in ("fused-first", "inboard-nudge", "inboard-feedback", "inboard-2mm-feedback"):
        for dependency in ("post_close", "cherry_head_acquisition", "short_bottle_observation_audit"):
            try:
                importlib.import_module(dependency)
            except ImportError as exc:
                p.error(f"fused-depth motion dependency unavailable before simulation: {exc}")
    station = {"29": STATION29, "96": STATION96}[a.host]
    checked(a.aligned_stations, station)
    root = a.root.resolve(strict=True)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    case = a.side_bottle
    catalog_override = None
    if case == FANTA_CASE:
        if not (a.shelf_bases == "recovery" and ((a.live_outward_refit and a.grasp_screen_only)
                or (a.outward_observe_only and not a.upright_push_screen and a.minor_bump_strength is not None))):
            p.error("Fanta requires a repaired-shelf geometry-only visual screen")
        catalog_override = root / "shelf_recovery_assets_v01/RoboBenchMart/assets/preprocessed/fanta_naranja_2l_rotated.glb"
        checked(catalog_override, "6fe7cdc705cf485ead64cab84d0428be0c158f5a2d00b2239fcaab8da5d42812")
    selected = f"{case}_side_impulse_{a.level:.2f}" if case != CASE else f"yogurt_side_impulse_{a.level:.2f}"
    if a.arm_pivot_screen and (not a.arm_empty_proof or a.arm_touch_proof):
        p.error("isolated pivot screen needs the geometry receipt and excludes live entry")
    if a.arm_touch_proof and not a.arm_empty_proof:
        p.error("fingertip probe requires matching geometry and empty entry proofs")
    if a.arm_empty_proof and not a.arm_bump_preview:
        p.error("empty shoulder entry requires the stationary geometry screen")
    if a.arm_bump_preview:
        if not (a.host=="29" and case==CASE and a.row_gap3 and a.shelf_bases=="recovery"
                and a.live_outward_refit and a.grasp_screen_only and a.recovery_band=="yogurt_gap"):
            p.error("arm bump preview requires a stationary repaired yogurt geometry screen")
        selected = ("arm_pivot_screen" if a.arm_pivot_screen else "arm_touch_probe" if a.arm_touch_proof else
                    "arm_empty_entry" if a.arm_empty_proof else "arm_bump_geometry_only")
    if case in PREVIEWS or selected in IMPULSES:
        p.error("the diagnostic name unexpectedly collides with an existing campaign")
    PREVIEWS.add(case)
    IMPULSES[selected] = (0., 0.)
    extras = dict(planner=a.planner.resolve(strict=True), published=published)
    if a.can_stationary and not a.can_axis_close:
        p.error("stationary comparison needs the reviewed coffee path")
    if a.gap_center and not (a.can_axis_close and a.row_gap3 and not a.gap_force_pair):
        p.error("center test requires the matched approach and standard preload")
    if a.can_load_proof:
        if not a.can_axis_close or not a.can_quiet or a.can_stationary:
            p.error("coffee load proof requires quiet live closure")
        digest = ("096f291e9ce285fba2105079d5c70224e730ae5676271cc302164ea59a4b0cbb" if a.gap_center else
                  "0176137e6e2914bb99eb55ecc22e07b0d625256f6c8561c1cc2d04938f82568d" if a.row_gap3 else
                  "d327075cd3323e0e26d864d2120fc62514f9815743134894452c32670e81ad40")
        proof = json.loads(checked(a.can_load_proof, digest))
        trial, = proof["trials"]
        record = trial["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or trial["case"] != case
                or trial["slot"] != [3,7,1] or record["status"] != "grasp_confirmed_without_lift"
                or record["held_tail"] != [True]*8):
            p.error("missing confirmed coffee latch")
        extras["can_load_sha"] = digest
    if a.gap_force_pair:
        if not a.row_gap3 or not a.can_load_proof:
            p.error("requires the matched 3 mm shelf load trial")
        failed = json.loads(checked(a.gap_force_pair,"bda45d21b8eb57dd82367947dd29d078789c0e500ccda87b73382a281e0afef4"))
        stop = failed["trials"][0]["active_view"]["physical"]
        if stop["preload_target_n"] != 12 or stop["status"] != "trial_lift_guarded_stop":
            p.error("not a paired load stop")
        extras["can_preload_n"] = 38
    if a.can_exit_proof:
        if not a.can_load_proof:
            p.error("coffee exit requires closure proof")
        digest = ("4845e9f9a64bc96e00381f5b4792b134f12a1dd92996483a362638ddbb7c9267" if a.gap_center else
                  "d6e76c21d4543b04f6c213d11200ccbbe3d39b6080198b82b4947ffc11611e53")
        proof = json.loads(checked(a.can_exit_proof, digest))
        trial, = proof["trials"]
        record = trial["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or trial["case"] != case
                or trial["slot"] != [3,7,1] or record["status"] != "trial_lift_verified"
                or record["can_load_sha"] != extras["can_load_sha"] or record["observed_lift_m"] < .006
                or record["clear_of_deck_substeps"] < 40):
            p.error("coffee lift not verified")
        extras["can_exit_sha"] = digest
    if a.can_snapshot:
        if not a.can_exit_proof:
            p.error("coffee snapshot requires verified exit chain")
        turn_digest = ("4e3dff650ac2a759224eee4038b342111309a07ada9af3ccb2a19cfe2aeca494" if a.gap_center else
                       "b10f7497e5950274aea8a6cd83d1f53aae3affa615025232fa93200cfa18e0dd")
        proof = json.loads(checked(a.can_snapshot,turn_digest))
        trial, = proof["trials"]
        record = trial["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or trial["case"] != case
                or trial["slot"] != [3,7,1] or record["status"] != "coffee_held_upright"
                or record["can_exit_sha"] != extras["can_exit_sha"]):
            p.error("unverified coffee turn")
        if not a.can_return_proof:
            extras["can_snapshot"] = record
        else:
            bridge_digest = ("d415af6b054a92c96514ddec543db2b2b0005e821d32be2173aa8ff78f13356c" if a.gap_center else
                             "b2ca6e61bb7986ec100eb2512626ee517de02d809299c67ccdf7c65e70c556fa")
            bridge = json.loads(checked(a.can_return_proof, bridge_digest))
            row, = bridge["trials"]
            audit = row["active_view"]["physical"]["return_preview"]
            if (bridge["aligned_stations_sha256"] != station or row["slot"] != trial["slot"]
                    or row["case"] != case or audit["status"] != "snapshot_geometry_only"
                    or audit["peak_deg"] > 8 or audit["simulated_commands"] != 0):
                p.error("missing upright coffee bridge")
            extras["can_return_proofs"] = (turn_digest, bridge_digest)
    elif a.can_return_proof:
        p.error("coffee return requires the original turn snapshot")
    if a.can_support_proof and not a.can_land_proof:
        p.error("support requires the centered landing proof")
    if a.can_land_proof:
        if not a.gap_center or not a.can_return_proof or a.can_home_screen or a.can_stationary:
            p.error("coffee landing requires the centered live shelf")
        digest = "f59ffabdb5fe7a6f5587a52a3229d799e20c1e460d58927f2396d3f083a2893f"
        data = json.loads(checked(a.can_land_proof,digest))
        row, = data["trials"]
        physical = row["active_view"]["physical"]
        from full_shelf_recipe_close96 import checked_landing_row
        checked_landing_row(physical["landing"])
        if (data["aligned_stations_sha256"] != station or row["case"] != case or row["slot"] != [3,7,1]
                or physical["simulated_commands"] or not data.get("row_gap3")):
            p.error("invalid centered landing proof")
        extras["can_land_sha"] = digest
        if a.can_support_proof:
            from full_shelf_recipe_close96 import COFFEE_SUPPORT_SHA
            data = json.loads(checked(a.can_support_proof,COFFEE_SUPPORT_SHA))
            row, = data["trials"]
            physical = row["active_view"]["physical"]
            checked_landing_row(physical["landing"])
            if (data["aligned_stations_sha256"] != station or row["case"] != case or row["slot"] != [3,7,1]
                    or physical["simulated_commands"] or not data.get("row_gap3")
                    or physical["paired_witness"]["status"] != "paired_airborne_geometry_only"):
                p.error("invalid leveled geometry proof")
            extras["can_land_sha"] = COFFEE_SUPPORT_SHA
    if a.release_archive and not (a.trimmed_archive and a.can_unload_screen):
        p.error("release audit requires offline trimmed archive")
    if a.trimmed_archive and not a.can_unload_screen:
        p.error("trimmed archive requires offline unload screen")
    if a.can_unload_screen and not (a.can_level_screen and a.can_home_screen and a.gap_center):
        p.error("unload audit requires the offline level screen")
    if a.can_level_screen and not (a.can_home_screen and a.gap_center):
        p.error("level screen requires centered hover archive")
    if a.can_home_screen:
        if not a.can_return_proof:
            p.error("coffee screen requires the full return chain")
        data = json.loads(checked(a.can_home_screen,
            "0a3fbe4dc9974539ee82ffe375427a21e147fffce7dd5ed7ac463bcbf4c92762" if a.can_level_screen else
            "252e7cf33b2fbf069df398339be87bba89578dd40d7faedcb8e38f9da01949d9" if a.gap_center else
            "cfe05d172b8598f7c526014bfdcb8af7ec4bf62c319e5f02b683802922a2bc48"))
        row, = data["trials"]
        physical = row["active_view"]["physical"]
        if (data["aligned_stations_sha256"] != station or row["case"] != case or row["slot"] != [3,7,1]
                or physical["status"] != ("coffee_level_guarded_stop" if a.can_level_screen else
                                          "coffee_return_guarded_stop" if a.gap_center else "coffee_held_hover")
                or physical["return_sha"] != turn_digest
                or physical["bridge_sha"] != bridge_digest):
            p.error("unverified coffee hover")
        if a.gap_center:
            physical["level_screen"] = a.can_level_screen
            expected = "coffee leveling not visually confirmed" if a.can_level_screen else "can return wrist unresolved"
            if physical["return_preview"]["stage"] != "hover" or physical["reason"] != expected:
                p.error("expected recorded hover stop")
            physical["archive"] = str(a.can_home_screen.parent/(case+"_"+row["impulse"]))
        if a.can_unload_screen:
            data = json.loads(checked(a.can_unload_screen,
                "8c79ebf3e8e90f9494b450a9a2b958d34f26414b4368aa3edbe85bc7070b2379" if a.release_archive else
                "426b2155fa0397a64221b3480f0359947938cf3d4272cce151a82105d12ddc6d" if a.trimmed_archive else
                "dc927a9c698140e8f86b54d6cc1175a9c72353e9f582f8ac0e9414252d38fc91"))
            item, = data["trials"]
            source = item["active_view"]["physical"]
            if (data["aligned_stations_sha256"]!=station or not data.get("row_gap3")
                    or item["slot"]!=row["slot"] or item["case"]!=case
                    or source["descent"]["support_ticks"]<40 or not source["descent"]["grounded_witness"]):
                p.error("unverified contact archive")
            physical["unload_archive"] = source
        extras["can_home_screen"] = physical
    if a.can_axis_close:
        extras["can_stationary"] = a.can_stationary
        if not (case == "BlackCoffeeCan" and a.shelf_bases == "recovery" and a.live_outward_refit
                and a.host == "96" and a.level == 1. and not a.can_axis_screen and not a.grasp_screen_only):
            p.error("coffee closure requires the reviewed 96 fixture")
        source = json.loads(checked(a.can_axis_close,
            "7cb4d68d61b641597f6892b40e460b5016f97a6f408b9d9e857575df71c66f36" if a.gap_center else
            "5344248519ecc2889ff7c196c9c49ed245f70c342c7da388af317a529661077a" if a.row_gap3 else
            "57e7a2ef3c4c499ddece20aa12946873ad854400c4d197935818d4d237c3d7c5"))
        if bool(source.get("row_gap3")) != a.row_gap3:
            p.error("coffee shelf variant mismatch")
        prior, = source["trials"]
        if (source["aligned_stations_sha256"] != station or prior["case"] != case
                or prior["slot"] != [3,7,1] or prior["active_view"]["status"] != "grasp_and_hover_geometry_checked"):
            p.error("unverified coffee station or geometry")
        extras["can_close"] = prior["active_view"]["screen"]["grasp_screen"]
        extras["can_axis_mesh"] = root / "shelf_recovery_assets_v01/shelf/scene/bottles/BlackCoffeeCan.glb"
    if a.can_axis_screen:
        if not (case == "BlackCoffeeCan" and a.shelf_bases == "recovery" and a.live_outward_refit
                and a.grasp_screen_only and a.level == 1.):
            p.error("can axis diagnostic requires the corrected coffee grasp screen")
        extras["can_axis_mesh"] = root / "shelf_recovery_assets_v01/shelf/scene/bottles/BlackCoffeeCan.glb"
    using_refit = (a.live_outward_refit or a.outward_observe_only or a.audit_exit_only or a.shoulder_screen or a.one_pad_screen
                   or a.one_pad_moment_only or a.overhead_pair_moment or a.overhead_geometry_proof or a.rebase_command_audit
                   or a.underbody_tip_screen or a.landing_recipe is not None)
    if a.lower_proof:
        from full_shelf_recipe_close96 import checked_landing_row
        if (not a.yogurt_return_proof or not a.yogurt_load or a.bridge_snapshot_only or a.pad_snapshot
                or case != CASE or a.level != 1. or (a.host == "29" and not a.bridge_proof)):
            p.error("lowering requires the verified host-specific yogurt route")
        digest = {"29":"3626fca49fbd571d2947dc3edcb40fc5be6e038e82574d39f602eaa9eba29dcc",
                  "96":"2b1902764d69a0ce142ff576c988c50a0eaf0485606934d48a524e425330d1b3"}[a.host]
        snap = json.loads(checked(a.lower_proof, digest))
        if snap["aligned_stations_sha256"] != station:
            p.error("descent proof station mismatch")
        checked_landing_row(snap["trials"][0]["active_view"]["physical"]["cad_landing"])
        extras["lower_sha"] = digest
    if a.release_at_home and not a.home_proof:
        p.error("release requires the original slot route")
    if a.home_proof:
        if not a.lower_proof or a.home_probe:
            p.error("home return requires a checked host descent")
        digest = {"96":"6981ab97a145151e55b62bbb500ea03ffbf1f6a13c6838a53560e13e79f6bd96",
                  "29":"8761af9e4d17fccd182823d8bf6fe1784eba82ed7cdb57d982de2597c5841085"}[a.host]
        snap = json.loads(checked(a.home_proof, digest))
        route = snap["trials"][0]["active_view"]["physical"]["routes"][0]
        if (snap["aligned_stations_sha256"] != station or route["yaw_deg"] != 8
                or route["drive"]["count"] != route["measured"]["count"]):
            p.error("home station or path mismatch")
        checked_landing_row(route["landing"])
        extras["home_sha"] = digest
        extras["release_at_home"] = a.release_at_home
    if a.pitch_probe and not a.rear_audit:
        p.error("pitch probe requires the offline pair audit")
    if a.rear_audit and not a.home_probe:
        p.error("rear audit is offline only")
    if a.home_probe and not a.pad_snapshot:
        p.error("home geometry requires a pad snapshot")
    if a.pad_snapshot:
        if not a.yogurt_return_proof or not a.yogurt_load or a.bridge_snapshot_only or case != CASE:
            p.error("pad scan requires the reviewed held bottle")
        digest, image_digest = {
            "96": ("a5d5305fbace32b627459ad9dbedf9a6fb4a3aa0024227a4a97793b7962509be",
                   "3dfa85e52c9220e0c13cba4b38770528aae0dff40bea1f002bd40cce2ddd2df4"),
            "29": ("9539c296bbd96855fa642f14e55098b5e63aeee8e21e9e2328a2d612675deddd",
                   "61ab10d6d18ffabf95bd44572f8c06085fc888b3ad5aa54017d08e4e86344ca6"),
        }[a.host]
        snap = json.loads(checked(a.pad_snapshot, digest))
        prior = snap["trials"][0]["active_view"]["physical"]
        if snap["aligned_stations_sha256"] != station or prior["status"] != "level_verified":
            p.error("unverified held bottle")
        depth = a.pad_snapshot.parent / "YogurtDrinkBottle_yogurt_side_impulse_1.00" / "recipe_level.npz"
        checked(depth, image_digest)
        extras["pad_snapshot"] = dict(prior, depth_path=depth, shelf_from_world=snap["trials"][0]["shelf_from_world"],
                                      home_probe=a.home_probe, rear_audit=a.rear_audit, pitch_probe=a.pitch_probe)
    if a.bridge_proof:
        if not a.yogurt_return_proof or a.host != "29" or a.bridge_snapshot_only:
            p.error("live upright bridge requires the 29 snapshot and turn")
        digest = "5b36662e222642797a72d482c466903766091d9703fab32bbe21bccbaf7d9ce6"
        snap = json.loads(checked(a.bridge_proof, digest))
        if (snap["aligned_stations_sha256"] != station or
                snap["trials"][0]["active_view"]["physical"]["status"] != "snapshot_geometry_only"):
            p.error("missing screened bridge")
        extras["bridge_sha"] = digest
    if a.bridge_snapshot_only and (not a.yogurt_return_proof or a.host != "29"):
        p.error("snapshot preview requires the 29 turn proof")
    if a.yogurt_return_proof:
        if not a.yogurt_righting_proof or a.host not in ("29", "96"):
            p.error("return requires reviewed host righting")
        digest = {"96":"d373615fcbeb6f6feca1c002bf97fc866367fce433d241bd263f65e2596e46d4",
                  "29":"ccf19c02807a63d014afcc670d7176cdaa5da1df141c8eb2a7b6c9e25b48c171"}[a.host]
        proof = json.loads(checked(a.yogurt_return_proof, digest))
        prior = proof["trials"][0]["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or prior["status"] != "yogurt_held_upright"
                or prior["retreat"][-1]["visual_tilt_deg"] > 8.):
            p.error("missing verified held upright stage")
        extras["return_sha"] = digest
        if a.bridge_snapshot_only:
            extras["bridge_snapshot"] = prior
    if a.yogurt_righting_proof:
        if not a.yogurt_retreat_proof or a.host not in ("29", "96"):
            p.error("righting needs the reviewed retreat")
        digest = {"29": "5dbf0cb4fbcdf4dbcebc367f8ca34a36685b62b259046e09e7288d5345a9b2a7",
                  "96": "62ee4ae39564dd35e02f45374e496f882a8e57015b21073f9fca14071f6e6c0f"}[a.host]
        proof = json.loads(checked(a.yogurt_righting_proof, digest))
        prior = proof["trials"][0]["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or prior["status"] != "yogurt_retreat_verified"
                or len(prior["retreat"]) != 8):
            p.error("incomplete yogurt retreat")
        extras["righting_sha"] = digest
    if a.yogurt_retreat_proof:
        if not a.yogurt_lift_receipt or a.host not in ("29", "96"):
            p.error("retreat needs the full host yogurt lift")
        digest = {"29": "448da7b5697f92a4eb19ae532547e36b31d5d0c7b9e6f703487f154d49fb83a2",
                  "96": "ad455b01f309493a8e7cbe3c09735c7bd33e57cac66282c7a5a585a0328047fb"}[a.host]
        proof = json.loads(checked(a.yogurt_retreat_proof, digest))
        prior = proof["trials"][0]["active_view"]["physical"]
        if (proof["aligned_stations_sha256"] != station or prior["status"] != "trial_lift_verified"
                or prior["observed_lift_m"] < .024 or prior["clear_of_deck_substeps"] < 40):
            p.error("full lift not confirmed")
        extras["yogurt_retreat_sha"] = digest
    if a.yogurt_lift_receipt:
        if not a.yogurt_load or a.host not in ("29", "96"):
            p.error("full yogurt lift requires the verified host pilot")
        pilot_sha = {"29": "d3edfcd307f24fbf9c69c089aaed89a2377b33c9f9fe996a67198d74fdba5b54",
                     "96": "e2393baf3af5ac2e0c56fc82eea3adf4a23512c83caf025d521d8ee311f101ff"}[a.host]
        pilot = json.loads(checked(a.yogurt_lift_receipt, pilot_sha))
        physical = pilot["trials"][0]["active_view"]["physical"]
        if (pilot["aligned_stations_sha256"] != station or physical["status"] != "trial_lift_verified"
                or physical["retained_during_lift"][-8:] != [True] * 8):
            p.error("missing verified yogurt pilot")
        extras["yogurt_lift_sha"] = pilot_sha
    if a.yogurt_load:
        if (not a.live_lift_proof or not a.landing_recipe or a.supported_roll or a.level != 1.
                or a.side_bottle != CASE or a.live_lift_proof_sha256 not in LANDING_SOURCE_SHA256
                or LANDING_SOURCE_SHA256[a.live_lift_proof_sha256] != a.landing_recipe_sha256):
            p.error("yogurt load requires the paired full-shelf lift and landing receipts")
        extras["yogurt_load"] = True
    if a.landing_recipe is not None:
        archived = json.loads(checked(a.landing_recipe, a.landing_recipe_sha256))
        trial, = archived["trials"]
        if archived["aligned_stations_sha256"] != station or trial["case"] != case:
            p.error("landing recipe does not match the bottle and measured station")
        extras.update(landing_recipe=trial["active_view"]["screen"]["grasp_screen"],
                      asset=root / "shelf_recovery_assets_v01/shelf/scene/bottles" / f"{case}.glb",
                      jaw_refine_m=a.jaw_refine_mm * .001, carry_recipe_sha256=a.landing_recipe_sha256,
                      supported_roll=a.supported_roll)
        if a.landing_recipe_sha256 == "4e963c1acfbfadd93a52eed37cc4f834dd6de6f28bb92950a936bf2adcd72483":
            if a.host != "96" or a.shelf_bases != "recovery" or a.live_lift_proof or a.audit_landing_contact:
                p.error("offline supported snapshot requires the repaired 96 scene")
            folder = a.landing_recipe.parent / "YogurtDrinkBottle_yogurt_side_impulse_1.00"
            checked(folder / "recipe_lower.npz", "82be78d6c1ab089dbcab63c29587e12806a3340c084247933ee3e5a414d9d2ae")
            checked(folder / "recipe_home.npz", "8f293dcd590a376ee947df1c4a81f737eb7501eb69a8ffafce6d1e31630522a7")
            extras["support_snapshot"] = (trial, folder)
        if a.audit_landing_contact:
            placed = json.loads(checked(a.audit_landing_contact, a.audit_landing_contact_sha256))
            placed_trial, = placed["trials"]
            if placed["aligned_stations_sha256"] != station or placed_trial["case"] != case:
                p.error("landing contact source uses a different bottle or station")
            extras["audit_landed"] = placed_trial["active_view"]["landing"]["attempts"][1]
        if a.live_lift_proof:
            accepted = json.loads(checked(a.live_lift_proof, a.live_lift_proof_sha256))
            accepted_trial, = accepted["trials"]
            checked_landing = accepted_trial["active_view"]
            source = checked_landing["landing"].get("carry_recipe_sha256",
                                                    LANDING_SOURCE_SHA256.get(a.live_lift_proof_sha256))
            if (accepted["aligned_stations_sha256"] != station or accepted_trial["case"] != CASE
                    or checked_landing["status"] != "wine_landing_and_open_retreat_geometry_checked"
                    or source != a.landing_recipe_sha256
                    or checked_landing["landing"].get("carry_rechecked_at_landing_jaw_width", {}).get(
                        "status") != "narrowed_carry_geometry_checked"):
                p.error("the live lift receipt does not prove the matching carry and dry release")
            extras["live_lift_receipt"] = a.live_lift_proof_sha256
    if a.first_slide_receipt:
        document = json.loads(checked(a.first_slide_receipt, a.first_slide_sha256))
        try:
            extras["followup_receipt"] = load_followup_receipt(document, sha256=a.first_slide_sha256,
                                                               station=station, lift_receipt=a.live_lift_proof_sha256,
                                                               for_third=a.reviewed_third_stage)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
    if a.righting_receipt:
        document = json.loads(checked(a.righting_receipt, a.righting_receipt_sha256))
        try:
            extras["followup_receipt"]["righting"] = load_righting_receipt(
                document, sha256=a.righting_receipt_sha256, station=station,
                lift_receipt=a.live_lift_proof_sha256, replay_sha256=a.first_slide_sha256)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
    if a.relocation_receipt:
        document = json.loads(checked(a.relocation_receipt, a.relocation_receipt_sha256))
        try:
            extras["followup_receipt"]["relocation"] = load_relocation_receipt(
                document, sha256=a.relocation_receipt_sha256, station=station,
                lift_receipt=a.live_lift_proof_sha256, replay_sha256=a.first_slide_sha256)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
    if a.tangent_relocation_receipt:
        document = json.loads(checked(a.tangent_relocation_receipt, a.tangent_relocation_receipt_sha256))
        try:
            extras["followup_receipt"]["relocation"]["tangent_source_sha256"] = load_tangent_relocation_receipt(
                document, sha256=a.tangent_relocation_receipt_sha256, station=station,
                failed_pulse_sha256=a.relocation_receipt_sha256)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
    if a.staged_relocation_receipt:
        document = json.loads(checked(a.staged_relocation_receipt, a.staged_relocation_receipt_sha256))
        try:
            extras["followup_receipt"]["relocation"]["staged_source_sha256"] = load_staged_relocation_receipt(
                document, sha256=a.staged_relocation_receipt_sha256, station=station,
                tangent_source_sha256=a.tangent_relocation_receipt_sha256)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
    if a.rebased_relocation_receipt:
        document = json.loads(checked(a.rebased_relocation_receipt, a.rebased_relocation_receipt_sha256))
        try:
            extras["followup_receipt"]["relocation"]["rebased_source_sha256"] = load_rebased_relocation_receipt(
                document, sha256=a.rebased_relocation_receipt_sha256, station=station,
                staged_source_sha256=a.staged_relocation_receipt_sha256)
        except (KeyError, TypeError, ValueError) as exc:
            p.error(str(exc))
        if a.audit_held_depth_truth:
            extras["followup_receipt"]["stop_after_calibrated_lead"] = True
    if a.audit_held_depth_truth:
        extras["audit_held_depth_truth"] = "camera-offsets" if a.audit_held_camera_offsets else True
    if using_refit:
        extras["observe_only"] = a.outward_observe_only
        extras["raised_withdrawal"] = a.raised_withdrawal
        extras["shoulder_screen"] = a.shoulder_screen
        extras["oblique_shoulder_screen"] = a.oblique_shoulder_screen
        extras["staggered_torque_screen"] = a.staggered_torque_screen
        extras["head_shoulder_visibility_only"] = a.head_shoulder_visibility_only
        extras["fused_shoulder_screen"] = a.fused_shoulder_screen
        extras["one_pad_screen"] = a.one_pad_screen
        extras["one_pad_moment_only"] = a.one_pad_moment_only
        extras["overhead_pair_moment"] = a.overhead_pair_moment
        extras["overhead_pair_portfolio"] = a.overhead_pair_portfolio
        if a.rebase_command_audit:
            try:
                extras["command_rebase_proof"] = load_rebase_command_audit(
                    json.loads(checked(a.rebase_command_audit, a.rebase_command_sha256)), station=station,
                    sha256=a.rebase_command_sha256)
            except (KeyError, TypeError, ValueError) as exc:
                p.error(str(exc))
            extras["command_rebase_proof"]["trim_screen"] = a.rebase_hold_trim_screen
            extras["command_rebase_proof"]["depth_grid"] = a.rebase_contact_depth_grid
            extras["command_rebase_proof"]["angle_grid"] = a.rebase_pad_angle_grid
        if a.overhead_geometry_proof:
            try:
                extras["overhead_geometry_proof"] = load_overhead_pair(
                    json.loads(checked(a.overhead_geometry_proof, a.overhead_geometry_sha256)), station=station,
                    sha256=a.overhead_geometry_sha256)
            except (KeyError, TypeError, ValueError) as exc:
                p.error(str(exc))
            extras["overhead_geometry_proof"]["free_approach"] = a.overhead_free_approach
        extras["cap_relocation_grid"] = a.cap_relocation_grid
        extras["cap_post_bypass"] = a.cap_post_bypass
        if a.cap_moment_proof:
            try:
                extras["cap_contacts"] = load_cap_contacts(
                    json.loads(checked(a.cap_moment_proof, a.cap_moment_sha256)), station)
            except (KeyError, TypeError, ValueError) as exc:
                p.error(str(exc))
        extras["underbody_tip_screen"] = a.underbody_tip_screen
        extras["raised_tip_screen"] = a.raised_tip_screen
        extras["aisle_tip_approach"] = a.aisle_tip_approach
        extras["stage_aisle_tip_yaw"] = a.stage_aisle_tip_yaw
        extras["stage_aisle_tip_pull"] = a.stage_aisle_tip_pull
        extras["opposite_tip_flank"] = a.opposite_tip_flank
        extras["clearance_tip_wrist"] = a.clearance_tip_wrist
        extras["exterior_tip_palm"] = a.exterior_tip_palm
        extras["exterior_tip_posts"] = a.exterior_tip_posts
        extras["park_tip_finger"] = a.park_tip_finger
        extras["compare_tip_apertures"] = a.compare_tip_apertures
        extras["search_retreat_corridor"] = a.search_retreat_corridor
        extras["audit_exit_only"] = a.audit_exit_only
        extras["aisle_lateral_offset_m"] = a.aisle_lateral_offset_m
        extras["grasp_screen_only"] = a.grasp_screen_only
        extras["return_forward_offset_m"] = a.return_forward_mm * .001
    if a.verified_standing_receipt:
        document = json.loads(checked(a.verified_standing_receipt, a.verified_standing_sha256))
        trial, = document["trials"]
        stand = trial["active_view"]
        if (document["aligned_stations_sha256"] != station or trial["case"] != case or trial["slot"] != [4, 12, 1]
                or stand["status"] != "fixture_stand_verified" or stand["robot_commands"] != 0
                or stand["passive_control"] or stand["precondition"]["status"] != "stock_quiet_before_fixture"
                or len(stand["samples"]) < 240 or not stand["candidate"]["clipped_support"]["qualified"]):
            p.error("standing fixture must confirm an upright pose in the same stationary full-shelf case")
        extras["standing_candidate"] = dict(stand["candidate"], fixture_sha256=a.verified_standing_sha256)
    if a.shoulder_slide_proof:
        document = json.loads(checked(a.shoulder_slide_proof, a.shoulder_slide_proof_sha256))
        trial, = document["trials"]
        active = trial["active_view"]
        if (document["aligned_stations_sha256"] != station or trial["case"] != CASE
                or active["status"] != "inboard_slide_geometry_checked"):
            p.error("shoulder comparison needs a checked virtual slide from the same station")
        extras["shoulder_slide"] = dict(active["landing"], receipt_sha256=a.shoulder_slide_proof_sha256)
    gap_slot_audit = (a.row_gap3 and a.host=="29" and case==CASE and a.oblique_slot_check
                      and not a.oblique_stage_check and not a.oblique_stage_proof
                      and a.stage_pad_boundary and a.shelf_bases=="recovery")
    if a.stage_pad_boundary and not (a.oblique_stage_check or gap_slot_audit):
        p.error("pad boundary is a staging audit only")
    if a.oblique_pad_audit or a.oblique_slot_check or a.oblique_stage_check:
        if (a.host != "29" or not a.landing_recipe or a.shelf_bases != "recovery" or a.live_lift_proof
                or a.audit_landing_contact or a.supported_roll or a.jaw_refine_mm or a.level != 1.
                or a.landing_recipe_sha256 != "5ba664bbf7e07e3455c6cfc7afc02017c0891ad337eaa662b0e56cf1c06c29e7"):
            p.error("expected the level-verified 29 oblique capture")
        held = trial["active_view"]["physical"]
        if held["status"] != "level_verified" or held["live_landing"]["release_commands"] != 0:
            p.error("expected held snapshot before release")
        extras.update(pad_snapshot=dict(held,oblique_pad_audit=True,slot_check=a.oblique_slot_check or a.oblique_stage_check,
                                        staging=a.oblique_stage_check,pad_boundary=a.stage_pad_boundary),
                      live_lift_receipt=a.landing_recipe_sha256)
    gap_bridge = a.oblique_bridge_check and a.row_gap3 and a.host == "29" and case == CASE
    if a.payload_preview and (not a.gap_landing_check or a.gap_depth_reference or a.gap_trim_preview or a.home_trim_preview):
        p.error("payload ramp requires isolated geometric preview")
    if a.home_trim_preview and (not a.gap_landing_check or a.gap_depth_reference or a.gap_trim_preview):
        p.error("home trim requires an isolated preview")
    if a.gap_trim_preview and (not a.gap_landing_check or a.gap_depth_reference):
        p.error("trim preview requires isolated dry check")
    if a.gap_depth_reference and not a.gap_landing_check:
        p.error("gap depth reference requires a dry landing check")
    if a.gap_landing_check:
        if not (a.row_gap3 and a.host=="29" and a.shelf_bases=="recovery" and case==CASE
                and a.level==1. and a.landing_recipe and not a.oblique_bridge_check
                and not a.live_lift_proof and not a.live_outward_refit and not a.oblique_close_mode
                and not a.audit_landing_contact and not a.supported_roll and not a.jaw_refine_mm
                and a.landing_recipe_sha256=="bcf1dca6119265fe55a6acbc35136213eccbe3de5d6a4ac1d5131fe4a7aa21ce"
                and archived.get("row_gap3")):
            p.error("expected the compensated gap hover snapshot")
        held = trial["active_view"]["physical"]
        if held["bridge_sha"] != "00a55521f48332555109f66e6b000d36a2d8b555f8c1302ef6cfb231ecca1480":
            p.error("incorrect gap return bridge")
        extras.update(bridge_snapshot=dict(held,gap_landing_only=True),live_lift_receipt=a.landing_recipe_sha256)
        if a.payload_preview:
            from full_shelf_recipe_close96 import LOAD_RAMP_SOURCE
            source = json.loads(checked(a.payload_preview,LOAD_RAMP_SOURCE))
            if source["aligned_stations_sha256"]!=station or not source["row_gap3"]:
                p.error("wrong station for payload preview")
            extras["bridge_snapshot"]["payload_snapshot"]=source["trials"][0]["active_view"]["physical"]
        if a.home_trim_preview:
            from full_shelf_recipe_close96 import HOME_TRIM_SOURCE
            source = json.loads(checked(a.home_trim_preview,HOME_TRIM_SOURCE))
            if source["aligned_stations_sha256"]!=station or not source["row_gap3"]:
                p.error("wrong station for home trim")
            extras["bridge_snapshot"]["home_trim_snapshot"]=source["trials"][0]["active_view"]["physical"]
        if a.gap_trim_preview:
            from full_shelf_recipe_close96 import YOGURT_TRIM_SOURCE
            source = json.loads(checked(a.gap_trim_preview,YOGURT_TRIM_SOURCE))
            if source["aligned_stations_sha256"]!=station or not source["row_gap3"]:
                p.error("mismatched trim snapshot")
            extras["bridge_snapshot"]["trim_snapshot"]=source["trials"][0]["active_view"]["physical"]
        if a.gap_depth_reference:
            from full_shelf_recipe_close96 import GAP_DEPTH_REFERENCE, gap_depth_calibration
            reference = json.loads(checked(a.gap_depth_reference,GAP_DEPTH_REFERENCE))
            if reference["aligned_stations_sha256"] != station:
                p.error("changed station for depth calibration")
            extras["bridge_snapshot"]["depth_calibration"] = gap_depth_calibration(reference)
    if a.oblique_bridge_check:
        expected_turn = {"29":"7ec9386864a1120c623792a5dff36798923e4f7662464c65be72e6947c5537a5",
                         "96":"dd48965de69837149379eea5db2a654045fcfca97171ea1260fdfd4fb58a3e22"}.get(a.host)
        if gap_bridge:
            expected_turn = "1e82e9689cffb00508f8449488546ad36c0e3abade97a8bd61153d54bc5c9e8e"
            if not a.landing_recipe or not archived.get("row_gap3") or a.oblique_close_mode or a.live_outward_refit:
                p.error("gap bridge expects an isolated snapshot from the gap shelf")
        if (not expected_turn or not a.landing_recipe or a.shelf_bases != "recovery" or a.live_lift_proof
                or a.audit_landing_contact or a.supported_roll or a.jaw_refine_mm or a.level != 1.
                or a.landing_recipe_sha256 != expected_turn):
            p.error("expected the verified oblique held bottle on this host")
        held = trial["active_view"]["physical"]
        if held["status"] != "yogurt_held_upright" or len(held["retreat"]) != 8:
            p.error("missing held turn")
        extras.update(bridge_snapshot=dict(held,oblique_snapshot=True,gap_yogurt=gap_bridge),
                      live_lift_receipt=a.landing_recipe_sha256)
        if gap_bridge:
            image = a.landing_recipe.parent / f"{case}_{trial['impulse']}" / "recipe_retreat_08.npz"
            checked(image,"f6a1640f565836f7683870cd216077b5057aa4f4f33738931bf3998b263e2e31")
            extras["bridge_snapshot"].update(turn_frame=image,shelf_from_world=trial["shelf_from_world"])
    if a.paired_release_check:
        if (a.shelf_bases != "recovery" or a.host != "96" or a.live_lift_proof or not a.landing_recipe
                or a.landing_recipe_sha256 != "6e6811e277134ab510c6a3fc2e14e20e5e6ffde2c47f4d3fb1307e84135e85b9"
                or a.jaw_refine_mm != .25 or a.supported_roll or a.audit_landing_contact):
            p.error("paired screen requires the dry 96 oblique landing recipe")
        extras["paired_release_check"] = True
    if a.oblique_close_mode:
        if not oblique_close or a.grasp_screen_only:
            p.error("closure comparison requires the checked oblique side corridor")
        extras["oblique_close_mode"] = a.oblique_close_mode
    if a.oblique_hold_proof:
        digest = {("29","encoder"):"d09caea4314d5d3a66a71ca05dcc96bb6f93df3ecd99301dd99dab2769b4211b",
                  ("96","encoder"):"12385ad7940f2344def8e7a917832e980c10431012492f738b3bb7449a1436d8",
                  ("96","balance"):"bcc81fc83a889c3eae394aabc9105bf8bc09677b0b98dc7df231ded4b15817fb"}.get((a.host,a.oblique_close_mode))
        if gap_close:
            # gapCenterGrip29.ATzz7LYz: 8/8 stationary holds, -10 mm axial offset.
            digest = "ff2e98513676b2a2f01b3c114c36bdef314a7726d300ad4e0cb0bcab229099f4"
        if not digest:
            p.error("no reviewed oblique hold for this station and closure")
        source = json.loads(checked(a.oblique_hold_proof, digest))
        if bool(source.get("row_gap3")) != gap_close:
            p.error("hold shelf does not match rear depth variant")
        trial, = source["trials"]
        view = trial["active_view"]
        if (source["aligned_stations_sha256"] != station or trial["case"] != case
                or view["status"] != "grasp_confirmed_without_lift"
                or view["physical"]["held_tail"] != [True]*8):
            p.error("oblique lift requires the verified stationary hold")
        extras["oblique_proof"] = dict(screen=view["screen"], sha=digest)
    if a.oblique_lift_proof:
        if a.host not in ("29","96") or not a.oblique_hold_proof or a.oblique_close_mode != "encoder":
            p.error("full lift requires a verified host encoder hold")
        lift = {"29":"9ad2d06eedceaaf8d7fcb06e95bac137f7f969fcb68cbe31d9d0210b3242cc81",
                "96":"8dc92b655767aa0b05bf6633ac9ddb52d58f1db387dc1f8382b330c276661362"}[a.host]
        if gap_close:
            lift = "8d20f8c86c994a28b06cc7e5ce98f926da4ab7c7d4dff6fd4a1f1bad32bbb5a3"
        prior = json.loads(checked(a.oblique_lift_proof,lift))
        if gap_close:
            pilot = prior["trials"][0]["active_view"]["physical"]
            if (not prior.get("row_gap3") or prior["trials"][0]["case"] != case
                    or pilot["preload_target_n"] != 20 or pilot["clear_of_deck_substeps"] < 40
                    or pilot["retained_during_lift"] != [True]*53):
                p.error("gap lift requires the reviewed 20 N free-space hold")
        view = prior["trials"][0]["active_view"]
        if (prior["aligned_stations_sha256"] != station or view["oblique_proof_sha256"] != digest
                or view["status"] != "trial_lift_verified" or not view["physical"]["retained_during_lift"]
                or not all(view["physical"]["retained_during_lift"])):
            p.error("short lift did not hold continuously")
        extras["oblique_proof"]["lift"] = lift
    if a.oblique_retreat_proof:
        if not a.oblique_lift_proof:
            p.error("retreat requires verified lift chain")
        retreat = {"29":"030333915fb43202817ba431cef9ddb792128bfbab8997df73988aa30ffbbfd0",
                   "96":"c98e4988d69559d473fb09ccd145101bd05231d36056ef2457231bd60a932b51"}[a.host]
        if gap_close:
            retreat = "073d25b479821d469ebae60c3d0e2b879c5409540df220e3fa422a2a621a4c2b"
        prior = json.loads(checked(a.oblique_retreat_proof,retreat))
        view = prior["trials"][0]["active_view"]
        motion = view["physical"]
        if gap_close and (not prior.get("row_gap3") or prior["trials"][0]["case"] != case
                          or motion["preload_target_n"] != 20 or motion["clear_of_deck_substeps"] < 40):
            p.error("gap retreat requires the reviewed full lift")
        if (prior["aligned_stations_sha256"] != station or view["oblique_proof_sha256"] != digest
                or motion["yogurt_lift_sha"] != lift or view["status"] != "trial_lift_verified"
                or motion["retained_during_lift"] != [True]*(145 if gap_close else 133)
                or motion["observed_lift_m"] < .024):
            p.error("full lift not verified")
        extras["oblique_proof"]["retreat"] = retreat
    if a.oblique_turn_proof:
        if not a.oblique_retreat_proof or not a.oblique_turn_sha256:
            p.error("turn requires a hashed seven-leg retreat")
        if gap_close and a.oblique_turn_sha256 != "018e78f23dfe54207780b3da9f39dff10d2071445468a15874efdd57bc303d01":
            p.error("gap turn requires the reviewed lateral-first retreat")
        prior = json.loads(checked(a.oblique_turn_proof,a.oblique_turn_sha256))
        view = prior["trials"][0]["active_view"]
        motion = view["physical"]
        legs = motion["retreat"]
        if gap_close and (not prior.get("row_gap3") or not gap_retreat_continuous(motion)):
            p.error("gap turn needs all seven loaded legs without interruption")
        if (prior["aligned_stations_sha256"] != station or view["oblique_proof_sha256"] != digest
                or motion["yogurt_retreat_sha"] != retreat or motion["yogurt_lift_sha"] != lift
                or motion["status"] != "yogurt_retreat_verified" or not motion["lifted"]
                or [leg["leg"] for leg in legs] != list(range(1,8))
                or any(leg["final_wrist"]["status"] != "wrist_pose_confirmed_against_offsets"
                       or not 0 <= leg["center_error_m"] <= .005
                       or not len(leg["trace"]) == leg["commands"] > 0
                       or any(not step[side]["passes_grasp_check"] for step in leg["trace"]
                              for side in ("left","right")) for leg in legs)):
            p.error("turn needs continuous retention and verified wrist checkpoints")
        extras["oblique_proof"]["turn"] = a.oblique_turn_sha256
    if a.oblique_return_proof or a.oblique_bridge_proof:
        if not (a.oblique_return_proof and a.oblique_bridge_proof and a.oblique_turn_proof):
            p.error("return needs turn, held upright and dry upright path reports")
        upright_sha, bridge_sha = {
            "29": ("7ec9386864a1120c623792a5dff36798923e4f7662464c65be72e6947c5537a5",
                   "35d0c025f4b041572103742a676faf2725d9de146c2e0077d536a983f97c0c5d"),
            "96": ("dd48965de69837149379eea5db2a654045fcfca97171ea1260fdfd4fb58a3e22",
                   "3e59ad968958410d4861ae609b7ca6d8933d3c041e39c9cedfffe4f97dc1b6c7"),
        }[a.host]
        if gap_close:
            upright_sha = "1e82e9689cffb00508f8449488546ad36c0e3abade97a8bd61153d54bc5c9e8e"
            bridge_sha = "00a55521f48332555109f66e6b000d36a2d8b555f8c1302ef6cfb231ecca1480"
        upright = json.loads(checked(a.oblique_return_proof, upright_sha))
        bridge = json.loads(checked(a.oblique_bridge_proof, bridge_sha))
        if gap_close and any(not doc.get("row_gap3") or doc["trials"][0]["case"] != case
                             for doc in (upright,bridge)):
            p.error("gap return requires matching shelf snapshots")
        held = upright["trials"][0]["active_view"]["physical"]
        audit = bridge["trials"][0]["active_view"]["physical"]["return_preview"]
        if gap_close and (audit["wrist_refit"]["status"] != "held_profile_consistent"
                          or not audit["end_deg"] <= 3. or not audit.get("compensation")):
            p.error("missing compensated gap bridge")
        if (any(x["aligned_stations_sha256"] != station for x in (upright, bridge))
                or held["righting_sha"] != a.oblique_turn_sha256 or held["status"] != "yogurt_held_upright"
                or audit["status"] != "snapshot_geometry_only" or audit["simulated_commands"] != 0
                or not audit["peak_deg"] <= 8 or not np.linalg.norm(audit["hover_error_m"]) <= .005
                or not min(audit["measured_joint_margin_rad"],audit["drive_joint_margin_rad"]) > 0):
            p.error("unverified upright return")
        extras["oblique_proof"].update({"return":upright_sha,"bridge":bridge_sha})
    if a.live_stage96:
        if (a.host != "96" or not a.oblique_return_proof or not a.oblique_bridge_proof
                or a.oblique_hover_proof or a.oblique_stage_proof or case != CASE
                or station != "f8e392903d2ea995978654adc3da530a4b82c5607e8bb21d2b578ed245f44878"):
            p.error("live staging requires the verified 96 return chain")
        extras["oblique_proof"].update(live_stage=True,
            level_asset=root / "shelf_recovery_assets_v01/shelf/scene/bottles" / f"{case}.glb")
    if a.oblique_hover_proof:
        if not (a.oblique_return_proof and a.oblique_bridge_proof and a.host == "29" and case == CASE):
            p.error("level check requires the reviewed 29 oblique return")
        hover_digest = ("bcf1dca6119265fe55a6acbc35136213eccbe3de5d6a4ac1d5131fe4a7aa21ce" if gap_close else
                        "bfa22f6283bef2cf6043b9aec0126802bbf43df8216df5708269980a30d010a6")
        prior = json.loads(checked(a.oblique_hover_proof,hover_digest))
        held = prior["trials"][0]["active_view"]["physical"]
        if (prior["aligned_stations_sha256"] != station or held["status"] != "yogurt_held_hover"
                or held["bridge_sha"] != bridge_sha or held["return_sha"] != upright_sha
                or not held["return_trace"] or not all(
                    s[side]["passes_grasp_check"] and .35 <= s[side]["force_n"] <= 50
                    for s in held["return_trace"] for side in ("left", "right"))):
            p.error("unverified hover retention")
        extras["oblique_proof"]["level_asset"] = root / "shelf_recovery_assets_v01/shelf/scene/bottles" / f"{case}.glb"
    if a.gap_landing_proof:
        if not (gap_close and a.oblique_hover_proof and prior.get("row_gap3")
                and len(held["return_trace"]) == 1086 and not a.gap_landing_check):
            p.error("gap landing requires the compensated gap hover")
        from full_shelf_recipe_close96 import checked_landing_row, GAP_HOMES, GAP_CENTER_SHA, GAP_DEPTH_REFERENCE
        witness = hashlib.sha256(a.gap_landing_proof.read_bytes()).hexdigest()
        if witness not in GAP_HOMES:
            p.error("unknown gap landing proof")
        dry = json.loads(checked(a.gap_landing_proof,witness))
        record, = dry["trials"]
        geom = record["active_view"]["physical"]
        if witness == GAP_CENTER_SHA and geom.get("depth_calibration") != dict(
                reference_sha256=GAP_DEPTH_REFERENCE,lag_m=.0003631019295414484):
            p.error("incorrect calibrated depth reference")
        if (dry["aligned_stations_sha256"] != station or not dry.get("row_gap3") or record["case"] != case
                or geom["status"] != "gap_landing_geometry_checked" or geom["simulated_commands"] != 0
                or geom["home"]["status"] != "home_path_screened" or geom["home"]["yaw_deg"] != 8
                or len(geom["home"]["endpoint_checks"]) != 5 or any(v["hits"] for v in geom["home"]["endpoint_checks"])):
            p.error("missing verified home and lowering corridor")
        checked_landing_row(geom["landing"])
        extras["oblique_proof"]["gap_landing"] = witness
    if a.gap_trim_proof:
        from full_shelf_recipe_close96 import GAP_CENTER_SHA, YOGURT_TRIM_SOURCE, YOGURT_TRIM_SHA
        if a.host!="29" or extras.get("oblique_proof",{}).get("gap_landing")!=GAP_CENTER_SHA:
            p.error("trim needs the calibrated 29 home route")
        dry = json.loads(checked(a.gap_trim_proof,YOGURT_TRIM_SHA))
        shot, = dry["trials"]
        trim = shot["active_view"]["physical"]
        if (dry["aligned_stations_sha256"]!=station or not dry["row_gap3"] or shot["case"]!=case
                or trim["source"]!=YOGURT_TRIM_SOURCE or trim["status"]!="trim_geometry_checked"
                or trim["simulated_commands"]!=0 or len(trim["drives"])!=108):
            p.error("invalid yogurt trim geometry")
        extras["oblique_proof"]["yogurt_trim"]=YOGURT_TRIM_SHA
    if a.payload_proof:
        from full_shelf_recipe_close96 import LOAD_RAMP_SHA,LOAD_RAMP_SOURCE,PAYLOAD_RETURN_STEPS
        if not a.gap_trim_proof or a.home_trim_proof or a.payload_preview or a.oblique_stage_proof:
            p.error("payload ramp requires calibrated gap trim only")
        dry = json.loads(checked(a.payload_proof,LOAD_RAMP_SHA))
        shot, = dry["trials"]
        proof = shot["active_view"]["physical"]
        if (dry["aligned_stations_sha256"]!=station or not dry["row_gap3"] or shot["case"]!=case
                or proof["source"]!=LOAD_RAMP_SOURCE or proof["status"]!="payload_geometry_checked"
                or proof.get("clearance_taper") is not True
                or proof.get("unloaded_balance") is not True
                or proof.get("neutral_roll") is not True
                or len(proof.get("original_delta_rad",[]))!=7
                or proof.get("delayed_drive_count",0)<=368
                or proof.get("return_steps")!=PAYLOAD_RETURN_STEPS
                or len(proof.get("encoder_floors_m",[]))!=proof["delayed_drive_count"]+PAYLOAD_RETURN_STEPS
                or len(proof.get("forecast_jaws_m",[]))!=proof["delayed_drive_count"]+PAYLOAD_RETURN_STEPS
                or proof["simulated_commands"]!=0 or len(proof["payload_fraction"])!=proof["delayed_drive_count"]+PAYLOAD_RETURN_STEPS):
            p.error("invalid payload preview")
        extras["oblique_proof"]["payload"]=LOAD_RAMP_SHA
    if a.home_trim_proof:
        from full_shelf_recipe_close96 import HOME_TRIM_SHA, HOME_TRIM_SOURCE
        if not a.gap_trim_proof or a.home_trim_preview or a.oblique_stage_proof:
            p.error("home trim requires calibrated gap trim only")
        dry = json.loads(checked(a.home_trim_proof,HOME_TRIM_SHA))
        shot, = dry["trials"]
        trim = shot["active_view"]["physical"]
        if (dry["aligned_stations_sha256"]!=station or not dry["row_gap3"] or shot["case"]!=case
                or trim["source"]!=HOME_TRIM_SOURCE or trim["status"]!="home_trim_geometry_checked"
                or trim["simulated_commands"]!=0 or len(trim["drives"])!=35):
            p.error("invalid home trim geometry")
        extras["oblique_proof"]["home_trim"]=HOME_TRIM_SHA
    if a.oblique_stage_proof:
        if not a.oblique_hover_proof or a.host != "29":
            p.error("staging requires the verified 29 hover")
        stage_sha = "58926b531409dc44a7b233cbb18d8668cd45afd0a29600b1a89fa411d09fa8eb"
        stage = json.loads(checked(a.oblique_stage_proof, stage_sha))
        view = stage["trials"][0]["active_view"]
        route, = view["physical"]["routes"]
        if (stage["aligned_stations_sha256"] != station or view["status"] != "oblique_slot_geometry_only"
                or route["yaw"] != 0 or route["status"] != "home_path_screened"):
            p.error("missing staged support geometry")
        from full_shelf_recipe_close96 import checked_landing_row
        checked_landing_row(route["landing"],stage_only=True)
        extras["oblique_proof"]["stage"] = stage_sha
    if a.recovery_band:
        if a.recovery_band=="yogurt_gap" and not (a.row_gap3 and a.host=="29" and (a.grasp_screen_only or gap_close)):
            p.error("gap refinement requires 29 geometry or checked closure")
        if not (a.shelf_bases == "recovery" and a.live_outward_refit and case == CASE and
                (a.grasp_screen_only or gap_close or (a.recovery_band == "base_oblique" and a.level == 1.
                 and a.search_retreat_corridor and not a.minor_bump_strength and not a.opposite_side_bump))):
            p.error("new bands require a repaired shelf yogurt screen or reviewed oblique approach")
        extras["recovery_band"] = a.recovery_band
    scan = partial(reobserve_and_grasp if using_refit else try_recovery, **extras)
    direction = (-1., .08) if a.opposite_side_bump else (1., .08)
    stimulus = partial(disturb, direction=direction, scale=a.level)
    if a.minor_bump_strength is not None:
        direction = {"side": (1., .08), "aisle": (0., -1.), "side-outward": (1., -.4),
                     "side-away": (1., -.16), "side-away-more": (1., -.28)}[a.minor_bump_direction]
        stimulus = partial(disturb, direction=direction, scale=a.level, strength=a.minor_bump_strength,
                           height_fraction=.22 if a.low_bump else .84)
    if a.upright_push_screen:
        from short_bottle_upright_push import screen_upright_push

        matched_hold = None
        trace_motion = None
        lateral_entry = None
        if a.upright_lateral_empty_receipt:
            try:
                document = json.loads(checked(a.upright_lateral_empty_receipt, a.upright_lateral_empty_sha256))
                lateral_entry = load_lateral_entry_receipt(document, a.upright_lateral_empty_sha256)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                p.error(f"rejected lateral entry receipt: {exc}")
        evidence_path = a.upright_hold_receipt or a.upright_trace_receipt or a.upright_prequiet_receipt
        evidence_sha = a.upright_hold_sha256 or a.upright_trace_sha256 or a.upright_prequiet_sha256
        if evidence_path:
            import numpy as np
            previous = json.loads(checked(evidence_path, evidence_sha))
            trial, = previous["trials"]
            active = trial["active_view"]
            entry = active["guarded_empty_entry"]
            if (previous["aligned_stations_sha256"] != station or trial["case"] != CASE or trial["slot"] != [4, 12, 1]
                    or active["status"] != "upright_empty_approach_guarded_stop" or entry["command_time_scale"] != .5
                    or entry["stage"] != "approach" or entry["contact_commands"] != 0
                    or not entry["reason"].startswith("new or increased neighbor contact:")
                    or not 1 <= entry["arm_commands"] <= 1000):
                p.error("the archived report is not the bounded half-speed neighbor-contact stop")
            if a.upright_hold_receipt:
                matched_hold = dict(ticks=entry["arm_commands"], sha256=evidence_sha,
                                    observed_delta=active["observation"]["median_origin_delta_m"])
            elif a.upright_trace_receipt:
                candidates = [(row, branch) for row in active["candidates"] for branch in row["branches"]
                              if len(branch.get("contact_pose_family", [])) == 8
                              and branch["shelf_arm_frames"]["status"] == "shelf_arm_frames_passed"]
                if len(candidates) != 1 or entry["receipt_sha256"] != a.upright_entry_sha256:
                    p.error("trace receipt lacks one verified connector from the same mesh-pad proof")
                row, branch = candidates[0]
                nodes = np.asarray(branch["nodes_rad"], dtype=float)
                if nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) < 2 or not np.isfinite(nodes).all():
                    p.error("trace receipt contains invalid connector nodes")
                trace_motion = dict(ticks=entry["arm_commands"], sha256=evidence_sha,
                                    expected_forward=entry["forward_commands"], nodes=nodes.tolist(),
                                    earliest_touch_sample=entry["earliest_touch_sample"],
                                    candidate={key: row[key] for key in ("contact_height_fraction", "yaw_deg",
                                                                         "finger", "contact_from_aisle_deg",
                                                                         "finger_roll_deg")})

        if a.upright_entry_receipt:
            previous = json.loads(checked(a.upright_entry_receipt, a.upright_entry_sha256))
            trial, = previous["trials"]
            dry = trial["active_view"]
            if (previous["aligned_stations_sha256"] != station or trial["case"] != CASE or trial["slot"] != [4, 12, 1]
                    or dry["status"] != "upright_recenter_footprint_and_touch_diagnostic_only"
                    or not dry["mesh_pad"] or dry["commands"] != 0 or dry["motion_authorized"]):
                p.error("empty entry receipt does not prove the required dry mesh-pad comparison")

        if a.water_open_receipt:
            digest = "f633d779e2bd635cc9d0b15b669bac3d5e57ac09fa543efbd7ebc8a4420801c2"
            required_status = "dry_water_setdown_checked"
            if a.host == "96":
                digest = "c22311977850e8e01c99c4adc75d16cf7d15c899e304ab624cd70b02aa622a9b"
                required_status = "dry_water_exit_checked"
            proof = json.loads(checked(a.water_open_receipt, digest))
            trial, = proof["trials"]
            dry = trial["active_view"]["water_bilateral"]
            if (proof["aligned_stations_sha256"] != station or trial["case"] != case
                    or trial["slot"] != [2, 6, 1] or dry["status"] != required_status
                    or not dry["open_arm_path_checked"] or dry["arm_commands"]):
                p.error("water open replay requires the checked geometry from this host")
            admission = None
            lift_source = None
            if a.water_lift_proof:
                lift_source = "c5d47084ae5d1c8f6f2bacc205324f4280c11922c57096d1f3f160a454038f63"
                if a.host == "96":
                    lift_source = "bf7aaf374dd175d6b569264fe5c02ea7970182869dcc6035e9955e2a601910bb"
                archived = json.loads(checked(a.water_lift_proof, lift_source))["trials"][0]["active_view"]
                grip = archived["open_replay"]
                if (grip["status"] != "grasp_confirmed_without_lift" or grip["held_tail"] != [True] * 8
                        or grip["closure_admission"]["entry_sha256"] != WATER_ENTRY_SHA[a.host]):
                    p.error("water lift requires confirmed stationary grip")
            if a.water_clamp_proof:
                entry_sha = WATER_ENTRY_SHA[a.host]
                prior = verified_water_entry(json.loads(checked(a.water_clamp_proof, entry_sha)), station, digest)

                def admission(guard, report):
                    if (guard.shelf_arm_frames is None or not guard.keep_front_active
                            or report["approach_commands"] != prior["approach_commands"]
                            or report.get("fixed_height_witness", {}).get("status") != "water_height_confirmed"
                            or [v["command"] for v in report["visual_checkpoints"]
                                if v["status"] == "visible_target_pose_confirmed"] != [251, 366]):
                        raise Rejected("fresh entry lacks fixed-camera or joint evidence")
                    delta = compare_water_pads(prior["preclose_pad_geometry"], report["preclose_pad_geometry"])
                    return dict(entry_sha256=entry_sha, max_pad_delta_m=delta, stationary_only=True)

        def scan(hold, shelf, target, before, settled, nominal, search, model, out):
            after = sensor_views(settled, np.linalg.inv(matrix(shelf)))
            prewake = None
            if a.water_prewake:
                from sapien.physx import PhysxRigidDynamicComponent
                from cola_near_contact_audit96 import rigid_readback
                from dataset_station import capture
                body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                if body is None or body.kinematic:
                    raise Rejected("water observation needs a dynamic target")
                q0 = hold.joints_now()[4:11].copy()
                for tick in range(1, 121):
                    if tick >= 74 and prewake is None and rigid_readback(body)["sleeping"]:
                        prewake = dict(tick=tick, before=rigid_readback(body))
                        body.wake_up()
                    hold.step()
                    if np.max(abs(hold.joints_now()[4:11] - q0)) > .005:
                        raise Rejected("station drift before water reobservation")
                if prewake is None:
                    return dict(status="water_did_not_sleep", commands=0)
                obs = hold.env.get_obs()
                capture(obs, out / "water_after_wake.npz", include_right_head=True)
                after = sensor_views(obs, np.linalg.inv(matrix(shelf)))
                prewake["after"] = rigid_readback(body)
            if a.water_awake_settle:
                from sapien.physx import PhysxRigidDynamicComponent
                from cola_near_contact_audit96 import rigid_readback
                from short_bottle_upright_audit import compare_upright
                from short_bottle_upright_push import stable_pair
                from dataset_station import capture
                body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                if body is None or body.kinematic:
                    raise Rejected("expected a dynamic water bottle")
                initial = hold.joints_now()[4:11].copy()
                observations = [compare_upright(before, after, nominal, model)]
                audit = []
                wakes = []
                for step in range(1, 401 if a.water_rewake_series else 241):
                    if not a.water_rewake_series:
                        body.wake_up()
                    elif (step >= 73 and len(wakes) < 2 and (not wakes or step >= wakes[-1] + 72)
                          and rigid_readback(body)["sleeping"]):
                        wakes.append(step)
                        body.wake_up()
                    hold.step()
                    if np.max(abs(hold.joints_now()[4:11] - initial)) > .005:
                        raise Rejected("arm drift during stationary observation")
                    if step % 12 == 0 or (wakes and step - wakes[-1] < 12):
                        obs = hold.env.get_obs()
                        capture(obs, out / f"awake_settle_{step:03}.npz", include_right_head=True)
                        observations.append(compare_upright(before, sensor_views(obs, np.linalg.inv(matrix(shelf))),
                                                            nominal, model))
                        audit.append(dict(step=step, physical_readback=rigid_readback(body),
                                          vision_stable=bool(stable_pair(*observations[-2:], check_axis=True))))
                return dict(status="awake_settle_observed", observations=observations, audit=audit,
                            wake_steps=wakes, commands=0)
            screen = screen_upright_push(hold, shelf, target, before, after, nominal, model,
                                       planner=a.planner, published=published,
                                       aisle_side=a.minor_bump_direction in ("side-away", "side-away-more")
                                       or a.upright_outward_lane_study,
                                       rolled_pad=a.upright_rolled_pad, mesh_pad=a.upright_mesh_pad,
                                       reviewed_entry=a.upright_entry_sha256, out=out, slow_entry=a.upright_entry_slow,
                                       audit_return_2d=a.upright_return_2d, audit_return_contact=a.upright_return_contact,
                                       audit_return_follow=a.upright_return_follow, matched_hold=matched_hold,
                                       trace_motion=trace_motion, wake_control=a.upright_stock_wake_control,
                                       prequiet=a.upright_prequiet_sha256, prequiet_mode=a.upright_prequiet_mode,
                                       gap_audit=a.upright_gap_audit, rear_head_scan=a.upright_rear_head_scan,
                                       rear_head_baseline=a.upright_rear_head_baseline,
                                       weak_head_audit={"level": ((-.38, .10), (.38, .10)),
                                                        "raised": ((-.34, .24), (.34, .24))}.get(
                                                            a.upright_weak_head_audit),
                                       weak_head_first_touch=a.upright_weak_head_first_touch,
                                       lateral_entry=lateral_entry, lateral_wake_study=a.upright_lateral_wake_study,
                                       water_dry=a.water_upright_geometry or bool(a.water_open_receipt),
                                       water_grasp_mode="water_release_exit" if a.water_open_receipt else a.water_bilateral_geometry)
            if prewake is not None:
                screen["prewake_audit"] = prewake
            if a.water_bilateral_geometry == "water_landing_grid" or a.water_open_receipt or a.water_prewake:
                from dataset_station import capture
                from full_shelf_contact_bump96 import detect_grasp_target
                from short_bottle_upright_audit import front_water_refit
                current = hold.env.get_obs()
                capture(current, out / "water_stationary.npz", include_right_head=True)
                views = sensor_views(current, np.linalg.inv(matrix(shelf)))
                screen["difference_fit"], _, _ = detect_grasp_target(
                    before, views, nominal, search, model, connected_depth_refit=True, extend_lateral_refit=True)
                try:
                    screen["front_fit"], _ = front_water_refit(before, views, nominal, model)
                except Rejected as exc:
                    screen["front_fit"] = dict(status="rejected", reason=str(exc))
                    if a.water_open_receipt:
                        return dict(screen, status="water_front_refit_rejected", reason=str(exc))
            if a.water_station_control and screen["status"] == "water_landing_geometry_checked":
                from full_shelf_recipe_close96 import LiveGuard, close_report
                from shelf_arm_frames import ShelfArmFrames
                from shared_exit import SharedExitCheck
                guard = LiveGuard(hold, shelf, target, trace_neighbor_id="MineralWater:0:1:5:1")
                checker = SharedExitCheck(hold.env, target, matrix(shelf), a.planner)
                guard.shelf_arm_frames = ShelfArmFrames(checker, cell_from_verified_shelf(published, nominal))
                q = hold.joints_now()[4:11].copy()
                control = dict(status="station_control", baseline_commands=0, closure_commands=0)
                guard.keep_front_active = a.water_continuous
                with guard:
                    try:
                        for step in range(1, 533):
                            control["baseline_commands"] = step
                            if step == 252 and a.water_wake_front:
                                from sapien.physx import PhysxRigidDynamicComponent
                                from cola_near_contact_audit96 import rigid_readback
                                body = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                                if body is None or body.kinematic or not rigid_readback(body)["sleeping"]:
                                    raise Rejected("stationary water target not asleep at the wake checkpoint")
                                control["pre_wake"] = rigid_readback(body)
                                body.wake_up()
                                control["post_wake"] = rigid_readback(body)
                            guard.step(q)
                            if np.max(abs(hold.joints_now()[4:11] - q)) > .005:
                                raise Rejected("water baseline arm drift")
                            if step in (251, 262, 532):
                                capture(hold.env.get_obs(), out / f"water_hold_{step}.npz", include_right_head=True)
                    except Rejected as exc:
                        control.update(status="station_control_guarded_stop", reason=str(exc))
                        capture(hold.env.get_obs(), out / "water_hold_stop.npz", include_right_head=True)
                screen["station_control"] = close_report(hold, guard, control)
                return screen
            if not a.water_open_receipt or screen["status"] != "dry_water_exit_checked":
                return screen
            from full_shelf_recipe_close96 import run_close
            fresh = screen["water_bilateral"]
            candidate = dry["candidates"][-1]
            path = np.asarray(candidate["approach"]["arm_path_rad"])
            compared = np.asarray(fresh["candidates"][-1]["approach"]["arm_path_rad"])
            if path.shape != compared.shape or not np.allclose(path, compared, atol=1e-6, rtol=0):
                return dict(screen, status="water_open_route_changed")
            recipe = dict(visual_pose_shelf=fresh["visual_pose_shelf"],
                          measured_start_arm_rad=dry["arm_seed_measured_rad"],
                          measured_start_jaws_m=dry["jaw_seed_measured_m"])
            replay = run_close(hold, shelf, target, before, hold.env.get_obs(), nominal, search, model, out,
                               recipe=recipe, candidate=candidate, planner=a.planner, slowdown=4,
                               verify_occluded=True, trace_contacts=True, connected_refit=True,
                               shelf_cell_root=published, approach_only=admission is None, front_water_check=True,
                               encoder_closure=admission is not None, admit_closure=admission,
                               continuous_water=a.water_continuous, water_lift_source=lift_source,
                               water_load_cap=a.water_load_cap, water_target_n=a.water_target_n,
                               water_trim_gain=a.water_trim_gain,
                               water_withdraw_sha=proof_sha if a.water_withdraw_proof else None,
                               trace_neighbor_id="MineralWater:0:1:5:1")
            return dict(status=replay["status"], reason=replay.get("reason"), commands=replay["approach_commands"],
                        screen=screen, open_replay=replay, source_sha256=digest)
    if a.active_end_view:
        from full_shelf_active_view import scan as scan_active

        scan = partial(scan_active, planner=a.planner, shelf_cell_root=published,
                       await_quiet=a.active_end_view_await_quiet)
    if a.inventory_audit:
        from shelf_passive_inventory import observe_inventory

        scan = partial(observe_inventory, published=published)
        stimulus = lambda *_: None
    if a.fixture_placement:
        from short_bottle_placement import test_placement_fixture

        report = json.loads(checked(a.fixture_placement, a.fixture_placement_sha256))
        trial, = report["trials"]
        if report["aligned_stations_sha256"] != station or trial["case"] != CASE or trial["slot"] != [4, 12, 1]:
            p.error("placement fixture does not use the same bottle and original station")
        candidates = trial["active_view"]["landing"]["clipped_nearest"]
        if a.fixture_candidate_index >= len(candidates) or not candidates[
                a.fixture_candidate_index]["clipped_support"]["qualified"]:
            p.error("placement fixture requires an independently checked support candidate")
        matched_passive = None
        if a.fixture_passive_reference:
            baseline = json.loads(checked(a.fixture_passive_reference, a.fixture_passive_reference_sha256))
            baseline_trial, = baseline["trials"]
            active = baseline_trial["active_view"]
            if (baseline["aligned_stations_sha256"] != station or baseline_trial["case"] != CASE
                    or active["status"] != "original_inventory_passive_window_measured"
                    or active["pose_overrides"] or active["arm_commands"]):
                p.error("settling reference must be passive readback in the same original station")
            matched_passive = dict(inventory=active["inventory"], sha256=a.fixture_passive_reference_sha256)
        scan = partial(test_placement_fixture, candidate=candidates[a.fixture_candidate_index],
                       source_sha256=a.fixture_placement_sha256, passive=a.fixture_passive_control,
                       await_quiet=a.fixture_await_quiet, planner=a.planner, published=published,
                       passive_reference=matched_passive)
        stimulus = lambda *_: None
    if a.pitch_probe=="base":
        from bottle_base_probe import study
        def scan(hold, shelf, target, before, settled, nominal, search, model, out):
            return dict(status="isolated_base_audit",physical=study(hold, target, root))
    if a.rear_passive:
        if case != CASE or a.level != 1. or not a.home_probe or not callable(stimulus):
            p.error("rear passive study requires the matched yogurt fixture")
        from rear_snapshot_audit import passive_pair
        stimulus, scan = passive_pair(stimulus, a.rear_passive)
    if a.flat_passive:
        if not a.rear_passive:
            p.error("flat fixture restricted to passive controls")
        stimulus.flat_diagnostic=True
    if a.flat_screen:
        if (case != CASE or not a.live_outward_refit or not a.grasp_screen_only or a.landing_recipe
                or a.rear_passive or a.yogurt_load or a.level!=1 or a.minor_bump_strength
                or a.opposite_side_bump or a.flat_passive):
            p.error("flat screen requires a new yogurt geometry-only run")
        scan=partial(reobserve_and_grasp,planner=a.planner.resolve(strict=True),published=published,
                     grasp_screen_only=True,raised_withdrawal=a.raised_withdrawal,
                     search_retreat_corridor=a.search_retreat_corridor,
                     aisle_lateral_offset_m=a.aisle_lateral_offset_m,return_forward_offset_m=a.return_forward_mm*.001)
        stimulus=partial(disturb,direction=direction,scale=a.level)
        stimulus.flat_diagnostic=True
    if a.can_quiet:
        if not (a.can_axis_screen or a.can_axis_close):
            p.error("quiet comparison restricted to coffee axis tests")
        stimulus.verify_quiet_stock = True
    if a.row_gap3:
        yogurt_screen = (a.host=="29" and case==CASE and a.shelf_bases=="recovery"
                         and a.recovery_band in ("base_oblique","yogurt_gap") and a.grasp_screen_only
                         and not a.landing_recipe and not a.oblique_hold_proof and a.level==1.)
        if not (gap_slot_audit or gap_bridge or a.gap_landing_check or yogurt_screen or gap_close or a.shelf_bases == "clearance" or (a.shelf_bases == "recovery" and
                ((a.can_axis_close and a.can_quiet and (not a.can_exit_proof or a.gap_center)) or
                 (a.can_axis_screen and a.grasp_screen_only)))):
            p.error("rear row comparison requires its own checked approach")
        stimulus.rear_gap3 = True
    if a.arm_bump_preview:
        from short_bottle_upright_push import preview_shoulder_entry
        def stimulus(*args):
            return None
        stimulus.rear_gap3 = True
        stimulus.stationary_preview = True
        proof = None
        if a.arm_empty_proof:
            digest = "9ecdc6039548fded76c46e9fb50ba3f57f60f09b947660002884c98d38387747"
            archived = json.loads(checked(a.arm_empty_proof,digest))
            source, = archived["trials"]
            if (archived["aligned_stations_sha256"]!=station or source["case"]!=CASE
                    or source["slot"]!=[4,12,1] or source["disturbance_source"]!="stationary_preview"
                    or source["imposed_disturbance"]):
                p.error("not the verified stationary shoulder screen")
            proof = dict(source["active_view"],sha256=digest)
        touch = None
        if a.arm_touch_proof:
            touch = "3e34c9120ec2b7764e7242996221dfa7e74b4c05a6823ac42267ac7cac9718f0"
            raw = json.loads(checked(a.arm_touch_proof,touch))
            row, = raw["trials"]
            prior = row["active_view"]["empty_trial"]
            if (raw["aligned_stations_sha256"]!=station or row["imposed_disturbance"]
                    or prior["status"]!="upright_empty_approach_and_retreat_verified"
                    or prior["sha256"]!=proof["sha256"] or prior["empty_sweep_hypotheses"]!=9):
                p.error("not the approved empty shoulder entry")
        pivot = None
        if a.arm_pivot_screen:
            pivot = "9060af89355550f047c7919fce74e98a9207c1718c90b0fe7b0fa789bdf5f439"
            case_doc = json.loads(checked(a.arm_pivot_screen,pivot))
            pilot, = case_doc["trials"]
            probe = pilot["active_view"]["empty_trial"]
            if (case_doc["aligned_stations_sha256"]!=station or pilot["imposed_disturbance"]
                    or probe["sha256"]!=proof["sha256"] or not probe["touch"]["loaded"]
                    or probe["status"]!="shoulder_touch_and_return_verified"):
                p.error("missing physical contact confirmation")
        scan = partial(preview_shoulder_entry,planner=a.planner.resolve(strict=True),published=published,
                       empty_proof=proof,touch_proof=touch,pivot_screen=pivot)
    if a.shelf_bases:
        if a.flat_screen or a.flat_passive:
            p.error("do not combine shelf bases with the single-asset diagnostic")
        from shelf_base_repair import install
        raw_run = run
        def run(*args, **kwargs):
            with install(a.shelf_bases, a.out.resolve()):
                return raw_run(*args, **kwargs)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json",
            a.out.resolve(), "cuda:0", case, True, selected,
            scan=scan, disturbance=stimulus,
            catalog_mesh=(a.out.resolve()/"scene/bottles/YogurtDrinkBottle_flat_probe.glb"
                          if a.flat_screen else catalog_override),
            published_shelf=published, aligned_stations=(a.aligned_stations, station))
    finally:
        PREVIEWS.remove(case)
        del IMPULSES[selected]
