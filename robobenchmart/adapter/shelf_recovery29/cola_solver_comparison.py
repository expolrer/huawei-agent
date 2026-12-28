"""Replay one checksum-locked open approach under a single PhysX ablation."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from cola_replan_body_grasp import STATIONS, body_grasp
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump
from full_shelf_recipe_close96 import require_recipe, run_close
from full_shelf_visual_probe import IMPULSES, run


SCENE_OPTIONS = {
    "baseline": {},
    "enhanced_determinism": {"enable_enhanced_determinism": True},
    "no_persistent_manifold": {"enable_pcm": False},
    "alternate_solver": {"enable_tgs": False},
}


def checked_axial_sweeps(approach, count):
    rows = approach.get("hypotheses", [])
    return (isinstance(rows, list) and len(rows) == 3 and all(isinstance(row, dict) for row in rows)
            and {row.get("lateral_pose_shift_mm") for row in rows} == {-1, 0, 1}
            and all(row.get("sampled") == row.get("probes") == 2 * count
                    and not row.get("initial_contacts") and row.get("failure") is None for row in rows)
            and approach.get("runtime_pose_recheck_required") is True
            and approach.get("shelf_arm_frames", {}).get("status") == "shelf_arm_frames_passed")


def checked_replay(path, digest, station_sha, reference, original, *, replay_kind="optical"):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("replay receipt SHA256 mismatch")
    doc = json.loads(raw)
    trial, = doc["trials"]
    if (doc["aligned_stations_sha256"] != station_sha or trial["case"] != "cola"
            or trial["slot"] != [2, 1, 1] or trial["impulse"] != "cola_outer_edge"):
        raise ValueError("replay receipt has a different shelf or station")
    view = trial["active_view"]
    physical = view["physical"]
    candidates = [x for x in view["candidates"] if x.get("approach", {}).get("status") == "open_approach_checked"
                  and x.get("carry_preview", {}).get("status") == "dry_transfer_to_hover_verified"
                  and len(x.get("bilateral_checks", [])) == 3]
    if (physical["reason"] != "neighbor displacement above 1.5 mm" or physical["closure_commands"] != 0
            or len(candidates) != 1):
        raise ValueError("replay requires one checked candidate and an observed open-approach neighbor stop")
    selected = candidates[0]
    replay = np.asarray(selected["approach"]["arm_path_rad"], dtype=float)
    if replay.ndim != 2 or replay.shape[1] != 7 or not np.isfinite(replay).all() or not 1 <= len(replay) <= 360:
        raise ValueError("archived trajectory is not a bounded seven-axis replay")
    if replay_kind == "axial":
        if (selected.get("axial_shift_m") != .004 or selected.get("final_band_m") != -.015
                or not checked_axial_sweeps(selected["approach"], len(replay))):
            raise ValueError("axial replay does not include the verified four millimeter retarget and sweeps")
    else:
        accepted = [e for v in selected["approach"]["variants"] for e in v.get("elbow_variants", [])
                    if e.get("route_separation", {}).get("admitted") and e.get("hypotheses") == [2 * len(replay)] * 3]
        if len(accepted) != 1:
            raise ValueError("receipt does not include three verified avoidance sweeps")
    recipe = dict(reference, visual_pose_shelf=view["observation"]["catalog_pose"])
    from payload_geometry import visual_matrix

    recipe["visual_pose_shelf"] = visual_matrix(recipe["visual_pose_shelf"]).tolist()
    candidate = dict(original, approach=selected["approach"], carry_preview=selected["carry_preview"],
                     offset_m=selected["final_band_m"], bilateral_checks=selected["bilateral_checks"])
    proof = dict(sha256=digest, original_neighbor_stop_command=physical["approach_commands"],
                 original_peak_neighbor_m=physical["peak_neighbor_m"], commands=len(replay) * 3)
    if replay_kind == "axial":
        proof["grasp_band_m"] = selected["final_band_m"]
    return recipe, candidate, proof


def verify_scene_config(hold, expected):
    cfg = hold.env.scene.px.config
    actual = {name: bool(getattr(cfg, name)) for name in
              ("enable_enhanced_determinism", "enable_pcm", "enable_tgs", "enable_ccd")}
    baseline = dict(enable_enhanced_determinism=False, enable_pcm=True, enable_tgs=True, enable_ccd=False)
    if actual != dict(baseline, **expected) or (hold.env.sim_freq, hold.env.control_freq) != (100, 20):
        raise ValueError(f"unexpected scene numerical configuration: {actual}")
    knobs = hold.env.sim_config.scene_config
    if (knobs.solver_position_iterations != 15 or knobs.solver_velocity_iterations != 1
            or not np.isclose(knobs.contact_offset, .02) or not np.isclose(knobs.rest_offset, 0.)):
        raise ValueError("the comparison altered stock contact iteration or distance settings")
    return actual


def checked_open_proof(path, digest, replay, station_sha, *, reviewed_commands=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("open approach proof SHA256 mismatch")
    report = json.loads(raw)
    trial, = report["trials"]
    active = trial["active_view"]
    commands = replay["commands"] if reviewed_commands is None else reviewed_commands
    if (report["aligned_stations_sha256"] != station_sha or trial["case"] != "cola"
            or trial["slot"] != [2, 1, 1] or trial["impulse"] != "cola_outer_edge"
            or active.get("source_replay") != replay
            or active["status"] != "open_approach_and_pad_geometry_verified"
            or active["approach_commands"] != commands + 8 or active["closure_commands"] != 0
            or not 0. <= active["peak_neighbor_m"] <= .0015 or not active.get("preclose_pad_geometry")):
        raise ValueError("closure requires a completed guarded open replay of the same route and station")
    if reviewed_commands is not None and (
            active.get("open_admission", {}).get("proof_sha256") != replay.get("reviewed_open_approach")
            or active.get("open_admission", {}).get("approach_commands") != reviewed_commands
            or [r.get("status") for r in active.get("reviewed_open_pad_sweep", [])] != ["bilateral_pads"] * 3):
        raise ValueError("reviewed closure requires the physical fine-pad readback")
    return digest


def checked_common_window(path, digest, open_sha, station, commands):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("shared pad proof SHA256 mismatch")
    report = json.loads(raw)
    trial, = report["trials"]
    active = trial["active_view"]
    common = active["common_pad_window"]
    witness = common["evidence"]
    widths = np.asarray(witness.get("chosen_jaws_m", []), dtype=float)
    if (report["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or active["status"] != "archived_endpoint_compared"
            or active["source_report_sha256"] != open_sha or active["command"] != commands + 8
            or active["arm_commands"] or active["closure_commands"] or common["status"] != "common_bilateral"
            or common["pose_family"] != "closed_jaw_axis" or witness.get("hypotheses_checked") != 3
            or widths.shape != (2,) or not np.isfinite(widths).all() or np.any((widths < .030) | (widths > .044))):
        raise ValueError("shared pad proof is not bound to the certified open endpoint")
    return dict(sha256=digest, chosen_jaws_m=widths.tolist())


def checked_follow_proof(geometry_path, geometry_sha, held_path, held_sha, station, receipt, closure_proof, *, slide=False,
                        planar=False, side_unload=False):
    def active(path, digest):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("supported-follow receipt SHA256 mismatch")
        doc = json.loads(raw)
        trial, = doc["trials"]
        if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
                or trial["impulse"] != "cola_outer_edge"):
            raise ValueError("supported-follow receipt belongs to a different station")
        return trial["active_view"]

    proof = active(geometry_path, geometry_sha)
    held = active(held_path, held_sha)
    rise = proof["rise"]
    pose = np.asarray(rise["held_pose_shelf"], dtype=float)
    jaws = np.asarray(held["closure_contact_trace"][-1]["measured_jaws_m"], dtype=float)
    if (held["status"] != "grasp_confirmed_without_lift" or held["source_replay"] != receipt
            or held["closure_admission"]["open_proof_sha256"] != closure_proof or not held["held_confirmed"]
            or not 0. <= held["peak_neighbor_m"] <= .0015 or held["held_tail"] != [True] * 8
            or proof["source_report_sha256"] != held_sha or proof["arm_commands"] or proof["closure_commands"]
            or rise["head_anchor"]["held_wrist_depth_witness"]["status"] != "wrist_pose_confirmed_against_offsets"
            or pose.shape != (4, 4) or not np.isfinite(pose).all() or jaws.shape != (2,) or not np.isfinite(jaws).all()):
        raise ValueError("supported follow is not bound to the stationary grasp and independent geometry")
    result = dict(sha256=geometry_sha, held_pose_shelf=pose, jaws_m=jaws)
    if side_unload:
        stage = rise["side_guide"]
        admitted = [c for c in stage["cases"] if c["status"] == "side_guide_timed_geometry_checked"]
        if (rise["status"] != "side_guide_timed_geometry_checked" or len(rise["anchor_bilateral_x_m"]) != 21
                or stage["arm_commands"] or stage["mode"] != "side-heel" or len(admitted) != 1):
            raise ValueError("side unload requires the timed guide and all archived bilateral checks")
        case, = admitted
        t = case["timed"]
        if (case["axial_offset_m"] != .018 or case["jaw_opening_each_m"] != .004 or case["checks"] < 3000
                or t["status"] != "command_and_midpoint_geometry_checked" or t["unload_commands"] != 164
                or t["shelf_arm_frames"]["status"] != "shelf_arm_frames_passed"):
            raise ValueError("side unload does not match the reviewed shortest heel route")
        result["side_unload"] = True
    elif planar:
        stage = rise["planar_stage"]
        chosen = [r for r in stage["cases"] if r["status"] == "geometry_checked"
                  and r["mode"] == "centered_yaw" and r["push_m"] == 0. and np.isclose(abs(r["yaw_deg"]), .12)]
        if (rise["status"] != "held_planar_seed_geometry_checked" or stage["arm_commands"] or len(chosen) != 1
                or len(rise["anchor_bilateral_x_m"]) != 21 or chosen[0]["checked_samples"] != 297
                or chosen[0]["arm_geometry"]["command_count"] != 16):
            raise ValueError("planar turn requires the held-family sweep without physical motion")
        result["planar_yaw_deg"] = chosen[0]["yaw_deg"]
    elif slide:
        if rise["status"] != "supported_slide_geometry_candidate" or len(rise["anchor_bilateral_x_m"]) != 21:
            raise ValueError("slide proof has no full measured-jaw support band")
        cases = [r for r in rise["slide"]["trials"] if r["direction"] == "jaw_tangent_toward_aisle"
                 and r["status"] == "geometry_passed" and np.isclose(np.linalg.norm(r["requested_m"]), .00120)]
        if len(cases) != 1:
            raise ValueError("slide proof requires exactly one checked 1.2 mm tangent")
        case, = cases
        delta = np.asarray(case["requested_m"], dtype=float)
        g = case["geometry"]
        if (delta.shape != (3,) or not np.isfinite(delta).all() or delta[1] >= -.00018 or delta[2] != 0.
                or case["checked_samples"] != 297 or g["command_count"] != 16
                or g["contact_proxy_m"] != 0. or case["support_margin_min_m"] < .002):
            raise ValueError("slide proof differs from the bounded response and contact checks")
        result["slide_m"] = delta
    else:
        follow = rise["anchor_follow"]
        g = follow["arm_sweep"]
        if (rise["status"] != "head_anchored_support_follow_checked"
                or follow["status"] != "supported_follow_geometry_candidate" or g["checked_samples"] < 579
                or g["contact_proxy_m"] != 0. or g["command_count"] != 96):
            raise ValueError("supported follow is not bound to the stationary grasp and independent geometry")
    return result


def checked_slide_bias(path, digest, station):
    from cola_endpoint_pad_audit import verified_bytes

    doc = json.loads(verified_bytes(path, digest))
    trial, = doc["trials"]
    v = trial["active_view"]["wrist_audit"]
    path_rad, errors = (np.asarray(v[key], dtype=float) for key in ("prefix_command_rad", "prefix_error_rad"))
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or not v["model_matches_measured_tcp"] or v["arm_commands"]
            or path_rad.shape != (17, 7) or errors.shape != (17, 7) or not np.isfinite([path_rad, errors]).all()):
        raise ValueError("bias receipt is not the stationary-held Coca-Cola controller audit")
    return dict(sha256=digest, commands=path_rad, errors=errors)


def checked_side_unload(path, digest, station, static_proof):
    from cola_endpoint_pad_audit import verified_bytes

    doc = json.loads(verified_bytes(path, digest))
    trial, = doc["trials"]
    active = trial["active_view"]
    state = active["cola_supported_pivot"]
    result = state["physical_unload"]
    width = np.asarray(result.get("jaw_delta_m", []), dtype=float)
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or state["source_geometry_sha256"] != static_proof
            or active["status"] != "unloaded_on_original_deck_verified" or state["arm_commands"]
            or not result.get("retains_closure_arm_setpoint") or not result["prefix_only"]
            or result["arm_reposition_commands"] or result["issued_commands"] != 258
            or result["finger_clear_substeps"] < 40 or not result["baseline_deck_contacts"]
            or result["end_unsupported_substeps"] or result.get("verified_pad_inset_m") != .00010
            or not 0. <= result["peak_neighbor_m"] <= .0015 or not 0. <= result["peak_finger_force_n"] <= 1.5
            or not 0. <= result["visual_shift_m"] <= .0005 or not abs(result["visual_yaw_deg"]) <= .20
            or result["vision"]["status"] != "head_anchor_with_wrist_depth_checked"
            or width.shape != (2,) or not np.isfinite(width).all() or np.any((width < .00375) | (width > .00425))):
        raise ValueError("empty heel sweep requires stationary release, original deck and matched RGB-D on this host")
    return dict(sha256=digest, jaw_delta_m=width)


def checked_heel_receipts(sweep_path, sweep_sha, vision_path, vision_sha, station, unload_sha):
    from cola_endpoint_pad_audit import verified_bytes

    sweep_path = sweep_path.resolve(strict=True)
    sweep = json.loads(verified_bytes(sweep_path, sweep_sha))
    vision = json.loads(verified_bytes(vision_path, vision_sha))
    trial, = sweep["trials"]
    state = trial["active_view"]["cola_supported_pivot"]
    moved = state["physical_relocate"]
    proof = vision["vision"]
    asset_path = sweep_path.parent / "cola_cola_outer_edge"
    paths = [sweep_path, asset_path / "guide_before_relocate.npz", asset_path / "guide_after_relocate.npz"]
    hashes = vision["evidence_sha256"]
    if (sweep["aligned_stations_sha256"] != station or vision["station"] != station or trial["case"] != "cola"
            or trial["slot"] != [2, 1, 1] or trial["impulse"] != "cola_outer_edge"
            or state["release_receipt_sha256"] != unload_sha or state["arm_commands"] != 82
            or moved["issued_commands"] != 82 or moved["support_loss_streak"]
            or not 0. <= moved["peak_target_shift_m"] <= .0005 or not moved["wrist_motion"]["passed"]
            or not 0. <= trial["active_view"]["peak_neighbor_m"] <= .0015
            or set(hashes) != {str(f) for f in paths} or hashes[str(sweep_path)] != sweep_sha
            or proof["status"] != "heel_stationarity_verified_from_two_fixed_heads_and_wrist"
            or proof["wrist_depth"]["status"] != "wrist_pose_confirmed_against_offsets"):
        raise ValueError("right-pad probe requires matched local sweep, original deck and three-camera proof")
    for f in paths[1:]:
        verified_bytes(f, hashes[str(f)])
    pose = np.asarray(vision["observed_pose_shelf"], dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("right-pad visual receipt has no finite target pose")
    return dict(sweep_sha256=sweep_sha, vision_sha256=vision_sha, pose=pose)


def checked_opening_stop(path, digest, station, unload_sha, heel_receipts, distance_mm):
    from cola_endpoint_pad_audit import verified_bytes

    doc = json.loads(verified_bytes(path, digest))
    trial, = doc["trials"]
    active = trial["active_view"]
    state = active["cola_supported_pivot"]
    move, contact = state["physical_relocate"], state["physical_heel_pad"]
    if (doc["aligned_stations_sha256"] != station or trial["case"] != "cola" or trial["slot"] != [2, 1, 1]
            or trial["impulse"] != "cola_outer_edge" or active["status"] != "heel_pad_guarded_stop"
            or state["reason"] != "jaw opening drifted during the heel probe"
            or state["heel_sweep_receipt_sha256"] != heel_receipts["sweep_sha256"]
            or state["heel_vision_receipt_sha256"] != heel_receipts["vision_sha256"]
            or state["release_receipt_sha256"] != unload_sha or move["heel_offset_mm"] != distance_mm
            or move["status"] != "empty_heel_sweep_verified" or not move["wrist_motion"]["passed"]
            or contact["right_contact_substeps"] < 20 or not 0. < contact["peak_right_force_n"] < .30
            or not 0. <= active["peak_neighbor_m"] <= .0015 or contact.get("jaw_stabilization_enabled")):
        raise ValueError("opening feedback requires the local fixed-opening stop with original contact protection")
    return digest


def admit_guarded_grasp(guard, *, proof):
    from recovery import Rejected

    if getattr(guard, "verified_cola_velocity_iteration_count", None) != 4 or proof is None:
        raise Rejected("closure has no live four-iteration readback and matching certified open replay")
    return dict(open_proof_sha256=proof, cola_velocity_iterations=4)


def admit_reviewed_open(guard, start, route, *, proof):
    from recovery import Rejected

    if getattr(guard, "verified_cola_velocity_iteration_count", None) != 4 or not proof:
        raise Rejected("new open replay requires the existing four-iteration contact audit")
    dt = float(guard.env.control_timestep)
    padded = np.vstack((start, start, route, route[-1]))
    speed = float(np.max(abs(np.diff(padded, axis=0))) / dt)
    acceleration = float(np.max(abs(np.diff(padded, n=2, axis=0))) / dt**2)
    if not (1 <= len(route) <= 1080 and speed <= .9 and acceleration <= 2.5):
        raise Rejected("fresh measured start invalidates the reviewed open-only timing")
    return dict(proof_sha256=proof, approach_commands=len(route), peak_speed_rad_s=speed,
                peak_acceleration_rad_s2=acceleration, cola_velocity_iterations=4)


def compare(hold, shelf, target, before, settled, nominal, search, model, out, *, recipe, candidate, planner,
            published, expected, receipt, observe_only, closure_proof=None, pivot_mode=None, plane_refit=False,
            collision_surface=False, new_open_proof=None, common_window=None, followed_proof=None):
    actual = verify_scene_config(hold, expected)
    move_after_grasp = None
    if pivot_mode is not None:
        from cola_supported_pivot import supported_pivot

        move_after_grasp = partial(supported_pivot, planner=planner, published=published, mode=pivot_mode,
                                   plane_refit=plane_refit, collision_surface=collision_surface)
    follow = None
    if followed_proof is not None:
        from cola_endpoint_pad_audit import run_head_supported_prefix
        follow = partial(run_head_supported_prefix, planner=planner, published=published,
                         followed_proof=followed_proof)
    g = run_close(hold, shelf, target, before, settled, nominal, search, model, out, recipe=recipe,
                  candidate=candidate, planner=planner, slowdown=candidate["slowdown"] if new_open_proof else 3,
                  verify_occluded=True, trace_contacts=True,
                  connected_refit=True, shelf_cell_root=published, trace_neighbor_id="CocaColaPETProxy:0:1:0:2",
                  approach_only=closure_proof is None, open_route_samples=360, observe_station_only=observe_only,
                  matched_observation_control=observe_only,
                  encoder_closure=closure_proof is not None,
                  lift_proof=closure_proof is not None and pivot_mode is None and common_window is None,
                  after_guarded_grasp=move_after_grasp,
                  admit_approach=partial(admit_reviewed_open, proof=new_open_proof) if new_open_proof else None,
                  reviewed_common_window=common_window,
                  reviewed_follow=follow,
                  admit_closure=partial(admit_guarded_grasp, proof=closure_proof) if closure_proof else None)
    return dict(g, numeric_comparison=True, actual_physx_scene=actual, source_replay=receipt, independent_standing=False)


def fresh_candidate(hold, shelf, target, before, settled, nominal, search, model, out, *, planner,
                    published, expected, observe_only):
    actual = verify_scene_config(hold, expected)
    result = body_grasp(hold, shelf, target, before, settled, nominal, search, model, out, planner=planner,
                        published=published, side=1., band_m=-.019, approach_only=True,
                        observe_station_only=observe_only)
    return dict(result, numeric_comparison=True, fresh_grasp=True, actual_physx_scene=actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "planner", "reference", "replay", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--host", required=True, choices=STATIONS)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--replay-sha256", required=True)
    p.add_argument("--replay-kind", choices=("optical", "axial"), default="optical")
    p.add_argument("--ablation", required=True, choices=SCENE_OPTIONS)
    p.add_argument("--observe-only", action="store_true")
    p.add_argument("--fresh-low-grasp", action="store_true")
    p.add_argument("--closure-open-proof", type=Path)
    p.add_argument("--closure-open-proof-sha256")
    p.add_argument("--reviewed-open-approach", type=Path)
    p.add_argument("--reviewed-open-approach-sha256")
    p.add_argument("--peer-open-station", type=Path)
    p.add_argument("--locally-proven-peer-closure", action="store_true")
    p.add_argument("--locally-proven-peer-slide", action="store_true")
    p.add_argument("--locally-proven-peer-unload", action="store_true")
    p.add_argument("--reviewed-common-pad-proof", type=Path)
    p.add_argument("--reviewed-common-pad-proof-sha256")
    p.add_argument("--reviewed-follow-proof", type=Path)
    p.add_argument("--reviewed-follow-proof-sha256")
    p.add_argument("--reviewed-follow-held", type=Path)
    p.add_argument("--reviewed-follow-held-sha256")
    p.add_argument("--reviewed-tangent-slide", action="store_true")
    p.add_argument("--reviewed-planar-yaw", action="store_true")
    p.add_argument("--reviewed-side-unload", action="store_true")
    p.add_argument("--reviewed-unload-receipt", type=Path)
    p.add_argument("--reviewed-unload-receipt-sha256")
    p.add_argument("--reviewed-heel-sweep", type=Path)
    p.add_argument("--reviewed-heel-sweep-sha256")
    p.add_argument("--reviewed-heel-vision", type=Path)
    p.add_argument("--reviewed-heel-vision-sha256")
    p.add_argument("--long-heel-mm", type=int, choices=(30, 42, 54))
    p.add_argument("--screen-heel-mm", type=int, choices=(30, 42, 54), action="append", default=[])
    p.add_argument("--opening-stop-receipt", type=Path)
    p.add_argument("--opening-stop-receipt-sha256")
    p.add_argument("--slide-arm-stiffness-comparison", action="store_true")
    p.add_argument("--reviewed-preload-bias-audit", type=Path)
    p.add_argument("--reviewed-preload-bias-audit-sha256")
    p.add_argument("--supported-pivot", choices=("full-check", "first-segment", "aisle-yaw-check",
                                                "aisle-route-check", "aisle-depth-route", "aisle-tilt-route",
                                                "support-rise-first", "support-trim-first"))
    p.add_argument("--refit-support-plane", action="store_true")
    p.add_argument("--collision-support-surface", action="store_true")
    args = p.parse_args()
    if args.peer_open_station and (args.host != "29" or not args.reviewed_open_approach
            or bool(args.closure_open_proof) != args.locally_proven_peer_closure
            or bool(args.reviewed_follow_proof) != (args.locally_proven_peer_slide or args.locally_proven_peer_unload)
            or args.supported_pivot or args.observe_only or args.fresh_low_grasp):
        p.error("a 96-to-29 receipt requires proven local stages; it does not permit other held motion")
    if args.locally_proven_peer_closure and not (args.peer_open_station and args.closure_open_proof
                                                 and args.reviewed_common_pad_proof):
        p.error("peer closure requires 29's physical open proof and 29's independently checked common jaw window")
    if args.locally_proven_peer_slide and not (args.locally_proven_peer_closure and args.reviewed_tangent_slide):
        p.error("peer slide requires locally certified bilateral hold and the checked tangent route")
    if args.locally_proven_peer_unload and not (args.locally_proven_peer_closure and args.reviewed_side_unload):
        p.error("peer unload requires 29's locally certified closure, stationary hold, and timed side route")
    if (bool(args.reviewed_open_approach) != bool(args.reviewed_open_approach_sha256)
            or args.reviewed_open_approach and (args.observe_only or args.fresh_low_grasp
                                              or args.ablation != "baseline" or args.replay_kind != "axial"
                                              or args.host != "96" and not args.peer_open_station)):
        p.error("reviewed new approach requires the matched axial baseline station")
    if (bool(args.reviewed_common_pad_proof) != bool(args.reviewed_common_pad_proof_sha256)
            or bool(args.reviewed_common_pad_proof) != bool(args.reviewed_open_approach and args.closure_open_proof)
            or args.reviewed_common_pad_proof and args.supported_pivot):
        p.error("reviewed closure requires both endpoint proofs and cannot run a supported pivot")
    follow_inputs = [args.reviewed_follow_proof, args.reviewed_follow_proof_sha256,
                     args.reviewed_follow_held, args.reviewed_follow_held_sha256]
    if any(follow_inputs) and not (all(follow_inputs) and args.reviewed_common_pad_proof):
        p.error("first supported turn requires the geometry and corresponding stationary grasp proof")
    if args.reviewed_tangent_slide and not all(follow_inputs):
        p.error("tangent slide requires its geometry and stationary grasp receipts")
    if args.reviewed_planar_yaw and not (args.host == "96" and all(follow_inputs) and not args.reviewed_tangent_slide):
        p.error("planar yaw requires the 96 stationary grasp and independent planar sweep")
    if args.reviewed_side_unload and not ((args.host == "96" or args.locally_proven_peer_unload) and all(follow_inputs)
                                           and not (args.reviewed_tangent_slide or args.reviewed_planar_yaw)):
        p.error("side unload requires station-local stationary grasp and timed side-guide proof")
    if (bool(args.reviewed_unload_receipt) != bool(args.reviewed_unload_receipt_sha256)
            or args.reviewed_unload_receipt and not args.reviewed_side_unload):
        p.error("empty heel sweep requires the original unload admission and a station-local unload receipt")
    heel_proofs = [args.reviewed_heel_sweep, args.reviewed_heel_sweep_sha256,
                   args.reviewed_heel_vision, args.reviewed_heel_vision_sha256]
    if any(heel_proofs) and not (all(heel_proofs) and args.reviewed_unload_receipt):
        p.error("right-pad probe requires both local sweep and independent RGB-D receipts")
    if (args.long_heel_mm or args.screen_heel_mm) and not all(heel_proofs):
        p.error("longer heel probes require the reviewed unload, local sweep and independent RGB-D receipts")
    if len(set(args.screen_heel_mm)) != len(args.screen_heel_mm) or args.long_heel_mm in args.screen_heel_mm:
        p.error("screening offsets must be distinct and must not repeat the physical offset")
    if (bool(args.opening_stop_receipt) != bool(args.opening_stop_receipt_sha256)
            or args.opening_stop_receipt and not (args.long_heel_mm and all(heel_proofs))):
        p.error("opening feedback requires the matched long-offset fixed-opening stop")
    if args.slide_arm_stiffness_comparison and not (args.host == "96" and args.reviewed_tangent_slide
                                                   and not args.reviewed_preload_bias_audit):
        p.error("arm stiffness comparison is restricted to the certified 96 slide without extra preload")
    if (bool(args.reviewed_preload_bias_audit) != bool(args.reviewed_preload_bias_audit_sha256)
            or args.reviewed_preload_bias_audit and not (args.reviewed_tangent_slide and args.host == "96")):
        p.error("a measured preload audit is restricted to the certified 96 tangent slide")
    if (bool(args.closure_open_proof) != bool(args.closure_open_proof_sha256)
            or args.closure_open_proof and (args.observe_only or args.fresh_low_grasp or args.ablation != "baseline")):
        p.error("guarded closure requires a matching baseline open-only proof")
    if args.supported_pivot and not args.closure_open_proof:
        p.error("supported pivot requires the admitted physical closure")
    if args.refit_support_plane and args.supported_pivot not in ("full-check", "first-segment"):
        p.error("support plane refit requires a supported vertical pivot")
    if args.collision_support_surface and (args.supported_pivot != "full-check" or args.refit_support_plane):
        p.error("collision support surface is an independent full-path planning comparison")
    root = args.root.resolve(strict=True)
    stations = args.aligned_stations.resolve(strict=True)
    station_sha = STATIONS[args.host]
    station_bytes = stations.read_bytes()
    if hashlib.sha256(station_bytes).hexdigest() != station_sha:
        p.error("requires the selected host station")
    source_station_sha = station_sha
    if args.peer_open_station:
        from cola_endpoint_pad_audit import require_peer_slide_station, verified_bytes

        source_station_sha = STATIONS["96"]
        verified = verified_bytes(args.peer_open_station.resolve(strict=True), source_station_sha)
        require_peer_slide_station(json.loads(station_bytes), json.loads(verified))
    profile = "cola_outer_edge"
    data, reference, original = require_recipe(args.reference, args.reference_sha256, "cola", profile)
    if data["aligned_stations_sha256"] != source_station_sha:
        p.error("the reference differs from the checked source station")
    recipe, candidate, receipt = checked_replay(args.replay, args.replay_sha256, source_station_sha, reference, original,
                                               replay_kind=args.replay_kind)
    reviewed_commands = None
    if args.reviewed_open_approach:
        from cola_wrist_support_search import read_open_candidate
        candidate = read_open_candidate(args.reviewed_open_approach, args.reviewed_open_approach_sha256,
                                        receipt, source_station_sha)
        receipt = dict(receipt, reviewed_open_approach=args.reviewed_open_approach_sha256)
        if args.peer_open_station:
            receipt["peer_station_sha256"] = source_station_sha
        reviewed_commands = len(candidate["approach"]["arm_path_rad"]) * candidate["slowdown"]
    closure_proof = (checked_open_proof(args.closure_open_proof, args.closure_open_proof_sha256, receipt, station_sha,
                                        reviewed_commands=reviewed_commands)
                     if args.closure_open_proof else None)
    common_window = (checked_common_window(args.reviewed_common_pad_proof, args.reviewed_common_pad_proof_sha256,
                                           closure_proof, station_sha, reviewed_commands)
                     if args.reviewed_common_pad_proof else None)
    followed_proof = (checked_follow_proof(*follow_inputs, station_sha, receipt, closure_proof,
                                         slide=args.reviewed_tangent_slide, planar=args.reviewed_planar_yaw,
                                         side_unload=args.reviewed_side_unload)
                      if all(follow_inputs) else None)
    if args.slide_arm_stiffness_comparison:
        followed_proof["stiffness_comparison"] = True
    if args.reviewed_unload_receipt:
        followed_proof["side_relocate"] = checked_side_unload(args.reviewed_unload_receipt,
                                                               args.reviewed_unload_receipt_sha256, station_sha,
                                                               followed_proof["sha256"])
    if all(heel_proofs):
        followed_proof["heel_pad"] = checked_heel_receipts(*heel_proofs, station_sha,
                                                           args.reviewed_unload_receipt_sha256)
        followed_proof["long_heel_mm"] = args.long_heel_mm
        followed_proof["screen_heel_mm"] = args.screen_heel_mm
    if args.opening_stop_receipt:
        followed_proof["opening_stop_sha256"] = checked_opening_stop(
            args.opening_stop_receipt, args.opening_stop_receipt_sha256, station_sha,
            args.reviewed_unload_receipt_sha256, followed_proof["heel_pad"], args.long_heel_mm)
    if args.reviewed_preload_bias_audit:
        followed_proof["preload_bias"] = checked_slide_bias(args.reviewed_preload_bias_audit,
                                                            args.reviewed_preload_bias_audit_sha256,
                                                            station_sha)
    published = root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work"
    knobs = SCENE_OPTIONS[args.ablation]
    planner = args.planner.resolve(strict=True)
    scan = partial(fresh_candidate, planner=planner, published=published, expected=knobs,
                   observe_only=args.observe_only) if args.fresh_low_grasp else (
        partial(compare, recipe=recipe, candidate=candidate, planner=planner, published=published, expected=knobs,
                receipt=receipt, observe_only=args.observe_only, closure_proof=closure_proof,
                pivot_mode=args.supported_pivot, plane_refit=args.refit_support_plane,
                collision_surface=args.collision_support_surface, new_open_proof=args.reviewed_open_approach_sha256,
                common_window=common_window, followed_proof=followed_proof))
    IMPULSES[profile] = (0., 0.)
    try:
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", args.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=published, aligned_stations=(stations, station_sha),
            sim_config={"scene_config": knobs}, disturbance=partial(bump, speed_budget=None,
                                                                    horizontal_direction=OUTER_EDGE_DIRECTION),
            scan=scan)
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
