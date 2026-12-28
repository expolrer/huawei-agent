"""Recover the unrecorded third-pick opening from verified physical replay."""

import argparse
from pathlib import Path
import shutil
import signal

import numpy as np

from depth_grasp_contract import save_json
from depth_grasp_target_anchor import digest, load


PROTOCOL = "third_row_opening_replayed_v1"
OPENING_STEPS = 15


def prepend_opening(frames, opening, control_hz):
    if len(opening) != OPENING_STEPS or control_hz != 20:
        raise ValueError("Expected the verified 15-step opening at 20 Hz")
    if any(x.keys() != frames.keys() or x["phase"] != 0 for x in opening):
        raise ValueError("Opening must provide the whole observation schema in phase zero")
    stamps = np.asarray([x["stamp_s"] for x in opening])
    if (not np.array_equal(stamps, np.arange(len(opening)) / control_hz)
            or frames["stamp_s"][0] != 0.):
        raise ValueError("Nonconsecutive opening or recording times")
    combined = {}
    for key, tail in frames.items():
        prefix = np.stack([x[key] for x in opening])
        if prefix.shape[1:] != tail.shape[1:] or prefix.dtype != tail.dtype:
            raise ValueError(f"Opening disagrees with the recorded {key} layout")
        combined[key] = np.concatenate((prefix, tail + len(opening) / control_hz if key == "stamp_s" else tail))
    return combined


def read_aligned(rebuilt, base_rows, aligned):
    manifest_path = aligned / "training_view.json"
    manifest = load(manifest_path)
    done = load(aligned / "finished.json")
    if (done["training_view_sha256"] != digest(manifest_path) or manifest["protocol"] != PROTOCOL
            or manifest["base_manifest_sha256"] != digest(rebuilt / "training_manifest.json")):
        raise ValueError("Aligned view does not match the original certified data")
    replacements = manifest["replacements"]
    expected = {r["job"]["actor"] for r in base_rows if r["job"]["row"] == 3}
    if expected != replacements.keys() or len(expected) != done["replayed_columns"]:
        raise ValueError("Every certified third row must get exactly one recovered opening")
    rows = []
    for base in base_rows:
        r = replacements.get(base["job"]["actor"])
        if r is not None:
            p = (aligned / r["file"]).resolve(strict=True)
            if (not p.is_relative_to((aligned / "episodes").resolve()) or r["sha256"] != digest(p)
                    or r["base_sha256"] != base["sha256"] or r["prefix_frames"] != OPENING_STEPS
                    or r["frames"] != base["frames"] + OPENING_STEPS):
                raise ValueError("Opening replay artifact changed or escaped its verified lineage")
            base = dict(base, file=str(p), frames=r["frames"], sha256=r["sha256"])
        rows.append(base)
    return rows, digest(manifest_path)


def main(run, rebuilt, output, early_close_counterfactual=False, recovery_baseline=None, adaptive_recovery=False,
         bounded_handoff=False, late_recovery=False, record_handoff=False,
         post_retirement_comparison=None, post_retirement_fit=None, pose_comparison=None, pose_fit=None,
         timing_view_source=None, retirement_timing_source=None, live_successor_comparison=None,
         pose_departure_side=None, pose_tool_fallback=False):
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as seq
    from assemble_depth_grasp_cohort import validate_episode
    from collect_depth_grasp_uninterrupted import replay
    from depth_grasp_support_geometry import same_mass_properties
    from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
    from evaluate_depth_grasp_dit import build_manifest
    from evaluate_depth_grasp_rebuilt_scene import roster
    from train_depth_grasp_phase_bc import read_cohort
    from train_depth_grasp_rebuilt_dit import split

    data, records, _ = split(run, rebuilt)
    collection = rebuilt / "collection"
    proof = load(collection / "protocol.json")
    scene_root = Path(sim.SCENE_ROOT)
    if proof["source_scene_sha256"] != digest(scene_root / "manifest.json") or proof["seed"] != 20261115:
        raise ValueError("Replay uses a different scene or preparation seed")
    scene = load(scene_root / "manifest.json")
    nominal = roster(build_manifest(scene))
    by_sku = {lane[0]["sku"]: lane for lane in nominal}
    approved = {r["job"]["actor"]: r for r in records}
    lanes = [lane for lane in proof["lanes"] if lane[0]["actor"] in approved]
    if ({j["actor"] for lane in lanes for j in lane} != approved.keys() or
            any(by_sku[lane[0]["sku"]] != lane for lane in lanes)):
        raise ValueError("Capture records no longer match the fixed roster")
    original, _ = read_cohort(data)
    tuck_id, tucked = seq.training_tuck(data, [r for r in original if r["job"]["id"] not in {7, 11, 15, 31, 33}])
    if tuck_id != proof["tuck_id"]:
        raise ValueError("Archive arrival posture changed")
    assets, sources = {}, {}
    for sku, item in proof["assets"].items():
        if sku not in by_sku or not sku.isalnum():
            raise ValueError("Unknown product asset")
        src = (scene_root / "scene/bottles" / (sku + ".glb")).resolve(strict=True)
        fixed = Path(item["path"]).resolve(strict=True)
        if (digest(src), digest(fixed)) != (item["visual_sha256"], item["sha256"]):
            raise ValueError("Replay asset changed")
        assets[src], sources[sku] = fixed, src

    episodes = output / "episodes"
    candidates = []
    if early_close_counterfactual and recovery_baseline is not None:
        raise ValueError("A timing counterfactual is not a corrective capture")
    if adaptive_recovery and recovery_baseline is None:
        raise ValueError("Adaptive recovery needs a locked pure-policy baseline")
    if late_recovery and (recovery_baseline is None or adaptive_recovery or not bounded_handoff):
        raise ValueError("Late recovery needs a terminal corrected baseline and an independent bounded handoff")
    if bounded_handoff and not (adaptive_recovery or late_recovery):
        raise ValueError("Bounded handoff belongs to the adaptive recovery protocol")
    if record_handoff and not late_recovery:
        raise ValueError("Recording the handoff requires the late recovery protocol")
    if (post_retirement_comparison is None)!=(post_retirement_fit is None):
        raise ValueError("Post-retirement capture must specify both the outcome and its unchanged fit")
    if (pose_comparison is None)!=(pose_fit is None):
        raise ValueError("Pose-ranked capture requires both a sealed comparison and its fit")
    if pose_departure_side is not None and pose_comparison is None:
        raise ValueError("Path-departure capture requires its unchanged pose comparison and fit")
    if pose_tool_fallback and pose_departure_side is None:
        raise ValueError("Tool fallback requires one frozen path-departure side")
    retirement_rules=None
    timing_plan=None
    retirement_probe=None
    live_successor_probe=None
    if live_successor_comparison is not None:
        if any((retirement_timing_source,timing_view_source,pose_comparison,post_retirement_comparison,
                recovery_baseline,early_close_counterfactual)):
            raise ValueError("Live successor observations must be separate from all collection or timing modes")
        from probe_depth_grasp_live_successor import plan
        live_successor_comparison=live_successor_comparison.resolve(strict=True)
        live_successor_probe=plan(rebuilt,live_successor_comparison)
        if not live_successor_probe["terminal_source"]:
            raise ValueError("Live successor probe must wait for the original comparison to close")
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(live_successor_probe,seed=proof["seed"]))
    elif retirement_timing_source is not None:
        if any((timing_view_source,pose_comparison,post_retirement_comparison,recovery_baseline,early_close_counterfactual)):
            raise ValueError("Retirement timing probe cannot be mixed with a capture or training view")
        from probe_depth_grasp_retirement_timing import plan
        retirement_timing_source=retirement_timing_source.resolve(strict=True)
        retirement_probe=plan(rebuilt,retirement_timing_source)
        if not retirement_probe["candidates"]:
            raise ValueError("No candidate passed the stationary retirement timing preflight")
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(retirement_probe,seed=proof["seed"]))
    elif timing_view_source is not None:
        if any((pose_comparison,post_retirement_comparison,recovery_baseline,early_close_counterfactual)):
            raise ValueError("Timing view must be collected as an independent replacement dataset")
        from capture_depth_grasp_timing_view import sealed_candidates
        timing_plan=sealed_candidates(timing_view_source.resolve(strict=True),rebuilt,lanes)
        if not timing_plan["candidates"]:
            raise ValueError("No physically tested later-row timing candidates")
        episodes.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(timing_plan,seed=proof["seed"],independent_replay_required=True))
    elif pose_comparison is not None:
        if recovery_baseline is not None or post_retirement_comparison is not None or early_close_counterfactual:
            raise ValueError("Pose-ranked correction must be collected in a separate version")
        from audit_depth_grasp_late_recovery import seal_pose_candidates
        from depth_grasp_recovery_prefix import POSE_COLLECTION
        urdf=Path(load(sim.REF/"variant.json")["extended_robot_urdf"]).resolve(strict=True)
        pose_sources=(pose_comparison.resolve(strict=True),rebuilt,urdf,pose_fit.resolve(strict=True))
        if pose_departure_side is None:
            selected=seal_pose_candidates(*pose_sources)
        else:
            from audit_depth_grasp_current_recovery import seal_departure_candidates
            selected=seal_departure_candidates(*pose_sources,pose_departure_side,tool_fallback=pose_tool_fallback)
        if {x["actor"] for x in selected["rows"]}!={lane[0]["actor"] for lane in lanes}:
            raise ValueError("Pose-ranked candidates must match the original training-only roster")
        candidates=[x for x in selected["rows"] if x["status"]=="requires_physical_recheck"]
        if not candidates:
            raise ValueError("No admissible pose-ranked candidates from the sealed source")
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(protocol=POSE_COLLECTION,source=selected,rows=selected["rows"],
            manifest_sha256=selected["manifest_sha256"],seed=proof["seed"],independent_replay_required=True,
            no_training=True,not_promoted=True))
    elif post_retirement_comparison is not None:
        if recovery_baseline is not None or early_close_counterfactual:
            raise ValueError("Post-retirement supervision is a separate physical capture")
        from capture_depth_grasp_next_rows import LIMIT_KEYS
        from depth_grasp_next_row_context import PROTOCOL as RETIREMENT_PROTOCOL, review as review_post_retirement
        source=post_retirement_comparison.resolve(strict=True)
        fit=post_retirement_fit.resolve(strict=True)
        selected=review_post_retirement(source,rebuilt,fit=fit)
        if not selected["terminal_source"]:
            raise ValueError("Post-retirement capture must wait for a sealed comparison")
        source_protocol=load(source/"protocol.json")
        retirement_rules={k:source_protocol[k] for k in LIMIT_KEYS}
        candidates=[x for x in selected["results"] if x["status"]=="requires_physical_recheck"]
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(protocol=RETIREMENT_PROTOCOL,source_comparison=str(source),
            source_fit=str(fit),source_review=selected,candidates=candidates,seed=proof["seed"]))
        if not candidates:
            from capture_depth_grasp_next_rows import capture
            capture(None,lanes,None,scene,tucked,output,candidates,proof["seed"],retirement_rules)
            return
    elif recovery_baseline is not None:
        from depth_grasp_recovery_prefix import LATE_COLLECTION, LATE_HANDOFF_COLLECTION, review
        if load(recovery_baseline/"comparison/finished.json")["columns"] != len(nominal):
            raise ValueError("Corrective capture requires a complete pure-policy evaluation")
        if late_recovery:
            from audit_depth_grasp_late_recovery import review as review_late
            urdf=Path(load(sim.REF/"variant.json")["extended_robot_urdf"])
            selected=review_late(recovery_baseline/"comparison",rebuilt,urdf)
            selected["rows"]=selected.pop("results")
        else:
            selected=review(recovery_baseline,rebuilt,adaptive=adaptive_recovery)
        if {x["actor"] for x in selected["rows"]} != {lane[0]["actor"] for lane in lanes}:
            raise ValueError("Every verified training column needs a candidate decision")
        candidates=[x for x in selected["rows"] if x["status"]=="requires_physical_recheck"]
        if bounded_handoff:
            for candidate in candidates:
                candidate["brake_handoff"]=True
        if not candidates:
            raise ValueError("No replayable precontact recovery candidates")
        output.mkdir(parents=True,exist_ok=False)
        label=(LATE_HANDOFF_COLLECTION if record_handoff else LATE_COLLECTION if late_recovery else
               "corrective_precontact_collection_v3" if bounded_handoff else "corrective_precontact_collection_v2"
               if adaptive_recovery else "corrective_precontact_collection_v1")
        save_json(output/"protocol.json",dict(selected,protocol=label,
            verified_expert_suffix_only=True,independent_replay_required=True,seed=proof["seed"],
            no_training=True,placement_tested=False,not_promoted=True))
    elif early_close_counterfactual:
        from audit_depth_grasp_close_readiness import audit
        from depth_grasp_early_close import EARLY_TICKS
        evidence = audit(rebuilt)
        candidates = [x for x in evidence["early_trigger_replay_candidates"]
                      if x["threshold"]==.85 and x["dwell"]==5
                      and x["recorded_close_frame"]-x["hypothetical_close_frame"]==EARLY_TICKS]
        if not candidates or len({x["actor"] for x in candidates}) != len(candidates):
            raise ValueError("No unique timing-only physical replay candidates")
        output.mkdir(parents=True,exist_ok=False)
        save_json(output/"protocol.json",dict(protocol="replay_early_close_only_v1",candidates=candidates,
            source_manifest_sha256=digest(rebuilt/"training_manifest.json"),same_arm_and_total_steps=True,
            preserves_original_gripper_ramp=True,no_new_training_data=True,placement_tested=False,not_promoted=True))
    else:
        episodes.mkdir(parents=True, exist_ok=False)
    replacements = {}

    def store_opening(job, record, frames, opening):
        actor = job["actor"]
        original = approved[actor]
        if job["row"] != 3 or actor in replacements or record["sha256"] != original["sha256"]:
            raise ValueError("Opening is not from the approved third-row recording")
        arrays = prepend_opening(frames, opening, record["control_hz"])
        name = f"episode_{original['job']['id']}.npz"
        path = episodes / name
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
        length = record["frames"] + OPENING_STEPS
        validate_episode(dict(record, frames=length), path)
        replacements[actor] = dict(file=str(path.relative_to(output)), frames=length, sha256=digest(path),
                                   base_sha256=record["sha256"], prefix_frames=OPENING_STEPS)

    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    with sim.extended_lift():
        raw = sim.get_env(scene_root / "scene")
        try:
            sim.mplib.set_global_seed(proof["seed"])
            snapshot(raw, lanes[0], ref, scene, tucked)
            products = raw.unwrapped.actors["products"]
            masses = {}
            for sku, src in sources.items():
                lane = by_sku[sku]
                value = physical_attributes(products[lane[0]["actor"]])
                if any(not same_mass_properties(value, physical_attributes(products[j["actor"]])) for j in lane[1:]):
                    raise ValueError("Stock mass properties changed")
                masses[src] = value
        finally:
            raw.close()
        with collision_overrides(assets, masses):
            if live_successor_probe is not None:
                from probe_depth_grasp_live_successor import run as replay_successor_observation
                replay_successor_observation(lambda: sim.get_env(scene_root/"scene"),nominal,ref,scene,tucked,
                    output,rebuilt,live_successor_comparison,proof["seed"],live_successor_probe)
                return
            if retirement_probe is not None:
                from probe_depth_grasp_retirement_timing import run
                run(lambda: sim.get_env(scene_root/"scene"),lanes,ref,scene,tucked,output,rebuilt,
                    retirement_timing_source,proof["seed"],retirement_probe)
                return
            if timing_plan is not None:
                from capture_depth_grasp_timing_view import capture
                capture(lambda: sim.get_env(scene_root/"scene"),lanes,ref,scene,tucked,output,rebuilt,
                        timing_plan,proof["seed"])
                return
            if retirement_rules is not None:
                from capture_depth_grasp_next_rows import capture
                capture(lambda: sim.get_env(scene_root/"scene"),lanes,ref,scene,tucked,output,candidates,
                        proof["seed"],retirement_rules)
                return
            if recovery_baseline is not None or pose_comparison is not None:
                from capture_depth_grasp_recovery import capture
                capture(lambda: sim.get_env(scene_root / "scene"),lanes,ref,scene,tucked,
                        output,candidates,proof["seed"])
                return
            env = sim.get_env(scene_root / "scene")
            completed = []
            try:
                if early_close_counterfactual:
                    by_actor = {j["actor"]: lane for lane in lanes for j in lane}
                    for candidate in candidates:
                        lane = by_actor[candidate["actor"]]
                        first = lane[0]
                        folder = collection / f"level_{first['level']}_column_{first['column']:02d}"
                        source = load(folder / "lane.json")
                        trial = dict(candidate=candidate,reference={},early_close={},accepted=False)
                        stage = "reference"
                        try:
                            for stage, alteration in (("reference",None),("early_close",candidate)):
                                sim.mplib.set_global_seed(proof["seed"])
                                report = trial[stage]
                                report["replay"] = replay(env,lane,ref,scene,tucked,source,folder,
                                                         early_close=alteration,replay_audit=report)
                            trial["accepted"] = trial["early_close"]["passed_mutation_frames"] == trial["early_close"]["expected_mutation_frames"]
                        except ValueError as exc:
                            trial.update(rejected_at=stage,error=str(exc))
                        completed.append(trial)
                        save_json(output/"summary.json",completed)
                    save_json(output/"finished.json",dict(attempts=len(completed),verified=sum(x["accepted"] for x in completed),
                        complete=True,training_records_written=0,promoted=False))
                    return
                for lane in lanes:
                    first = lane[0]
                    folder = collection / f"level_{first['level']}_column_{first['column']:02d}"
                    if shutil.disk_usage(output).free < 12 * 1024**3:
                        raise OSError("Disk reserve is below 12 GiB")
                    sim.mplib.set_global_seed(proof["seed"])
                    evidence = replay(env, lane, ref, scene, tucked, load(folder / "lane.json"), folder,
                                      on_opening_replayed=store_opening)
                    if [e["sha256"] for e in evidence] != [approved[j["actor"]]["sha256"] for j in lane]:
                        raise ValueError("Opening alignment did not replay the whole approved lane")
                    completed.append(first["sku"])
                    save_json(output / "progress.json", completed)
            finally:
                env.close()
    view = output / "training_view.json"
    save_json(view, dict(protocol=PROTOCOL, base_manifest_sha256=digest(rebuilt / "training_manifest.json"),
                         replacements=replacements, preserves_recorded_tail=True))
    save_json(output / "finished.json", dict(replayed_columns=len(completed), training_view_sha256=digest(view)))
    read_aligned(rebuilt, records, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "rebuilt", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--early-close-counterfactual",action="store_true")
    parser.add_argument("--recovery-baseline",type=Path)
    parser.add_argument("--adaptive-recovery",action="store_true")
    parser.add_argument("--bounded-handoff",action="store_true")
    parser.add_argument("--late-recovery",action="store_true")
    parser.add_argument("--record-handoff",action="store_true")
    parser.add_argument("--post-retirement-comparison",type=Path)
    parser.add_argument("--post-retirement-fit",type=Path)
    parser.add_argument("--pose-comparison",type=Path)
    parser.add_argument("--pose-fit",type=Path)
    parser.add_argument("--pose-departure-side",choices=("before","after_confirmation"))
    parser.add_argument("--pose-tool-fallback",action="store_true")
    parser.add_argument("--timing-view-source",type=Path)
    parser.add_argument("--retirement-timing-source",type=Path)
    parser.add_argument("--live-successor-comparison",type=Path)
    main(**vars(parser.parse_args()))
