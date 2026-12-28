"""Paired evaluation of lateral clearance on the original drink rack."""

import argparse
from collections import Counter
from contextlib import ExitStack
import copy
import hashlib
import json
from pathlib import Path
import shutil
import signal


BASE = Path("/work/storage/depth/depth_grasp_pilot50_third_retirement_frozen_refit_v01")
RUN = Path("/work/robot/robobenchmart-dexgraspvla/data/depth_grasp_pilot50_v03")
MODEL_SHA = "5ca3e0ecf1cb30a98c48c0c914878eac994842e71735440f31e6e3af5a60130f"
GRAPH = "pick_to_basket_1_c018431d_5_mixed_shelf.json"
ARMS = ("original_gap", "one_width_gap")
GEOMETRY_TOL_M = 0.0002


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else (
            hashlib.sha256(stream.read()).hexdigest())


def window(column):
    left = min(max(column - 1, 1), 10)
    return range(left, left + 3)


def pair_positions(boxes, anchor, span, keep_existing=False):
    """Place 3 columns twice, keeping the target anchor identical in both."""
    baseline = [lo for lo, hi in boxes]
    widths = [hi - lo for lo, hi in boxes]
    if len(boxes) != 3 or anchor not in range(3) or min(widths) <= 0:
        raise ValueError("Invalid window geometry")
    if min(baseline[i + 1] - boxes[i][1] for i in range(2)) < -GEOMETRY_TOL_M:
        raise ValueError("Baseline neighboring columns overlap")
    requested = [max(a, b) for a, b in zip(widths, widths[1:])]
    if keep_existing:
        requested = [max(gap, baseline[i + 1] - boxes[i][1]) for i, gap in enumerate(requested)]
    wide = [0.]
    for width, gap in zip(widths, requested):
        wide.append(wide[-1] + width + gap)
    wide = [x + baseline[anchor] - wide[anchor] for x in wide]
    lower = span[0] - min(baseline[0], wide[0])
    upper = span[1] - max(baseline[-1], wide[-1]) - widths[-1]
    if lower > upper:
        raise ValueError("Paired window cannot fit on the original shelf")
    shift = min(max(0., lower), upper)
    return {
        "original_gap": [shift] * 3,
        "one_width_gap": [b - a + shift for a, b in zip(baseline, wide)],
    }, requested, shift


def summarize(cases):
    result = {}
    for arm in ARMS:
        rows = [case[arm] for case in cases if arm in case]
        result[arm] = dict(
            completed=len(rows), first_started=sum(r["first_started"] for r in rows),
            first_strong_close=sum(r["first_strong_close"] for r in rows),
            first_stable_grasp=sum(r["first_stable_grasp"] for r in rows),
            first_held_clear=sum(r["physical_held_exits"] > 0 for r in rows),
            strict_first_exit=sum(r["strict_held_exits"] > 0 for r in rows),
            strict_three=sum(r["strict_three"] for r in rows),
            first_stop_reasons=Counter(r["stop"] for r in rows),
        )
    paired = [case for case in cases if all(arm in case for arm in ARMS)]
    result["paired_columns"] = len(paired)
    result["wide_only_first_exit"] = [
        case["sku"] for case in paired
        if not case[ARMS[0]]["physical_held_exits"] and case[ARMS[1]]["physical_held_exits"]]
    result["original_only_first_exit"] = [
        case["sku"] for case in paired
        if case[ARMS[0]]["physical_held_exits"] and not case[ARMS[1]]["physical_held_exits"]]
    return result


def evaluate(out, rebuilt, reuse=None, keep_existing=False, depth_trial=None):
    import numpy as np
    import torch
    import yaml
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as seq
    from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
    from evaluate_depth_grasp_dit import build_manifest, rollout_prepared
    from evaluate_depth_grasp_rebuilt_scene import roster
    from train_depth_grasp_phase_bc import read_cohort
    from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy
    from verify_depth_grasp_lane_evidence import inspect_held_prefix, verify_pass
    from depth_grasp_support_geometry import same_mass_properties

    frozen = read(BASE / "comparison/protocol.json")
    ckpt = BASE / "fit/latest.pt"
    scene_root = Path(sim.SCENE_ROOT)
    source = scene_root / "scene"
    scene = read(scene_root / "manifest.json")
    capture = rebuilt / "collection/protocol.json"
    proof = read(capture)
    fitted = read(BASE / "fit/protocol.json")
    model_manifest = digest(rebuilt / "training_manifest.json")
    if (frozen["checkpoint_sha256"] != MODEL_SHA or digest(ckpt) != MODEL_SHA
            or frozen["rebuilt_provenance_sha256"] != digest(capture)
            or proof["source_scene_sha256"] != digest(scene_root / "manifest.json")
            or proof["seed"] != 20261115 or frozen["learned_policy_uses_simulator_planning_geometry"]
            or not frozen["uses_simulator_target_masks"] or frozen["placement_tested"]):
        raise ValueError("Wrong original scene, checkpoint or benchmark protocol")
    nominal = read(BASE / "comparison/finished.json")
    manifest = build_manifest(scene)
    lanes = roster(manifest)
    if lanes != frozen["lanes"]:
        raise ValueError("Original rollout identities or seeds changed")
    by_sku = {lane[0]["sku"]: lane for lane in lanes}
    by_slot = {(lane[0]["level"], lane[0]["column"]): lane for lane in lanes}
    data = RUN / "verified_pilot50/verified_episodes"
    train, validation = read_cohort(data)
    tuck_id, tucked = seq.training_tuck(data, [r for r in train if r["job"]["id"] not in {7, 11, 15, 31, 33}])
    if tuck_id != proof["tuck_id"] or proof["split_sha256"] != digest(data / "progress.json"):
        raise ValueError("Original locked station/tuck inputs changed")
    asset_replacements, asset_lanes = {}, {}
    for sku, asset in proof["assets"].items():
        src = (source / "bottles" / (sku + ".glb")).resolve(strict=True)
        dst = Path(asset["path"]).resolve(strict=True)
        if digest(src) != asset["visual_sha256"] or digest(dst) != asset["sha256"]:
            raise ValueError("Original collision/visual asset is no longer exact")
        asset_replacements[src] = dst
        asset_lanes[src] = by_sku[sku]
    scene_graph = read(source / GRAPH)
    graph = {"[ENV#0]_" + name: (parent, name, props) for parent, name, props in scene_graph["graph"]}
    if len(graph) != 108 or set(graph) != {j["actor"] for lane in lanes for j in lane}:
        raise ValueError("Original graph no longer describes the fixed 108 products")
    catalog = yaml.safe_load((source / "input_config.yaml").read_text(encoding="utf-8"))
    hierarchy = catalog["assets"]["products_hierarchy"]

    def asset_name(actor):
        node = hierarchy
        for key in graph[actor][1].split(":")[0].split("."):
            node = node[key]
        return node["asset_name"]
    policy = RebuiltDiTPolicy(
        ckpt, "cuda", model_manifest,
        expected_view=frozen["aligned_training_view_sha256"],
        expected_corrective_view=frozen["corrective_training_view_sha256"],
        expected_late_corrective_view=frozen["late_corrective_training_view_sha256"],
        expected_next_row_view=frozen["next_row_training_view_sha256"],
    )
    if policy.action_encoding != frozen["dit_action_encoding"]:
        raise ValueError("Action decoding differs from the original")
    model = torch.load(ckpt, map_location="cpu", weights_only=True)
    if (len(model["training_episode_ids"]) != 103 or model["training_episode_ids"] != fitted["training_episode_ids"]
            or model["validation_episode_ids"] != [r["job"]["id"] for r in validation]
            or model["next_row_training_view_sha256"] != fitted["next_row_training_view_sha256"]):
        raise ValueError("Not the sealed 103/9 checkpoint")
    del model
    controls = dict(manifest["control"], control_hz=20)
    limits = {key: frozen[key] for key in ("maximum_future_translation_m",
              "maximum_future_rotation_deg", "maximum_base_rotation_deg")}
    if tuple(limits.values()) != (seq.MAX_FUTURE_SHIFT_M, seq.MAX_FUTURE_ROTATION_DEG, seq.MAX_BASE_ROTATION_DEG):
        raise ValueError("Guard thresholds differ from original")

    def bounds(actor, frame):
        p = (sim.cloud(actor) - frame[:3, 3]) @ frame[:3, :3]
        return p.min(axis=0), p.max(axis=0)

    def scene_bounds(env):
        b = env.unwrapped
        shelf = b.actors["fixtures"]["shelves"][b.active_shelves[0][0]]
        frame = sim.transform(shelf.pose)
        return bounds(shelf, frame), {k: bounds(a, frame) for k, a in b.actors["products"].items()}

    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    trace = seq.install_trace()
    if reuse is not None and keep_existing:
        raise ValueError("The monotonic-gap repair has its own isolated output")
    cases = []
    reuse_note = None
    if reuse is not None:
        old = read(reuse / "protocol.json")
        old_cases = read(reuse / "results.json")
        if (old["original_checkpoint_sha256"] != MODEL_SHA
                or old["original_scene_graph_sha256"] != digest(source / GRAPH)
                or old["original_comparison_sha256"] != digest(BASE / "comparison/protocol.json")
                or old["protocol"] != "dit103_lateral_clearance_paired_three_column_windows_v1"
                or old["arms"] != list(ARMS) or len(old_cases) > len(lanes)):
            raise ValueError("Previous partial run does not match this evaluation")
        for case, lane in zip(old_cases, lanes):
            first = lane[0]
            level, col = first["level"], first["column"]
            if (any(case[k] != first[k] for k in ("level", "column", "sku"))
                    or not all(arm in case for arm in ARMS)
                    or "Fanta Sabor Naranja 2L" not in {
                        asset_name(j["actor"]) for l in (2, 3, 4) for c in window(col) for j in by_slot[l, c]}):
                raise ValueError("Cannot reuse an incomplete case or one affected by target selection")
            name = f"level_{level}_column_{col:02d}"
            for arm in ARMS:
                for file in ("layout_check.json", "lane.json"):
                    read(reuse / name / arm / file)
            shutil.copytree(reuse / name, out / name)
        cases = old_cases
        reuse_note = dict(source=str(reuse), paired_columns=len(cases),
                          results_sha256=digest(reuse / "results.json"), only_unaffected_fanta_present_windows=True)
        save(out / "results.json", cases)
    with sim.extended_lift():
        raw = sim.get_env(source)
        try:
            sim.mplib.set_global_seed(proof["seed"])
            snapshot(raw, lanes[0], ref, scene, tucked)
            products = raw.unwrapped.actors["products"]
            masses = {}
            for asset, jobs in asset_lanes.items():
                mass = physical_attributes(products[jobs[0]["actor"]])
                if any(not same_mass_properties(mass, physical_attributes(products[j["actor"]])) for j in jobs[1:]):
                    raise ValueError("Mass properties changed between instances")
                masses[asset] = mass
        finally:
            raw.close()
        with collision_overrides(asset_replacements, masses):
            full = sim.get_env(source)
            try:
                full.reset(seed=1, options={"reconfigure": True})
                rack, exact = scene_bounds(full)
            finally:
                full.close()
            if depth_trial is not None:
                return depth_trial(sim=sim, seq=seq, ref=ref, scene=scene, source=source,
                    lanes=lanes, exact=exact, rack=rack, scene_bounds=scene_bounds,
                    tucked=tucked, trace=trace, controls=controls, limits=limits,
                    policy=policy, proof=proof, frozen=frozen, asset_name=asset_name)
            span = (float(rack[0][0]) + .001, float(rack[1][0]) - .001)
            def x_bounds(level, col, observations):
                part = [observations[j["actor"]] for j in by_slot[level, col]]
                return float(min(p[0][0] for p in part)), float(max(p[1][0] for p in part))

            def layout(level, col, keep=False):
                selected = tuple(window(col))
                return pair_positions([x_bounds(level, c, exact) for c in selected],
                                      selected.index(col), span, keep_existing=keep)

            target_lanes = lanes
            active_arms = ARMS
            if keep_existing:
                active_arms = (ARMS[1],)
                target_lanes = [lane for lane in lanes if any(
                    layout(l, lane[0]["column"], True)[1] != layout(l, lane[0]["column"])[1]
                    for l in (2, 3, 4))]
            full_wide_span = {}
            for level in (2, 3, 4):
                widths = [hi - lo for lo, hi in (x_bounds(level, col, exact) for col in range(1, 13))]
                full_wide_span[level] = sum(widths) + sum(max(a, b) for a, b in zip(widths, widths[1:]))
            save(out / "protocol.json", dict(
                protocol=("dit103_lateral_clearance_monotonic_gap_repair_v1" if keep_existing
                          else "dit103_lateral_clearance_paired_three_column_windows_v1"),
                arms=active_arms, original_checkpoint_sha256=MODEL_SHA,
                original_comparison_sha256=digest(BASE / "comparison/protocol.json"),
                original_full_rack_result=nominal, original_scene_graph_sha256=digest(source / GRAPH),
                original_fit_manifest_sha256=model_manifest, limits=limits, controls=controls, rack_safe_span_m=span,
                needed_full_12_column_span_m=full_wide_span,
                environment_label_fallback_only_when_fanta_missing=True, reused=reuse_note,
                lateral_gap_rule=("max of original gap and both adjacent collision envelope widths" if keep_existing
                                  else "greater width of the two adjacent lane collision envelopes"),
                same_three_columns_on_each_level_in_both_arms=True, depth_unchanged=True,
                same_absolute_target_lateral_position_between_arms=True, policy_inference_only=True,
                planned=[(l[0]["level"], l[0]["column"], l[0]["sku"]) for l in target_lanes],
            ))
            for lane in target_lanes[len(cases):]:
                first = lane[0]
                level, col, sku = (first[k] for k in ("level", "column", "sku"))
                name = f"level_{level}_column_{col:02d}"
                selected = tuple(window(col))
                rows = {(l, c): by_slot[l, c] for l in (2, 3, 4) for c in selected}
                from dsynth.envs.pick_to_basket import PickToBasketContFantaEnv
                fanta_name = PickToBasketContFantaEnv.TARGET_PRODUCT_NAME
                present = {asset_name(j["actor"]) for jobs in rows.values() for j in jobs}
                env_product = fanta_name if fanta_name in present else asset_name(first["actor"])
                transforms = {l: layout(l, col, keep_existing) for l in (2, 3, 4)}
                case = dict(level=level, column=col, sku=sku, window_columns=selected,
                     split=("train" if [level, col] in frozen["trained_columns"] else
                            "held_out" if [level, col] in frozen["held_out_columns"] else "other"))
                cases.append(case)
                for arm in active_arms:
                    save(out / "status.json", dict(state="running", active=dict(case=name, arm=arm), **summarize(cases)))
                    folder = out / name / arm
                    folder.mkdir(parents=True)
                    cfg = folder / "scene"
                    shutil.copytree(source, cfg, ignore=shutil.ignore_patterns("scene_items.csv"))
                    graph_items = []
                    selected_scene = dict(scene, placement_records=[])
                    for (l, c), jobs in rows.items():
                        dx = transforms[l][0][arm][selected.index(c)]
                        for job in jobs:
                            actor = job["actor"]
                            parent, key, attrs = copy.deepcopy(graph[actor])
                            attrs["matrix"][0][3] += dx
                            graph_items.append((parent, key, attrs))
                            placement = copy.deepcopy(job)
                            for label in ("collision_min_m", "collision_max_m"):
                                placement[label][0] += dx
                            selected_scene["placement_records"].append(placement)
                    save(cfg / GRAPH, dict(scene_graph, graph=graph_items, scene_cache={}))
                    with ExitStack() as resources:
                        if env_product != fanta_name:
                            resources.callback(setattr, PickToBasketContFantaEnv, "TARGET_PRODUCT_NAME", fanta_name)
                            PickToBasketContFantaEnv.TARGET_PRODUCT_NAME = env_product
                        env = sim.get_env(cfg)
                        resources.callback(env.close)
                        if env.unwrapped.markers_enabled:
                            raise ValueError("Target placeholder must not change rendered observations")
                        env.reset(seed=1, options={"reconfigure": True})
                        measured_rack, measured = scene_bounds(env)
                        if (len(measured) != 27 or measured.keys() != {j["actor"] for js in rows.values() for j in js}
                                or not np.allclose(measured_rack, rack, atol=GEOMETRY_TOL_M, rtol=0)):
                            raise ValueError("Derived scene does not preserve the original rack and selected actors")
                        for (l, c), jobs in rows.items():
                            dx = transforms[l][0][arm][selected.index(c)]
                            for job in jobs:
                                k = job["actor"]
                                if not np.allclose(measured[k], np.asarray(exact[k]) + [dx, 0., 0.],
                                                   atol=GEOMETRY_TOL_M, rtol=0):
                                    raise ValueError(f"Wrong scene translation for {k}")
                        gaps = {}
                        for l in (2, 3, 4):
                            edges = [x_bounds(l, c, measured) for c in selected]
                            gaps[l] = [b[0] - a[1] for a, b in zip(edges, edges[1:])]
                            if (min(gaps[l]) < 0 or edges[0][0] < span[0] - GEOMETRY_TOL_M
                                    or edges[-1][1] > span[1] + GEOMETRY_TOL_M
                                    or (arm == ARMS[1] and not np.allclose(gaps[l], transforms[l][1],
                                          atol=GEOMETRY_TOL_M, rtol=0))):
                                raise ValueError(f"Incorrect physical gap or rack support at level {l}")
                        save(folder / "layout_check.json", dict(measured_initial_gaps_m=gaps,
                             expected_wide_gaps_m={l: transforms[l][1] for l in transforms},
                             shared_shift_m={l: transforms[l][2] for l in transforms},
                             source_actor_count=108, matched_window_actor_count=27,
                             environment_target_product_label=env_product, placement_reward_used=False))
                        sim.mplib.set_global_seed(proof["seed"])
                        def pick(e, actors, origin):
                            policy.reset()
                            return rollout_prepared(sim, e, policy, actors, controls, guard_origin=origin)
                        result = seq.run_lane(env, lane, ref, selected_scene, None, tucked,
                            folder / "lane.json", trace, None, False, 0., True, True,
                            trace_stock_contacts=True, live_pick=pick, audit_starts=True)
                        details = inspect_held_prefix(folder, lane, result, limits)
                        full_pass = False
                        if result["completed_without_prior_row_disturbance"]:
                            try:
                                result["independent_verification"] = verify_pass(folder, lane, result, limits)
                                full_pass = True
                            except ValueError as exc:
                                result["independent_rejection"] = str(exc)
                        save(folder / "lane.json", result)
                        opening = next(iter(result["rows"]), {})
                        last = next(reversed(result["rows"]), {})
                        frames = read(folder / opening["trace"])["steps"] if opening.get("trace") else []
                        err = last.get("error") or result.get("error") or ""
                        stop = ("future_stock_guard" if err.startswith("Future row disturbed") else
                                "forbidden_contact" if "unexpected physical contact" in err else
                                "station_guard" if "Base rotation" in err or "base or lift drifted" in err else
                                "start_rejected" if not frames else "other_guard" if err else
                                "strict_complete" if full_pass else "end_without_strict_pass")
                        case[arm] = dict(first_started=bool(frames),
                            first_strong_close=any(f["command_gripper"] < -.5 for f in frames),
                            first_stable_grasp=bool(opening.get("reached_grasp")), strict_three=full_pass,
                            first_steps=len(frames), rows_started=len(result["rows"]), stop=stop, error=err,
                            measured_target_layer_gaps_m=gaps[level], shared_target_shift_m=transforms[level][2],
                            **details)
                        save(out / "results.json", cases)
                        print(json.dumps(dict(case=name, sku=sku, arm=arm, **case[arm])), flush=True)
    save(out / "status.json", dict(state="finished", **summarize(cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--reuse-complete-from", type=Path)
    parser.add_argument("--repair-only-keep-wider-existing-gaps", action="store_true")
    args = parser.parse_args()
    evaluate(args.output, args.rebuilt, args.reuse_complete_from, args.repair_only_keep_wider_existing_gaps)
