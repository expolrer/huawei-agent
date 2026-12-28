"""Compare the two controllers at a common settled shelf front stop."""

import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import shutil
import signal
import traceback

import diagnose_depth_grasp_station_lock as station
import evaluate_depth_grasp_lateral_spacing as base
import evaluate_depth_grasp_depth_spacing as depth
import probe_cola_guided_feed as cola
import probe_depth_grasp_gravity_feed as feed
from check_depth_grasp_feed_priority import DIRECT, DIRECT_SHA

START_OFFSETS_M = (0., -.002, .002)
SLOPE_DEG = 10.


def direct_tray():
    path = DIRECT / "probe_depth_grasp_gravity_feed.py"
    if base.digest(path) != DIRECT_SHA:
        raise ValueError("Lit direct incline geometry does not match the verified version")
    spec = importlib.util.spec_from_file_location("sealed_direct_incline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Tray


def offset_tray(factory, offset):
    def setup(sim, env, lane, shelf, angle):
        tray = factory(sim, env, lane, shelf, angle)
        if offset:
            obj = tray.actors[lane[0]["actor"]]
            pose = sim.transform(obj.pose)
            pose[:3, 3] += offset * tray.frame[:3, 0]
            obj.set_pose(sim.pose(pose))
        return tray
    return setup


def trial_offsets(trials):
    if trials <= len(START_OFFSETS_M):
        return START_OFFSETS_M[:trials]
    generator = random.Random(20261123)
    return (*START_OFFSETS_M, *(round(generator.uniform(-.002, .002), 7) for _ in range(trials-3)))


class PolicyAudit:
    """Record inference separately from fixture preparation and action execution."""

    def __init__(self, policy):
        self.policy = policy
        self.calls = 0
        self.min_head_pixels = None
        self.first_head_pixels = None
        self.first_model_mask_pixels = None
        self.missing_model_mask_predictions = 0

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def predict(self, frame, rng):
        from train_depth_grasp_dit import depth_input

        model_pixels = int(depth_input(frame, 0, "head")[-1].count_nonzero().item())
        actions = self.policy.predict(frame, rng)
        if not self.calls:
            self.first_model_mask_pixels = model_pixels
        self.missing_model_mask_predictions += int(model_pixels == 0)
        pixels = int(frame["head_mask"].sum())
        if not self.calls:
            self.first_head_pixels = pixels
            self.min_head_pixels = pixels
        self.calls += 1
        self.min_head_pixels = min(self.min_head_pixels, pixels)
        return actions


def run(out, selected, methods, trials, candidate_profile, seed_policy, grip_latch, shared_withdrawal,
        resume, guide_front, retract_occupied_start, trial_indices, held_exit_extension, lateral_observation_step, settle_extra_ticks, low_guide,
        anchored_close_ticks, observe_on_read, latch_window, grippy_dock, guide_lit, audit_dit=False, **ctx):
    sim = ctx["sim"]
    offsets = trial_offsets(trials)
    roster = [(trial, offsets[trial - 1]) for trial in trial_indices]
    by_case = {}
    for lane in ctx["lanes"]:
        first = lane[0]
        key = (first["level"], first["column"])
        case = station.CASES.get(key, (first["sku"], ""))[0]
        if case in by_case:
            raise ValueError(f"Repeated case name {case}")
        by_case[case] = (key, lane)
    if selected == ["all"]:
        selected = list(by_case)
    if set(selected) - by_case.keys() or len(set(selected)) != len(selected):
        raise ValueError(f"Use a unique case from {', '.join(by_case)} or 'all'")
    if "vision" in methods:
        from run_depth_grasp_front_stop_vision import visual_pick
        vision = partial(visual_pick, profile=candidate_profile)
    else:
        vision = None
    protocol = dict(
        protocol="inclined_front_stop_paired_v2", slope_deg=SLOPE_DEG, checkpoint_sha256=base.MODEL_SHA,
        methods=methods, selected=selected, start_offsets_m=[shift for _, shift in roster],
        trial_indices=trial_indices, held_exit_extension=held_exit_extension,
        lateral_observation_step=lateral_observation_step, settle_extra_ticks=settle_extra_ticks,
        anchored_close_ticks=anchored_close_ticks, observe_on_read=observe_on_read, latch_window=latch_window,
        hopper_rows_left_in_scene=True, attempted_picks_per_reset=1, fixed_station=True,
        stable_front_settle_ticks=feed.STABLE_TICKS, acceptance="stable physical hold and six clear exit ticks",
        initially_trailing_stock_motion_is_not_a_failure=True, collision_guards_enabled=True,
        dit_target_mask="simulator", vision_target_pose="head and wrist depth only", vision_profile=candidate_profile,
        no_refill_or_placement_attempted=True, seed_policy=seed_policy, grip_latch=grip_latch, shared_withdrawal=shared_withdrawal,
        guided_front_dock=guide_front, retract_occupied_start=retract_occupied_start, low_guide=low_guide, grippy_dock=grippy_dock, guide_lit=guide_lit)
    if audit_dit:
        protocol.update(protocol="inclined_front_stop_commanded_hold_v3",
                        dit_requires_six_commanded_holds=True, close_command_below=-.5)
        ctx["controls"] = dict(ctx["controls"], require_commanded_hold=True)
    original_policy = ctx["policy"]
    protocol_path = out / "protocol.json"
    results_path = out / "results.json"
    if resume:
        if base.read(protocol_path) != protocol:
            raise ValueError("Resume requires the original protocol")
        cases = base.read(results_path) if results_path.is_file() else {}
    else:
        if protocol_path.exists():
            raise FileExistsError(protocol_path)
        cases = {}
        base.save(protocol_path, protocol)
    planned = len(selected) * len(methods) * len(roster)
    base.save(out / "status.json", dict(state="running", planned=planned))
    guided_tray = partial(cola.GuidedTray, lower_rails=low_guide, grippy_dock=grippy_dock)
    for case in selected:
        key, lane = by_case[case]
        source = station.SOURCE / f"level_{key[0]}_column_{key[1]:02}"
        cfg, scene, product = station.depth_entry(ctx, lane, source, key)
        graph = None
        tray = guided_tray if guide_front else feed.Tray
        if case == "lit":
            tray = guided_tray if guide_lit else direct_tray()
        if case == "cola":
            graph, names = cola.variant_graph(base.read(cfg / base.GRAPH))
            sprite_actors = sorted({"[ENV#0]_" + name for name in names})
            for j in scene["placement_records"]:
                if j["actor"] in sprite_actors:
                    for field in ("collision_min_m", "collision_max_m"):
                        j[field][0] += cola.SPRITE_SHIFT_M
            tray = guided_tray
        case_dir = out / case
        if not case_dir.exists():
            run_cfg = station.copy_scene(cfg, case_dir)
            if graph is not None:
                base.save(run_cfg / base.GRAPH, graph)
        else:
            run_cfg = case_dir / "scene"
            actual = base.read(run_cfg / base.GRAPH)
            expected = graph if graph is not None else base.read(cfg / base.GRAPH)
            if actual != expected:
                raise ValueError(f"Existing scene copy changed for {case}")
        result_by_method = cases.setdefault(case, {})
        for method in methods:
            records = result_by_method.setdefault(method, [])
            for i, (trial, shift) in enumerate(roster):
                if i < len(records):
                    prior_result = records[i]
                    if (prior_result["trial"] != trial
                            or prior_result["initial_lateral_offset_m"] != shift
                            or not (out / prior_result["result"]).is_file()):
                        raise ValueError(f"Cannot verify completed row {case}/{method}/{i+1}")
                    continue
                stem = case_dir / method / f"trial_{trial:02}"
                folder = stem
                repeat = 0
                while folder.exists():
                    repeat += 1
                    folder = stem.with_name(f"{stem.name}_continuation_{repeat}")
                folder.mkdir(parents=True)
                seed = lane[0]["rollout_seed"] + (trial - 1 if seed_policy == "varied" else 0)
                infrastructure_error = None
                audit = PolicyAudit(original_policy) if audit_dit and method != "vision" else None
                ctx["policy"] = audit if audit is not None else original_policy
                print(f"START {case} {method} trial={trial} seed={seed} front_offset_m={shift}", flush=True)
                try:
                    signal.alarm(220)
                    with depth.environment(sim, run_cfg, product) as env:
                        if graph is not None:
                            layout = cola.proof_for_shelf(ctx, env, lane, sprite_actors)
                            base.save(folder / "layout_check.json", layout)
                        controller = vision if method == "vision" else None
                        if method == "dit-staged":
                            from probe_depth_grasp_front_stop_dit_stage import staged_pick
                            controller = partial(staged_pick, ctx=ctx, rollout_seed=seed, shared_withdrawal=shared_withdrawal)
                        if method == "dit-front":
                            from probe_depth_grasp_front_stop_dit_stage import choose_front_view
                            controller = partial(choose_front_view, ctx=ctx, rollout_seed=seed,
                                                 held_exit_extension=held_exit_extension,
                                                 lateral_observation_step=lateral_observation_step,
                                                 shared_withdrawal=shared_withdrawal)
                        if method in {"dit-pregrasp", "dit-preclose"}:
                            from probe_depth_grasp_front_stop_dit_stage import planned_pregrasp_pick
                            controller = partial(planned_pregrasp_pick, ctx=ctx, rollout_seed=seed,
                                                 shared_withdrawal=shared_withdrawal,
                                                 close_ready=method == "dit-preclose",
                                                 anchored_close_ticks=anchored_close_ticks if method == "dit-preclose" else 0)
                        result = feed.cycle(ctx, env, lane, scene, SLOPE_DEG, False, policy_limit=1,
                                            tray_factory=offset_tray(tray, shift), front_only=True,
                                            pick=controller, rollout_seed=seed, grip_latch=grip_latch and method != "vision",
                                            retract_occupied_start=retract_occupied_start, settle_extra_ticks=settle_extra_ticks,
                                            observe_on_read=observe_on_read, latch_window=latch_window)
                except (sim.Rejected, TimeoutError) as error:
                    result = dict(picks=[], stop=str(error), front_stop_only=True)
                    if audit_dit and isinstance(error, (TimeoutError, sim.PlanningBudget)):
                        infrastructure_error = f"Wall-clock timeout: {error}"
                except Exception as error:
                    infrastructure_error = f"{type(error).__name__}: {error}"
                    (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    result = dict(picks=[], stop=infrastructure_error, front_stop_only=True)
                finally:
                    signal.alarm(0)
                if audit_dit and result.get("stop") == "episode planning budget expired":
                    infrastructure_error = result["stop"]
                terminal_verified = False
                for row in result["picks"]:
                    if "trace" in row:
                        trace = row.pop("trace")
                        base.save(folder / "trace.json", trace)
                        row["trace_file"] = "trace.json"
                        terminal_verified = len(trace) >= 6 and all(
                            (tick.get("event") or {}).get("held")
                            and not tick["event"]["target_neighbor_contact"]
                            and tick["event"]["clearance_m"] >= .017 for tick in trace[-6:])
                first = result["picks"][0] if result["picks"] else {}
                if first.get("held_clear") and not terminal_verified:
                    infrastructure_error = "The controller reported a clear exit without six verified terminal steps"
                entry = dict(case=case, sku=lane[0]["sku"], level=key[0], column=key[1],
                             method=method, trial=trial, rollout_seed=seed,
                             initial_lateral_offset_m=shift, front_ready=bool(first),
                             strong_close=first.get("first_strong_close") is not None,
                             stable_grasp=bool(first.get("stable_grasp")),
                             held_clear=bool(first.get("held_clear") and terminal_verified),
                             stop=result["stop"], infrastructure_error=infrastructure_error,
                             result=folder.relative_to(out).as_posix()+"/result.json")
                if audit is not None:
                    result["policy_audit"] = dict(predictions=audit.calls, first_head_mask_pixels=audit.first_head_pixels,
                                                  min_head_mask_pixels=audit.min_head_pixels,
                                                  first_model_mask_pixels=audit.first_model_mask_pixels,
                                                  missing_model_mask_predictions=audit.missing_model_mask_predictions)
                    entry["policy_predictions"] = audit.calls
                base.save(folder / "result.json", result)
                records.append(entry)
                base.save(results_path, cases)
                print("RESULT " + json.dumps(entry), flush=True)
    rows = [row for case in cases.values() for records in case.values() for row in records]
    base.save(out / "status.json", dict(state="finished", planned=planned, total=len(rows),
                                       passed=sum(r["held_clear"] for r in rows),
                                       infrastructure_errors=sum(r.get("infrastructure_error") is not None for r in rows)))


@contextmanager
def isolated_runtime_scenes(out):
    """Keep simulator-generated scene CSV files inside this run."""
    import collect_depth_grasp_pilot as sim

    original = sim.get_env
    root = out.resolve()
    copies = {}

    def open_scene(source):
        source = Path(source).resolve()
        if source.is_relative_to(root):
            return original(source)
        if source not in copies:
            tag = sha256(str(source).encode()).hexdigest()[:12]
            target = root / "runtime_scenes" / tag
            target.mkdir(parents=True, exist_ok=True)
            for item in sorted(source.iterdir()):
                if item.name == "scene_items.csv":
                    continue
                destination = target / item.name
                if destination.exists():
                    continue
                if item.is_dir():
                    destination.symlink_to(item.resolve(), target_is_directory=True)
                else:
                    shutil.copy2(item, destination)
            copies[source] = target
        return original(copies[source])

    sim.get_env = open_scene
    try:
        yield
    finally:
        sim.get_env = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rebuilt", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=["cola", "lit"], help="Case names (cola, lit, or a catalogue SKU), or all")
    p.add_argument("--methods", nargs="+", choices=("dit", "vision", "dit-staged", "dit-front", "dit-pregrasp", "dit-preclose"), default=["dit", "vision"])
    p.add_argument("--trials", type=int, choices=(1, 2, 3, 50), default=3)
    p.add_argument("--vision-profile", choices=("basic", "observe"), default="observe")
    p.add_argument("--seed-policy", choices=("varied", "archived"), default="varied")
    p.add_argument("--grip-latch", action="store_true")
    p.add_argument("--shared-withdrawal", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--guide-front", action="store_true", help="Use the same guided front dock for the other shelf lanes")
    p.add_argument("--retract-occupied-start", action="store_true",
                   help="Find a clear simulated reset arm pose if the tray occupies the archived start")
    p.add_argument("--trial-indices", type=int, nargs="+",
                   help="Select indices without changing the offsets or seeds of the planned roster")
    p.add_argument("--held-exit-extension", type=int, choices=(0, 90), default=0,
                   help="Allow up to 90 more DiT steps on a continuing physical exit")
    p.add_argument("--lateral-observation-step", type=int, choices=(186, 192), default=192,
                   help="End the lateral DiT observation path at a verified reference waypoint")
    p.add_argument("--settle-extra-ticks", type=int, choices=(0, 110), default=0,
                   help="Let the front item finish settling under the same stationary admission gate")
    p.add_argument("--low-guide", action="store_true",
                   help="Use 8 mm rails above the front dock in place of the 16 mm rails")
    p.add_argument("--anchored-close-ticks", type=int, choices=(0, 30), default=0,
                   help="Hold the verified preclose arm pose while DiT controls the gripper")
    p.add_argument("--observe-on-read", action="store_true",
                   help="Sample cameras when queried while retaining every physical control step")
    p.add_argument("--latch-window", type=int, choices=(3, 4), default=4,
                   help="Consecutive strong closure and measured aperture samples required by the latch")
    p.add_argument("--grippy-dock", action="store_true",
                   help="Use a higher-friction surface on the horizontal front dock")
    p.add_argument("--guide-lit", action="store_true",
                   help="Test the guided front dock and anti-pressure gates on the Lit lane")
    p.add_argument("--audit-dit", action="store_true",
                   help="Audit inference and require six physically held steps with DiT closure commands")
    args = p.parse_args()
    if args.audit_dit and (set(args.methods) - {"dit", "dit-front", "vision"} or args.shared_withdrawal):
        p.error("--audit-dit supports the DiT front pick without planner withdrawal")
    if args.latch_window != 4 and not args.grip_latch:
        p.error("A different latch window requires --grip-latch")
    if args.anchored_close_ticks and "dit-preclose" not in args.methods:
        p.error("Anchored closure requires the open preclose diagnostic")
    indices = args.trial_indices if args.trial_indices is not None else list(range(1, args.trials + 1))
    if len(set(indices)) != len(indices) or any(not 1 <= index <= args.trials for index in indices):
        p.error("Trial indices must be unique and within --trials")
    if args.held_exit_extension and "dit-front" not in args.methods:
        p.error("The guarded exit extension applies to dit-front")
    if args.shared_withdrawal and any(m not in {"dit-front", "dit-staged", "dit-pregrasp", "dit-preclose"} for m in args.methods):
        p.error("Shared withdrawal is an explicit DiT-to-planner comparison")
    with isolated_runtime_scenes(args.output):
        base.evaluate(args.output, args.rebuilt,
                      depth_trial=partial(run, args.output, args.cases, args.methods, args.trials,
                                          args.vision_profile, args.seed_policy, args.grip_latch,
                                          args.shared_withdrawal, args.resume, args.guide_front,
                                          args.retract_occupied_start, indices, args.held_exit_extension,
                                          args.lateral_observation_step, args.settle_extra_ticks, args.low_guide,
                                          args.anchored_close_ticks, args.observe_on_read, args.latch_window, args.grippy_dock, args.guide_lit, args.audit_dit))


if __name__ == "__main__":
    main()
