"""Freeze the arrival joints, not the arm, in two sealed depth-gap scenes."""

import argparse
import copy
from functools import partial
from pathlib import Path
import shutil
import subprocess
import json

import evaluate_depth_grasp_lateral_spacing as base
import evaluate_depth_grasp_depth_spacing as depth
from render_depth_grasp_paired_review import encoder, HZ


SOURCE = Path("/work/storage/depth/dit103_depth_gap_o6qwDG")
SOURCE_RESULTS = "7e0506b744efdb5163076cf785c979ed433d1ebe897b6a38f4ca4b0b0edcdb3c"
SOURCE_PROTOCOL = "a3e16f73cd19885e53428809c5b287bc1118a02d3220595918f15f9c10a35310"
CASES = {(2, 1): ("cola", "可乐瓶 · 第 2 层第 1 列"), (3, 2): ("lit", "Lit 能量饮料 · 第 3 层第 2 列")}
JOINTS = ("root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint", "torso_lift_joint")
HALF_WIDTH = 1e-6
MAX_LOCK_ERROR = 0.00025


def yaw_motion(ref, v):
    import numpy as np
    a, b = np.asarray(ref, dtype=float), np.asarray(v, dtype=float)
    return float(np.degrees(2 * np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1))))


class StationLock:
    def __init__(self, sim):
        self.sim = sim
        self.active = False
        self.samples = 0
        self.max_world_rotation_deg = 0.
        self.max_world_xy_m = 0.

    def install(self, env):
        import numpy as np
        b = env.unwrapped
        self.robot = b.agent.robot
        joints = {j.name: (i, j) for i, j in enumerate(self.robot.get_active_joints())}
        self.ids = [joints[k][0] for k in JOINTS]
        self.start = self.sim.collect.as_numpy(self.robot.get_qpos())[0, self.ids].copy()
        self.origin = self.sim.collect.fixed_body_state(b).copy()
        self.max_error = np.zeros(len(self.ids))
        self.limits = {}
        for name, q in zip(JOINTS, self.start):
            j = joints[name][1]
            lo, hi = self.sim.collect.as_numpy(j.get_limits())[0]
            interval = np.array([[max(lo, q - HALF_WIDTH), min(hi, q + HALF_WIDTH)]], np.float32)
            if not np.isfinite(interval).all() or not interval[0, 0] <= q <= interval[0, 1]:
                raise ValueError("Can't fix an out-of-limit arrival joint")
            j.set_limits(interval)
            readback = self.sim.collect.as_numpy(j.get_limits())
            if not np.array_equal(readback, interval):
                raise ValueError(f"Solver limit did not read back for {name}: {readback}")
            self.limits[name] = interval[0].tolist()
        self.active = True
        self.measure(b)

    def measure(self, b):
        import numpy as np
        if not self.active:
            return
        self.samples += 1
        q = self.sim.collect.as_numpy(self.robot.get_qpos())[0, self.ids]
        self.max_error = np.maximum(self.max_error, np.abs(q - self.start))
        state = self.sim.collect.fixed_body_state(b)
        self.max_world_rotation_deg = max(self.max_world_rotation_deg, yaw_motion(self.origin[-4:], state[-4:]))
        self.max_world_xy_m = max(self.max_world_xy_m, float(np.linalg.norm(state[-7:-5] - self.origin[-7:-5])))
        if (not np.isfinite(q).all() or self.max_error.max() > MAX_LOCK_ERROR
                or self.max_world_xy_m > MAX_LOCK_ERROR or self.max_world_rotation_deg > .03):
            raise RuntimeError(f"Station constraints did not hold: {self.max_error}")

    def receipt(self):
        return dict(method="physx_joint_position_limits_at_settled_arrival",
            locked_joints=list(JOINTS), target=list(map(float, self.start)), limits=self.limits, samples=self.samples,
            max_joint_errors=self.max_error.tolist(), max_world_xy_m=self.max_world_xy_m,
            max_world_rotation_deg=self.max_world_rotation_deg, per_step_teleport=False)


def depth_entry(ctx, lane, archive, key):
    import numpy as np
    cfg = archive / "scene"
    graph = base.read(cfg / base.GRAPH)
    checked = base.read(archive / "layout_check.json")
    if (base.digest(cfg / base.GRAPH) != checked["after_scene_graph_sha256"]
            or any(base.digest(cfg / f) != base.digest(ctx["source"] / f) for f in ("input_config.yaml", depth.LAYOUT))):
        raise ValueError("Measured layout was modified")
    source_graph = {name: d for _, name, d in base.read(ctx["source"] / base.GRAPH)["graph"]}
    jobs = {j["actor"]: j for l in ctx["lanes"] for j in l}
    copied = []
    for _, name, d in graph["graph"]:
        job = copy.deepcopy(jobs["[ENV#0]_" + name])
        diff = np.asarray(d["matrix"])[:3, 3] - np.asarray(source_graph[name]["matrix"])[:3, 3]
        for field in ("collision_min_m", "collision_max_m"):
            job[field] = (np.asarray(job[field]) + diff).tolist()
        copied.append(job)
    labels = {ctx["asset_name"](j["actor"]) for j in copied}
    label = "Fanta Sabor Naranja 2L" if "Fanta Sabor Naranja 2L" in labels else ctx["asset_name"](lane[0]["actor"])
    if label not in labels:
        raise ValueError(f"The scene for column {key} lacks the selected label")
    return cfg, dict(ctx["scene"], placement_records=copied), label


def copy_scene(source, folder):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = folder / "scene"
    shutil.copytree(source, cfg, ignore=shutil.ignore_patterns("scene_items.csv"))
    return cfg


def pick_metrics(folder, lane, record, limits):
    from verify_depth_grasp_lane_evidence import inspect_held_prefix, verify_pass

    audit = inspect_held_prefix(folder, lane, record, limits)
    full = False
    if record["completed_without_prior_row_disturbance"]:
        try:
            record["independent_verification"] = verify_pass(folder, lane, record, limits)
            full = True
        except ValueError as exc:
            record["independent_rejection"] = str(exc)
    base.save(folder / "lane.json", record)
    rows = []
    for i, job in enumerate(lane):
        row = next((r for r in record["rows"] if r["row"] == job["row"]), {})
        ticks = base.read(folder / row["trace"])["steps"] if row else []
        first_close = next((t["step"] for t in ticks if t["command_gripper"] < -.5), None)
        first_held = next((t["step"] for t in ticks if (t.get("event") or {}).get("held")), None)
        rows.append(dict(row=job["row"], commands=len(ticks), strong_close_step=first_close,
             first_held_step=first_held, stable_hold=bool(row.get("reached_grasp")),
             physically_held_clear=i < audit["physical_held_exits"],
             strict_held_clear=i < audit["strict_held_exits"], error=row.get("error")))
    return dict(rows=rows, strict_three=full, **audit)


def baseline_yaw(folder):
    d = base.read(folder / "lane.json")
    ref = d["initial_fixed_body"][-4:]
    rows = []
    for p in d["rows"]:
        t = base.read(folder / p["trace"])
        stock = t["stock_contacts"]
        frames = t["steps"]
        angles = [yaw_motion(ref, step["base_quat"]) for step in frames]
        rows.append(dict(row=p["row"], frames=len(frames),
            yaw_start_deg=yaw_motion(ref, p["initial_fingerprint"]["body"][-4:]),
            yaw_peak_deg=max(angles), yaw_end_deg=angles[-1],
            max_robot_stock_impulse_ns=stock["max_robot_stock_impulse_ns"],
            max_robot_fixture_impulse_ns=stock["max_robot_fixture_impulse_ns"], error=p["error"]))
    return rows


def run_trial(out, **ctx):
    from evaluate_depth_grasp_dit import rollout_prepared
    from verify_depth_grasp_lane_evidence import inspect_held_prefix

    if (base.digest(SOURCE / "protocol.json") != SOURCE_PROTOCOL or
            base.digest(SOURCE / "results.json") != SOURCE_RESULTS):
        raise ValueError("Depth compare source no longer sealed")
    reports = {(c["level"], c["column"]): c for c in base.read(SOURCE / "results.json")}
    sim, seq, ref, tucked, trace = (ctx[k] for k in ("sim", "seq", "ref", "tucked", "trace"))
    seed = ctx["proof"]["seed"]
    base.save(out / "protocol.json", dict(
        stage="dit103_same_spacing_station_lock_v1", checkpoint_sha256=base.MODEL_SHA,
        source_results_sha256=SOURCE_RESULTS, source_protocol_sha256=SOURCE_PROTOCOL, targets=list(CASES),
        fixed_joints=JOINTS, soft_window_half_width=HALF_WIDTH, fixed_max_measured_error=MAX_LOCK_ERROR,
        controls=ctx["controls"], original_guards=ctx["limits"], pick_first_then_continue=True,
        bodies_never_reset_between_picks=True, placement_tested=False, shelf_feed_tested=False))
    records = {}
    config = {}
    for key, (short, _) in CASES.items():
        lane, = (l for l in ctx["lanes"] if (l[0]["level"], l[0]["column"]) == key)
        archive = SOURCE / f"level_{key[0]}_column_{key[1]:02}"
        prior = base.read(archive / "lane.json")
        src, scene, label = depth_entry(ctx, lane, archive, key)
        folder = out / short / "fixed"
        cfg = copy_scene(src, folder)
        lock = StationLock(sim)
        previous_settle, previous_capture = seq.await_stable_stock, sim.Capture
        print(f"FIXED START {short}", flush=True)

        def settled(env, lane, actors, origin, evidence):
            actors = previous_settle(env, lane, actors, origin, evidence)
            future = seq.FutureRows(env.unwrapped.actors["products"], lane)
            v = seq.pick_start_fingerprint(env, actors, future, lane)
            if v != prior["rows"][0]["initial_fingerprint"]:
                raise ValueError("First-row initial observation or stock differs before locking")
            lock.install(env)
            return actors

        class CaptureWithLock(previous_capture):
            def monitor(self):
                super().monitor()
                lock.measure(self.unwrapped)

        def pick(env, actors, origin):
            ctx["policy"].reset()
            result = rollout_prepared(sim, env, ctx["policy"], actors, ctx["controls"], guard_origin=origin)
            j = actors[-1]["row"]
            print(json.dumps(dict(fixed_case=short, row=j, reached=result["reached_grasp"],
                                  held_clear=result["held_clear"], stop=result["error"])), flush=True)
            return result

        with depth.environment(sim, cfg, label) as env:
            sim.mplib.set_global_seed(seed)
            try:
                seq.await_stable_stock, sim.Capture = settled, CaptureWithLock
                fixed = seq.run_lane(env, lane, ref, scene, None, tucked, folder / "lane.json", trace,
                                    None, False, 0., True, True, trace_stock_contacts=True, live_pick=pick,
                                    audit_starts=True)
            finally:
                seq.await_stable_stock, sim.Capture = previous_settle, previous_capture
        metrics = pick_metrics(folder, lane, fixed, ctx["limits"])
        current = dict(sku=lane[0]["sku"], level=key[0], column=key[1], control=reports[key]["after"],
                       original_rotation=baseline_yaw(archive), fixed=metrics, lock=lock.receipt())
        records[short] = current
        config[short] = (lane, archive, prior, src, scene, label)
        base.save(out / "results.json", records)
        base.save(out / "status.json", dict(state="fixed_runs", complete=list(records)))
        print("FIXED VERIFIED " + json.dumps(dict(case=short, metrics=metrics, lock=current["lock"])), flush=True)

    def stationary(short, lane, archive, prior, src, scene, label):
        import numpy as np
        dst = out / short / "third_row_stationary"
        cfg = copy_scene(src, dst)
        capture = {}

        def pick(e, actors, origin):
            obs, target, shelf, slot, body, _, job = actors
            j = job["row"]
            row = prior["rows"][j - 1]
            with sim.Capture(e, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
                cap.origin = origin.copy()
                cap.register_rear(job)
                prior_steps = base.read(archive / row["trace"])["steps"]
                if j < 3:
                    for step in prior_steps:
                        cap.phase = step["phase"]
                        cap.tick(step["command_arm"], step["command_gripper"])
                        if trace[-1] != step:
                            raise ValueError("Stationary test did not reproduce original first and second rows")
                    return dict(row)
                observed = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
                grip = float(np.clip((observed[7] - .02) / .03, -1., 1.))
                reject = None
                try:
                    for _ in prior_steps:
                        cap.tick(observed[:7], grip)
                except sim.Rejected as exc:
                    reject = str(exc)
                ref_q = prior["initial_fixed_body"][-4:]
                start_q = prior["rows"][2]["initial_fingerprint"]["body"][-4:]
                yaw = [yaw_motion(ref_q, item["base_quat"]) for item in trace]
                capture.update(row=3, matched_prefix=True, planned_steps=len(prior_steps), actual_steps=len(trace),
                    original_third_rotation_deg=yaw_motion(ref_q, prior_steps[-1]["base_quat"]),
                    stationary_initial_rotation_deg=yaw_motion(ref_q, start_q), stationary_end_rotation_deg=yaw[-1],
                    stationary_max_rotation_deg=max(yaw), third_row_commands="hold measured arm and gripper",
                    base_and_lift_controller="original_unlocked", error=reject)
                return dict(held_clear=False, steps=len(trace), error=reject)

        with depth.environment(sim, cfg, label) as env:
            sim.mplib.set_global_seed(seed)
            record = seq.run_lane(env, lane, ref, scene, None, tucked, dst / "lane.json", trace, None,
                                  False, 0., True, True, live_pick=pick, audit_starts=True, trace_stock_contacts=True)
        if len(record["rows"]) != 3 or not capture or any(
                a["initial_fingerprint"] != b["initial_fingerprint"] for a, b in zip(record["rows"], prior["rows"])):
            raise ValueError("Stationary test changed an initial row state")
        return capture

    for short, args in config.items():
        try:
            records[short]["third_row_stationary"] = stationary(short, *args)
            print("STATIONARY " + json.dumps(dict(case=short, **records[short]["third_row_stationary"])), flush=True)
        except (ValueError, RuntimeError) as exc:
            records[short]["stationary_error"] = str(exc)
            print(f"STATIONARY ERROR {short}: {exc}", flush=True)
        base.save(out / "results.json", records)

    preview = out / "verified_preview"
    preview.mkdir()
    pairs, errors = {}, {}
    for key, (short, label_zh) in CASES.items():
        lane, archive, prior, src, scene, label = config[short]
        expected_fixed = out / short / "fixed"
        pair = dict(title=label_zh, clips={})
        for mode in ("before", "after"):
            path = preview / f"{short}_{mode}.mp4"
            check = out / short / "video" / mode
            cfg = copy_scene(src, check)
            lock = StationLock(sim)
            previous_settle, previous_capture = seq.await_stable_stock, sim.Capture
            def integrate(env, lane, actors, origin, evidence):
                actors = previous_settle(env, lane, actors, origin, evidence)
                lock.install(env)
                return actors

            class WatchReplay(previous_capture):
                def monitor(self):
                    super().monitor()
                    lock.measure(self.unwrapped)

            try:
                if mode == "after":
                    seq.await_stable_stock, sim.Capture = integrate, WatchReplay
                with depth.environment(sim, cfg, label) as env:
                    sim.mplib.set_global_seed(seed)
                    depth.replay_clip(sim, seq, env, lane, ref, scene, tucked, trace,
                        archive if mode == "before" else expected_fixed, check, path,
                        lane[0]["sku"] + (" | Original base and lift" if mode == "before" else " | Locked base and lift"),
                        reports[key]["after"]["depth_gaps_m"])
                saved = records[short]["control"] if mode == "before" else records[short]["fixed"]
                pair["clips"][mode] = dict(file=path.name, sha256=base.digest(path),
                     gap_m=reports[key]["after"]["depth_gaps_m"], held_exits=saved["physical_held_exits"])
                print(f"VIDEO VERIFIED {short} {mode}", flush=True)
            except (ValueError, RuntimeError, OSError) as exc:
                errors[f"{short}_{mode}"] = str(exc)
                print(f"VIDEO ERROR {short} {mode} {exc}", flush=True)
            finally:
                seq.await_stable_stock, sim.Capture = previous_settle, previous_capture
        if len(pair["clips"]) == 2:
            pairs[short] = pair
    base.save(preview / "preview_receipt.json", dict(pairs=pairs, video_errors=errors, comparison_kind="station_lock"))
    base.save(out / "status.json", dict(state="finished", fixed_cases=len(records), video_pairs=len(pairs),
                                       video_errors=errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rebuilt", type=Path)
    p.add_argument("--bind")
    p.add_argument("--port", type=int, default=8785)
    p.add_argument("--token")
    args = p.parse_args()
    if args.bind:
        depth.serve(args.output, args.bind, args.port, args.token, 120)
    else:
        base.evaluate(args.output, args.rebuilt, depth_trial=partial(run_trial, args.output))
