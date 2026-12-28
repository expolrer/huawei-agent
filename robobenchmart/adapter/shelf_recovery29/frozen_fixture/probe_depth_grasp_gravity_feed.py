"""Mechanically qualify a feed tray, then evaluate pure DiT at its front stop."""

import argparse
from collections import deque
from functools import partial
import json
import math
from pathlib import Path
import subprocess

import diagnose_depth_grasp_station_lock as station
import evaluate_depth_grasp_depth_spacing as depth
import evaluate_depth_grasp_lateral_spacing as base
from render_depth_grasp_paired_review import encoder, HEIGHT, HZ, WIDTH


CANDIDATES = (10., 14., 18., 21.)
SETTLE_BUDGET = 220
STABLE_TICKS = 20
LIP_HEIGHT = .012
LINER = (.015, .01, 0.)
CONTACT_PARTS = ("feed_ramp", "feed_front_stop", "feed_level_dock")


def rotated_x(angle):
    import numpy as np
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def stationary_front(samples):
    import numpy as np
    if len(samples) < STABLE_TICKS:
        return False
    pos, quat = samples[-1]
    return (max(float(np.linalg.norm(p - pos)) for p, _ in samples) <= .0012
            and max(station.yaw_motion(q, quat) for _, q in samples) <= .8)


def feed_gate(samples, toe_gap, tilt_error_deg, lateral_offset):
    return (abs(toe_gap) <= .007 and abs(lateral_offset) <= .013 and tilt_error_deg <= 8.
            and stationary_front(samples))


class Tray:
    def __init__(self, sim, env, lane, shelf, angle):
        import numpy as np
        self.sim, self.env, self.lane, self.angle = sim, env, lane, angle
        self.b = env.unwrapped
        self.shelf = shelf
        self.frame = sim.transform(shelf.pose)
        self.R = rotated_x(math.radians(angle))
        self.n = self.R[:, 2]
        self.actors = self.b.actors["products"]
        self.pending = [j["actor"] for j in lane]
        raw = [self.vertices(a) for a in self.pending]
        first = raw[0]
        self.x = float(first[:, 0].mean())
        self.stop_y = float(first[:, 1].min() - .002)
        self.floor = float(first[:, 2].min())
        xmin = min(v[:, 0].min() for v in raw)
        xmax = max(v[:, 0].max() for v in raw)
        self.width = float(xmax - xmin + .024)
        self.middle_x = float((xmax + xmin) / 2)
        self.dock_end = float(first[:, 1].max() + .014)
        self.dock_z = self.floor + .006
        self.anchor = np.array([self.middle_x, self.dock_end, self.dock_z])
        self.end_y = float(raw[-1][:, 1].max() + .012)
        run = self.end_y - self.anchor[1]
        centerline = run / self.R[1, 1]
        half_thickness = .0025
        self.box(CONTACT_PARTS[0], self.anchor + self.R @ [0., centerline / 2, -half_thickness],
                 self.R, [self.width/2, centerline/2, half_thickness], LINER, (.18, .38, .43))
        dock_start = self.stop_y - .011
        self.box(CONTACT_PARTS[2], [self.middle_x, (dock_start + self.dock_end) / 2, self.dock_z - half_thickness],
                 np.eye(3), [self.width/2, (self.dock_end-dock_start)/2, half_thickness],
                 (.35, .26, 0.), (.37, .51, .50))
        lip_z = self.dock_z
        self.box(CONTACT_PARTS[1], [self.middle_x, self.stop_y - .003, lip_z + LIP_HEIGHT/2 - .002],
                 np.eye(3), [self.width/2, .003, LIP_HEIGHT/2 + .002], (.55, .45, 0.), (.83, .59, .14))
        for i, (a, stock) in enumerate(zip(self.pending, raw)):
            actor = self.actors[a]
            old = np.linalg.solve(self.frame, sim.transform(actor.pose))
            new = old.copy()
            tilt = self.R if i else np.eye(3)
            new[:3, :3] = tilt @ old[:3, :3]
            vertices = (stock - old[:3, 3]) @ tilt.T + old[:3, 3]
            ground = self.above_floor(vertices)
            toe = vertices[ground <= ground.min() + .035, 1]
            dy = max(0., self.stop_y + .002 - float(toe.min()))
            vertices[:, 1] += dy
            new[1, 3] += dy
            new[2, 3] += .0008 - self.above_floor(vertices).min()
            actor.set_pose(sim.pose(self.frame @ new))
            if self.vertices(a)[:, 2].max() > self.floor + .392:
                raise sim.Rejected("Inclined loading would reach the upper shelf")
        self.b.scene.update_render()

    def vertices(self, actor):
        return (self.sim.cloud(self.actors[actor]) - self.frame[:3, 3]) @ self.frame[:3, :3]

    def above_floor(self, vertices):
        import numpy as np
        top = self.dock_z + np.maximum(vertices[:, 1] - self.dock_end, 0.) * math.tan(math.radians(self.angle))
        return vertices[:, 2] - top

    def box(self, name, center, rotation, half, friction, rgb):
        import numpy as np
        local = np.eye(4)
        local[:3, :3], local[:3, 3] = rotation, center
        sapien = self.sim.sapien
        b = self.b.scene.sub_scenes[0].create_actor_builder()
        mat = sapien.physx.PhysxMaterial(*friction)
        b.add_box_collision(half_size=half, material=mat)
        b.add_box_visual(half_size=half, material=sapien.render.RenderMaterial(base_color=[*rgb, 1.]))
        b.set_initial_pose(self.sim.pose(self.frame @ local))
        actor = b.build_static(name=name)
        if actor.name != name:
            raise ValueError("Unexpected physical fixture name")

    def observed(self, actor):
        import numpy as np
        v = self.vertices(actor)
        low = self.above_floor(v)
        toe = v[low <= low.min() + .035]
        obj = self.actors[actor]
        local = np.linalg.solve(self.frame, self.sim.transform(obj.pose))
        normal = self.n if local[1, 3] > self.dock_end else np.array([0., 0., 1.])
        tilt = math.degrees(math.acos(float(np.clip(local[:3, 2] @ normal, -1., 1.))))
        return float(toe[:, 1].min() - self.stop_y), low.min(), float(local[0, 3]-self.x), tilt

    def render_camera(self):
        import numpy as np
        eye = np.array([self.middle_x + .71, self.stop_y - .77, self.floor + .55])
        forward = np.array([self.middle_x, self.stop_y + .105, self.floor + .10]) - eye
        forward /= np.linalg.norm(forward)
        left = np.cross([0., 0., 1.], forward)
        left /= np.linalg.norm(left)
        pose = np.eye(4)
        pose[:3, 3] = eye
        pose[:3, :3] = np.stack((forward, left, np.cross(forward, left)), axis=1)
        camera = self.b.scene.sub_scenes[0].add_camera("gravity_feed_view", 368, 368, .87, .01, 12.)
        camera.set_pose(self.sim.pose(self.frame @ pose))
        return camera


def film(sim, cap, camera, stream, title, line):
    import cv2
    import numpy as np
    if stream is None:
        return
    camera.take_picture()
    external = np.asarray(camera.get_picture("Color"))[..., :3]
    head = sim.collect.as_numpy(cap.obs["sensor_data"][sim.collect.HEAD_CAMERA]["rgb"])[0, ..., :3]
    canvas = np.full((HEIGHT, WIDTH, 3), (30, 25, 22), np.uint8)
    for i, (label, a) in enumerate((("SHELF", external), ("HEAD", head))):
        if a.dtype.kind == "f":
            a = np.uint8(np.clip(a, 0., 1.) * 255)
        x = 12 + i * 376
        canvas[48:416, x:x+368] = cv2.cvtColor(cv2.resize(a, (368,368)), cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, label, (x+8, 72), cv2.FONT_HERSHEY_SIMPLEX, .55, (250,250,250), 2, cv2.LINE_AA)
    cv2.putText(canvas, title, (12,31), cv2.FONT_HERSHEY_SIMPLEX, .65, (245,245,245), 2, cv2.LINE_AA)
    cv2.putText(canvas, line, (12,444), cv2.FONT_HERSHEY_SIMPLEX, .53, (219,229,232), 1, cv2.LINE_AA)
    stream.write(canvas.tobytes())


def cycle(ctx, env, lane, scene, angle, mechanical, stream=None, policy_limit=3, single_front=False,
          tray_factory=Tray, *, front_only=False, pick=None, rollout_seed=None, grip_latch=False,
          retract_occupied_start=False, settle_extra_ticks=0, observe_on_read=False, latch_window=4):
    if front_only and (mechanical or single_front or policy_limit != 1):
        raise ValueError("Front-stop trials use one pick and leave the rest of the lane in place")
    if not front_only and (pick is not None or rollout_seed is not None or grip_latch or retract_occupied_start or settle_extra_ticks or observe_on_read):
        raise ValueError("Custom first-pick controller and seed require front-only evaluation")
    if observe_on_read and stream is not None:
        raise ValueError("Per-step video needs the per-step camera stream")
    import numpy as np
    from evaluate_depth_grasp_dit import rollout_prepared
    sim, seq, ref, tucked, trace = (ctx[k] for k in ("sim", "seq", "ref", "tucked", "trace"))
    sim.mplib.set_global_seed(ctx["proof"]["seed"])
    actors, origin, _ = seq.prepare_collection_sequence(env, lane[0], ref, scene, tucked, True)
    _, _, shelf, _, body, arrival, _ = actors
    lock = station.StationLock(sim)
    lock.install(env)
    tray = tray_factory(sim, env, lane, shelf, angle)
    setup_audit = None
    if retract_occupied_start:
        from diagnose_depth_grasp_arrival import planner_for, retracted_arm

        start = seq.live_actors(env, lane[0], shelf, body, arrival)
        obs, target, _, slot, _, _, _ = start
        # The tray raises the front item relative to the archived flat scene.
        # Verify the reset pose before taking the first physics step.
        with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
            planner = planner_for(env)
            arm = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
            grip = float(np.clip((arm[-1] - .02) / .03, -1., 1.))
            initial = sim.check_opening_clearance(cap, planner, grip)
            setup_audit = dict(initial_conflict=initial, retracted_arm_used=False)
            if initial is not None and not retracted_arm(cap, planner, grip, setup_audit):
                raise sim.Rejected("No collision-free reset arm pose around the front tray")
        lock.measure(env.unwrapped)
    camera = tray.render_camera() if stream else None
    unchanged = sim.Capture
    controller = "Passive feed test" if mechanical else "Vision" if pick else "DiT 103"
    title = f"{lane[0]['sku']} | {angle:.0f} deg | {controller}"
    pending = {j["actor"]: j for j in lane}
    if single_front:
        for i, a in enumerate(list(pending)[1:], 2):
            obj = tray.actors[a]
            obj.set_pose(sim.sapien.Pose(p=[18. + i, 18., 1.], q=obj.pose.sp.q))
            del pending[a]
    records = []
    settle_audit = {}
    settle_budget = SETTLE_BUDGET + settle_extra_ticks
    active = False
    current = ""

    if grip_latch:
        from depth_grasp_grip_observer import WithdrawalGripLatch

    class FeedCapture(unchanged):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fixtures.update(getattr(tray, "fixture_names", CONTACT_PARTS))
            self.front_stop_only = front_only
            if front_only:
                self.front_support_name = "feed_level_dock" if hasattr(tray, "dock_z") else "feed_ramp"
                # At a gravity-fed stop the target can initially touch the
                # lip as well as the base; path_for verifies separation.
                support_names = set(CONTACT_PARTS) | {"cola_guide_left_dock", "cola_guide_right_dock"}
                self.front_support_names = support_names.intersection(self.fixtures)
            self.front_grip = WithdrawalGripLatch(steps=latch_window) if grip_latch and active else None

        def monitor(self):
            super().monitor()
            lock.measure(self.unwrapped)

        def read(self, *args, **kwargs):
            if observe_on_read and not self.obs:
                self.obs = self.unwrapped.get_obs()
            return super().read(*args, **kwargs)

        def tick(self, q, g):
            requested = g
            if self.front_grip is not None:
                aperture = float(sim.collect.arm_state(self.unwrapped, self.joint_names)[7])
                g = self.front_grip.command(len(self.trace) + 1, g, aperture)
            obs_mode = self.unwrapped._obs_mode if observe_on_read else None
            if observe_on_read:
                self.unwrapped._obs_mode = "none"
            try:
                super().tick(q, g)
                if not front_only and hasattr(tray, "check_waiting_stock"):
                    tray.check_waiting_stock()
            finally:
                if observe_on_read:
                    self.unwrapped._obs_mode = obs_mode
                if self.front_grip is not None and self.trace:
                    self.trace[-1].update(model_requested_gripper=float(requested),
                        grip_latched_at=self.front_grip.latched_at, grip_overrides=self.front_grip.overrides)
                if active:
                    suffix = f"pick {len(records)} | step {len(self.events):03} | gripper {g:+.2f}"
                    film(sim, self, camera, stream, title, suffix)

    def settle():
        nominal = pending[next(iter(pending))]
        obs, obj, shelf_, slot, body_, _, _ = seq.live_actors(env, nominal, shelf, body, arrival)
        with sim.Capture(env, obs, obj, shelf_, slot, retain_frames=False, body_target=body_) as cap:
            cap.origin = origin.copy()
            cap.strict_preparation = True
            arm = sim.collect.arm_state(cap.unwrapped, cap.joint_names)
            grip = float(np.clip((arm[-1]-.02)/.03, -1., 1.))
            release = None
            if len(records) and hasattr(tray, "release"):
                release = tray.release(nominal, cap, arm[:7], grip, lambda i: film(
                    sim, cap, camera, stream, title, f"Open feed gate | next item {len(records)+1} | {i:02}"))
            candidates = [nominal["actor"]] if front_only else pending
            samples = {a: deque(maxlen=STABLE_TICKS) for a in candidates}
            first = None
            for step in range(1, settle_budget + 1):
                cap.tick(arm[:7], grip)
                front = []
                for a in candidates:
                    ob = tray.actors[a]
                    samples[a].append((ob.pose.sp.p.copy(), ob.pose.sp.q.copy()))
                    toe, clearance, x, tilt = tray.observed(a)
                    front.append((toe, a, clearance, x, tilt))
                    if abs(x) > .025 or tilt > 31. or clearance < -.015:
                        raise sim.Rejected(f"Product left/tilted off the feed lane: {a}, toe={toe}, x={x}, tilt={tilt}")
                front.sort()
                toe, first, _, x, tilt = front[0]
                film(sim, cap, camera, stream, title, f"Wait for stop | next item {len(records)+1} | {step:03}")
                separated = len(front) == 1 or front[1][0] - toe > .030
                if separated and feed_gate(samples[first], toe, tilt, x):
                    fresh = seq.live_actors(env, pending[first], shelf, body, arrival)
                    b = env.unwrapped
                    cam = sim.collect.HEAD_CAMERA
                    seg = sim.collect.as_numpy(fresh[0]["sensor_data"][cam]["segmentation"])[0,:,:,0]
                    mask_id = sim.scalar(tray.actors[first].per_scene_id)
                    pixels = int(np.count_nonzero(seg == mask_id))
                    if pixels == 0 and not mechanical and pick is None:
                        raise sim.Rejected("Parked front object has no head-mask pixels")
                    proof = dict(actor=first, steps=step, front_toe_gap_m=toe, tilt_deg=tilt, head_mask_pixels=pixels,
                                 stable_ticks=STABLE_TICKS, nominal_row=pending[first]["row"])
                    if release is not None:
                        proof["released_feeder"] = release
                        proof["passive_forward_motion_m"] = release["start_y_m"] - tray.local_y(first)
                        if proof["passive_forward_motion_m"] < .015:
                            raise sim.Rejected("No meaningful gravity feed after opening the gate")
                    return proof, fresh
            why = (f"front toe gap {toe:.4f} m, tilt {tilt:.2f} deg, x {x:.4f} m"
                   if first is not None else "no front instance")
            if first is not None:
                pos, quat = samples[first][-1]
                observed_contacts = []
                names = {getattr(body, "entity", body).name for body in tray.actors[first]._objs}
                for contact in cap.unwrapped.scene.get_contacts():
                    pair = [getattr(body, "entity", body).name for body in contact.bodies]
                    if names.intersection(pair):
                        impulse = max((float(np.linalg.norm(point.impulse)) for point in contact.points), default=0.)
                        observed_contacts.append(dict(pair=pair, impulse_ns=impulse))
                settle_audit["last_step_contacts"] = observed_contacts
                settle_audit.update(steps=settle_budget, front_toe_gap_m=toe, tilt_deg=tilt, lateral_m=x,
                                    window_shift_m=max(float(np.linalg.norm(p-pos)) for p, _ in samples[first]),
                                    window_rotation_deg=max(station.yaw_motion(q, quat) for _, q in samples[first]))
            raise sim.Rejected(f"Front stop never produced a stable candidate within {settle_budget} ticks: {why}")

    sim.Capture = FeedCapture
    stop = None
    try:
        while pending and len(records) < (3 if mechanical else policy_limit):
            settled, actors = settle()
            current = settled["actor"]
            if current != next(iter(pending)):
                raise sim.Rejected("Unexpected inventory order at the front stop")
            row = dict(front=settled)
            records.append(row)
            if mechanical:
                row["passive_front_ready"] = True
                row["manually_cleared_for_next_passive_stage"] = True
                obs, obj, shelf, slot, body, _, _ = actors
                with sim.Capture(env, obs, obj, shelf, slot, retain_frames=False, body_target=body) as view:
                    for _ in range(HZ):
                        film(sim, view, camera, stream, title, f"Front stable {len(records)}/3 | manual removal next")
            else:
                active = True
                try:
                    if pick is None:
                        ctx["policy"].reset()
                        if rollout_seed is not None:
                            actors = (*actors[:-1], dict(actors[-1], rollout_seed=rollout_seed))
                        run = rollout_prepared(sim, env, ctx["policy"], actors, ctx["controls"], guard_origin=origin)
                    else:
                        run = pick(sim, env, actors, origin, tray)
                finally:
                    active = False
                ticks = trace.copy()
                held = [f for f in ticks if (f.get("event") or {}).get("held")]
                row.update(steps=len(ticks), first_strong_close=next(
                    (f["step"] for f in ticks if f["command_gripper"] < -.5), None),
                    stable_grasp=run["reached_grasp"], first_held_step=held[0]["step"] if held else None,
                    held_clear=run["held_clear"], error=run["error"], end_reason=run["end_reason"],
                    strict_closed_withdrawal=bool(run["held_clear"] and all(
                        f["command_gripper"] <= -.99 and (f.get("event") or {}).get("held")
                        for f in ticks if f["phase"] >= 2)),
                    held_frame_count=len(held), trace=ticks)
                if grip_latch and ticks:
                    row["grip_latched_at"] = ticks[-1].get("grip_latched_at")
                    row["grip_overrides"] = ticks[-1].get("grip_overrides", 0)
                for detail in ("visual", "staging"):
                    if detail in run:
                        row[detail] = run[detail]
                row["retired_only_after_verified_clear"] = bool(run["held_clear"] and not front_only)
                if not run["held_clear"]:
                    stop = run["error"] or "No held-and-clear withdrawal before timeout"
                    break
            if front_only:
                break
            actor = tray.actors[current]
            actor.set_pose(sim.sapien.Pose(p=[18. + len(records), 18., 1.], q=actor.pose.sp.q))
            del pending[current]
    except sim.Rejected as exc:
        stop = str(exc)
    finally:
        sim.Capture = unchanged
    out = dict(slope_deg=angle, passive_only=mechanical, picks=records, stop=stop,
               finished_three=(not single_front and not pending and stop is None), fixed_station=lock.receipt())
    if front_only:
        out["front_stop_only"] = True
    if settle_audit:
        out["unsettled_front"] = settle_audit
    if setup_audit is not None:
        out["reset_arm"] = setup_audit
    if single_front:
        out["single_front_supplement_not_autofeed"] = True
    if hasattr(tray, "report"):
        out["feed_hardware"] = tray.report()
    return out


def run_trial(out, **ctx):
    if (base.digest(station.SOURCE / "protocol.json") != station.SOURCE_PROTOCOL
            or base.digest(station.SOURCE / "results.json") != station.SOURCE_RESULTS):
        raise ValueError("The sealed lateral/depth scene source changed")
    sim = ctx["sim"]
    cases = {}
    media = {}
    base.save(out / "protocol.json", dict(checkpoint_sha256=base.MODEL_SHA, cases=list(station.CASES),
        original_rack_and_station=True, source_depth_results_sha256=station.SOURCE_RESULTS,
        station_locked_joints=station.JOINTS, front_stop_height_m=LIP_HEIGHT, liner_material=LINER,
        slopes_deg=CANDIDATES, level_front_dock=True, stable_ticks=STABLE_TICKS, settle_budget=SETTLE_BUDGET,
        shape_poses_are_loaded_onto_incline_only_on_reset=True,
        passive_trials_allow_manual_removal_after_settle=True, policy_removes_only_after_held_clear=True,
        camera_target="Measured lead instance at front stop; GT instance mask, not a learned detector",
        continuous_no_arm_reset=True, action_controls=ctx["controls"], no_placement=True))
    preview = out / "verified_preview"
    preview.mkdir()
    for key, (short, name) in station.CASES.items():
        lane, = (l for l in ctx["lanes"] if (l[0]["level"], l[0]["column"]) == key)
        source = station.SOURCE / f"level_{key[0]}_column_{key[1]:02}"
        src, scene, env_product = station.depth_entry(ctx, lane, source, key)
        trials = []
        def trial(folder, angle, passive, filename=None, limit=3):
            cfg = station.copy_scene(src, folder)
            try:
                with depth.environment(sim, cfg, env_product) as env:
                    if filename is None:
                        result = cycle(ctx, env, lane, scene, angle, passive, policy_limit=limit)
                    else:
                        with encoder(preview / filename) as stream:
                            result = cycle(ctx, env, lane, scene, angle, passive, stream, policy_limit=limit)
            except sim.Rejected as exc:
                result = dict(slope_deg=angle, passive_only=passive, picks=[], stop=str(exc), finished_three=False)
            for i, r in enumerate(result["picks"], 1):
                if "trace" in r:
                    base.save(folder / f"pick_{i}_trace.json", r.pop("trace"))
                    r["trace_file"] = f"pick_{i}_trace.json"
            base.save(folder / "result.json", result)
            return result

        selected = None
        for angle in CANDIDATES:
            attempt = trial(out / short / f"passive_{angle:.0f}", angle, True)
            trials.append(attempt)
            print("PASSIVE " + json.dumps(dict(sku=lane[0]["sku"], slope=angle,
                   front_ready=len(attempt["picks"]), stop=attempt["stop"])), flush=True)
            if attempt["finished_three"]:
                selected = angle
                break
        policy_limit = 3
        if selected is None:
            possible = [r for r in trials if r["picks"]]
            if possible:
                most_ready = max(possible, key=lambda r: len(r["picks"]))
                selected = most_ready["slope_deg"]
                policy_limit = len(most_ready["picks"])
        cases[short] = dict(sku=lane[0]["sku"], passive=trials, selected_slope_deg=selected,
                            policy_limit=policy_limit)
        base.save(out / "results.json", cases)
        if selected is None:
            print(f"POLICY BLOCKED {short}: no stable first item at any bounded tilt", flush=True)
            continue
        left, right = f"{short}_before.mp4", f"{short}_after.mp4"
        repeat = trial(out / short / "passive_preview", selected, True, left)
        if repeat != next(t for t in trials if t["slope_deg"] == selected):
            raise ValueError("The photographed mechanical feed did not reproduce the selected trial")
        policy = trial(out / short / "policy", selected, False, right, limit=policy_limit)
        cases[short]["policy"] = policy
        base.save(out / "results.json", cases)
        held = sum(r["held_clear"] for r in policy["picks"])
        closed = sum(r["first_strong_close"] is not None for r in policy["picks"])
        stable = sum(r["stable_grasp"] for r in policy["picks"])
        print("POLICY " + json.dumps(dict(sku=lane[0]["sku"], slope=selected, tries=len(policy["picks"]),
                    closed=closed, stable=stable, held_clear=held, stop=policy["stop"])), flush=True)
        for f in (left, right):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(preview / f), "-f", "null", "-"],
                           check=True)
        media[short] = dict(title=name, clips={
            "before": dict(file=left, sha256=base.digest(preview / left), gap_m=[], held_exits=0,
                caption=f"{selected:.0f}°：{len(repeat['picks'])} 件依次滑到前挡并通过停稳检查。前件由测试程序移除。"),
            "after": dict(file=right, sha256=base.digest(preview / right), gap_m=[], held_exits=held,
                caption=f"{selected:.0f}°：启动 {len(policy['picks'])} 次，强闭爪 {closed} 次，稳定持物 {stable} 次，完整退架 {held} 次。")})
    base.save(preview / "preview_receipt.json", dict(comparison_kind="gravity_feed", pairs=media, video_errors={}))
    base.save(out / "status.json", dict(state="finished", preflight_cases=len(cases), verified_pairs=len(media)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rebuilt", type=Path)
    p.add_argument("--bind")
    p.add_argument("--port", type=int, default=8786)
    p.add_argument("--token")
    args = p.parse_args()
    if args.bind:
        depth.serve(args.output, args.bind, args.port, args.token, 120)
    else:
        base.evaluate(args.output, args.rebuilt, depth_trial=partial(run_trial, args.output))
