"""Run the archived post-recovery vision pick on the current simulation state."""

import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from archived_fixture import build_fixtures
from dataset_station import ARM, FINGERS, STATION, archive_profile, as_array, capture, dataset_reset
from pick_handoff_contract import fresh_pick_attempts, read_standby, standby_delta
from pregrasp_check import load_planner
from probe_disturbance import StationHold, pause_at_rest, tilt_degrees
from probe_simulation import gpu_render_cpu_readback, open_scene
from recovery_acceptance import original_pick_score, standing_after_release


HASHES = {
    "run_depth_grasp_front_stop_vision.py": "72f75bd7ed7c54aa7dc1d839cb5af122a398e272511a4ee71d1e340fea991a43",
    "collect_depth_grasp_pilot.py": "2235a8e7edf3e33f66c4b3de1d765a7485058759ad105e3f59f770abea60e3d7",
    "diagnose_depth_grasp_station_lock.py": "65349a9804926471389b683db808de7accde4f42991c543d148ca227b44fe29a",
    "collect_fixed_arm.py": "53671ebf95254ef04eafb00452231980d0201756c2f83df759e64e13aa8a03ab",
    "collect_unified_transport.py": "cad8ea01abf27485d2098629f90c89187dd24e906580e64f63e7340a6105b898",
    "unified_transport_math.py": "5106ed399d70fce87dfe33127d0be22516cb2ef8f151530093d7d054a8a9496d",
}


def checked_bytes(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[path.name]:
        raise ValueError(f"archived source mismatch: {path.name}")
    return data


def symbols(path, names, supplied):
    tree = ast.parse(checked_bytes(path), filename=str(path))
    found = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if len(found) != len(names) or {n.name for n in found} != set(names):
        raise ValueError(f"missing unique archived definitions in {path.name}")
    namespace = dict(supplied)
    exec(compile(ast.Module(body=found, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def adopt_existing_station_lock(lock, b):
    """Keep the dataset station's solver limits rather than locking twice."""
    joints = {j.name: (i, j) for i, j in enumerate(b.agent.robot.get_active_joints())}
    lock.robot = b.agent.robot
    lock.ids = [joints[n][0] for n in STATION]
    values = np.asarray([as_array(joints[n][1].get_limits())[0] for n in STATION], dtype=float)
    lock.start = values.mean(axis=1)
    q = as_array(lock.robot.get_qpos())[0, lock.ids]
    if (not np.isfinite(values).all() or np.any(np.diff(values, axis=1) < 0.)
            or np.any(np.diff(values, axis=1) > 2.1e-6) or np.any(abs(q - lock.start) > .00025)):
        raise ValueError("missing or inconsistent dataset station limits before original vision")
    lock.limits = dict(zip(STATION, values.tolist()))
    lock.origin = lock.sim.collect.fixed_body_state(b).copy()
    lock.max_error = np.zeros(len(STATION))
    lock.active = True
    lock.measure(b)


def measure_standby(env, actor, tcp):
    robot = env.agent.robot
    q = as_array(robot.get_qpos()).reshape(-1)
    joints = dict(zip((j.name for j in robot.get_active_joints()), q.tolist()))
    base = env.agent.base_link.pose.sp
    return dict(arm_rad=[joints[n] for n in ARM], finger_joint_m=[joints[n] for n in FINGERS],
                tcp_world_m=tcp.p.tolist(), tcp_world_quat_wxyz=tcp.q.tolist(),
                base_world_m=base.p.tolist(), base_world_quat_wxyz=base.q.tolist(),
                lift_m=joints["torso_lift_joint"], target_world_m=actor.pose.sp.p.tolist())


def terminal_force_balance(samples, mass, gravity, hz):
    tail = samples[-160:]
    if len(tail) < 60 or any(row["phase"] != "2" or row["other_loaded_contacts"] for row in tail):
        return dict(status="no_contiguous_free_carry_window", samples=len(tail))
    pose = np.asarray([row["target_xyz_m"] for row in tail], dtype=float)
    on_fingers = np.asarray([row["force_on_fingers_world_n"] for row in tail], dtype=float)
    gravity = np.asarray(gravity, dtype=float)
    if not (mass > 0. and hz > 0. and np.isfinite(pose).all() and np.isfinite(on_fingers).all()
            and np.isfinite(gravity).all() and np.linalg.norm(on_fingers, axis=-1).min() > .5):
        return dict(status="insufficient_bilateral_force_readback", samples=len(tail))
    design = np.c_[np.ones(20), np.arange(20) / hz]
    initial_v = np.linalg.lstsq(design, pose[:20], rcond=None)[0][1]
    terminal_v = np.linalg.lstsq(design, pose[-20:], rcond=None)[0][1]
    acceleration = (terminal_v - initial_v) * hz / (len(pose) - 20)
    expected = mass * (acceleration - gravity)
    recorded = -on_fingers.sum(axis=1).mean(axis=0)
    residual = recorded - expected
    verified = np.linalg.norm(residual) <= max(.3, .1 * mass * np.linalg.norm(gravity))
    return dict(status="force_balance_consistent" if verified else "force_balance_unresolved", samples=len(tail),
                observed_on_target_n=recorded.tolist(), expected_on_target_n=expected.tolist(),
                residual_n=residual.tolist(), calibration_diagnostic_only=True)


def run_original_pick(env, tray, actor_name, asset, fixture_sources, legacy, audit_dir, *,
                      recovery_ticks=None, detection_band=None, upright_control=False,
                      reference_file=None, case=None, force_audit=False):
    """The control is separate; a real handoff requires independent standing evidence."""
    from mplib.collision_detection.fcl import CollisionRequest

    if force_audit and not upright_control:
        raise ValueError("demonstration force readback is restricted to the no-disturbance control")
    if upright_control:
        if recovery_ticks is not None:
            raise ValueError("do not mix an upright control and recovery evidence")
        standing = dict(status="initial_upright_control")
    else:
        if recovery_ticks is None or detection_band is None:
            return dict(mode="post_recovery", standing=dict(status="release_and_independent_standing_unverified"),
                        score=original_pick_score([], None))
        standing = standing_after_release(recovery_ticks, detection_band)
        if standing["status"] != "standing_verified":
            return dict(mode="post_recovery", standing=standing, score=original_pick_score([], None))
        if reference_file is None or case not in ("cola", "CherrySodaCan"):
            return dict(mode="post_recovery", standing=standing, standby=dict(status="verified_reference_required"),
                        score=original_pick_score([], None))
    import mplib
    import sapien
    import trimesh
    from transforms3d.quaternions import mat2quat

    for name in HASHES:
        checked_bytes(legacy / name)
    sys.path.insert(0, str(legacy))
    try:
        sim = importlib.import_module("collect_depth_grasp_pilot")
        visual = importlib.import_module("run_depth_grasp_front_stop_vision")
        sim.collect = importlib.import_module("collect_fixed_arm")
        sim.mplib, sim.sapien, sim.mat2quat = mplib, sapien, mat2quat
        limits = symbols(legacy / "collect_unified_transport.py", ("contact_depths", "validate_contact_escape"),
                         dict(np=np, CONTACT_REQUEST=CollisionRequest(num_max_contacts=100, enable_contact=True)))
        sim.contact_depths, sim.validate_contact_escape = limits["contact_depths"], limits["validate_contact_escape"]
        sim.safe_reference_targets = symbols(legacy / "unified_transport_math.py", ("safe_reference_targets",),
                                             dict(np=np))["safe_reference_targets"]
        locker = symbols(legacy / "diagnose_depth_grasp_station_lock.py", ("StationLock", "yaw_motion"),
                         dict(JOINTS=("root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint", "torso_lift_joint"),
                              HALF_WIDTH=1e-6, MAX_LOCK_ERROR=.00025))
        lock = locker["StationLock"](sim)
        adopt_existing_station_lock(lock, env.unwrapped)
        trace = []
        force_samples = []
        original_capture, original_detector = sim.Capture, visual.PickVision
        module_name = "diagnose_depth_grasp_arrival"
        previous_module = sys.modules.get(module_name)
        bridge = ModuleType(module_name)
        bridge.planner_for = lambda instance: load_planner(instance, fixture_sources / "frame_consistent_planner.py")
        sys.modules[module_name] = bridge

        class DepthOnlyDetector(original_detector):
            def read(self, frame):
                return super().read({f"{c}_{field}": frame[f"{c}_{field}"] for c in visual.CAMERAS
                                     for field in ("depth_raw_mm", "cam2world_gl", "intrinsic_cv")})

        class GuardedCapture(original_capture):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.fixtures.update(tray.fixture_names)
                self.front_stop_only = True
                self.front_support_name = "feed_level_dock"
                self.front_support_names = self.fixtures.intersection(
                    ("feed_ramp", "feed_front_stop", "feed_level_dock", "cola_guide_left_dock", "cola_guide_right_dock"))

            def monitor(self):
                super().monitor()
                lock.measure(self.unwrapped)

            def read(self, commands):
                if not self.obs:
                    self.obs = self.unwrapped.get_obs()
                return super().read(commands)

            def tick(self, q, g):
                mode = self.unwrapped._obs_mode
                self.unwrapped._obs_mode = "none"
                previous = len(self.events)
                substep = self.unwrapped._after_simulation_step

                def read_substep():
                    substep()
                    left = self.unwrapped.agent.finger1_link
                    right = self.unwrapped.agent.finger2_link
                    contacts = self.unwrapped.scene.get_contacts()
                    names = {getattr(body, "entity", body).name for body in actor._objs}
                    finger_names = [left.name, right.name]
                    fingers = set(finger_names)
                    impulses = np.zeros((2, 3))
                    external = []
                    for pair in contacts:
                        ordered = [getattr(h, "entity", h).name for h in pair.bodies]
                        labels = set(ordered)
                        if labels & names and not labels & fingers and any(np.linalg.norm(pc.impulse) > 1e-6
                                                                          for pc in pair.points):
                            external.append(sorted(labels))
                        if labels & names and labels & fingers:
                            f = next(iter(labels & fingers))
                            sign = 1. if ordered[0] == f else -1.
                            impulses[finger_names.index(f)] += sign * sum((np.asarray(pc.impulse) for pc in pair.points),
                                                                          start=np.zeros(3))
                    vectors = [as_array(self.unwrapped.scene.get_pairwise_contact_forces(finger, actor)).reshape(-1, 3)[0]
                               for finger in (left, right)]
                    force_samples.append(dict(command=len(trace) + 1, substep=len(force_samples) + 1,
                                              phase=str(self.phase), force_on_fingers_world_n=[v.tolist() for v in vectors],
                                              force_from_contact_impulse_n=(impulses * self.unwrapped.sim_freq).tolist(),
                                              other_loaded_contacts=external, target_xyz_m=actor.pose.sp.p.tolist()))

                try:
                    if force_audit:
                        self.unwrapped._after_simulation_step = read_substep
                    return super().tick(q, g)
                finally:
                    if force_audit:
                        self.unwrapped._after_simulation_step = substep
                    self.unwrapped._obs_mode = mode
                    trace.append(dict(step=len(trace) + 1, phase=self.phase, command_arm=np.asarray(q).tolist(),
                                      command_gripper=float(g), contacts=sorted(self.contacts),
                                      event=self.events[-1] if len(self.events) > previous else None))

        sim.Capture, visual.PickVision = GuardedCapture, DepthOnlyDetector
        b = env.unwrapped
        actor = tray.actors[actor_name]
        origin = sim.collect.fixed_body_state(b)
        body = sim.collect.as_numpy(b.agent.controller.controllers["body"].qpos)[0].copy()
        bounds = trimesh.load(asset, force="scene").to_mesh().bounds
        job = dict(actor=actor_name, row=1, collision_min_m=bounds[0].tolist(), collision_max_m=bounds[1].tolist())
        ready = None

        def sense(generation):
            obs = b.get_obs()
            snapshot = measure_standby(b, actor, sim.collect.get_tcp_pose(b))
            filename = f"original_pick_fresh_{generation}.npz"
            capture(obs, audit_dir / filename)
            snapshot["rgbd_file"] = filename
            return obs, snapshot

        def execute(obs):
            # Same original detector and planner, with a new observation and measured station.
            measured_origin = sim.collect.fixed_body_state(b)
            measured_body = sim.collect.as_numpy(b.agent.controller.controllers["body"].qpos)[0].copy()
            args = (obs, actor, tray.shelf, visual.calibrated_stop(tray), measured_body, None, job)
            return visual.visual_pick(sim, env, args, measured_origin, tray)

        try:
            if reference_file is not None:
                entry = read_standby(reference_file, case)
                current = measure_standby(b, actor, sim.collect.get_tcp_pose(b))
                ref = entry["nominal_standby"]["standby"]
                ready = standby_delta(ref, current)
                ready.update(reference_trial=entry["nominal_standby"]["trial"], current=current)
                if ready["status"] != "standby_verified" and not upright_control:
                    return dict(mode="post_recovery", standing=standing, standby=ready,
                                score=original_pick_score([], None))
            result, final_trace, attempts = fresh_pick_attempts(sense, execute, trace)
        finally:
            sim.Capture, visual.PickVision = original_capture, original_detector
            if previous_module is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = previous_module
            (audit_dir / "original_vision_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
            if force_audit:
                rigid = actor._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                gripper = b.agent.controller.controllers["gripper"].config
                receipt = dict(samples=force_samples, sample_hz=b.sim_freq, controller_hz=b.control_freq,
                               original_pick_recovery=False, target_mass_kg=float(rigid.get_mass()),
                               gravity_m_s2=np.asarray(b.scene.px.get_config().gravity).tolist(),
                               gripper_control={name: np.asarray(getattr(gripper, name)).tolist()
                                                for name in ("stiffness", "damping", "force_limit")})
                receipt["terminal_force_balance"] = terminal_force_balance(
                    force_samples, receipt["target_mass_kg"], receipt["gravity_m_s2"], b.sim_freq)
                (audit_dir / "original_pick_finger_forces.json").write_text(json.dumps(receipt, allow_nan=False) + "\n")
        return dict(mode="upright_control" if upright_control else "post_recovery", standing=standing,
                    standby=ready, attempts=attempts, score=original_pick_score(final_trace, result),
                    station_lock=lock.receipt(),
                    vision_input="fresh raw head and wrist depth, camera extrinsics and intrinsics, stop and SKU dimensions",
                    source_hashes=HASHES)
    finally:
        sys.path.remove(str(legacy))


def main():
    p = argparse.ArgumentParser(description="29 simulation: original vision control with no induced disturbance")
    for field in ("assets", "out", "calibration", "fixture_sources", "legacy"):
        p.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    p.add_argument("--case", choices=("CherrySodaCan", "cola"), default="CherrySodaCan")
    p.add_argument("--force-audit", action="store_true")
    args = p.parse_args()
    assets, out, calibration, fixtures, legacy = (
        getattr(args, k).resolve() for k in ("assets", "out", "calibration", "fixture_sources", "legacy"))
    case = args.case
    profile = archive_profile(calibration, case)
    with gpu_render_cpu_readback(), open_scene(assets, case, out, "cuda:0", obs_mode="rgb+depth+segmentation") as (env, _):
        station = dataset_reset(env, profile)
        tray, name, fixture_hashes = build_fixtures(env, case, out / "scene" / "scene_items.csv", fixtures,
                                                  profile["fixture"])
        hold = StationHold(env)
        idle = pause_at_rest(hold, tray, tray.actors[name], 42)
        tilt = tilt_degrees(tray.frame[:3, :3].T @ idle["last_pose"][:3, :3])
        if not idle["stable"] or tilt > 8.:
            raise RuntimeError("upright control did not start from settled stock")
        mesh_name = "CocaColaPETProxy" if case == "cola" else case
        asset = assets / "shelf" / "scene" / "bottles" / f"{mesh_name}.glb"
        result = run_original_pick(env, tray, name, asset, fixtures, legacy, out, upright_control=True,
                                   force_audit=args.force_audit)
        result.update(reset_station=station, fixture_hashes=fixture_hashes, recovered_object_tested=False)
        (out / "original_vision_handoff.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
