"""Preflight (default) or execute one open-hand fixed-station simulation probe."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from audit_depth_grasp_frontlock import plan_xz, sha
from audit_depth_grasp_frontlock_cohort import read, write
from depth_grasp_frontlock import world_slot
from depth_grasp_recovery_handoff import TRACKING_TOLERANCE_RAD
from depth_grasp_retime import envelope
from probe_depth_grasp_stopped_observation import ObservationRejected, sim_observation


PROBE_SHA256 = "8e117cf9c24301c5fc44859770a3101772faffec75fbbd7615600953d723b326"
TRAIN_SHA256 = "6ad4ccd6c3fc02dce6d796dae836abe729a89bdfbf82aebcc06d07dec839edd6"
PLAN_SHA256 = "e51427ca154e596ddc3d5a3515dfb9db10a7a1a72ee049ba5e40dfe5132fa7be"
DONOR_SHA256 = "2c6fd01a46f3164cbcab7ed9eaf29f8787d58435adf4c833aa746611261173c1"
SKUS = ("TonicWaterCan", "GingerAleCan", "CherrySodaCan")


def preflight(args):
    training, capture, scene, plan, donor, probes = (
        args.training, args.capture, args.scene, args.planogram, args.calibration, args.probes
    )
    train = read(training)
    proof = read(capture)
    if ((sha(training), sha(plan), sha(donor), sha(probes)) !=
            (TRAIN_SHA256, PLAN_SHA256, DONOR_SHA256, PROBE_SHA256)
            or train["capture_protocol_sha256"] != sha(capture)
            or proof["source_scene_sha256"] != sha(scene)
            or proof["protocol"] != "combined_fixed_station_capture_v1" or proof["seed"] != 20261115):
        raise ValueError("Observation preflight identity check failed")
    bundle = read(probes)
    if (bundle["protocol"] != "short_can_open_observation_stopped_probe_v1"
            or [r["sku"] for r in bundle["rows"]] != list(SKUS) or bundle["commands_sent"] != 0):
        raise ValueError("Unexpected probe publisher or roster")
    probe, = [r for r in bundle["rows"] if r["sku"] == args.sku]
    lane, = [lane for lane in proof["lanes"] if lane[0]["actor"] == probe["actor"]]
    record, = [r for r in train["examples"] if r["sha256"] == probe["source_episode_sha256"]]
    # The frozen dataset assembler adds the training tag and offsets the source ID.
    training_jobs = {r["job"]["actor"]: r["job"] for r in train["examples"]}
    if (record["job"] != dict(lane[0], id=10000 + lane[0]["id"], split="train")
            or lane[0]["sku"] != args.sku or [j["row"] for j in lane] != [1, 2, 3]
            or any(j["sku"] != args.sku or training_jobs.get(j["actor"]) != dict(j, id=10000 + j["id"], split="train")
                   for j in lane)
            or [lane[0]["level"], lane[0]["column"]] in proof["excluded_validation_columns"]
            or sha(args.episode) != record["sha256"] or sha(args.trace) != probe["source_trace_sha256"]):
        raise ValueError("The source is not the exact untouched first row")
    with np.load(args.episode, allow_pickle=False) as raw:
        if not np.array_equal(raw["state"][0, :7], probe["start_measured_q"]):
            raise ValueError("Candidate starting joints changed")
    path = np.asarray(probe["stopped_candidate_q"], dtype=float)
    if (path.shape != (probe["planned_ticks"], 7) or not 2 <= len(path) <= 430
            or not np.isfinite(path).all() or not np.array_equal(path[-1], path[-2])
            or any(a > b for a, b in zip(envelope(path, probe["start_measured_q"], 20), (.65, 1.75)))):
        raise ValueError("Observation path failed preflight dynamics")
    d = read(donor)
    graph = read(plan)["graph"]
    slot = world_slot(d["rows"][0]["initial_fingerprint"]["slot"], plan_xz(graph, d["sku"]),
                      plan_xz(graph, args.sku))
    scene_data = read(scene)
    spec, = [r for group in scene_data["per_level_catalog"].values() for r in group if r["sku"] == args.sku]
    return proof, lane, probe, scene_data, spec, slot


def require_live_start(frame, archive):
    if (np.shape(frame["state"]) != (8,)
            or not np.allclose(frame["state"], archive["state"][0], atol=TRACKING_TOLERANCE_RAD, rtol=0)):
        raise ObservationRejected("Different live eight-channel arrival state")
    for side in ("head", "wrist"):
        key = side + "_depth_raw_mm"
        if not np.array_equal(frame[key], archive[key][0]):
            raise ObservationRejected("Starting raw depth did not replay: " + side)
        for suffix in ("_cam2world_gl", "_intrinsic_cv"):
            key = side + suffix
            if not np.allclose(frame[key], archive[key][0], atol=1e-6, rtol=0):
                raise ObservationRejected("Starting calibration did not replay: " + key)


def simulate_one(args, prepared):
    # Linux simulation dependencies and the global project lock are never needed for preflight.
    import fcntl
    import signal
    import collect_depth_grasp_pilot as sim
    import evaluate_depth_grasp_sequence as sequence
    from depth_grasp_support_geometry import same_mass_properties
    from diagnose_depth_grasp_bottle_foot import collision_overrides, physical_attributes, snapshot
    from evaluate_depth_grasp_dit import build_manifest
    from evaluate_depth_grasp_rebuilt_scene import roster
    from train_depth_grasp_phase_bc import read_cohort

    proof, lane, probe, scene, spec, slot = prepared
    root = Path(sim.SCENE_ROOT).resolve(strict=True)
    if args.scene != (root / "manifest.json").resolve(strict=True):
        raise ValueError("Live scene must be the original simulator asset root")
    if args.output == args.output.parent or not args.output.is_relative_to(Path("/work/storage/depth")):
        raise ValueError("Use a new independent directory under /work/storage/depth")
    if shutil.disk_usage(args.output.parent).free < 12 * 1024**3:
        raise OSError("Insufficient project disk reserve")
    data = args.original / "verified_pilot50/verified_episodes"
    if sha(data / "progress.json") != proof["split_sha256"]:
        raise ValueError("Original training split identity changed")
    train, _ = read_cohort(data)
    tuck_id, tucked = sequence.training_tuck(data, [r for r in train if r["job"]["id"] not in {7, 11, 15, 31, 33}])
    if tuck_id != proof["tuck_id"]:
        raise ValueError("Different common station tuck reference")
    # The capture roster omits holdouts, but its collision overrides belong
    # to the complete scene. Restore them exactly as in the capture workflow.
    by_sku = {entries[0]["sku"]: entries for entries in roster(build_manifest(scene))}
    if by_sku.get(args.sku) != lane:
        raise ValueError("Observation lane differs from the nominal scene roster")
    assets, source_by_sku = {}, {}
    for sku, info in proof["assets"].items():
        if not sku.isalnum() or sku not in by_sku:
            raise ValueError("Unexpected collision asset identity")
        source = (root / "scene/bottles" / (sku + ".glb")).resolve(strict=True)
        collision = Path(info["path"]).resolve(strict=True)
        if (sha(source), sha(collision)) != (info["visual_sha256"], info["sha256"]):
            raise ValueError("Collision or visual asset modified: " + sku)
        assets[source], source_by_sku[sku] = collision, source
    lane_receipt = read(args.lane_receipt)
    expected = lane_receipt["initial_future_poses"]
    if (lane_receipt["reset_after_start"] or not lane_receipt["completed_without_prior_row_disturbance"]
            or lane_receipt["rows"][0]["recording"]["sha256"] != probe["source_episode_sha256"]
            or set(expected) != {j["actor"] for j in lane}):
        raise ValueError("Missing the independently replayed intact-lane receipt")
    with (sim.ROOT / "data/after_contact_collection.lock").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir()
        report = dict(protocol="stopped_observation_sim_only_v1", sku=args.sku, actor=probe["actor"],
                      probes_sha256=PROBE_SHA256, source_episode_sha256=probe["source_episode_sha256"],
                      observation_probe_passed=False, grasp_attempted=False, inventory_updated=False)
        signal.signal(signal.SIGALRM, sim.planning_timeout)
        try:
            signal.alarm(300)
            sim.initialize_sim()
            ref = sim.reconstruct_reference()
            with sim.extended_lift():
                sim.mplib.set_global_seed(proof["seed"])
                raw = sim.get_env(root / "scene")
                try:
                    snapshot(raw, lane, ref, scene, tucked)
                    products = raw.unwrapped.actors["products"]
                    masses = {}
                    for sku, file in source_by_sku.items():
                        a, *others = by_sku[sku]
                        value = physical_attributes(products[a["actor"]])
                        if any(not same_mass_properties(value, physical_attributes(products[b["actor"]])) for b in others):
                            raise ObservationRejected("Live mass property mismatch: " + sku)
                        masses[file] = value
                finally:
                    raw.close()
                with collision_overrides(assets, masses):
                    sim.mplib.set_global_seed(proof["seed"])
                    env = sim.get_env(root / "scene")
                    try:
                        actors, origin, _ = sequence.prepare_collection_sequence(env, lane[0], ref, scene, tucked, True)
                        actors = sequence.await_stable_stock(env, lane, actors, origin, {})
                        for name, pose in expected.items():
                            live_pose = sequence.actor_pose(env.unwrapped.actors["products"][name])
                            shift, turn = sequence.pose_delta(tuple(map(np.asarray, pose)), live_pose)
                            if shift > 1e-5 or turn > .01:
                                raise ObservationRejected("Different settled stock pose: " + name)
                        obs, target, shelf, physical_slot, body, _, _ = actors
                        cap = sim.Capture(env, obs, target, shelf, physical_slot, retain_frames=False, body_target=body)
                        with np.load(args.episode, allow_pickle=False) as archive:
                            require_live_start(cap.read(np.zeros(8)), archive)
                        report["live_start_matched"] = True
                        sim_observation(env, actors, origin, lane, spec, slot, probe, report)
                    finally:
                        env.close()
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            signal.alarm(0)
            write(args.output / "report.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sku", choices=SKUS, required=True)
    p.add_argument("--execute-sim", action="store_true")
    for name in ("training", "capture", "scene", "planogram", "calibration", "probes", "episode", "trace"):
        p.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve(strict=True))
    for name in ("original", "lane_receipt", "output"):
        p.add_argument("--" + name.replace("_", "-"), type=lambda v: Path(v).resolve())
    args = p.parse_args()
    prepared = preflight(args)
    if not args.execute_sim:
        print(json.dumps(dict(sku=args.sku, actor=prepared[2]["actor"], preflight_passed=True,
                              commands_sent=0, collision_checked=False)))
        return 0
    if sys.platform != "linux" or not all((args.original, args.lane_receipt, args.output)):
        p.error("Simulation requires the original Linux environment, original run, lane receipt and new output")
    simulate_one(args, prepared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
