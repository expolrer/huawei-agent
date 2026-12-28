"""Independently replay guarded train-only recollections before using them to fit."""

import argparse
import json
from pathlib import Path
import signal

import numpy as np

import collect_depth_grasp_pilot as sim
from assemble_depth_grasp_cohort import validate_episode
from depth_grasp_contract import save_json
from diagnose_depth_grasp_arrival import (opening_conflict, planner_for, recapture_ids,
                                          retracted_arm, training_tuck, transformed_setup)
from train_depth_grasp_phase_bc import digest, read_cohort


def replay(env, ref, scene, row, ep, tucked):
    job = row["job"]
    selected, = (a for a in row["setup_attempts"] if a["accepted"])
    if selected["setup"] != row["setup"] or selected["guarded_ticks"] != 15:
        raise ValueError("Missing selected preparation")
    setup_ref, setup_job = transformed_setup(env, ref, job, row["setup"], tucked)
    obs, target, shelf, slot, body, _ = sim.prepare_exposed_slot(env, setup_job, setup_ref, scene, settle_steps=0)
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        cap.strict_preparation = True
        planner = planner_for(env)
        opening = sim.aperture_for(sim.cloud(target), np.cross(cap.inward, [0., 0., 1.]))
        if selected.get("retracted_arm_used"):
            signal.alarm(18)
            try:
                if not retracted_arm(cap, planner, opening, {}):
                    raise sim.Rejected("Could not reconstruct the safe retracted start")
            finally:
                signal.alarm(0)
        if opening_conflict(cap, planner, opening) is not None:
            raise sim.Rejected("Replayed preparation opening would collide")
        q0 = sim.collect.arm_state(cap.unwrapped, cap.joint_names)[:7]
        for _ in range(15):
            cap.tick(q0, opening)
        base = np.linalg.solve(cap.t, sim.collect.get_base_pose(cap.unwrapped).to_transformation_matrix())
        lift = float(sim.collect.fixed_body_state(cap.unwrapped)[2])
        if (np.max(np.abs(base - row["realized_base_in_shelf"])) > 1e-5
                or abs(lift - row["realized_initial_lift_m"]) > 1e-5):
            raise sim.Rejected("Replayed preparation did not reach the recorded base/lift")
        obs, origin = cap.obs, cap.origin.copy()

    n = len(ep["action"])
    held_at_close = 0
    with sim.Capture(env, obs, target, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        cap.origin = origin
        for i, (cmd, phase) in enumerate(zip(ep["action"], ep["phase"])):
            cap.phase = int(phase)
            reading = cap.read(np.r_[cmd, body, 0., 0.])
            for key in ("state", "slot_in_arm", "head_cam2world_gl", "wrist_cam2world_gl"):
                if not np.allclose(reading[key], ep[key][i], rtol=0., atol=1e-5):
                    raise sim.Rejected(f"Recording differs at frame {i} field {key}")
            for side in ("head", "wrist"):
                for key in (side+"_depth_raw_mm", side+"_mask"):
                    if not np.array_equal(reading[key], ep[key][i]):
                        raise sim.Rejected(f"Recording differs at frame {i} field {key}")
            cap.tick(cmd[:7], float(cmd[7]))
            ev = cap.events[-1]
            if cap.phase == 1:
                held_at_close = held_at_close+1 if ev["held"] else 0
            if cap.phase >= 2 and not ev["held"]:
                raise sim.Rejected(f"Target not held at replay frame {i}")
        if len(cap.events) != n or held_at_close < 6 or not all(
            ev["held"] and ev["clearance_m"] >= .017 and not ev["target_neighbor_contact"]
            for ev in cap.events[-6:]
        ):
            raise sim.Rejected("Did not replay sustained grasp and clear exit")
        return dict(frames=n, held_clear=True, state_depth_mask_aligned=True,
                    max_base_drift_m=cap.max_base_drift, max_lift_drift_m=cap.max_lift_drift,
                    end_clearance_m=cap.events[-1]["clearance_m"])


def main(run, audit, recaptures, output):
    data = run / "verified_pilot50/verified_episodes"
    train, _ = read_cohort(data)
    ids = recapture_ids(audit, data / "progress.json", train)
    originals = {r["job"]["id"]: r["job"] for r in train if r["job"]["id"] in ids}
    protocol = json.loads((recaptures / "protocol.json").read_text())
    results = json.loads((recaptures / "summary.json").read_text())
    if (protocol["experiment"] != "guarded_train_only_recapture_v1" or len(results) != len(ids)
            or {r["id"] for r in results} != ids
            or json.loads((recaptures / "finished.json").read_text())["cases"] != len(ids)):
        raise ValueError("Expected a complete recapture attempt for every excluded training ID")
    donor, tucked = training_tuck(data, [r for r in train if r["job"]["id"] not in ids])
    if donor != protocol["tuck_training_episode"] or protocol["tuck_frame"] != 24:
        raise ValueError("Retracted pose reference did not match the recorded provenance")
    output.mkdir()
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    sim.initialize_sim()
    signal.signal(signal.SIGALRM, sim.planning_timeout)
    ref = sim.reconstruct_reference()
    verified, attempts = [], []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for row in results:
                ident = row["id"]
                job = originals[ident]
                if any(row["job"].get(key) != value for key, value in job.items()):
                    raise ValueError("Recapture identity differs from priority training episode")
                if not row["recapture_accepted"]:
                    attempts.append(dict(id=ident, result="not_collected", error=row["error"]))
                    continue
                rec = row["recording"]
                if rec["file"] != f"ep_{ident:03d}.npz":
                    raise ValueError("Unexpected recording path")
                path = recaptures / rec["file"]
                if digest(path) != rec["sha256"]:
                    raise ValueError("Recapture file digest differs from capture report")
                rec = dict(rec, job=job, file=str(path.resolve()), status="accepted",
                           arrival_lift_error_m=abs(row["commanded_arrival_lift_m"]-row["realized_initial_lift_m"]))
                validate_episode(rec, path)
                if hasattr(sim.mplib, "set_global_seed"):
                    sim.mplib.set_global_seed(protocol["fixed_seed"])
                try:
                    with np.load(path, allow_pickle=False) as source:
                        evidence = replay(env, ref, scene, row, {k: source[k] for k in source.files}, tucked)
                except sim.Rejected as e:
                    attempts.append(dict(id=ident, result="replay_rejected", error=str(e)))
                else:
                    attempts.append(dict(id=ident, result="replay_verified", **evidence))
                    verified.append(dict(rec, replay=evidence))
                save_json(output / "attempts.json", attempts)
                print("REPLAY_RESULT", json.dumps(attempts[-1]), flush=True)
        finally:
            env.close()
    save_json(output / "verified_replacements.json", dict(
        protocol="guarded_training_replay_v1", original_progress_sha256=digest(data / "progress.json"),
        audit_summary_sha256=digest(audit / "summary.json"), recapture_summary_sha256=digest(recaptures / "summary.json"),
        attempted_ids=sorted(ids), records=verified, attempts=attempts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "audit", "recaptures", "output"):
        p.add_argument("--" + option, type=Path, required=True)
    main(**vars(p.parse_args()))
