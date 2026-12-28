"""Forensically reproduce only the original unscored settling commands."""

import argparse
import json
from pathlib import Path

import numpy as np

import collect_depth_grasp_pilot as sim
from depth_grasp_contract import save_json
from diagnose_depth_grasp_matched import start_spec
from train_depth_grasp_phase_bc import digest, read_cohort


def reconstruct_raw(env, ref, scene, data, rows, row):
    q, base, slot = ref
    q, base = q.copy(), base.copy()
    profile, _, advance, donor = start_spec(row)
    base[1, 3] += advance
    if donor is not None:
        env.reset(seed=1, options={"reconfigure": True})
        b = env.unwrapped
        names = [j.name for j in b.agent.robot.get_active_joints()]
        indices = [names.index(n) for n in sim.collect.arm_joint_names(b)]
        with np.load(data / rows[donor]["file"], allow_pickle=False) as other:
            q[0, indices] = other["state"][24, :7]
    return sim.prepare_exposed_slot(env, row["job"], (q, base, slot), scene, profile, settle_steps=0)


def xyz(actor):
    return np.asarray(actor.pose.sp.p, dtype=np.float64).copy()


def reproduce_settle(env, ref, scene, data, rows, row):
    job = row["job"]
    obs, actor, shelf, slot, body, _ = reconstruct_raw(env, ref, scene, data, rows, row)
    b = env.unwrapped
    hidden = {p["actor"] for p in scene["placement_records"]
              if (p["level"], p["column"]) == (job["level"], job["column"]) and p["row"] < job["row"]}
    products = {k: v for k, v in b.actors["products"].items() if k not in hidden}
    initial = {k: xyz(v) for k, v in products.items()}
    with sim.Capture(env, obs, actor, shelf, slot, retain_frames=False, body_target=body) as cap:
        cap.register_rear(job)
        cmd = np.r_[sim.collect.arm_state(b, cap.joint_names)[:7], 1., body, 0., 0.].astype(np.float32)
        base0 = sim.collect.fixed_body_state(b)
        first = None
        max_base = max_lift = 0.
        for tick in range(15):
            # Historical reproduction, not a new grasp attempt or safety acceptance.
            cap.obs, *_ = env.step(cmd)
            state = sim.collect.fixed_body_state(b)
            max_base = max(max_base, float(np.linalg.norm(state[-7:-5] - base0[-7:-5])))
            max_lift = max(max_lift, float(abs(state[2] - base0[2])))
            if cap.contacts and first is None:
                first = tick + 1
        frame = cap.read(cmd)
    base_world = np.asarray(sim.collect.get_base_pose(b).to_transformation_matrix(), dtype=float)
    base_error = float(np.abs(np.linalg.solve(cap.t, base_world) - row["realized_base_in_shelf"]).max())
    lift_error = abs(float(sim.collect.fixed_body_state(b)[2]) - row["realized_initial_lift_m"])
    shifts = {k: float(np.linalg.norm(xyz(v) - initial[k])) for k, v in products.items()}
    with np.load(data / row["file"], allow_pickle=False) as f:
        state_error = float(np.abs(frame["state"] - f["state"][0]).max())
        pose_error = float(np.abs(frame["slot_in_arm"] - f["slot_in_arm"][0]).max())
        same_depth = float(np.mean(frame["head_depth_raw_mm"] == f["head_depth_raw_mm"][0]))
        original_mask, observed_mask = f["head_mask"][0].astype(bool), frame["head_mask"].astype(bool)
        mask_iou = float(np.count_nonzero(original_mask & observed_mask)
                         / max(1, np.count_nonzero(original_mask | observed_mask)))
    match = max(base_error, lift_error, state_error, pose_error) <= 1e-5 and min(same_depth, mask_iou) >= .999
    return dict(
        matched_first_frame=match, base_error=base_error, lift_error_m=lift_error, state_error=state_error,
        slot_pose_error=pose_error, head_depth_equal_fraction=same_depth, head_mask_iou=mask_iou,
        preparation_first_contact=first, forbidden_contacts=sorted(cap.contacts),
        preparation_max_base_drift_m=max_base, preparation_max_lift_drift_m=max_lift,
        unscored_preparation_exceeds_guards=bool(cap.contacts or max_base > .012 or max_lift > .006),
        target_shift_m=shifts[job["actor"]], largest_visible_shifts_m=sorted(
            shifts.items(), key=lambda pair: pair[1], reverse=True)[:5])


def main(run, output, episode=None):
    data = run / "verified_pilot50/verified_episodes"
    train, holdout = read_cohort(data)
    rows = {r["job"]["id"]: r for r in train + holdout}
    selected = sorted(rows) if episode is None else [episode]
    scene_dir = Path(sim.SCENE_ROOT)
    scene = json.loads((scene_dir / "manifest.json").read_text())
    output.mkdir()
    save_json(output / "protocol.json", dict(
        audit="historical_unscored_settle_only_v1", motion_commands_per_episode=15,
        scored_grasp_actions=0, verified_manifest_sha256=digest(data / "progress.json"),
        source_actor_count=len(rows), selected_ids=selected, read_only_source=True,
        excludes_intentionally_removed_front_instances_from_displacement=True))
    sim.initialize_sim()
    ref = sim.reconstruct_reference()
    records = []
    with sim.extended_lift():
        env = sim.get_env(scene_dir / "scene")
        try:
            for i in selected:
                row = rows[i]
                j = row["job"]
                print("AUDIT_START", i, j["sku"], flush=True)
                try:
                    evidence = reproduce_settle(env, ref, scene, data, rows, row)
                except (FileNotFoundError, ValueError) as e:
                    evidence = dict(matched_first_frame=False, error=str(e))
                evidence.update(id=i, sku=j["sku"], split=j["split"], level=j["level"], row=j["row"])
                records.append(evidence)
                save_json(output / "summary.json", records)
                print("AUDIT_RESULT", json.dumps(evidence), flush=True)
        finally:
            env.close()
    save_json(output / "finished.json", dict(cases=len(records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episode", type=int)
    a = p.parse_args()
    main(a.run, a.output, a.episode)
