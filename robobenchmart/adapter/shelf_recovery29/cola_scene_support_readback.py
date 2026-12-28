"""Read the contact reporter in the original loaded shelf without approaching it."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from cola_near_contact_audit96 import pair_points
from cola_replan_body_grasp import STATIONS
from cola_support_wrench_audit import FRONT_SUFFIX, summarize
from full_shelf_contact_bump96 import OUTER_EDGE_DIRECTION, bump
from full_shelf_recovery_probe import matrix
from full_shelf_visual_probe import IMPULSES, run
from sapien.physx import PhysxRigidDynamicComponent


def inspect(hold, shelf, target, before, settled, nominal, search, model, out, *, control):
    env = hold.env
    frame = matrix(shelf)
    actor_name = next(n for n, a in env.actors["products"].items() if a is target)
    if not actor_name.endswith(FRONT_SUFFIX):
        raise ValueError("readback is restricted to the original bottle")
    rigid = target._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
    gravity = np.asarray(env.scene.px.get_config().gravity, dtype=float)
    dt = 1. / env.sim_freq
    names = {entity.name for entity in target._objs}
    rows = []
    neighbors = [(item, matrix(item)[:3, 3]) for item in env.actors["products"].values() if item is not target]
    peak_neighbor = 0.
    initial = matrix(target)

    def contacts():
        return [p for c in env.scene.get_contacts() if (p := pair_points(c, names, set(), set()))]

    def sample():
        if len(rows) >= 250:
            return
        rows.append(dict(shelf_world=frame.tolist(), actors_shelf={"front": np.linalg.solve(frame, matrix(target)).tolist()},
                         velocity_world_m_s=np.asarray(rigid.linear_velocity, dtype=float).tolist(),
                         angular_velocity_world_rad_s=np.asarray(rigid.angular_velocity, dtype=float).tolist(),
                         contacts=contacts()))

    sample()
    commands = 0
    previous = env._after_simulation_step
    alternate = []

    def watch():
        nonlocal peak_neighbor
        first = contacts() if control == "repeat_query" else None
        previous()
        sample()
        if first is not None:
            alternate.append(dict(same_step_before_callback=first == rows[-1]["contacts"],
                                  same_step_repeat_query=contacts() == rows[-1]["contacts"]))
        peak_neighbor = max(peak_neighbor, max(float(np.linalg.norm(matrix(actor)[:3, 3] - origin))
                                               for actor, origin in neighbors))
        if peak_neighbor > .0015:
            raise RuntimeError("neighbor moved beyond 1.5 mm during stationary readback")

    try:
        env._after_simulation_step = watch
        rigid.wake_up()
        for _ in range(8):
            hold.step()
            commands += 1
    except RuntimeError as exc:
        if peak_neighbor <= .0015:
            raise
        reason = str(exc)
    else:
        reason = None
    finally:
        env._after_simulation_step = previous
    if len(rows) < 2:
        raise ValueError("stationary readback did not advance a physics step")
    summary = summarize(rows[1:], dt)
    force = sum((np.array(item["mean_force_shelf_n"]) for item in summary.values()), np.zeros(3))
    expected = float(rigid.mass) * (frame[:3, :3].T @ (
        (np.asarray(rows[-1]["velocity_world_m_s"]) - rows[0]["velocity_world_m_s"]) / (dt * max(1, len(rows) - 1))
        - gravity))
    report = dict(status="stationary_support_readback", abort=reason, arm_commands=0, closure_commands=0,
                  stationary_commands=commands, substeps=len(rows)-1, contact_summary=summary, control=control,
                  actual_pcm=bool(env.scene.px.get_config().enable_pcm),
                  actual_tgs=bool(env.scene.px.get_config().enable_tgs), repeated_queries=alternate,
                  max_neighbor_m=peak_neighbor, target_travel_m=float(np.linalg.norm(matrix(target)[:3, 3] - initial[:3, 3])),
                  scene_gravity_world_m_s2=gravity.tolist(), recorded_mass_kg=float(rigid.mass),
                  resultant_reported_shelf_force_n=force.tolist(), expected_shelf_force_n=expected.tolist(),
                  unexplained_shelf_force_n=(force - expected).tolist())
    (out / "passive_support_samples.json").write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned-stations", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--host", choices=STATIONS, required=True)
    p.add_argument("--control", choices=("baseline", "pcm_off", "repeat_query", "tgs_off"), default="baseline")
    a = p.parse_args()
    station = a.aligned_stations.resolve(strict=True)
    digest = STATIONS[a.host]
    if hashlib.sha256(station.read_bytes()).hexdigest() != digest:
        p.error("aligned station differs")
    root = a.root.resolve(strict=True)
    profile = "cola_outer_edge"
    IMPULSES[profile] = (0., 0.)
    try:
        knobs = {"pcm_off": {"enable_pcm": False}, "tgs_off": {"enable_tgs": False}}.get(a.control)
        run(root / "shelf_recovery_assets_v01", root / "recovery_v01/shelf_calibration.json", a.out.resolve(),
            "cuda:0", "cola", True, profile, published_shelf=root / "data/assorted_beverage_shelf_gap125_edges.TQxM3bIC/work",
            aligned_stations=(station, digest), scan=partial(inspect, control=a.control),
            sim_config={"scene_config": knobs} if knobs else None,
            disturbance=partial(bump, speed_budget=None, horizontal_direction=OUTER_EDGE_DIRECTION))
    finally:
        del IMPULSES[profile]


if __name__ == "__main__":
    main()
