"""Record poses and contact impulses without feeding simulator truth into recovery."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np


WRIST_LINKS = {"wrist_flex_link", "wrist_roll_link", "gripper_link", "l_gripper_finger_link", "r_gripper_finger_link"}


def wrist_contact_offsets(robot, *, limit_m=None):
    records = []
    for link in robot.get_links():
        if link.name not in WRIST_LINKS:
            continue
        for entity in link._objs:
            for i, shape in enumerate(entity.collision_shapes):
                before, rest = float(shape.contact_offset), float(shape.rest_offset)
                after = before
                if limit_m is not None and before > rest + .004:
                    after = min(before, max(rest + .004, limit_m))
                    shape.set_contact_offset(after)
                    if not np.isclose(shape.contact_offset, after, atol=1e-7) or shape.rest_offset != rest:
                        raise ValueError("failed to read back wrist contact configuration")
                records.append(dict(link=link.name, shape=i, contact_before_m=before,
                                    contact_after_m=float(shape.contact_offset), rest_m=rest))
    return records


def pair_points(contact, stock, deck, robot):
    bodies = [getattr(body, "entity", body).name for body in contact.bodies]
    if not (stock.intersection(bodies) or deck.intersection(bodies) and robot.intersection(bodies)):
        return None
    points = []
    for point in contact.points:
        position = np.asarray(point.position, dtype=float)
        impulse = np.asarray(point.impulse, dtype=float)
        separation = float(point.separation)
        normal = np.asarray(point.normal, dtype=float)
        if (np.isfinite(position).all() and np.isfinite(impulse).all() and np.isfinite(separation)
                and np.isfinite(normal).all()):
            points.append(dict(world_m=position.tolist(), impulse_on_first_ns=impulse.tolist(),
                               separation_m=separation, normal_world=normal.tolist()))
    return dict(body_order=bodies, points=points)


def rigid_readback(rigid):
    sleeping = rigid.is_sleeping
    return dict(sleeping=bool(sleeping() if callable(sleeping) else sleeping),
                linear_velocity_world_m_s=np.asarray(rigid.linear_velocity, dtype=float).tolist(),
                angular_velocity_world_rad_s=np.asarray(rigid.angular_velocity, dtype=float).tolist())


def set_cola_velocity_iterations(rigids, expected_count, reject):
    # Verify all three defaults before changing just the velocity solve.
    settings = {role: (int(body.get_solver_position_iterations()), int(body.get_solver_velocity_iterations()))
                for role, body in rigids.items()}
    if set(settings) != {"front", "second", "third"} or any(setting != (15, 1) for setting in settings.values()):
        raise reject(f"unexpected initial cola solver settings: {settings}")
    status = {role: rigid_readback(body) for role, body in rigids.items()}
    for body in rigids.values():
        body.set_solver_velocity_iterations(expected_count)
    readings = {}
    for role, body in rigids.items():
        if (int(body.get_solver_position_iterations()) != settings[role][0]
                or int(body.get_solver_velocity_iterations()) != expected_count):
            raise reject("cola velocity solver value did not read back without a position solver change")
        readings[role] = dict(position_iterations=settings[role][0], velocity_iterations_before=settings[role][1],
                              velocity_iterations_after=expected_count, dynamics_before=status[role],
                              dynamics_after=rigid_readback(body))
    return readings


def capture(guard, shelf, actors, stock, rigids, matrix, tick):
    shelf_world = matrix(shelf)
    return dict(command=guard.guard_commands, substep=tick, shelf_world=shelf_world.tolist(),
                actors_shelf={key: np.linalg.solve(shelf_world, matrix(actor)).tolist()
                              for key, actor in actors.items()},
                actor_dynamics={role: rigid_readback(rigid) for role, rigid in rigids.items()},
                palm_shelf=np.linalg.solve(shelf_world, matrix(guard.palm)).tolist(),
                measured_joints=guard.hold.joints_now().tolist(),
                contacts=[row for contact in guard.env.scene.get_contacts()
                          if (row := pair_points(contact, stock, guard.deck, guard.robot)) is not None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--first-command", type=int, default=580)
    parser.add_argument("--last-command", type=int, default=760)
    parser.add_argument("--rear-bottle-solver-factor", type=int, choices=(1, 2), default=1)
    parser.add_argument("--wrist-contact-window-mm", type=int, choices=(4, 10))
    parser.add_argument("--wake-cola-at-command", type=int)
    parser.add_argument("--cola-velocity-iterations", type=int, choices=(4,))
    args, remaining = parser.parse_known_args()
    grasp_proof = any(arg.split("=", 1)[0] == "--closure-open-proof" for arg in remaining)
    new_open = any(arg.split("=", 1)[0] == "--reviewed-open-approach" for arg in remaining)
    tight_neighbor_audit = grasp_proof or new_open
    if not 1 <= args.first_command <= args.last_command <= args.first_command + 220:
        parser.error("capture one bounded near-shelf command window")
    if (args.rear_bottle_solver_factor != 1 or args.wrist_contact_window_mm is not None) and "--approach-only" not in remaining:
        parser.error("physics comparisons cannot execute closure or lift")
    if args.rear_bottle_solver_factor != 1 and args.wrist_contact_window_mm is not None:
        parser.error("compare one physics parameter at a time")
    if args.cola_velocity_iterations is not None:
        if (args.runner.stem != "cola_solver_comparison" or args.rear_bottle_solver_factor != 1
                or args.wrist_contact_window_mm is not None or "--fresh-low-grasp" in remaining
                or not any(remaining[i:i + 2] == ["--ablation", "baseline"] for i in range(len(remaining)))):
            parser.error("cola velocity iteration comparison requires the frozen baseline replay")
    if tight_neighbor_audit and (args.cola_velocity_iterations != 4 or args.wake_cola_at_command is not None):
        parser.error("guarded closure and new open replay require the verified solver override without explicit wake")
    if args.wake_cola_at_command is not None:
        if (args.runner.stem != "cola_solver_comparison" or "--observe-only" not in remaining
                or args.wrist_contact_window_mm is not None or args.rear_bottle_solver_factor != 1
                or not args.first_command < args.wake_cola_at_command < args.last_command):
            parser.error("explicit waking is restricted to a captured, stationary comparison")
    from full_shelf_active_view import entity_names
    from full_shelf_recovery_probe import matrix
    from sapien.physx import PhysxRigidDynamicComponent
    import full_shelf_recipe_close96 as guard_module

    if args.runner.stem not in ("full_shelf_recipe_close96", "cola_solver_comparison"):
        parser.error("unsupported isolated audit runner")
    runner = importlib.import_module(args.runner.stem)
    if args.runner.resolve() != Path(runner.__file__).resolve() or Path(runner.__file__).parent != Path(guard_module.__file__).parent:
        parser.error("audit and runner must use the same frozen module")
    LiveGuard = guard_module.LiveGuard

    original_init, original_inspect, original_step = LiveGuard.__init__, LiveGuard.inspect, LiveGuard.step
    rows, errors = [], []
    attached, iterations, initial = {}, {}, {}
    offsets, wake_actions = [], []
    velocity_iterations = {}
    substep_neighbor_origins, substep_neighbor_peak = {}, {}

    def init(guard, hold, shelf, target, **kwargs):
        original_init(guard, hold, shelf, target, **kwargs)
        names = [key for key, actor in hold.env.actors["products"].items() if actor is target]
        if len(names) != 1 or not names[0].endswith("CocaColaPETProxy:0:1:0:0"):
            errors.append("physics audit did not receive the reviewed cola front bottle")
            return
        prefix = names[0][:-1]
        stock = hold.env.actors["products"]
        actors = {key: stock.get(prefix + str(index)) for index, key in enumerate(("front", "second", "third"))}
        if any(actor is None for actor in actors.values()):
            errors.append("physics audit could not resolve all three cola positions")
            return
        rigids = {role: actor._objs[0].find_component_by_type(PhysxRigidDynamicComponent)
                  for role, actor in actors.items()}
        if any(rigid is None or rigid.kinematic for rigid in rigids.values()):
            errors.append("contact dynamics audit requires three dynamic bottles")
            return
        initial.update({role: dict(rigid_readback(rigid), mass_kg=float(rigid.mass),
                                   sleep_threshold=float(rigid.sleep_threshold)) for role, rigid in rigids.items()})
        if args.cola_velocity_iterations is not None:
            velocity_iterations.update(set_cola_velocity_iterations(rigids, args.cola_velocity_iterations,
                                                                   guard_module.Rejected))
            guard.verified_cola_velocity_iteration_count = args.cola_velocity_iterations
        if tight_neighbor_audit:
            origins = {id(item): pos for item, pos in guard.origins}
            substep_neighbor_origins[id(guard)] = {role: origins[id(actors[role])] for role in ("second", "third")}
        mm = args.wrist_contact_window_mm
        offsets.extend(wrist_contact_offsets(hold.robot, limit_m=None if mm is None else .001 * mm))
        if mm is not None and not any(r["contact_before_m"] != r["contact_after_m"] for r in offsets):
            raise guard_module.Rejected("there is no positive-distance wrist contact window to narrow")
        if args.rear_bottle_solver_factor != 1:
            for name in ("second", "third"):
                component = rigids[name]
                before = int(component.get_solver_position_iterations())
                after = before * args.rear_bottle_solver_factor
                component.set_solver_position_iterations(after)
                if component.get_solver_position_iterations() != after:
                    raise guard_module.Rejected("rear-bottle solver iterations did not read back")
                iterations[name] = dict(position_iterations_before=before, position_iterations_after=after)
        watched_stock = set().union(*(entity_names(actor) for actor in actors.values()))
        attached[id(guard)] = (shelf, actors, watched_stock, rigids)

    def inspect(guard):
        try:
            original_inspect(guard)
            if id(guard) in substep_neighbor_origins:
                actors = attached[id(guard)][1]
                for role, origin in substep_neighbor_origins[id(guard)].items():
                    shift = float(np.linalg.norm(matrix(actors[role])[:3, 3] - origin))
                    substep_neighbor_peak[role] = max(substep_neighbor_peak.get(role, 0.), shift)
                    if shift > .0015:
                        raise guard_module.Rejected(f"{role} bottle exceeded 1.5 mm at a physics substep")
        finally:
            bound = attached.get(id(guard))
            if (bound is not None and not errors and (guard.phase == "open_approach" or tight_neighbor_audit)
                    and args.first_command <= guard.guard_commands <= args.last_command):
                try:
                    rows.append(capture(guard, *bound, matrix, guard.guard_substeps))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")

    def step(guard, arm, grip=None, *, head=None):
        if args.wake_cola_at_command == guard.guard_commands + 1:
            if id(guard) not in attached or grip is not None or head is not None or np.max(
                    abs(np.asarray(arm) - guard.hold.joints_now()[4:11])) > .00010:
                raise guard_module.Rejected("manual wake requires a stationary arm and the verified three bottles")
            rigids = attached[id(guard)][3]
            before = {role: rigid_readback(rigid) for role, rigid in rigids.items()}
            for rigid in rigids.values():
                rigid.wake_up()
            after = {role: rigid_readback(rigid) for role, rigid in rigids.items()}
            wake_actions.append(dict(command=guard.guard_commands + 1, before=before, after=after))
        return original_step(guard, arm, grip, head=head)

    LiveGuard.__init__, LiveGuard.inspect, LiveGuard.step = init, inspect, step
    sys.argv = [str(args.runner), *remaining]
    try:
        runner.main()
    finally:
        LiveGuard.__init__, LiveGuard.inspect, LiveGuard.step = original_init, original_inspect, original_step
        if not rows and not errors:
            errors.append("verified approach did not reach the requested trace window")
        args.audit.write_text(json.dumps(dict(offline_truth_only=True, diagnostic_solver_iterations=iterations,
                                              cola_velocity_iterations=velocity_iterations,
                                              guarded_substep_neighbor_peak_m=substep_neighbor_peak,
                                              initial_actor_dynamics=initial, wrist_contact_offsets=offsets,
                                              stationary_wake_actions=wake_actions, audit_errors=errors, rows=rows),
                                        allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
