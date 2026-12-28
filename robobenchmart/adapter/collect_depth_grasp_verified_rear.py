"""Recheck rear-item collision depth using a separating axis during withdrawal."""
import types

import numpy as np

def signed_axis_gap(front_vertices, rear_vertices, axis):
    """A positive projection gap certifies separation of the complete convex sets."""
    front, rear, axis = map(np.asarray, (front_vertices, rear_vertices, axis))
    if (front.ndim != 2 or rear.ndim != 2 or front.shape[1] != 3 or
            rear.shape[1] != 3 or not len(front) or not len(rear) or
            axis.shape != (3,) or not all(np.isfinite(a).all() for a in (front, rear, axis)) or
            not np.isclose(np.linalg.norm(axis), 1., atol=1e-6)):
        raise ValueError("Invalid geometry for rear-item separation check")
    return float(np.min(rear @ axis) - np.max(front @ axis))


def convex_vertices(obj):
    from mplib.collision_detection.fcl import Convex

    blocks = []
    for shape in obj.shapes:
        geometry = shape.get_collision_geometry()
        if not isinstance(geometry, Convex):
            return None
        m = shape.pose.to_transformation_matrix()
        blocks.append(np.asarray(geometry.get_vertices()) @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(blocks) if blocks else None


def install(collect):
    original_path = collect.path_for
    original_depths = collect.contact_depths
    original_validate = collect.validate_contact_escape

    def verified_path(cap, planner, goal, allow_finger=False, escape=False):
        rear_name = getattr(cap, "rear_collision_name", None)
        if not escape or rear_name is None:
            return original_path(cap, planner, goal, allow_finger, escape)
        target_name = collect.collect.get_fcl_object_name(cap.actor)
        pair = tuple(sorted((target_name, rear_name)))
        axis = planner.world_from_plan.to_transformation_matrix()[:3, :3].T @ cap.inward
        logged = False

        def certified_depths(world):
            nonlocal logged
            depths = original_depths(world)
            if pair not in depths:
                return depths
            held, rear = world.get_attached_object(target_name), world.get_object(rear_name)
            if held is None or rear is None:
                return depths
            vertices, obstacles = convex_vertices(held.get_object()), convex_vertices(rear)
            if vertices is not None and obstacles is not None:
                gap = signed_axis_gap(vertices, obstacles, axis)
                # Keep the pair in the per-step escape audit, with zero certified penetration.
                if gap > 1e-5:
                    if not logged:
                        print(f"REAR_SEPARATION {pair!r} gap_m={gap:.9f} "
                              f"reported_depth_m={depths[pair]:.9f}", flush=True)
                        logged = True
                    depths[pair] = 0.
            return depths

        validate = types.FunctionType(original_validate.__code__,
                                      dict(original_validate.__globals__, contact_depths=certified_depths))
        path = types.FunctionType(original_path.__code__,
                                  dict(original_path.__globals__, contact_depths=certified_depths,
                                       validate_contact_escape=validate))
        return path(cap, planner, goal, allow_finger, escape)

    collect.path_for = verified_path


def main():
    import fcntl
    import shutil

    import collect_depth_grasp_pilot as collect

    with (collect.ROOT / "data/after_contact_collection.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if shutil.disk_usage(collect.ROOT).free < 8 * 1024**3:
            raise RuntimeError("Less than 8 GiB free; refusing to start collection")
        collect.initialize_sim()
        install(collect)
        collect.main()


if __name__ == "__main__":
    main()
