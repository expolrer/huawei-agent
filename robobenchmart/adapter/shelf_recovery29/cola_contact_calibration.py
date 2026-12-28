"""Check the installed PhysX contact reports on a simple static support."""

import argparse
import json

import numpy as np
import sapien


def run(*, compound=False, offset=0.):
    if compound:
        sapien.physx.set_shape_config(contact_offset=.02, rest_offset=0.)
    scene = sapien.Scene()
    scene.set_timestep(.01)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[.23, .23, .025])
    if compound:
        builder.add_box_collision(pose=sapien.Pose([.085, 0., .085]),
                                  half_size=[.025, .23, .12])
    builder.set_initial_pose(sapien.Pose([offset, 0., -.025]))
    floor = builder.build_static(name="calibration_floor")
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[.04, .04, .06])
    builder.set_initial_pose(sapien.Pose([offset, 0., .09]))
    body = builder.build(name="calibration_body")
    proxy = body.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    proxy.set_mass(.7)
    for _ in range(250):
        scene.step()
    proxy.wake_up()
    rows = []
    for _ in range(20):
        scene.step()
        impulse = np.zeros(3)
        normals, gaps = [], []
        for pair in scene.get_contacts():
            names = [getattr(actor, "entity", actor).name for actor in pair.bodies]
            if sorted(names) != sorted([body.name, floor.name]):
                raise ValueError("unexpected body in unloaded block calibration")
            sign = 1 if names[0] == body.name else -1
            for point in pair.points:
                impulse += sign * np.array(point.impulse, dtype=float)
                normals.append((sign * np.array(point.normal, dtype=float)).tolist())
                gaps.append(float(point.separation))
        rows.append(dict(impulse_ns=impulse.tolist(), normals=normals, separations_m=gaps))
    scalar_mass = float(proxy.mass)
    gravity = np.asarray(scene.physx_system.get_config().gravity, dtype=float)
    force = np.mean([r["impulse_ns"] for r in rows], axis=0) / .01
    return dict(compound=compound, x_offset_m=offset, mass_kg=scalar_mass, gravity_world_m_s2=gravity.tolist(),
                support_force_world_n=force.tolist(), expected_n=(-scalar_mass * gravity).tolist(),
                force_error_n=(force + scalar_mass * gravity).tolist(), samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compound", action="store_true")
    parser.add_argument("--offset", type=float, choices=(0., 16.8), default=0.)
    args = parser.parse_args()
    print(json.dumps(run(compound=args.compound, offset=args.offset), indent=2, allow_nan=False))
