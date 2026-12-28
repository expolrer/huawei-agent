"""Finite-force position hold for the simulated Fetch's three planar joints."""
import numpy as np


BASE_HOLD = dict(
    mode="planar_position_hold_after_arrival",
    joint_names=["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"],
    stiffness=[12000., 12000., 10000.],
    damping=[1000., 1000., 1000.],
    force_limit=[500., 500., 500.],
)


def hold_arrival_pose(env):
    base = env.unwrapped.agent.controller.controllers["base"]
    if list(base.config.joint_names) != BASE_HOLD["joint_names"] or base.sets_target_qpos:
        raise ValueError("Expected the original Fetch planar velocity controller")
    if (not np.allclose(base.config.damping, BASE_HOLD["damping"]) or
            not np.allclose(base.config.force_limit, BASE_HOLD["force_limit"]) or
            base.config.drive_mode != "force"):
        raise ValueError("Original damping or force limit differs from the locked base-hold protocol")
    arrival = base.qpos.clone()
    if arrival.shape != (1, 3) or not bool(arrival.isfinite().all()):
        raise ValueError("Expected one finite simulation arrival pose")
    base.articulation.set_joint_drive_targets(arrival, base.joints, base.active_joint_indices)
    for joint, k, d, limit in zip(base.joints, BASE_HOLD["stiffness"],
                                  BASE_HOLD["damping"], BASE_HOLD["force_limit"]):
        # The velocity controller continues to supply zero velocity, not a new position.
        joint.set_drive_properties(k, d, force_limit=limit, mode="force")
    return arrival[0].cpu().tolist()
