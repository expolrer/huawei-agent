"""Rebuild a geometry-only planning start from a recorded vision and joint snapshot."""

import numpy as np

from recovery import Rejected


def read_held_state_for_planning(checker, receipt):
    """Verify frame and chain equivalence; do not write actual simulator joints."""
    joints=np.asarray(receipt["planning_start_joints"],dtype=float)
    previous=np.asarray(receipt["preceding_arm_command"],dtype=float)
    current=checker.start.copy()
    ix=np.asarray(checker.indices)
    if (joints.shape!=current.shape or previous.shape!=(7,) or not np.isfinite(joints).all()
            or not np.isfinite(previous).all() or not np.array_equal(ix,receipt["arm_indices"])):
        raise Rejected("held snapshot and archived arm have inconsistent joint identities")
    fixed=np.ones(len(joints),dtype=bool)
    fixed[ix]=False
    fixed[checker.jaws]=False
    error=float(np.max(abs(joints[fixed]-current[fixed]),initial=0.))
    if error>.002 or np.max(abs(previous-joints[ix]))>.006:
        raise Rejected("held snapshot changed fixed joints or has no continuous incoming arm command")
    frame=np.asarray(receipt["slot_from_plan"],dtype=float)
    payload=np.asarray(receipt["visual_start_payload_slot"],dtype=float)
    attachment=np.asarray(receipt["attachment"],dtype=float)
    for pose in (frame,payload,attachment):
        if (pose.shape!=(4,4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3],[0.,0.,0.,1.],atol=1e-7)
                or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=2e-5)
                or np.linalg.det(pose[:3,:3])<.9999):
            raise Rejected("non-rigid held snapshot transform")
    frame_error=float(np.max(abs(frame@checker.scene.plan_from_slot-np.eye(4))))
    if frame_error>.001:
        raise Rejected("rebuilt shelf and held snapshot have different planning frames")
    pn=checker.pp.pinocchio_model
    pn.compute_forward_kinematics(joints)
    wrist=pn.get_link_pose(checker.pp.move_group_link_id).to_transformation_matrix()
    expected=checker.scene.plan_from_slot@payload@attachment
    wrist_error=float(np.max(abs(wrist-expected)))
    if wrist_error>.001:
        raise Rejected("measured joint state and stored held-payload transform disagree after rebuild")
    return dict(status="held_snapshot_matches_planning_chain",fixed_joint_max_error=error,
                frame_max_error=frame_error,wrist_transform_max_error=wrist_error,simulation_steps=0,
                measured_joints=joints,preceding_command=previous)
