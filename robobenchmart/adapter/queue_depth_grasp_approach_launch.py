"""Train one isolated approach-launch loss variant after the existing GPU0 queue."""

import argparse

from queue_depth_grasp_endpoint_probe import ROOT
from queue_depth_grasp_joint_velocity import HELPERS as COMMON


QUEUE=tuple(ROOT/f"depth_grasp_pilot50_{name}" for name in (
    "eval_import_recovery_v01","handoff_corrective_dit_v02","next_rows_dit_v02","rear_idle_control_v02",
    "gripper_transition_dit_v01","timing_replacement_dit_v01","pose_recovery_dit_v01","opening_arm_supervision_dit_v02",
    "retirement_timing_probe_v01","second_retirement_dit_v01","confirmed_hold_dit_v01","live_successor_probe_v01"))
OUT=ROOT/"depth_grasp_pilot50_approach_launch_dit_v01"
SCRIPT="queue_depth_grasp_approach_launch.py"
HELPERS=(*COMMON,"queue_depth_grasp_joint_velocity.py")
OVERLAY=("queue_depth_grasp_transition_supervision.py","depth_grasp_approach_launch.py","depth_grasp_opening_supervision.py",
         "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py")


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,QUEUE[-1],SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py","audit_depth_grasp_version_pairs.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if p.parse_args().worker:
        from queue_depth_grasp_transition_supervision import worker
        worker(out=OUT,queue=QUEUE,approach_launch=True)
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
