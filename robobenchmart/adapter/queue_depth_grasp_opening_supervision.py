"""Run the isolated opening-arm supervision comparison after the existing GPU0 queue."""

import argparse

from queue_depth_grasp_endpoint_probe import ROOT
from queue_depth_grasp_transition_supervision import HELPERS as SHARED_HELPERS
from queue_depth_grasp_transition_supervision import OUT as GRIPPER, QUEUE as EARLIER


POSE=ROOT/"depth_grasp_pilot50_pose_recovery_dit_v01"
QUEUE=(*EARLIER,GRIPPER,ROOT/"depth_grasp_pilot50_timing_replacement_dit_v01",POSE)
OUT=ROOT/"depth_grasp_pilot50_opening_arm_supervision_dit_v02"
SCRIPT="queue_depth_grasp_opening_supervision.py"
HELPERS=(*SHARED_HELPERS,"queue_depth_grasp_transition_supervision.py")
OVERLAY=("queue_depth_grasp_transition_supervision.py","depth_grasp_opening_supervision.py",
         "train_depth_grasp_rebuilt_dit.py","evaluate_depth_grasp_rebuilt_scene.py")


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline

    stage_pipeline(encoded,OUT,QUEUE,POSE,SCRIPT,HELPERS,OVERLAY,
                   ("audit_depth_grasp_rollout_comparison.py","audit_depth_grasp_version_pairs.py"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if parser.parse_args().worker:
        from queue_depth_grasp_transition_supervision import worker
        worker(out=OUT,queue=QUEUE,opening_arm=True)
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline

        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
