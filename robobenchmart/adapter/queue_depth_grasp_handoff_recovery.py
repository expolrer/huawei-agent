"""Queue re-collection of guarded brake supervision after the active GPU0 comparisons."""

import argparse

from queue_depth_grasp_endpoint_probe import ROOT
from queue_depth_grasp_late_recovery import HELPERS as EARLIER_HELPERS, OVERLAY as LATE_OVERLAY, OUT as LATE, worker


OUT = ROOT/"depth_grasp_pilot50_handoff_corrective_dit_v02"
QUEUE = (ROOT/"depth_grasp_pilot50_eval_import_recovery_v01",)
SCRIPT = "queue_depth_grasp_handoff_recovery.py"
HELPERS = (*EARLIER_HELPERS, "queue_depth_grasp_late_recovery.py")
OVERLAY = (*LATE_OVERLAY, "depth_grasp_recovery_handoff.py", "collect_depth_grasp_uninterrupted.py",
           "audit_depth_grasp_rollout_comparison.py", "queue_depth_grasp_late_recovery.py")


def stage(encoded):
    from queue_depth_grasp_joint_velocity import stage_pipeline
    stage_pipeline(encoded,OUT,QUEUE,LATE,SCRIPT,HELPERS,OVERLAY,("audit_depth_grasp_version_pairs.py",))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deploy",action="store_true")
    mode.add_argument("--worker",action="store_true")
    if parser.parse_args().worker:
        worker(OUT,QUEUE,record_handoff=True)
    else:
        from queue_depth_grasp_joint_velocity import deploy_pipeline
        deploy_pipeline(SCRIPT,HELPERS,OVERLAY)
