from pathlib import Path
import unittest
from unittest.mock import patch

from depth_grasp_command_dynamics import ARM_DYNAMICS
from queue_depth_grasp_corrective_dynamics import verify_comparison


class CorrectiveDynamicsAuditTest(unittest.TestCase):
    def test_recomputes_full_pass_and_requires_named_same_start_pairs(self):
        original, candidate=Path("/old"),Path("/new")
        lanes=[[dict(sku=str(i),level=2,column=i)] for i in range(36)]
        references=[dict(lane[0],learned_full_pass=False) for lane in lanes]
        receipt={key:"digest" for key in ("protocol.json","summary.json","finished.json")}
        limits=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.,maximum_base_rotation_deg=1.)
        common=dict(dit_action_encoding="relative",held_out_columns=[[2,1]],trained_columns=[[2,2]])
        p=dict(common,protocol="paired_corrective_arm_dynamics_only_v1",arm_command_intervention=ARM_DYNAMICS,
               all_fixed_stock_columns=True,learned_policy_uses_simulator_planning_geometry=False,
               checkpoint_sha256="weight",rebuilt_provenance_sha256="scene",aligned_training_view_sha256="opening",
               corrective_training_view_sha256="early",no_return_reference_sha256=receipt,lanes=lanes,**limits)
        motion=dict(same_first_start=True,arm_dynamics_bound_verified_rows=1)
        sample=dict(rows=[{}],completed_without_prior_row_disturbance=False)
        summaries=[dict(row,original_full_pass=False,bounded_full_pass=False,**motion)
                   for row in (lane[0] for lane in lanes)]
        done=dict(columns=36,same_first_starts=36,paired_original_passes=0,paired_bounded_passes=0,
                  all_bounded_passes=0,promoted=False)
        files={original/"protocol.json":common,candidate/"protocol.json":p,
               candidate/"summary.json":summaries,candidate/"finished.json":done}
        with (patch("queue_depth_grasp_corrective_dynamics.read",side_effect=lambda f:files.get(f,sample)),
              patch("depth_grasp_return_pairing.read_reference",return_value=(references,receipt)) as ref,
              patch("depth_grasp_command_dynamics.paired_motion",return_value=motion),
              patch("verify_depth_grasp_lane_evidence.inspect_held_prefix",
                    return_value=dict(physical_held_exits=1,strict_held_exits=1))):
            report=verify_comparison(original,candidate)
            self.assertEqual(report["comparison"],done)
            self.assertEqual(ref.call_args.kwargs["corrective_sha"],"early")
            summaries[0]["bounded_full_pass"]=True
            with self.assertRaisesRegex(ValueError,"independent evidence"):
                verify_comparison(original,candidate)
            summaries[0]["bounded_full_pass"]=False
            summaries[0]["same_first_start"]=False
            with self.assertRaisesRegex(ValueError,"matched start"):
                verify_comparison(original,candidate)
