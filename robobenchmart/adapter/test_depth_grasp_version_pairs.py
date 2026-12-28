import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from audit_depth_grasp_version_pairs import compare_first_retirement, geometry_failure, paired_commands


def pick(error):
    item=dict(actor="A",row=1,initial_fingerprint=dict(arm=[0.]*8))
    log=dict(preparation=[], steps=[dict(completed_guard_step=True,command_arm=[error]*7,
                                        measured_arm=[error]*7) for _ in range(12)])
    return item,log


class VersionPairTest(unittest.TestCase):
    @patch("depth_grasp_return_pairing.load")
    def test_first_exit_loss_requires_replay_evidence_and_identical_start(self,load):
        lane=[dict(actor=k) for k in "ABC"]
        limits=dict(maximum_future_translation_m=.002,maximum_future_rotation_deg=2.)
        proof=dict(row=1,actor="A",error=None,held_clear=True,retired_after_verified_exit=True,
                   initial_fingerprint=dict(arm=[0.]*8),steps=6,trace="first.json",
                   future_pose_peaks_m_deg={"B":[.001,1.],"C":[.001,1.]})
        load.return_value=dict(preparation=[],steps=[dict(completed_guard_step=True,contacts=[],
            event=dict(held=True,clearance_m=.02,target_neighbor_contact=False)) for _ in range(6)])
        old=(Path("old"),dict(reset_after_start=False,rows=[proof]))
        stopped=dict(proof,held_clear=False,retired_after_verified_exit=False,error="Future row disturbed")
        new=(Path("new"),dict(reset_after_start=False,rows=[stopped]))
        self.assertEqual(compare_first_retirement(old,new,lane,limits),"lost")
        self.assertEqual(compare_first_retirement(new,old,lane,limits),"gained")
        self.assertEqual(compare_first_retirement(old,old,lane,limits),"preserved")
        stopped["initial_fingerprint"]=dict(arm=[.001]*8)
        self.assertEqual(compare_first_retirement(old,new,lane,limits),"different_start")
        stopped["initial_fingerprint"]=proof["initial_fingerprint"]
        proof["future_pose_peaks_m_deg"]["C"][1]=2.01
        with self.assertRaisesRegex(ValueError,"both future targets"):
            compare_first_retirement(old,new,lane,limits)

    def test_a_different_start_or_reference_must_not_count(self):
        old=[pick(0.),pick(.08)]
        new=[pick(0.),pick(.02)]
        matched=paired_commands(old,new)
        self.assertEqual(matched["prefixes"][12]["command_arm_mae_rad"],[.08,.02])
        changed=copy.deepcopy(new)
        changed[0][1]["steps"][6]["command_arm"][0]=.01
        by_prefix=paired_commands(old,changed)
        self.assertEqual(by_prefix["reference_mismatch"],[12])
        self.assertEqual(set(by_prefix["prefixes"]),{1,6})
        changed[1][0]["initial_fingerprint"]["arm"][0]=.01
        self.assertFalse(paired_commands(old,changed)["prefixes"])

    def test_guard_stops_are_not_filled_and_ik_attempts_are_not_unreachability(self):
        newer=[pick(0.),pick(.02)]
        newer[1][1]["steps"][9]["completed_guard_step"]=False
        self.assertEqual(set(paired_commands([pick(0.),pick(.08)],newer)["prefixes"]),{1,6})
        trial=dict(completed_without_prior_row_disturbance=False,rows=[dict(error="No feasible approach",
            plan_audit=dict(high_entry_plans=[dict(accepted=False,error="connected insertion IK at grasp endpoint: no solution")]))])
        self.assertEqual(geometry_failure(trial),"all_tested_grasp_endpoint_ik_failed")
        trial["rows"][0]["plan_audit"]["high_entry_plans"].append(dict(accepted=False,error="Retiming failed"))
        self.assertEqual(geometry_failure(trial),"failed_approach_mixed_reasons")
