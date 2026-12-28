import unittest

import numpy as np

from audit_depth_grasp_live_handoff import compare_archived, handoff_budget


class HandoffBudgetTest(unittest.TestCase):
    def test_bounded_acceleration_uses_previous_motion_instead_of_zero_velocity(self):
        targets=np.zeros((4,7))
        targets[:,0]=np.cumsum([.025,.019,.013,.007])
        result=handoff_budget([-.031,0.,0.,0.,0.,0.,0.],np.zeros(7),targets)
        self.assertAlmostEqual(result["incoming_motion_rad_s"],.62)
        self.assertAlmostEqual(result["execution_velocity_rad_s"],.5)
        self.assertAlmostEqual(result["execution_acceleration_rad_s2"],2.4)

    def test_archive_keeps_all_expert_tails_while_admitting_new_handoff(self):
        raw=[dict(sha256=x) for x in ("first","second","third")]
        archive=dict(actor="lane-a",accepted=True,replayed_rows=raw,
                     recordings=[raw[0],raw[1],dict(sha256="third-with-opening")])
        newer=dict(archive,recordings=[dict(sha256="first-with-handoff"),*archive["recordings"][1:]],
                   replayed_first_handoff=dict(base_sha256="first"))
        compare_archived(archive,newer)
        newer["replayed_rows"]=raw[:1]+[dict(sha256="altered"),raw[2]]
        with self.assertRaisesRegex(ValueError,"expert tail"):
            compare_archived(archive,newer)
