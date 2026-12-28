import unittest

import numpy as np

from audit_depth_grasp_label_coverage import label_coverage


class PhaseLabelCoverageTest(unittest.TestCase):
    def test_counts_only_valid_future_labels_and_actual_duplicate_uses(self):
        phase=np.array([0,0,0,1,2,2,3,3])
        action=np.zeros((len(phase),8))
        action[:,7]=[1,1,1,-.5,-1,.5,-1,-1]
        out=label_coverage(phase,action)
        self.assertEqual(out["full_horizon"]["rows_total"],36)
        self.assertEqual(out["full_horizon"]["phase_rows"],[6,4,11,15])
        chunk=out["executed_prefix"]
        self.assertEqual(chunk["rows_total"],33)
        self.assertEqual(chunk["first_close_action_rows"],4)
        self.assertEqual(chunk["hold_full_close_rows"],17)
        self.assertEqual(chunk["hold_positive_grip_rows"],6)

    def test_detects_reversed_phase_order(self):
        with self.assertRaisesRegex(ValueError,"phase order"):
            label_coverage([0,1,3,2],np.zeros((4,8)))
