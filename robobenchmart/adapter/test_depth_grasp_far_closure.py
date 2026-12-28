import unittest

import numpy as np

from audit_depth_grasp_far_closure import observe, score_folds


class FarClosureTest(unittest.TestCase):
    def test_unknown_depth_does_not_prove_near_or_far(self):
        self.assertEqual(observe(float("nan"),.18),"unknown_depth")
        self.assertEqual(observe(.18,.18),"not_vetoed")
        self.assertEqual(observe(.21,.18),"outside_close_envelope")

    def test_held_column_cannot_expand_its_own_close_envelope(self):
        episodes=[]
        for i,d in enumerate((.08,.16,.25),1):
            values=np.r_[np.full(18,.3),np.full(6,.09),d]
            episodes.append(dict(group=(2,i),actor=str(i),sku=str(i),row=1,close=24,distance=values))
        result=score_folds(episodes,.03)
        self.assertAlmostEqual(result[-1]["close_upper_m"],.19)
        self.assertEqual(result[-1]["recorded_close_state"],"outside_close_envelope")
        self.assertEqual(result[-1]["last_open_window"],{"not_vetoed":6})
        self.assertEqual(result[-1]["early_approach"],{"outside_close_envelope":5})
