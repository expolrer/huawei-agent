from itertools import product
import unittest
import numpy as np
from side_clearance_review import projected_support, sweep_review


class SideClearance(unittest.TestCase):
    def setUp(self):
        self.v=np.array(list(product([-.003,.003],[-.004,.004],[0.,.1])))
        self.obstacles={"can":([.106,0,0],self.v)}

    def test_spin_and_reversed_tip(self):
        for sign in (-1,1):
            axis=[sign,0,0]
            d=projected_support(self.v,axis,np.array([axis,[0,1,0],[-sign,0,0]]))
            np.testing.assert_allclose(d,[.1,.005,0],atol=1e-10)

    def test_endpoint_not_permission(self):
        result=sweep_review(self.v,[0,0,0],[1,0,0],self.obstacles,[[-4,0],[130,0]])
        row=result["neighbors"][0]
        self.assertFalse(result["motion_authorized"])
        self.assertAlmostEqual(row["start_mm"],1)
        self.assertAlmostEqual(row["end_mm"][0],5)
        self.assertAlmostEqual(row["sweep_mm"][0],1)
        self.assertGreater(row["end_mm"][1],0)
        self.assertLess(row["sweep_mm"][1],0)

    def test_missing_or_invalid_input(self):
        for obs,axis in [({},[1,0,0]),(self.obstacles,[0,0,0]),(self.obstacles,[np.nan,0,0])]:
            with self.assertRaises(ValueError):
                sweep_review(self.v,[0,0,0],axis,obs,[[1,1]])
