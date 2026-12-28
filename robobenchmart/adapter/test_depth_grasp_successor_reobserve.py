import unittest

import numpy as np

from depth_grasp_successor_reobserve import successor_home


class SuccessorReobserveTest(unittest.TestCase):
    def setUp(self):
        self.lane = [dict(row=i, actor=f"bottle-{i}") for i in (1, 2, 3)]
        self.good = dict(state=[0.] * 7 + [.04], actor="bottle-2")

    def test_unchanged_without_explicit_diagnostic(self):
        self.assertIsNone(successor_home(None, self.lane))
        self.assertIsNone(successor_home({"prefix_steps": 54}, self.lane))

    def test_only_accepts_finite_second_row_arrival_with_open_fingers(self):
        np.testing.assert_array_equal(successor_home({"successor_reacquire": self.good}, self.lane),
                                      self.good["state"])
        for bad in (dict(self.good, actor="bottle-3"),
                    dict(self.good, state=[0.] * 7 + [.02]),
                    dict(self.good, state=[float("nan")] * 7 + [.04])):
            with self.assertRaises(ValueError):
                successor_home({"successor_reacquire": bad}, self.lane)
