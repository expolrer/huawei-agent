import unittest

import numpy as np

from align_depth_grasp_opening import OPENING_STEPS, prepend_opening
from depth_grasp_contract import EXECUTION_CHUNK, action_window


class OpeningAlignmentTest(unittest.TestCase):
    def data(self):
        tail = dict(stamp_s=np.arange(10) / 20, phase=np.uint8([0, 0, 0, 1, 1, 2, 3, 3, 3, 3]),
                    action=np.full((10, 8), .2, dtype=np.float32),
                    state=np.full((10, 8), .1, dtype=np.float32),
                    head_mask=np.ones((10, 2, 2), dtype=np.uint8))
        prep = [dict(stamp_s=np.float64(t / 20), phase=np.uint8(0),
                     action=np.full(8, t / 20, dtype=np.float32),
                     state=np.full(8, (t + 1) / 20, dtype=np.float32),
                     head_mask=np.ones((2, 2), dtype=np.uint8)) for t in range(OPENING_STEPS)]
        return tail, prep

    def test_first_executed_chunk_comes_from_real_preparation(self):
        tail, prep = self.data()
        result = prepend_opening(tail, prep, 20)
        actions, valid = action_window(result["action"], 0)
        np.testing.assert_array_equal(actions[:EXECUTION_CHUNK], [f["action"] for f in prep[:EXECUTION_CHUNK]])
        self.assertTrue(valid.all())
        for key in tail:
            if key != "stamp_s":
                np.testing.assert_array_equal(result[key][OPENING_STEPS:], tail[key])
        np.testing.assert_allclose(np.diff(result["stamp_s"]), .05, rtol=0, atol=1e-8)

    def test_rejects_missing_or_reordered_observations(self):
        tail, prep = self.data()
        with self.assertRaises(ValueError):
            prepend_opening(tail, prep[1:], 20)
        with self.assertRaises(ValueError):
            prepend_opening(tail, prep[::-1], 20)
        prep[0]["head_mask"] = np.ones((2, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            prepend_opening(tail, prep, 20)
