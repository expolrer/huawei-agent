import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from audit_depth_grasp_first_close_timing import query_after
from depth_grasp_frontlock_admission import SlotEnvelope
from depth_grasp_frontlock_handoff import PickCounter, observe_pick
from depth_grasp_frontlock_mask import overlap_metrics, visible_mask


class HandoffTests(unittest.TestCase):
    def pick(self, ys, counts=None, wrist=None, inventory=0):
        y = np.asarray(ys)
        if counts is None:
            counts = [(10, 10)] * len(y)
        frames = [((0., a, .03), c) for a, c in zip(y, counts)]
        w = np.column_stack((np.zeros_like(y), y if wrist is None else wrist))
        return observe_pick(frames, w, np.full(len(y), .03),
                            SlotEnvelope(.06, .02), inventory)

    def test_six_terminal_frames(self):
        r = self.pick([.05] + [-.06] * 6)
        self.assertEqual(r["witness"], [False] * 6 + [True])
        self.assertEqual(r["first_witness_frame"], 6)

    def test_not_latched(self):
        r = self.pick([.05] + [-.06] * 7, [(10, 10)] * 7 + [(7, 10)])
        self.assertEqual(r["first_witness_frame"], 6)
        self.assertFalse(r["terminal_witness"])

    def test_stationary_wrist(self):
        r = self.pick([.05] + [-.06] * 8, wrist=[.05] * 9)
        self.assertIsNone(r["first_witness_frame"])

    def test_unknown_or_wrong_inventory(self):
        for inventory in (None, 1):
            r = self.pick([.05] + [-.06] * 7, inventory=inventory)
            self.assertFalse(any(r["witness"]))

    def test_missing_retirement_blocks_all_future_rows(self):
        ledger = PickCounter()
        def resolve(exit_ok):
            return ledger.resolve(admitted=True, terminal_witness=True,
                                  independently_verified_exit=exit_ok)
        self.assertTrue(resolve(True))
        self.assertFalse(resolve(False))
        self.assertFalse(resolve(True))
        self.assertEqual(ledger.removed, 1)

    def test_query_requires_next_action(self):
        self.assertEqual([s for s in range(108, 115) if query_after(s, 120, 6)], [108, 114])
        self.assertFalse(query_after(114, 114, 6))


class MaskTests(unittest.TestCase):
    def project(self, points, pixels, seeds):
        pts = SimpleNamespace(xyz=np.asarray(points, float).reshape(-1, 3),
                              pixel=np.asarray(pixels, dtype=int))
        with patch("depth_grasp_frontlock_mask.point_support", return_value=pts):
            return visible_mask(np.zeros((8, 8)), None, None, None, (0., 0., .03),
                                np.asarray(seeds, int), .06, .14)

    def test_only_supported_component(self):
        pixels = [0, 1, 2, 8, 9, 10, 16, 17, 62, 63]
        result = self.project([[0., 0., .06]] * 10, pixels, pixels[:8])
        self.assertEqual(result.sum(), 8)
        self.assertFalse(result[7, 7])

    def test_no_raw_points_or_too_few_seeds(self):
        self.assertFalse(self.project([], [], list(range(8))).any())
        self.assertFalse(self.project([[0., 0., .05]] * 7, range(7), range(7)).any())

    def test_no_visible_truth_not_perfect_iou(self):
        zero = np.zeros((2, 8, 8), dtype=np.uint8)
        truth = zero.copy()
        truth[1, 0, 0] = 1
        results = overlap_metrics(zero, truth)
        self.assertIsNone(results[0]["iou"])
        self.assertEqual(results[1]["iou"], 0.)

    def test_reject_unaligned_or_nonbinary_truth(self):
        a = np.zeros((2, 8, 8), dtype=np.uint8)
        for b in (a[:1], a + 2):
            with self.assertRaises(ValueError):
                overlap_metrics(a, b)


if __name__ == "__main__":
    unittest.main()
