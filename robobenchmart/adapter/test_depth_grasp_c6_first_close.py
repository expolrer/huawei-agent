import unittest

from audit_depth_grasp_c6_first_close import classify


class FirstCloseTimingTest(unittest.TestCase):
    def test_compares_first_strong_command_not_last(self):
        self.assertEqual(classify([1, -.8, 1, -.9, -.9, -.9], 3), "early")
        self.assertEqual(classify([1, 1, 1, -.8, -.9, -.9], 3), "on_time")
        self.assertEqual(classify([1, 1, 1, 1, -.9, -.9], 3), "late")

    def test_moderate_close_is_not_a_strong_close(self):
        self.assertEqual(classify([1, 1, 1, -.5, -.3, 0], 3), "no_strong_close")

    def test_rejects_bad_shape_evidence_or_expected_index(self):
        for grip, offset in (([1]*5, 0), ([1]*6, 6), ([1]*5+[float("nan")], 0)):
            with self.subTest(grip=grip, offset=offset), self.assertRaises(ValueError):
                classify(grip, offset)
