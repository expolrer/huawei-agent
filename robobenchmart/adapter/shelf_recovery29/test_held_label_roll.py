import unittest

from held_label_roll import agree_on_roll


class LabelRollTests(unittest.TestCase):
    def test_two_views_with_agreeing_heldout_angle(self):
        scores = [[.8, .3, .1], [.9, .4, .2]]
        result = agree_on_roll([12., 45., 192.], scores, scores)
        self.assertEqual(result["status"], "multi_view_label_roll_supported")
        self.assertEqual(result["best_angle_deg"], 12.)
        self.assertFalse(result["motion_authorized"])

    def test_preserves_nearly_repeated_labels(self):
        scores = [[.8, .81, .1], [.9, .88, .2]]
        result = agree_on_roll([12., 192., 45.], scores, scores)
        self.assertEqual(result["status"], "label_roll_ambiguous")

    def test_leaving_one_view_out_reveals_conflict(self):
        train = [[.95, .49, .3], [.58, .78, .3]]
        held = [[.9, .42, .3], [.5, .72, .3]]
        result = agree_on_roll([0., 180., 90.], train, held)
        self.assertEqual(result["status"], "label_roll_ambiguous")
        self.assertTrue(any(not x["matches_global_mode"] for x in result["leave_one_view_out"]))


if __name__ == "__main__":
    unittest.main()
