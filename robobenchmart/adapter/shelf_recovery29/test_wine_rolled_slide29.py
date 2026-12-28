import math
import unittest

from full_shelf_inward_support import slide_readback


def fit(x, y, tilt):
    angle = math.radians(tilt)
    return dict(origin_m=[x, y, 0.], upright=[0., math.sin(angle), math.cos(angle)])


class SlideReadbackTest(unittest.TestCase):
    def test_bottle_bottom_translates_and_tilt_stays_near_start(self):
        row = slide_readback(fit(0., -.264, 6.4), fit(.0002, -.262, 6.3), .003)
        self.assertTrue(row["inward_progress_verified"])
        self.assertAlmostEqual(row["visual_foot_inward_gain_m"], .002)

    def test_pitch_without_bottom_motion_is_not_progress(self):
        row = slide_readback(fit(0., -.264, 6.4), fit(0., -.264, 6.9), .003)
        self.assertFalse(row["inward_progress_verified"])

    def test_excess_pitch_lateral_drift_and_overshoot_are_rejected(self):
        for after in (fit(0., -.262, 7.1), fit(.0012, -.262, 6.4), fit(0., -.259, 6.4)):
            with self.subTest(after=after):
                self.assertFalse(slide_readback(fit(0., -.264, 6.4), after, .003)["inward_progress_verified"])
