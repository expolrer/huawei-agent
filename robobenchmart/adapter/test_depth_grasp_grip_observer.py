import unittest

from depth_grasp_grip_observer import ApertureHoldCandidate


class GripperApertureEvidenceTest(unittest.TestCase):
    def test_empty_claw_never_triggers_and_six_supported_steps_are_required(self):
        observer=ApertureHoldCandidate()
        for t in range(1,20):
            self.assertFalse(observer.observe(t,-1.,.00024))
        for t in range(20,25):
            self.assertFalse(observer.observe(t,-.95,.030))
        self.assertTrue(observer.observe(25,-.95,.0303))

    def test_invalid_or_missing_observation_breaks_consecutive_evidence(self):
        for action,aperture in ((.5,.030),(-1.,float('nan'))):
            observer=ApertureHoldCandidate()
            for t in range(1,6):
                self.assertFalse(observer.observe(t,-1.,.030))
            self.assertFalse(observer.observe(6,action,aperture))
            self.assertFalse(observer.observe(7,-1.,.03))
        observer=ApertureHoldCandidate()
        for t in range(1,6):
            self.assertFalse(observer.observe(t,-1.,.030))
        self.assertFalse(observer.observe(7,-1.,.030))

    def test_aperture_change_does_not_count_as_stationary_hold(self):
        observer=ApertureHoldCandidate()
        observed=[observer.observe(t,-1.,.020+t*.0005) for t in range(1,10)]
        self.assertFalse(any(observed))
