import unittest

from audit_depth_grasp_paired_path import precontact_prefix, precontact_progress


class PairedPathTest(unittest.TestCase):
    def test_until_end_distinguishes_delayed_arrival_from_stop_and_off_path_progress(self):
        def q(x,y=0.):
            return [x,y]+[0.]*5
        reference=[q(0.),q(.5),q(1.)]
        delayed=precontact_progress(reference,[q(0.),q(.25),q(.25),q(.8),q(.95)],2)
        self.assertEqual(delayed["paired_step_progress"],.25)
        self.assertEqual(delayed["first_at_ninety_percent_within_path_band"],4)
        slow=precontact_progress(reference,[q(0.),q(.25),q(.25),q(.25),q(.25)],2)
        self.assertIsNone(slow["first_at_ninety_percent_within_path_band"])
        missed=precontact_progress(reference,[q(0.),q(.25),q(.95,.2)],2)
        self.assertEqual(missed["maximum_progress"],.95)
        self.assertIsNone(missed["first_at_ninety_percent_within_path_band"])
        off_path=precontact_progress(reference,[q(0.),q(.25),q(.5)]+[q(.95,.2)]*6,2)
        self.assertEqual(off_path["first_sustained_path_departure"]["start_step"],3)

    def test_prefix_ends_at_first_guard_failure_even_if_later_frames_look_valid(self):
        good=dict(phase=0,completed_guard_step=True,contacts=[],event=dict(held=False,target_neighbor_contact=False))
        first=dict(good,step=1,measured_arm=[.01]*7)
        blocked=dict(good,step=2,completed_guard_step=False)
        later=dict(good,step=3,measured_arm=[.02]*7)
        self.assertEqual(precontact_prefix([first,blocked,later]),[[.01]*7])
        with self.assertRaisesRegex(ValueError,"control-step sequence"):
            precontact_prefix([first,later])
