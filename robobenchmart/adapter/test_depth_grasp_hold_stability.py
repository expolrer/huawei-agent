import unittest

from audit_depth_grasp_hold_stability import first_hold_window, guarded_withdrawal_metrics, loss_timeline, withdrawal_onset


class HoldStabilityEvidenceTest(unittest.TestCase):
    @staticmethod
    def trace(held, rigid):
        return [dict(completed_guard_step=True,contacts=[],event={"held":ok},measured_tcp_xyz=[i*.01,0.,0.],
                     measured_tcp_quat=[1.,0.,0.,0.],target_xyz=[.10+(i*.01 if rigid else 0.),0.,0.],
                     command_gripper=-.98,measured_gripper=.03,phase=int(i>=6)*2) for i,ok in enumerate(held)]

    def test_rigid_world_motion_does_not_count_as_slip(self):
        result=first_hold_window(self.trace([True]*6+[False],True))
        self.assertAlmostEqual(result["target_origin_slip_in_tool_m"],0.)
        self.assertAlmostEqual(result["tcp_speed_peak_m_s"],.20)
        self.assertEqual(result["later_loss_step"],7)

    def test_a_single_missed_hold_breaks_the_initial_run(self):
        result=first_hold_window(self.trace([True]*5+[False]+[True]*6,False))
        self.assertEqual(result["first_step"],7)
        self.assertAlmostEqual(result["target_origin_slip_in_tool_m"],.05)

    def test_closing_aperture_with_target_slip_is_not_reopening(self):
        steps=self.trace([True]*8+[False],False)
        for t,a in zip(steps[5:],[.026,.024,.010,0.],strict=True):
            t["measured_gripper"]=a
        got=loss_timeline(steps,first_hold_window(steps))
        self.assertEqual(got["first_exit_command_step"],7)
        self.assertAlmostEqual(got["largest_opening_from_confirmed_hold_m"],0.)
        self.assertAlmostEqual(got["aperture_last_held_m"],.010)
        self.assertAlmostEqual(got["peak_tool_relative_slip_before_loss_m"],.02)
        self.assertAlmostEqual(got["tool_relative_slip_at_loss_m"],.03)

    def test_does_not_treat_loss_tick_opening_as_prior_reopening(self):
        steps=self.trace([True]*8+[False],True)
        steps[7]["measured_gripper"]=.032
        steps[8]["measured_gripper"]=.050
        got=loss_timeline(steps,first_hold_window(steps))
        self.assertAlmostEqual(got["largest_opening_from_confirmed_hold_m"],.002)
        self.assertAlmostEqual(got["aperture_at_loss_m"],.050)
        self.assertAlmostEqual(got["peak_tool_relative_slip_before_loss_m"],0.)

    def test_missing_post_hold_measurement_does_not_imply_a_continuous_grasp(self):
        steps=self.trace([True]*8+[False],True)
        steps[6]["completed_guard_step"]=False
        with self.assertRaisesRegex(ValueError,"unobserved or interrupted"):
            loss_timeline(steps,first_hold_window(steps))

    def test_withdrawal_onset_aligns_to_confirmed_hold_not_whole_rollout(self):
        steps=self.trace([False]+[True]*14,True)
        for i,frame in enumerate(steps):
            frame.update(command_arm=[i*.02]*7,max_command_acceleration=i*.1)
            frame["event"]["clearance_m"]=i*.004
        result=withdrawal_onset(steps,first_hold_window(steps))
        self.assertTrue(result["complete_window"])
        self.assertEqual(result["confirmed_hold_step"],7)
        self.assertAlmostEqual(result["maximum_command_speed_rad_s"],.4)
        self.assertAlmostEqual(result["maximum_command_acceleration_rad_s2"],1.4)
        self.assertAlmostEqual(result["clearance_gain_m"],.032)
        self.assertAlmostEqual(result["peak_tool_relative_slip_m"],0.)

    def test_withdrawal_measurement_stops_at_first_guard_rejected_tick(self):
        steps=self.trace([True]*14,True)
        steps[8]["completed_guard_step"]=False
        result=withdrawal_onset(steps,first_hold_window(steps))
        self.assertEqual(result,dict(confirmed_hold_step=6,observed_steps=2,complete_window=False))

    def test_strict_command_gap_is_not_mistaken_for_a_physical_release(self):
        steps=self.trace([True]*12,True)
        for i,f in enumerate(steps,1):
            f.update(step=i,command_gripper=-1.)
        steps[6]["command_gripper"]=-.989
        steps[8]["command_gripper"]=-.95
        steps[7]["command_gripper"]=-.99
        result=guarded_withdrawal_metrics(steps)
        self.assertEqual(result["above_full_close_steps"],[7,9])
        self.assertEqual(result["positive_open_commands"],0)
        self.assertAlmostEqual(result["aperture_increase_from_withdrawal_start_m"],0.)
        self.assertAlmostEqual(result["peak_tool_origin_slip_m"],0.)
        steps[8]["event"]["held"]=False
        with self.assertRaisesRegex(ValueError,"physically verified"):
            guarded_withdrawal_metrics(steps)
