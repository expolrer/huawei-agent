import unittest

import numpy as np

from audit_depth_grasp_correction_direction import (audit, correction_components, launch_observation_contrast,
                                                   mean_arm_commands, motion_window, prelaunch_components,
                                                   reference_support, select_scored_motion)
from depth_grasp_approach_launch import launch_weights
from depth_grasp_contract import ACTION_HORIZON, EXECUTION_CHUNK


class CorrectionDirectionTest(unittest.TestCase):
    def test_pose_approach_probe_does_not_treat_braking_as_forward_motion(self):
        phase=np.repeat(np.arange(4),[52,8,14,8])
        action=np.zeros((len(phase),8))
        action[:52,7]=.8
        action[6:12,0]=np.arange(1,7)*.01
        action[12:,0]=.06
        action[26:32,1]=np.arange(1,7)*.01
        action[32:,1]=.06
        source=dict(action=action,phase=phase)
        self.assertEqual(select_scored_motion(source,0)[0],6)
        start,prior,window=select_scored_motion(source,14)
        self.assertEqual(start,26)
        np.testing.assert_array_equal(prior,action[25,:7])
        np.testing.assert_array_equal(window,action[26:32])

    def test_prelaunch_scores_only_excess_over_the_recorded_earlier_motion(self):
        ref=np.zeros((6,8))
        ref[:,0]=.018
        direction=np.zeros(7)
        direction[0]=.12
        limits=np.repeat([[-1.,1.]],7,axis=0)
        result=prelaunch_components(ref,np.zeros(7),ref,limits,direction)
        self.assertEqual(result["peak_premature_launch_fraction"],0.)
        self.assertAlmostEqual(result["reference_excursion_rad"],.018)
        predicted=ref.copy()
        predicted[:,0]+=.06
        predicted[4:,7]=-1.
        result=prelaunch_components(predicted,np.zeros(7),ref,limits,direction)
        self.assertAlmostEqual(result["peak_premature_launch_fraction"],.5)
        self.assertAlmostEqual(result["peak_excess_joint_distance_rad"],.06)
        self.assertEqual(result["strong_close_ticks"],2)

    def test_contrast_exposes_grip_change_while_arm_holds_before_launch(self):
        n=24
        data=dict(state=np.zeros((n,8),dtype=np.float32),action=np.zeros((n,8),dtype=np.float32),
                  slot_in_arm=np.stack([np.eye(4)]*n),head_mask=np.ones((n,96,96),dtype=np.uint8))
        for side in ("head","wrist"):
            data[f"{side}_depth_fused_mm"]=np.full((n,96,96),600,dtype=np.uint16)
            for mode in ("raw","fused"):
                data[f"{side}_valid_{mode}"]=np.ones((n,96,96),dtype=np.uint8)
        data["state"][12:,7]=.02
        data["wrist_depth_fused_mm"][12,8,9]+=20
        data["action"][12:18,0]=np.arange(1,7)*.015
        got=launch_observation_contrast(data,12)
        self.assertAlmostEqual(got["previous_block_arm_excursion_rad"],0.)
        self.assertAlmostEqual(got["launch_block_net_arm_rad"],.09)
        for row in got["inputs"]:
            self.assertAlmostEqual(row["gripper_change_mm"],20.,places=5)
            self.assertEqual(row["head"]["changed_input_elements"],0)
            self.assertEqual(row["wrist"]["changed_input_elements"],1)

    def test_support_distinguishes_normalized_clipping_from_rate_limit(self):
        state={"state":np.zeros((1,8))}
        ref=np.zeros((6,8))
        ref[:,0]=.09
        limits=np.repeat([[-1.,1.]],7,axis=0)
        report=reference_support(state,np.zeros(7),ref,limits,np.full(8,.005))
        self.assertEqual(report["clipped_reference_ticks"],6)
        self.assertEqual(report["rate_or_joint_limited_ticks"],1)
        self.assertAlmostEqual(report["maximum_executor_difference_rad"],.045)
        report=reference_support(state,ref[0,:7],ref,limits,np.ones(8))
        self.assertEqual(report["clipped_reference_ticks"],0)
        self.assertEqual(report["rate_or_joint_limited_ticks"],0)

    def test_no_silent_combining_of_preregistered_noise_protocols(self):
        with self.assertRaisesRegex(ValueError,"separately"):
            audit(None,None,None,None,None,[],None,paired_noise=True,all_rows=True)

    def test_launch_weights_match_each_real_command_once_with_no_early_supervision(self):
        w=launch_weights(40,12)
        self.assertEqual(int(np.count_nonzero(w)),21)
        self.assertTrue(np.all(w[:12]==0))
        self.assertTrue(np.all(w[18:]==0))
        by_tick={}
        for t,k in zip(*np.where(w>0),strict=True):
            by_tick[t+k]=by_tick.get(t+k,0.)+float(w[t,k])
        self.assertEqual(sorted(by_tick),list(range(12,12+EXECUTION_CHUNK)))
        np.testing.assert_allclose(list(by_tick.values()),1.,atol=1e-7)
        with self.assertRaisesRegex(ValueError,"replan boundary"):
            launch_weights(40,13)

    def test_average_arm_keeps_first_gripper_and_does_not_rewrite_inputs(self):
        a=np.ones((ACTION_HORIZON,8))
        b=np.full_like(a,-.5)
        z=mean_arm_commands(a,b)
        np.testing.assert_array_equal(z[:,:7],np.full((ACTION_HORIZON,7),.25))
        np.testing.assert_array_equal(z[:,7],a[:,7])
        self.assertTrue(np.all(a==1.))
        self.assertTrue(np.all(b==-.5))
        b[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"finite decoded"):
            mean_arm_commands(a,b)

    def test_first_complete_open_motion_block_uses_prior_command(self):
        phase = np.repeat(np.arange(4), [30, 8, 14, 8])
        action = np.zeros((len(phase), 8))
        action[:30, 7] = .8
        action[12:18, 3] = np.arange(1,7) * .01
        action[18:, 3] = .06
        start, anchor, prefix = motion_window(action, phase)
        self.assertEqual(start, 12)
        np.testing.assert_array_equal(anchor, action[11, :7])
        np.testing.assert_array_equal(prefix, action[12:18])
        action[12:18, 7] = 0
        self.assertIsNone(motion_window(action, phase))

    def test_direction_distinguishes_correct_reverse_and_lateral(self):
        prior = np.zeros(7)
        ref = np.zeros((6, 8))
        ref[:, 0] = np.arange(1,7) * .015
        ref[:, 7] = .65
        limits = np.repeat([[-1., 1.]], 7, axis=0)
        self.assertAlmostEqual(correction_components(ref, prior, ref, limits)["along_teacher_fraction"], 1.)
        flipped = ref.copy()
        flipped[:, 0] *= -1.
        result = correction_components(flipped, prior, ref, limits)
        self.assertAlmostEqual(result["along_teacher_fraction"], -1.)
        self.assertAlmostEqual(result["perpendicular_rad"], 0.)
        lateral = ref.copy()
        lateral[:, [0, 2]] = lateral[:, [2, 0]]
        result = correction_components(lateral, prior, ref, limits)
        self.assertEqual(result["along_teacher_fraction"], 0.)
        self.assertAlmostEqual(result["perpendicular_rad"], .09)

    def test_no_direction_for_static_reference(self):
        ref = np.zeros((6, 8))
        with self.assertRaisesRegex(ValueError, "nontrivial displacement"):
            correction_components(ref, np.zeros(7), ref, np.repeat([[-1., 1.]], 7, axis=0))
