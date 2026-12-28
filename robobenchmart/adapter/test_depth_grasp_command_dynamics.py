import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from depth_grasp_command_dynamics import ARM_DYNAMICS, ArmCommandDynamics, braking_speed, paired_motion


class ArmDynamicsTest(unittest.TestCase):
    def test_reversals_preserve_sampled_position_velocity_and_acceleration(self):
        limits=np.column_stack((-np.arange(1,8)/10,np.arange(2,9)/10))
        first=np.zeros(7)
        limit=ArmCommandDynamics(first,limits,20,ARM_DYNAMICS)
        rng=np.random.default_rng(42)
        targets=list(rng.normal(size=(400,7))*40.)+[limits[:,1]+1.]*120+[limits[:,0]-1.]*120
        sent=np.stack([first,*[limit.step(t) for t in targets]])
        self.assertTrue(np.all(sent>=limits[:,0]-1e-10))
        self.assertTrue(np.all(sent<=limits[:,1]+1e-10))
        speed=np.diff(sent,axis=0)*20
        accel=np.diff(np.vstack([np.zeros((1,7)),speed]),axis=0)*20
        self.assertLessEqual(float(np.abs(speed).max()),.9+1e-8)
        self.assertLessEqual(float(np.abs(accel).max()),2.5+1e-8)
        np.testing.assert_allclose(sent[-1],limits[:,0],atol=1e-10,rtol=0.)

    def test_unchanged_target_can_represent_zero_and_first_step_is_not_velocity_only(self):
        limits=np.tile([-2.,2.],(7,1))
        d=ArmCommandDynamics(np.zeros(7),limits,20,ARM_DYNAMICS)
        np.testing.assert_array_equal(d.step(np.zeros(7)),np.zeros(7))
        np.testing.assert_allclose(d.step(np.ones(7)),.00625,rtol=0,atol=1e-12)
        np.testing.assert_allclose(d.step(-np.ones(7)),.00625,rtol=0,atol=1e-12)
        np.testing.assert_allclose(d.step(-np.ones(7)),0.,rtol=0,atol=1e-12)

    def test_stopping_distance_counts_current_velocity_sample(self):
        distance=np.array([0.,.003125,.01875])
        speed=braking_speed(distance,.125,.05,.9)
        np.testing.assert_allclose(speed,[0.,.0625,.25],rtol=0,atol=1e-12)

    def test_already_feasible_moving_target_is_not_slowed(self):
        d=ArmCommandDynamics(np.zeros(7),np.tile([-2.,2.],(7,1)),20,ARM_DYNAMICS)
        targets=np.cumsum(np.r_[np.arange(1,7),np.arange(5,-1,-1)]*.005,axis=0)
        for q in targets:
            expected=np.full(7,q)
            np.testing.assert_allclose(d.step(expected),expected,rtol=0,atol=1e-12)

    def test_invalid_request_does_not_advance_command(self):
        d=ArmCommandDynamics(np.zeros(7),np.tile([-1.,1.],(7,1)),20,ARM_DYNAMICS)
        with self.assertRaisesRegex(ValueError,"Invalid predicted"):
            d.step(np.full(7,np.nan))
        np.testing.assert_array_equal(d.q,np.zeros(7))

    def test_pair_exposes_first_step_and_rejects_a_logged_acceleration_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source,candidate=root/"original",root/"bounded"
            source.mkdir()
            candidate.mkdir()
            rec=dict(reset_after_start=False,rows=[dict(actor="A",row=1,trace="pick.json",
                    initial_fingerprint=dict(arm=[0.]*8))])

            def log(where,q):
                (where/"pick.json").write_text(json.dumps(dict(preparation=[],between_pick_transition=[],
                    steps=[dict(command_arm=[q]*7,max_command_acceleration=400*q)])))

            log(source,.045)
            log(candidate,.00625)
            notes=paired_motion(rec,rec,source,candidate,20)
            self.assertTrue(notes["same_first_start"])
            self.assertEqual(notes["first_command_rad"],[.045,.00625])
            log(candidate,.045)
            with self.assertRaisesRegex(ValueError,"did not obey"):
                paired_motion(rec,rec,source,candidate,20)
