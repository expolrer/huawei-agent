import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from full_shelf_supported_transfer import open_approach_preview
from recovery import Rejected


class BilateralOpenApproachTests(unittest.TestCase):
    def test_replay_sensor_near_plane(self):
        from short_bottle_upright_audit import restore_sensor_depth
        native=np.array([[0,79,80,81,2700]],dtype=np.int32)
        saved=native.astype(np.float32)*.001
        restored=restore_sensor_depth(saved)
        np.testing.assert_array_equal(restored,native*.001)
        np.testing.assert_array_equal(restored>.08,[[False,False,False,True,True]])
        for bad in (np.nan,-.002,.0804):
            with self.assertRaises(ValueError):
                restore_sensor_depth([[bad]])

    def test_loaded_pose_follows_jaw_center_not_aperture(self):
        from full_shelf_recipe_close96 import encoder_held_pose
        home=np.eye(4)
        pose,dx=encoder_held_pose(home,[-1,0,0],[.033,.035],[.0315,.0365])
        self.assertAlmostEqual(dx,.0015)
        np.testing.assert_allclose(pose[:3,3],[-.0015,0,0])
        np.testing.assert_equal(home,np.eye(4))
        for bad in ([.030,.038],[.032,.034],[np.nan,.035]):
            with self.assertRaises(ValueError):
                encoder_held_pose(home,[1,0,0],[.033,.035],bad)

    def test_continued_encoder_lift(self):
        from full_shelf_recipe_close96 import continued_encoder_lift, confirm_encoder_pilot
        q=np.zeros((121,7))
        rows=[dict(commanded_rad=np.zeros(7),measured_rad=np.full(7,.006 if i else 0.)) for i in range(53)]
        path=continued_encoder_lift(q,rows,.05)
        self.assertEqual(path.shape,(133,7))
        np.testing.assert_allclose(path[40:],-.00445)
        partial=continued_encoder_lift(q,rows,.05,fraction=.82)
        np.testing.assert_allclose(partial,path*.82)
        with self.assertRaises(Rejected):
            continued_encoder_lift(q,rows,.05,fraction=1.2)
        with self.assertRaises(Rejected):
            continued_encoder_lift(q,rows,.05,wrist_reserve=True)
        for row in rows:
            row["measured_rad"][-1]*=.35
        reserved=continued_encoder_lift(q,rows,.05,wrist_reserve=True)
        baseline=continued_encoder_lift(q,rows,.05)
        np.testing.assert_allclose(reserved[:53],baseline[:53])
        np.testing.assert_allclose(reserved[72:,-1]-baseline[72:,-1],-.0025)
        q[41,0]=.02
        with self.assertRaises(Rejected):
            continued_encoder_lift(q,rows,.05)
        result=dict(lift_commands=53,retained_during_lift=[True]*53)
        motion=dict(touching_deck=False,continuous_clear_substeps=160,rise_m=.007,slip_m=.00155,tilt_change_deg=.08)
        confirm_encoder_pilot(result,motion)
        for bad in (dict(touching_deck=True),dict(rise_m=.0059),dict(slip_m=.0021),dict(continuous_clear_substeps=39)):
            with self.assertRaises(Rejected):
                confirm_encoder_pilot(result,dict(motion,**bad))
        result["retained_during_lift"][4]=False
        with self.assertRaises(Rejected):
            confirm_encoder_pilot(result,motion)

    def test_weight_compensation(self):
        from full_shelf_recipe_close96 import encoder_feedforward
        q=np.zeros((41,7))
        rows=[dict(commanded_rad=np.zeros(7),measured_rad=np.full(7,.006 if i else 0.)) for i in range(53)]
        path=encoder_feedforward(q,rows,.05)
        np.testing.assert_allclose(path[0],0.)
        np.testing.assert_allclose(path[-1],-.00445)
        self.assertTrue((np.diff(path,axis=0)<=0).all())
        for invalid in (rows[:-1],rows+[rows[0]],[dict(rows[0],measured_rad=[np.nan]*7)]+rows[1:]):
            with self.assertRaises(Rejected):
                encoder_feedforward(q,invalid,.05)
        with self.assertRaises(Rejected):
            encoder_feedforward(q+.001,rows,.05)

    def test_withdrawal_preserves_measured_load_offset(self):
        from full_shelf_recipe_close96 import loaded_withdrawal_preview
        path = np.zeros((2, 3, 7))
        path[1, :, 2] = [.006, .012, .018]
        preview = dict(stages=["lift", "withdraw_for_righting"], lift_height_m=.009,
                       dry_arm_paths_rad=path)
        cmd, predicted = loaded_withdrawal_preview(preview, np.full(7, .004), np.full(7, .001), .05)
        self.assertEqual(cmd.shape, (60, 7))
        np.testing.assert_allclose(cmd - predicted, .003)
        self.assertAlmostEqual(cmd[0, 2], .0043)
        self.assertAlmostEqual(predicted[-1, 2], .019)
        for bad in (.006, np.nan):
            with self.assertRaises(Rejected):
                loaded_withdrawal_preview(preview, np.full(7, bad), np.zeros(7), .05)
        path[1, 0, 1] = .5
        with self.assertRaises(Rejected):
            loaded_withdrawal_preview(preview, np.zeros(7), np.zeros(7), .05)

    def test_load_trim_preserves_sign_and_limits(self):
        from full_shelf_recipe_close96 import loaded_joint_trim
        goal = np.linspace(-.003, .003, 7)
        for gain in (.6, .9):
            np.testing.assert_allclose(loaded_joint_trim(goal, np.zeros(7), gain), goal * gain)
        for invalid in (0., [0.] * 6, [np.nan] * 7, [.01] * 7):
            with self.assertRaises(Rejected):
                loaded_joint_trim(goal, invalid, .9)
        with self.assertRaises(Rejected):
            loaded_joint_trim(goal, np.zeros(7), 1.2)

    def test_load_cap_does_not_force_grip_to_ceiling(self):
        from full_shelf_recipe_close96 import preload_water
        guard = Mock(water_jaw_start=np.full(2, .031))
        guard.hold.joints_now.return_value = np.full(13, .031)
        guard.held.return_value = True
        guard.finger_readback.return_value = dict(left=dict(force_n=12.), right=dict(force_n=12.5))
        result = {}
        self.assertEqual(preload_water(guard, None, .3, 50, result, target_n=12), .3)
        self.assertEqual((result["load_cap_n"], result["preload_target_n"]), (50, 12))
        with self.assertRaises(Rejected):
            preload_water(guard, None, .3, 50, {}, target_n=51)

    def test_pad_stop_sums_matching_pair_with_consistent_order(self):
        from types import SimpleNamespace as NS
        from full_shelf_recipe_close96 import pad_stop_snapshot
        def contact(a,b,value):
            return NS(bodies=[NS(name=a),NS(name=b)],points=[NS(position=[0,0,0],impulse=[value,0,0])])
        samples=[contact("can","pad",.18),contact("pad","can",-.014),contact("pad","deck",.4)]
        row=pad_stop_snapshot(samples,("can","pad"),.11,100)
        self.assertEqual(len(row["points"]),2)
        self.assertAlmostEqual(row["resultant_n"],19.4)
        from full_shelf_recipe_close96 import pad_history_frame
        pair=("can","pad")
        tick,=pad_history_frame(samples,{pair:.18},{pair:.11},100)
        self.assertEqual(tick,dict(row,peak_ns=.18))
        self.assertEqual(pad_history_frame(samples,{}, {},100),[])
        samples[0].points[0].impulse[0]=.01
        self.assertEqual(tick["points"][0]["force_n"][0],18.)

    def test_steady_pad_load_cannot_hide_impacts(self):
        from full_shelf_recipe_close96 import check_load_impulse
        check_load_impulse(.38, .379, 100)
        for sample in [(.38, 0, 100), (.38, .33, 100), (.501, .5, 100), (.38, .379, 200)]:
            with self.assertRaises(Rejected):
                check_load_impulse(*sample)

    def test_steady_50n_boundary_across_physics_rates(self):
        from full_shelf_recipe_close96 import check_load_impulse
        for hz in (100, 200, 500):
            with self.subTest(hz=hz):
                check_load_impulse(50 / hz, 50 / hz, hz)
                with self.assertRaises(Rejected):
                    check_load_impulse(50.01 / hz, 50 / hz, hz)

    def test_50n_limit_is_per_finger_not_sum_or_average(self):
        from full_shelf_recipe_close96 import preload_water
        guard = Mock(water_jaw_start=np.full(2, .031))
        guard.hold.joints_now.return_value = np.full(13, .031)
        guard.held.return_value = True
        for left, right in [(50.01, 38.), (38., 50.01)]:
            guard.finger_readback.return_value = dict(left=dict(force_n=left), right=dict(force_n=right))
            with self.assertRaises(Rejected):
                preload_water(guard, None, .33, 50, {})
        guard.step.assert_not_called()
        result = {}
        guard.finger_readback.return_value = dict(left=dict(force_n=38.), right=dict(force_n=50.))
        self.assertEqual(preload_water(guard, None, .33, 50, result), .33)
        self.assertEqual((result["load_cap_n"], result["preload_target_n"]), (50, 38.))

    def test_preload_needs_bilateral_contact_and_valid_tier(self):
        from full_shelf_recipe_close96 import preload_water
        guard = Mock()
        for cap, held in [(5, False), (25, True)]:
            guard.held.return_value = held
            with self.assertRaises(Rejected):
                preload_water(guard, None, .3, cap, {})
        guard.step.assert_not_called()

    def test_preload_ramp_and_stationary_hold(self):
        from full_shelf_recipe_close96 import preload_water
        guard = Mock(water_jaw_start=np.full(2, .031))
        guard.held.return_value = True
        guard.hold.joints_now.return_value = np.full(13, .031)
        def forces():
            force = .64 + min(22, guard.step.call_count) * .15
            return {key: dict(force_n=force) for key in ("left", "right")}
        guard.finger_readback.side_effect = forces
        result = {}
        grip = preload_water(guard, None, .33, 5, result)
        self.assertAlmostEqual(grip, .33 - 22 * .00015 / .03)
        self.assertEqual(len(result["preload_trace"]), 32)
        guard.hold.joints_now.return_value = np.full(13, .029)
        with self.assertRaisesRegex(Rejected, "displaced"):
            preload_water(guard, None, .33, 5, {})

    def test_preload_refuses_nonfinite_or_excessive_force(self):
        from full_shelf_recipe_close96 import preload_water
        guard = Mock()
        guard.held.return_value = True
        for force in (np.nan, 5.01, .34):
            guard.finger_readback.return_value = dict(left=dict(force_n=force), right=dict(force_n=1.))
            with self.assertRaisesRegex(Rejected, "force budget"):
                preload_water(guard, None, .33, 5, {})
        guard.step.assert_not_called()

    def test_height_cannot_rescue_lateral_ambiguity_or_sparse_reference(self):
        from full_shelf_temporal_track import water_height_witness
        wrist = dict(nominal=dict(passed=True, matching=200, score=180.),
                     alternatives=[dict(axis=a, offset_m=d, score=175. if a==2 else 90.)
                                   for a in range(3) for d in (-.006, .006)])
        with patch("full_shelf_temporal_track.confirm_visible_rays") as visible:
            visible.return_value = dict(views=[dict(camera="head", passed=True, matching=36)])
            self.assertEqual(water_height_witness({}, {}, [], wrist)["status"], "water_height_unresolved")
            visible.assert_called_once()
            wrist["alternatives"][0]["score"] = 160.
            self.assertEqual(water_height_witness({}, {}, [], wrist)["status"], "water_height_unresolved")
            visible.assert_called_once()
    def test_continuous_dynamics_refuses_to_resume_a_sleeping_target(self):
        from full_shelf_recipe_close96 import LiveGuard

        front, rear = Mock(), Mock()
        guard = SimpleNamespace(hold=Mock(), guard_commands=0, keep_front_active=True,
                                audit_bodies=(front, rear))
        with patch("cola_near_contact_audit96.rigid_readback", return_value={"sleeping": True}):
            with self.assertRaisesRegex(Rejected, "slept before"):
                LiveGuard.step(guard, np.zeros(7))
        guard.hold.step.assert_not_called()
        front.wake_up.assert_not_called()
        rear.wake_up.assert_not_called()

    def test_continuous_dynamics_cannot_override_shelf_gate(self):
        from full_shelf_recipe_close96 import LiveGuard

        gate, front = Mock(), Mock()
        gate.audit.return_value = {"status": "blocked"}
        guard = SimpleNamespace(hold=Mock(), guard_commands=0, keep_front_active=True,
                                audit_bodies=(front,), shelf_arm_frames=gate)
        guard.hold.joints_now.return_value = np.zeros(13)
        with self.assertRaisesRegex(Rejected, "shelf lane"):
            LiveGuard.step(guard, np.zeros(7))
        guard.hold.step.assert_not_called()
        front.wake_up.assert_not_called()

    def test_last_airborne_offset_cannot_be_ignored(self):
        from short_bottle_upright_push import screen_water_landing_grid

        scene = Mock()
        scene.contacts.side_effect = [[]] * 143 + [[{"obstacle": "rear"}]] + [[]] * 144
        with (patch("short_bottle_upright_push.collision_support_points", return_value=np.zeros((4, 3))),
              patch("short_bottle_upright_push.inspect_clipped_support",
                    return_value=dict(checked_nodes=1, expected_nodes=1))):
            grid = screen_water_landing_grid(SimpleNamespace(scene=scene), None, None,
                                             SimpleNamespace(floor=.58), np.zeros((2, 3)), None)
        self.assertEqual(grid["best"], 1)
        self.assertFalse(grid["candidates"][0]["qualified"])
        self.assertEqual(grid["candidates"][0]["airborne"]["checked"], 143)
        self.assertEqual(grid["candidates"][1]["airborne"]["checked"], 144)
        self.assertFalse(grid["motion_authorized"])

    def test_collision_in_last_xy_hypothesis_rejects_entire_path(self):
        checker = SimpleNamespace(start=np.zeros(9), indices=np.arange(7), jaws=np.arange(7, 9),
                                  label="water", world=object(), place=Mock())
        labels = [(0., 0.)] + [(i * .001, -.001) for i in range(-4, 4)]
        poses = [np.eye(4) for _ in labels]
        path = np.zeros((2, 7))
        with (patch("full_shelf_supported_transfer.smooth_carry_timing", return_value=path),
              patch("full_shelf_supported_transfer.require_arm_frames"),
              patch("full_shelf_supported_transfer.contact_depths", return_value={}),
              patch("full_shelf_supported_transfer.verify_sweep") as sweep):
            sweep.side_effect = [None] * 8 + [Rejected("last offset hits the rear item")]
            result = open_approach_preview(checker, poses, checker.start, False, .05, pose_labels=labels)
        self.assertEqual(result["status"], "open_approach_rejected")
        self.assertEqual(result["hypotheses"][-1]["pose_shift_xy_m"], labels[-1])
        self.assertEqual(sweep.call_count, 9)


if __name__ == "__main__":
    unittest.main()
