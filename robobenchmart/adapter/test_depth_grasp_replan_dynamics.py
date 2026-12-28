import math
import unittest

from audit_depth_grasp_replan_dynamics import (
    hold_evidence, paired_tracking_terms, station_motion_order, stats_at_boundary, stopping_stage, terminal_outcome,
)


class ReplanDynamicsTest(unittest.TestCase):
    def test_measured_gap_includes_command_tracking_cross_term(self):
        def trace(command, feedback):
            return [dict(step=i, completed_guard_step=True, command_arm=[command]*7,
                         measured_arm=[feedback]*7) for i in (1, 2)]

        ref = trace(.1, .08)
        model = trace(.2, .14)
        out = paired_tracking_terms(ref, model)
        mse = out["square_rad2"]
        self.assertAlmostEqual(mse["command_gap"], .1**2)
        self.assertAlmostEqual(mse["differential_tracking"], .04**2)
        self.assertAlmostEqual(out["cross_rad2"], -.008)
        self.assertAlmostEqual(mse["measured_gap"], .06**2)
        self.assertAlmostEqual(mse["command_gap"]+mse["differential_tracking"]+out["cross_rad2"],
                               mse["measured_gap"])

        same_commands = paired_tracking_terms(ref, trace(.1, .04))["square_rad2"]
        self.assertEqual(same_commands["command_gap"], 0.)
        self.assertAlmostEqual(same_commands["measured_gap"], same_commands["differential_tracking"])
        model[1]["completed_guard_step"] = False
        with self.assertRaisesRegex(ValueError, "guard-complete"):
            paired_tracking_terms(ref, model)

    def test_startup_is_not_a_replan_and_reversals_are_counted_at_the_boundary(self):
        frames=[]
        last=last_v=0.
        for i in range(12):
            q=last+(.03 if i<6 else -.03)
            v=20*(q-last)
            frames.append(dict(command_arm=[q]+[0.]*6,max_command_acceleration=20*abs(v-last_v)))
            last,last_v=q,v
        result=stats_at_boundary(frames,[0.]*7)
        self.assertEqual(len(result["replan"]),1)
        self.assertAlmostEqual(result["startup"][0],12.)
        self.assertAlmostEqual(result["replan"][0],24.)
        self.assertLess(max(result["interior"]),1e-10)
        frames[6]["max_command_acceleration"]=0.
        with self.assertRaisesRegex(ValueError,"Logged acceleration"):
            stats_at_boundary(frames,[0.]*7)

    def test_no_contact_and_hold_loss_are_distinct(self):
        row=dict(held_clear=False)
        trace=dict(steps=[dict(completed_guard_step=True,event={"held":False})],
                   stock_contacts=dict(max_robot_stock_impulse_ns=0.))
        self.assertEqual(stopping_stage(row,trace),"no_hold_or_robot_stock_contact")
        trace["steps"]=[dict(completed_guard_step=True,event={"held":True}) for _ in range(6)]
        self.assertEqual(stopping_stage(row,trace),"stable_hold_without_verified_exit")
        self.assertEqual(stopping_stage(dict(row,error="Future row disturbed before its pick"),trace),"rear_stock_guard")

    def test_rear_guard_does_not_erase_hold_evidence_or_count_rejected_tick(self):
        trace = dict(steps=[dict(completed_guard_step=good, event={"held": held})
                            for good, held in [(True, True), (True, False)] + [(True, True)]*6 + [(False, True)]])
        row = dict(held_clear=False, error="Future row disturbed before its pick")
        self.assertEqual(stopping_stage(row, trace), "rear_stock_guard")
        self.assertEqual(hold_evidence(trace), dict(held_steps=7, longest_held_streak=6,
                                                   first_stable_hold_start=3, last_held_step=8))

    def test_physical_stage_does_not_erase_the_fixed_station_guard(self):
        row=dict(held_clear=False,error="Base rotation exceeded fixed arrival tolerance: 1.003 deg")
        self.assertEqual(terminal_outcome(row,{}),"fixed_station_guard")
        self.assertEqual(terminal_outcome(None,dict(error="Stock did not settle")),"setup_rejected")

    def test_order_uses_arrival_pose_and_ignores_one_step_command_spike(self):
        expert=[]
        model=[]
        for step in range(1,14):
            turn=.01 if step<10 else .30 if step<13 else 1.01
            theta=math.radians(turn)/2.
            expert.append(dict(step=step,command_arm=[0.]*7))
            model.append(dict(step=step,command_arm=[.06 if step==1 or 4<=step<=9 else 0.]*7,
                              base_quat=[math.cos(theta),0.,0.,math.sin(theta)]))
        measured=station_motion_order(expert,model,[1.,0.,0.,0.])
        self.assertEqual(measured["first_sustained_command_gap_step"],4)
        self.assertAlmostEqual(measured["rotation_at_onset_deg"],.01)
        self.assertEqual((measured["first_over_quarter_degree"],measured["first_over_one_degree"]),(10,13))
        with self.assertRaisesRegex(ValueError,"contiguous"):
            station_motion_order(expert,model[1:],[1.,0.,0.,0.])
