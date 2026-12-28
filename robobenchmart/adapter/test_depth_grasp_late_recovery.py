import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from audit_depth_grasp_late_recovery import (POSE_WITNESS, PROTOCOL, late_candidate, near_grasp_candidate,
                                             seal_pose_candidates)
from depth_grasp_contract import save_json
from depth_grasp_recovery_prefix import prefix_steps
from depth_grasp_target_anchor import digest


def frames(n):
    return [dict(step=i, phase=0, completed_guard_step=True, contacts=[],
                 event={"held": False, "target_neighbor_contact": False},
                 command_arm=[0.] * 7, measured_arm=[0.] * 7, target_xyz=[0.] * 3, command_gripper=.75)
            for i in range(1, n+1)]


class LateRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.limits = np.tile([-1., 1.], (7, 1))
        self.origin = np.zeros(3)

    def test_selection_stays_ahead_of_contact_and_caps_total_horizon(self):
        steps = frames(230)
        touch = dict(control_step=193, contacts=[{"robot": True}])
        result = late_candidate(dict(steps=steps, stock_contacts={"last_substeps": [touch]}),
                                self.origin, self.limits)
        self.assertEqual(result["prefix_steps"], 180)
        self.assertEqual(result["earliest_logged_contact_step"], 193)
        self.assertEqual(result["checked_handoff"]["remaining_ticks_after_maximum_settle"], 395)
        later = late_candidate(dict(steps=frames(500)), self.origin, self.limits)
        self.assertEqual(later["prefix_steps"], 240)

    def test_does_not_cross_a_closing_command_or_an_earlier_guard_failure(self):
        steps = frames(210)
        steps[119]["command_gripper"] = .3
        self.assertEqual(late_candidate(dict(steps=steps), self.origin, self.limits)["prefix_steps"], 108)
        steps[79]["completed_guard_step"] = False
        self.assertEqual(late_candidate(dict(steps=steps), self.origin, self.limits)["prefix_steps"], 78)
        steps[23]["target_xyz"][1] = .002
        self.assertEqual(late_candidate(dict(steps=steps), self.origin, self.limits)["status"],
                         "target_already_displaced")

    def test_rejects_out_of_range_braking_without_reusing_future_commands(self):
        steps = frames(200)
        limits = self.limits.copy()
        limits[0] = [0., .04]
        # Beyond step 102 the arm is already outside this narrowed joint range.
        steps[102]["command_arm"][0] = .08
        for x in steps[103:]:
            x["command_arm"][0] = .08
        self.assertEqual(late_candidate(dict(steps=steps), self.origin, limits)["prefix_steps"], 102)

    def test_late_witness_cannot_enter_the_legacy_or_unbounded_capture(self):
        candidate = dict(prefix_steps=180, expected_frames=frames(180))
        with self.assertRaisesRegex(ValueError, "replan boundaries"):
            prefix_steps(candidate)
        candidate.update(selection_protocol=PROTOCOL, planned_stop_before=193)
        with self.assertRaisesRegex(ValueError, "bounded handoff"):
            prefix_steps(candidate)
        candidate["brake_handoff"] = True
        self.assertEqual(prefix_steps(candidate), 180)
        candidate["planned_stop_before"] = 191
        with self.assertRaisesRegex(ValueError, "precontact buffer"):
            prefix_steps(candidate)

    def test_pose_ranking_never_prefers_a_better_pose_after_the_contact_buffer(self):
        raw=frames(230)
        for r in raw:
            r["measured_tcp_xyz"]=[.10,0.,0.]
            r["measured_tcp_quat"]=[1.,0.,0.,0.]
        raw[107]["measured_tcp_xyz"]=[.045,0.,0.]
        raw[191]["measured_tcp_xyz"]=[0.,0.,0.]
        trace=dict(steps=raw,stock_contacts={"last_substeps":[dict(control_step=193,contacts=[{"robot":True}])]})
        target=dict(measured_tcp_xyz=[0.,0.,0.],target_xyz=[0.,0.,0.],measured_tcp_quat=[1.,0.,0.,0.])
        ranked=near_grasp_candidate(trace,self.origin,self.limits,target)
        self.assertEqual(ranked["status"],"numerical_candidate_only")
        self.assertEqual(ranked["latest"]["prefix_steps"],180)
        self.assertEqual(ranked["nearest"]["prefix_steps"],108)
        self.assertAlmostEqual(ranked["nearest"]["distance_mm"],45.)
        with self.assertRaises(ValueError):
            prefix_steps(dict(ranked["nearest"],expected_frames=raw[:108]))
        raw[47]["measured_tcp_xyz"]=[.030,0.,0.]
        ranked=near_grasp_candidate(trace,self.origin,self.limits,target)
        self.assertEqual(ranked["nearest"]["prefix_steps"],48)
        self.assertEqual(ranked["nearest_late"]["prefix_steps"],108)
        self.assertEqual(late_candidate(trace,self.origin,self.limits)["prefix_steps"],180)

    def test_pose_witness_requires_sealed_source_and_bounded_braking(self):
        candidate = dict(prefix_steps=48, expected_frames=frames(48), selection_protocol=POSE_WITNESS,
                         planned_stop_before=61)
        with self.assertRaises(ValueError):
            prefix_steps(candidate)
        candidate["terminal_source"] = True
        with self.assertRaises(ValueError):
            prefix_steps(candidate)
        candidate["brake_handoff"] = True
        self.assertEqual(prefix_steps(candidate),48)
        candidate["planned_stop_before"] = 59
        with self.assertRaises(ValueError):
            prefix_steps(candidate)

    def test_sealed_pose_witness_rejects_a_modified_trace(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"learned").mkdir()
            trace=root/"learned"/"trace.json"
            raw=frames(60)
            save_json(trace,dict(steps=raw))
            row=dict(status="numerical_candidate_only",learned_trace=trace.name,learned_trace_sha256=digest(trace),
                     nearest=dict(status="requires_physical_recheck",prefix_steps=48,planned_stop_before=61))
            with patch("audit_depth_grasp_late_recovery.review",side_effect=lambda *a,**k:dict(results=[row])) as review:
                report=seal_pose_candidates(root,root,root/"robot.urdf",root/"fit")
                self.assertTrue(review.call_args.kwargs["require_terminal"])
                self.assertEqual(report["rows"][0]["expected_frames"],raw[:48])
                save_json(trace,dict(steps=raw[:-1]))
                with self.assertRaisesRegex(ValueError,"trace changed"):
                    seal_pose_candidates(root,root,root/"robot.urdf",root/"fit")
