import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cola_endpoint_pad_audit import (center_offsets, compare_pad_steps, counterfactual_cases, endpoint_row, held_endpoint,
                                     measured_planner_joints, require_peer_slide_station, shared_pad_window)
from cola_solver_comparison import checked_common_window, checked_follow_proof
from recovery import Rejected


class EndpointAuditTest(unittest.TestCase):
    def test_peer_certificate_rejects_a_changed_station_or_shelf(self):
        local = dict(shelf_sha256={"mesh": "sha"}, desired_in_mount_m=[1., 0., .2],
                     poses=[dict(case="cola", level=2, column=1, status="aligned", lift=.05)])
        peer = json.loads(json.dumps(local))
        require_peer_slide_station(local, peer)
        peer["poses"][0]["lift"] += .001
        with self.assertRaisesRegex(ValueError, "station differs"):
            require_peer_slide_station(local, peer)
        peer = json.loads(json.dumps(local))
        peer["shelf_sha256"]["mesh"] = "different"
        with self.assertRaisesRegex(ValueError, "asset"):
            require_peer_slide_station(local, peer)

    def test_follow_certificate_is_bound_to_stationary_grasp_and_has_no_virtual_aperture(self):
        def archived(view):
            trial = dict(active_view=view, case="cola", slot=[2, 1, 1], impulse="cola_outer_edge")
            raw = json.dumps(dict(aligned_stations_sha256="station", trials=[trial])).encode()
            return SimpleNamespace(read_bytes=lambda: raw), hashlib.sha256(raw).hexdigest()

        receipt = dict(reviewed_open_approach="new")
        hold, hold_sha = archived(dict(status="grasp_confirmed_without_lift", source_replay=receipt,
                                       closure_admission={"open_proof_sha256": "open"}, held_confirmed=True,
                                       peak_neighbor_m=.001, held_tail=[True] * 8,
                                       closure_contact_trace=[{"measured_jaws_m": [.038, .038]}]))
        geometry = dict(checked_samples=579, contact_proxy_m=0., command_count=96)
        rise = dict(anchor_follow=dict(arm_sweep=geometry, status="supported_follow_geometry_candidate"),
                    held_pose_shelf=np.eye(4).tolist(), status="head_anchored_support_follow_checked",
                    head_anchor=dict(held_wrist_depth_witness=dict(status="wrist_pose_confirmed_against_offsets")))
        view = dict(rise=rise, source_report_sha256=hold_sha, arm_commands=0, closure_commands=0)

        def read():
            path, sha = archived(view)
            return checked_follow_proof(path, sha, hold, hold_sha, "station", receipt, "open")

        np.testing.assert_array_equal(read()["jaws_m"], [.038, .038])
        geometry["contact_proxy_m"] = .0001
        with self.assertRaisesRegex(ValueError, "stationary grasp"):
            read()

        tangent = [.001183714, -.000197031, 0.]
        slide_row = dict(direction="jaw_tangent_toward_aisle", status="geometry_passed",
                         requested_m=tangent, checked_samples=297, support_margin_min_m=.025,
                         geometry=dict(command_count=16, contact_proxy_m=0.))
        rise.update(status="supported_slide_geometry_candidate", anchor_bilateral_x_m=np.linspace(-.001, .001, 21).tolist(),
                    slide=dict(trials=[slide_row]))

        def read_slide():
            path, sha = archived(view)
            return checked_follow_proof(path, sha, hold, hold_sha, "station", receipt, "open", slide=True)

        np.testing.assert_array_equal(read_slide()["slide_m"], tangent)
        slide_row["geometry"]["contact_proxy_m"] = .00010
        with self.assertRaisesRegex(ValueError, "contact checks"):
            read_slide()

    def test_factor_audit_preserves_the_selected_center_when_changing_axis(self):
        old, new = np.eye(4), np.eye(4)
        new[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        new[:3, 3] = [.03, .10, .21]
        q0, q1 = np.zeros(10), np.ones(10)
        h = .24
        cases = {key: (pose, q) for key, pose, q in counterfactual_cases(
            old, new, q0, q1, h, list(range(7)), [8, 9])}
        self.assertEqual(len(cases), 16)
        changed_axis, joints = cases[(1, 0, 1, 0)]
        np.testing.assert_array_equal(changed_axis[:3, :3], new[:3, :3])
        np.testing.assert_array_equal(changed_axis[:3, 3] + .5 * h * changed_axis[:3, 2], [0., 0., h / 2.])
        np.testing.assert_array_equal(joints, [1.] * 8 + [0., 0.])

    def test_off_center_contact_interval_selects_shift_with_correct_sign(self):
        self.assertEqual(center_offsets([dict(shelf_x_m=.0008, status="bilateral")]), (-.0018, -.002, -.0022))
        self.assertEqual(center_offsets([dict(shelf_x_m=0., status="bilateral")]), (.0004, .0005, .0006))

    def test_rise_uses_held_encoder_width_and_rejects_mismatched_or_unilateral_closure(self):
        opened = np.r_[np.zeros(11), [.048, .048]]
        q = np.r_[np.zeros(11), [.038, .039]]
        trace = dict(audit_errors=[], rows=[dict(command=40, substep=i, measured_joints=q.tolist())
                                           for i in range(196, 201)])
        side = dict(force_n=.7, passes_grasp_check=True)
        tail = [dict(held=True, left=side.copy(), right=side.copy(), measured_jaws_m=q[-2:].tolist()) for _ in range(8)]
        active = dict(approach_commands=30, closure_commands=10, held_confirmed=True,
                      encoder_closure=dict(hold_commands=14), closure_contact_trace=tail)
        np.testing.assert_array_equal(held_endpoint(trace, active, opened)[1], q)
        tail[-1]["left"]["force_n"] = .1
        with self.assertRaisesRegex(ValueError, "bilateral"):
            held_endpoint(trace, active, opened)
        tail[-1]["left"]["force_n"] = .7
        tail[-1]["measured_jaws_m"] = [.037, .039]
        with self.assertRaisesRegex(ValueError, "held joint readback"):
            held_endpoint(trace, active, opened)

    def test_common_window_certificate_is_bound_to_physical_open_attempt(self):
        window = dict(status="common_bilateral", pose_family="closed_jaw_axis",
                      evidence=dict(hypotheses_checked=3, chosen_jaws_m=[.0374, .0374]))
        active = dict(status="archived_endpoint_compared", source_report_sha256="open", command=938,
                      arm_commands=0, closure_commands=0, common_pad_window=window)
        trial = dict(active_view=active, case="cola", slot=[2, 1, 1], impulse="cola_outer_edge")
        raw = json.dumps(dict(aligned_stations_sha256="station", trials=[trial])).encode()
        path = SimpleNamespace(read_bytes=lambda: raw)
        sha = hashlib.sha256(raw).hexdigest()
        self.assertEqual(checked_common_window(path, sha, "open", "station", 930)["chosen_jaws_m"], [.0374] * 2)
        with self.assertRaisesRegex(ValueError, "certified open endpoint"):
            checked_common_window(path, sha, "another", "station", 930)
        with self.assertRaisesRegex(ValueError, "certified open endpoint"):
            checked_common_window(path, sha, "open", "station", 929)

    def test_common_scan_checks_all_three_poses_on_one_shared_jaw_path(self):
        q = np.r_[np.zeros(7), [.047, .048]]
        check = SimpleNamespace(start=q, jaws=[7, 8], place=lambda *args: None)
        with patch("cola_endpoint_pad_audit.measured_closing_axis", return_value=np.array([0., 1., 0.])), patch(
                "cola_endpoint_pad_audit.common_closed_jaws", return_value=(None, {"reason": "too deep"})) as close:
            result = shared_pad_window(check, np.eye(4), q, .033)
        self.assertEqual(result["status"], "common_bilateral_rejected")
        np.testing.assert_allclose(close.call_args.args[2][-2:], [.0305, .0305])
        np.testing.assert_array_equal(close.call_args.kwargs["pose_family"][:, 1, 3], [0., .001, -.001])

    def test_maps_only_arm_and_fingers_and_keeps_other_planner_joints(self):
        check = SimpleNamespace(start=np.zeros(12), indices=[2, 3, 4, 5, 6, 7, 8], jaws=[10, 11])
        result = measured_planner_joints(check, np.arange(13.))
        np.testing.assert_array_equal(result, [0, 0, 4, 5, 6, 7, 8, 9, 10, 0, 11, 12])
        np.testing.assert_array_equal(check.start, np.zeros(12))

    def test_recovers_last_substep_and_rejects_missing_or_closed_readback(self):
        q = [0.] * 11 + [.047, .048]
        trace = dict(audit_errors=[], rows=[dict(command=123, substep=i, measured_joints=q.copy())
                                           for i in range(611, 616)])
        active = dict(approach_commands=123)
        row, measured = endpoint_row(trace, active)
        self.assertEqual(row["substep"], 615)
        np.testing.assert_array_equal(measured, q)
        trace["rows"][-1]["measured_joints"][-1] = .038
        with self.assertRaisesRegex(ValueError, "fully open endpoint"):
            endpoint_row(trace, active)
        trace["rows"].pop()
        with self.assertRaisesRegex(ValueError, "complete 20 Hz"):
            endpoint_row(trace, active)

    def test_compares_each_family_independently_and_keeps_first_rejected_contact(self):
        def checked(pose, q, radius, *, max_jaw_step_m, observe_contact):
            if max_jaw_step_m is None:
                observe_contact(dict(fingertip=True, depth_m=.0031, sample=4))
                raise Rejected("too deep")
            return dict(sampled_jaw_positions=20)

        fk = SimpleNamespace(compute_forward_kinematics=lambda q: None, get_link_pose=lambda i: SimpleNamespace(
            to_transformation_matrix=lambda: np.eye(4)))
        check = SimpleNamespace(pp=SimpleNamespace(pinocchio_model=fk, move_group_link_id=0),
                                start=np.zeros(9), place=lambda pose, arm: None, pad_contact=checked,
                                scene=SimpleNamespace(plan_from_slot=np.eye(4)))
        result = compare_pad_steps(check, np.eye(4), check.start, .036)
        self.assertEqual(len(result), 12)
        self.assertEqual(result[0]["first_conflict"]["sample"], 4)
        self.assertEqual(result[1]["status"], "bilateral")
