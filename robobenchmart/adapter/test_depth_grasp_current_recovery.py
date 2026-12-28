import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from audit_depth_grasp_current_recovery import (approach_evidence, approach_progress, departure_brackets,
                                               first_measured_deviation, seal_departure_candidates, sealed_window,
                                               select_departure, tool_path_departure, verify_source_view)
from depth_grasp_corrective_view import recompute_pose_source
from depth_grasp_recovery_prefix import PATH_DEPARTURE_WITNESS, TOOL_FALLBACK_WITNESS, prefix_steps


def frames(gaps):
    return [dict(step=i,phase=0,completed_guard_step=True,contacts=[],measured_arm=[d]+[0.]*6,
                 event=dict(held=False,target_neighbor_contact=False)) for i,d in enumerate(gaps,1)]


class CurrentRecoveryPreviewTest(unittest.TestCase):
    def test_tool_fallback_measures_relative_path_and_never_skips_a_contact(self):
        g,l=frames([0.]*15),frames([0.]*15)
        for i,(a,b) in enumerate(zip(g,l,strict=True)):
            a.update(measured_tcp_xyz=[.01*i,0.,0.],target_xyz=[0.,0.,0.])
            b.update(measured_tcp_xyz=[.01*i+.2,.3+(.025 if i>=4 else 0.),.4],target_xyz=[.2,.3,.4])
        self.assertIsNone(select_departure(None,g,l))
        d=select_departure(None,g,l,tool_fallback=True)
        self.assertEqual((d["start_step"],d["confirmed_step"],d["metric"]),(5,10,"relative_tool_path"))
        self.assertAlmostEqual(d["path_error_mm"],25.)
        joint=dict(start_step=11,confirmed_step=16,path_error_rad=.04)
        self.assertEqual(select_departure(joint,g,l,tool_fallback=True),dict(joint,metric="joint_path_rms"))
        l[8]["event"]["target_neighbor_contact"]=True
        self.assertIsNone(tool_path_departure(g,l))

    @patch("audit_depth_grasp_current_recovery.seal_departure_candidates")
    def test_new_fallback_receipt_recomputes_the_exact_metric_version(self, seal):
        item=dict(actor="front",sku="item",path_departure=dict(start_step=19,confirmed_step=24,
            metric="relative_tool_path",diagnostic_band_mm=20.,path_error_mm=21.))
        window=dict(status="requires_physical_recheck",prefix_steps=18,planned_stop_before=120)
        p=sealed_window(item,window,"before",{},dict(sha256="open"),dict(trace="expert.json"),
                        dict(trace="learner.json"),[b"{}",b"[]"],frames([0.]*30),tool_fallback=True)
        self.assertEqual(p["selection_protocol"],TOOL_FALLBACK_WITNESS)
        self.assertEqual(prefix_steps(p),18)
        p["path_departure"]["path_error_mm"]=20.
        with self.assertRaisesRegex(ValueError,"relative tool departure"):
            prefix_steps(p)
        source=dict(protocol=TOOL_FALLBACK_WITNESS,departure_side="before",source_comparison="comparison",
                    source_fit="fit",source_urdf="robot.urdf")
        self.assertIs(recompute_pose_source(source,Path("rebuilt")),seal.return_value)
        seal.assert_called_once_with(Path("comparison"),Path("rebuilt"),Path("robot.urdf"),Path("fit"),"before",
                                     tool_fallback=True)

    @patch("capture_depth_grasp_next_rows.read_view",return_value=(
        [dict(job=dict(id=41)),dict(job=dict(id=42))],"verified"))
    def test_post_retirement_source_binds_view_and_ordered_suffix(self, read):
        key="next_row_training_view_sha256"
        protocol={"protocol":"full_combined_scene_post_retirement_relative_dit_v1",key:"verified"}
        fit={key:"verified","training_episode_ids":[1,2,41,42],"validation_episode_ids":[3]}
        rebuilt=Path("scene")
        path=Path("trial/fit")
        verify_source_view(None,rebuilt,protocol,fit,path)
        read.assert_called_once_with(rebuilt,Path("trial/training_view"))
        for corrupt in (dict(fit,training_episode_ids=[1,2,42,41]),
                        dict(fit,training_episode_ids=[1,41,41,42]),
                        dict(fit,validation_episode_ids=[3,42])):
            with self.subTest(fit=corrupt),self.assertRaisesRegex(ValueError,"fitted training suffix"):
                verify_source_view(None,rebuilt,protocol,corrupt,path)
        read.return_value=(read.return_value[0],"changed")
        with self.assertRaisesRegex(ValueError,"fitted training suffix"):
            verify_source_view(None,rebuilt,protocol,fit,path)
        with self.assertRaisesRegex(ValueError,"different corrective views"):
            verify_source_view(None,rebuilt,protocol,{key:"other"},path)

    @patch("audit_depth_grasp_current_recovery.load",return_value={"training_view_sha256":"pose"})
    @patch("audit_depth_grasp_current_recovery.digest",return_value="pose")
    def test_pose_recovery_view_keeps_original_receipt(self, digest, load):
        protocol={"pose_corrective_view_sha256":"pose"}
        verify_source_view(None,Path("scene"),protocol,protocol,Path("trial/fit"))
        digest.assert_called_once_with(Path("trial/capture/verified_corrective_examples.json"))
        load.assert_called_once_with(Path("trial/capture/finished.json"))

    def test_preview_needs_sustained_measured_gap_before_any_contact(self):
        baseline=frames([0.]*20)
        current=frames([0.]+[.08]*4+[0.]+[.07]*14)
        probe=first_measured_deviation(baseline,current)
        self.assertEqual((probe["start_step"],probe["confirmed_step"]),(7,12))
        current[10]["event"]["target_neighbor_contact"]=True
        self.assertIsNone(first_measured_deviation(baseline,current))

    def test_path_departure_distinguishes_lag_from_off_path_motion(self):
        baseline=frames([.02*i for i in range(1,21)])
        live=frames([.005*i for i in range(1,21)])
        self.assertIsNotNone(first_measured_deviation(baseline,live))
        self.assertIsNone(approach_progress([0.]*7,baseline,live)["first_sustained_path_departure"])
        for f in live[6:]:
            f["measured_arm"][1]=.12
        d=approach_progress([0.]*7,baseline,live)["first_sustained_path_departure"]
        self.assertEqual((d["start_step"],d["confirmed_step"]),(7,12))
        live[11]["contacts"]=["guarded contact"]
        self.assertIsNone(approach_progress([0.]*7,baseline,live)["first_sustained_path_departure"])

    def test_near_end_on_arm_path_does_not_certify_grasp_pose(self):
        reference=frames([.02*i for i in range(1,21)]+[.4]*6)
        live=frames([.02*i for i in range(1,20)])
        for f in [*reference,*live]:
            f.update(measured_tcp_xyz=[.04,0.,0.],target_xyz=[0.,0.,0.],
                     measured_tcp_quat=[1.,0.,0.,0.],command_gripper=.7)
        for f in reference[20:]:
            f.update(phase=2,measured_tcp_xyz=[0.,0.,0.],command_gripper=-1.)
            f["event"]["held"]=True
        got=approach_evidence(dict(arm=[0.]*8,slot=np.eye(4)),dict(steps=reference),
                              dict(steps=live,stock_contacts=None),"front",{"rear1","rear2"})
        self.assertIsNotNone(got["path"]["first_at_ninety_percent_within_path_band"])
        self.assertEqual(got["grasp_pose"]["diagnostic_status"],"never_near_reference_position")
        self.assertIsNone(got["grasp_pose"]["first_strong_close"])
        self.assertEqual(got["rear_contact"]["evidence"],"contact_trace_unavailable")

    def test_brackets_dont_reuse_boundary_at_departure_start(self):
        windows=[dict(prefix_steps=i) for i in (24,12,6,18)]
        result=departure_brackets(dict(start_step=12,confirmed_step=18),windows)
        self.assertEqual(result["before"]["prefix_steps"],6)
        self.assertEqual(result["after_confirmation"]["prefix_steps"],18)
        result=departure_brackets(dict(start_step=6,confirmed_step=25),windows)
        self.assertIsNone(result["before"])
        self.assertIsNone(result["after_confirmation"])

    @patch("audit_depth_grasp_current_recovery.audit",return_value={"terminal":False})
    def test_live_progress_cannot_be_sealed_for_capture(self, audit):
        with self.assertRaisesRegex(ValueError,"terminal, audited source"):
            seal_departure_candidates(Path("comparison"),Path("rebuilt"),Path("robot.urdf"),Path("fit"),"before")
        audit.assert_called_once_with(Path("comparison"),fit=Path("fit"))

    def test_sealed_boundary_binds_archived_trace_and_exact_departure_side(self):
        item=dict(actor="front",sku="item",path_departure=dict(start_step=19,confirmed_step=24))
        ref=dict(sha256="original")
        window=dict(status="requires_physical_recheck",prefix_steps=18,planned_stop_before=120)
        geom,live=dict(trace="expert.json"),dict(trace="learned.json")
        row=sealed_window(item,window,"before",{},ref,geom,live,[b"{}",b"[]"],frames([0.]*30))
        self.assertEqual(prefix_steps(row),18)
        self.assertNotEqual(row["learned_trace_sha256"],row["geometry_trace_sha256"])
        self.assertEqual(row["expected_frames"][-1]["step"],18)
        with self.assertRaisesRegex(ValueError,"departure side"):
            prefix_steps(dict(row,departure_side="after_confirmation"))
        with self.assertRaisesRegex(ValueError,"sealed before running"):
            prefix_steps(dict(row,terminal_source=False))

    @patch("audit_depth_grasp_current_recovery.seal_departure_candidates")
    def test_training_recomputes_from_fixed_source_not_saved_window(self, seal):
        p=dict(protocol=PATH_DEPARTURE_WITNESS,departure_side="before",source_comparison="comparison",
               source_fit="fit",source_urdf="robot.urdf",rows=[{"prefix_steps":99}])
        self.assertIs(recompute_pose_source(p,Path("rebuilt")),seal.return_value)
        seal.assert_called_once_with(Path("comparison"),Path("rebuilt"),Path("robot.urdf"),Path("fit"),"before")
