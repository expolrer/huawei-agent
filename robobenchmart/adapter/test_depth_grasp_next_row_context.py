import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from depth_grasp_next_row_context import (POST_RETIREMENT_POLICY, ContextNeighborContact, check_second_entry,
                                         is_supported_policy, replay_first_context, validate_context_commands)


def frames():
    return [dict(step=i, phase=0 if i<=6 else 2, command_arm=[i*.01]*7,
                 command_gripper=-.98, completed_guard_step=True, contacts=[],
                 event=dict(held=True, clearance_m=.020 if i>=7 else -.020, target_neighbor_contact=False))
            for i in range(1,13)]


class Capture:
    def __init__(self, expected, *, diverge=False):
        self.events=[]
        self.trace=[]
        self.retain_frames=False
        self.expected=expected
        self.diverge=diverge

    def tick(self,q,g):
        ref=copy.deepcopy(self.expected[len(self.trace)])
        ref.update(phase=self.phase,command_arm=q,command_gripper=g)
        if self.diverge:
            ref["event"]["clearance_m"]+=.01
        self.trace.append(ref)
        self.events.append(ref["event"])


class NextRowContextTest(unittest.TestCase):
    def setUp(self):
        self.history=frames()
        self.witness=dict(status="requires_physical_recheck",terminal_source=True,first_pick_trainable=False,
                          initial_fingerprint={"start":"frame"},expected_frames=self.history,
                          second_actor="next",second_initial_fingerprint={"post_exit":"frame"})

    def test_only_terminal_nontraining_context_from_matching_start_is_replayed(self):
        for updates in (dict(terminal_source=False),dict(first_pick_trainable=True),dict(initial_fingerprint={})):
            cap=Capture(self.history)
            with self.assertRaisesRegex(ValueError,"sealed"):
                replay_first_context(cap,dict(self.witness,**updates),self.witness["initial_fingerprint"])
            self.assertFalse(cap.trace)
        cap=Capture(self.history)
        replay_first_context(cap,self.witness,self.witness["initial_fingerprint"])
        self.assertEqual(cap.trace,self.history)

    def test_phase_and_stock_contact_must_match_the_original_protocol(self):
        for key,value in (("phase",0),("contacts",["other"]),("completed_guard_step",False)):
            steps=copy.deepcopy(self.history)
            steps[6][key]=value
            with self.assertRaises(ValueError):
                validate_context_commands(steps)
        cap=Capture(self.history,diverge=True)
        with self.assertRaisesRegex(ValueError,"measured evidence"):
            replay_first_context(cap,self.witness,self.witness["initial_fingerprint"])
        self.assertEqual(len(cap.trace),1)

    def test_second_entry_refuses_a_different_camera_or_target(self):
        check_second_entry(self.witness,self.witness["second_initial_fingerprint"],"next")
        for snapshot,target in (({},"next"),(self.witness["second_initial_fingerprint"],"wrong")):
            with self.assertRaisesRegex(ValueError,"post-retirement"):
                check_second_entry(self.witness,snapshot,target)

    def test_earlier_neighbor_contact_rejects_even_a_clear_final_window(self):
        steps=copy.deepcopy(self.history)
        steps[4]["event"]["target_neighbor_contact"]=True
        cap=Capture(steps)
        with self.assertRaises(ContextNeighborContact) as err:
            replay_first_context(cap,dict(self.witness,expected_frames=steps),self.witness["initial_fingerprint"])
        self.assertEqual(err.exception.step,5)
        self.assertFalse(cap.trace)

    def test_capture_rejects_first_pick_as_a_label(self):
        from capture_depth_grasp_next_rows import certify
        witness=dict(self.witness,first_trace_sha256="sealed")
        result=dict(rows=[dict(context_only=True,recording={"file":"policy.npz"}),{},{}],reset_after_start=False)
        proof=dict(rows=[dict(context_only=True),{},{}],independent_second_entry=witness["second_initial_fingerprint"],
                   independent_first_pick_context=dict(steps=len(self.history),trainable=False,trace_sha256="sealed"))
        with self.assertRaisesRegex(ValueError,"never be a training label"):
            certify(None,None,None,witness,result,proof,None)

    def test_successor_npz_matches_precommand_state_and_real_third_opening(self):
        from capture_depth_grasp_next_rows import verify_recorded_successor

        def record(q, phase):
            return dict(measured_arm=[q]*7,measured_gripper=.02,command_arm=[q+.01]*7,
                        command_gripper=-.9,phase=phase)

        start=[0.]*7+[.02]
        previous=dict(steps=[record(0.,2)])
        prefix=[record(i*.01,0) for i in range(1,16)]
        tail=[record(.16,1),record(.17,2)]
        history=dict(preparation=prefix,steps=tail,between_pick_transition=[])
        timeline=prefix+tail
        data=dict(state=np.asarray([start]+[[*f["measured_arm"],f["measured_gripper"]] for f in timeline[:-1]],np.float32),
                  action=np.asarray([[*f["command_arm"],f["command_gripper"]] for f in timeline],np.float32),
                  phase=np.asarray([f["phase"] for f in timeline],np.uint8))
        verify_recorded_successor(previous,start,history,data,3)
        with self.assertRaisesRegex(ValueError,"inherit"):
            verify_recorded_successor(previous,[.01]*7+[.02],history,data,3)
        with self.assertRaisesRegex(ValueError,"intervention"):
            verify_recorded_successor(previous,start,dict(history,preparation=prefix[:-1]),data,3)
        with self.assertRaisesRegex(ValueError,"synchronized"):
            verify_recorded_successor(previous,start,history,dict(data,state=np.roll(data["state"],1,axis=0)),3)
        with self.assertRaisesRegex(ValueError,"synchronized"):
            verify_recorded_successor(previous,start,history,dict(data,action=np.roll(data["action"],1,axis=0)),3)

    def test_fit_cannot_use_a_stale_or_unbound_post_retirement_view(self):
        from train_depth_grasp_rebuilt_dit import RebuiltDiTPolicy
        fit=dict(protocol="rebuilt_sequence_v_prediction_prefix_supervision_v1",
                 rebuilt_manifest_sha256="base",fully_trained=True,aligned_training_view_sha256="aligned",
                 corrective_training_view_sha256="early",late_corrective_training_view_sha256="late",
                 next_row_training_view_sha256="old")
        with patch("train_depth_grasp_rebuilt_dit.torch.load",return_value=fit):
            for required in (None,"new"):
                with self.assertRaisesRegex(ValueError,"exact rebuilt scene"):
                    RebuiltDiTPolicy("dummy","cpu","base","aligned","early",
                                     expected_late_corrective_view="late",expected_next_row_view=required)

    def test_post_retirement_source_must_match_its_original_training_view(self):
        key = "next_row_training_view_sha256"
        source = {"protocol": POST_RETIREMENT_POLICY, key: "ab"*32}
        self.assertTrue(is_supported_policy(source,{key:"ab"*32}))
        self.assertFalse(is_supported_policy(source,{key:"ac"*32}))
        self.assertFalse(is_supported_policy(source,{}))
        self.assertFalse(is_supported_policy(dict(source,**{key:"g"*64}),{key:"g"*64}))
        self.assertFalse(is_supported_policy(dict(source,protocol="paired_learned_policy_physical_return_v1"),source))
        self.assertTrue(is_supported_policy(dict(protocol="full_combined_scene_late_corrective_relative_dit_v1"),{}))

    def test_bundle_preserves_order_and_reverifies_both_sources(self):
        from capture_depth_grasp_next_rows import extend_bundle, read_view, seal_bundle

        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            first, second, bundle = (root/n for n in ("old","new","bundle"))
            parts={}
            third=root/"third"
            for i, part in enumerate((first, second, third)):
                part.mkdir()
                sample=part/"episode.npz"
                sample.touch()
                parts[part.resolve()] = ([dict(job=dict(id=i,actor=f"actor{i}"),file=str(sample))],f"seal{i}")
            with patch("capture_depth_grasp_next_rows._read_single_view",side_effect=lambda _, p:parts[p]):
                rows, sha=seal_bundle(root,bundle,[first,second])
                self.assertEqual([r["job"]["id"] for r in rows],[0,1])
                self.assertEqual(read_view(root,bundle),(rows,sha))
                expanded=root/"expanded"
                added, seal=extend_bundle(root,expanded,bundle,third,sha)
                self.assertEqual(added[:2],rows)
                self.assertEqual([r["job"]["id"] for r in added],[0,1,2])
                self.assertEqual(read_view(root,expanded),(added,seal))
                self.assertEqual(read_view(root,bundle),(rows,sha))
                with self.assertRaisesRegex(ValueError,"fitted weight"):
                    extend_bundle(root,root/"wrong_view",bundle,third,"different")
                with self.assertRaisesRegex(ValueError,"distinct sealed"):
                    extend_bundle(root,root/"duplicate_new",bundle,second,sha)
                with self.assertRaisesRegex(ValueError,"distinct sealed"):
                    seal_bundle(root,root/"duplicate",[first,first])
                records,_=parts[second.resolve()]
                parts[second.resolve()]=(records,"changed-seal")
                with self.assertRaisesRegex(ValueError,"source changed"):
                    read_view(root,bundle)
                records[0]["job"]["actor"]="actor0"
                with self.assertRaisesRegex(ValueError,"duplicate a post-retirement actor"):
                    seal_bundle(root,root/"overlap",[first,second])
