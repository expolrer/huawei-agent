import copy
import json
from pathlib import Path
import tempfile
import unittest

from capture_depth_grasp_recovery import accepted_records
from depth_grasp_corrective_view import read_corrective, read_recovery_views
import numpy as np

from depth_grasp_recovery_prefix import PREFIX_STEPS, earliest_deviation, prefix_steps, replay_prefix, witness
from depth_grasp_target_anchor import digest, load


def save_json(path, payload):
    path.write_text(json.dumps(payload),encoding="utf-8")


def row(i):
    return dict(step=i, phase=0, command_arm=[0.]*7, measured_arm=[0.]*7, command_gripper=1.,
                target_xyz=[0.,0.,0.], completed_guard_step=True, contacts=[],
                event=dict(held=False,target_neighbor_contact=False))


class FakeCapture:
    def __init__(self, mismatch=False):
        self.events=[]
        self.trace=[]
        self.mismatch=mismatch

    def tick(self, q, g):
        assert self.strict_preparation and self.phase == 0
        evidence=row(len(self.trace)+1)
        evidence.update(command_arm=q,command_gripper=g)
        if self.mismatch:
            evidence["measured_arm"][0] += .01
        self.trace.append(evidence)
        self.events.append(evidence["event"])


class RecoveryPrefixTest(unittest.TestCase):
    def setUp(self):
        self.start={"stock":{"target":[[0.,0.,0.],[1.,0.,0.,0.]]}}
        self.frames=[row(i) for i in range(1,PREFIX_STEPS+1)]
        self.candidate=dict(status="requires_physical_recheck", initial_fingerprint=self.start,
                            actor="target",expected_frames=self.frames)

    def test_screen_rejects_disturbed_or_not_really_completed(self):
        self.assertIsNone(witness(self.frames,[0.,0.,0.]))
        for key, value in (("target_xyz",[.002,0.,0.]), ("command_gripper",-.02),
                           ("completed_guard_step",False), ("contacts",["target"])):
            with self.subTest(key=key):
                frames=copy.deepcopy(self.frames)
                frames[2][key]=value
                self.assertIsNotNone(witness(frames,[0.,0.,0.]))

    def test_replay_requires_same_setup_before_any_command(self):
        cap=FakeCapture()
        with self.assertRaisesRegex(ValueError,"untouched"):
            replay_prefix(cap,self.candidate,{})
        self.assertFalse(cap.trace)
        replay_prefix(cap,self.candidate,self.start)
        self.assertEqual(cap.trace,self.frames)

    def test_replay_aborts_on_first_measured_mismatch(self):
        cap=FakeCapture(mismatch=True)
        with self.assertRaisesRegex(ValueError,"did not reproduce"):
            replay_prefix(cap,self.candidate,self.start)
        self.assertEqual(len(cap.trace),1)

    def test_adaptive_recovery_finds_earliest_late_deviation_and_cannot_skip_contact(self):
        ref=[row(i) for i in range(1,31)]
        live=copy.deepcopy(ref)
        for f in live[12:]:
            f["measured_arm"]=[.055]*7
        act=np.asarray([f["command_arm"]+[1.] for f in ref],dtype=np.float32)
        states=np.zeros((len(ref)+1,8),dtype=np.float32)
        first=earliest_deviation(ref,live,[0.]*3,act,states,False)
        self.assertEqual(first["status"],"below_deviation_floor")
        selected=earliest_deviation(ref,live,[0.]*3,act,states,True)
        self.assertEqual(selected["prefix_steps"],18)
        self.assertEqual(selected["status"],"requires_physical_recheck")
        self.assertEqual(prefix_steps(dict(selected,expected_frames=live[:18])),18)
        with self.assertRaisesRegex(ValueError,"declared replan"):
            prefix_steps(dict(prefix_steps=17,expected_frames=live[:17]))
        live[13]["contacts"]=["target"]
        rejected=earliest_deviation(ref,live,[0.]*3,act,states,True)
        self.assertEqual(rejected["status"],"non_precontact_or_rejected")
        self.assertEqual(rejected["rejected_at_boundary"],18)

    def test_training_view_preserves_the_verified_three_rows_and_opening(self):
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt=Path(tmp)/"source"
            root=Path(tmp)/"correction"
            folder=root/"level_2_column_01"
            (folder/"episodes").mkdir(parents=True)
            rebuilt.mkdir()
            lane=[dict(actor=f"actor{i}",row=i,id=i,level=2,column=1) for i in (1,2,3)]
            episodes=[folder/"episodes"/f"row_{i}.npz" for i in (1,2,3)]
            for i,p in enumerate(episodes):
                p.write_bytes(f"fresh recorded suffix {i}".encode())
            opening=folder/"episodes"/"third_opening.npz"
            opening.write_bytes(b"replayed opening and unchanged tail")
            checked=[dict(j,frames=18,sha256=digest(p)) for j,p in zip(lane,episodes,strict=True)]
            aligned=dict(file=opening.name,frames=33,sha256=digest(opening),base_sha256=checked[-1]["sha256"])
            result=dict(completed_without_prior_row_disturbance=True,reset_after_start=False,
                        rows=[dict(j,held_clear=True,recording=dict(file=p.name,frames=j["frames"],
                                sha256=j["sha256"])) for j,p in zip(checked,episodes,strict=True)])
            records=accepted_records(lane,result,checked,folder,aligned)
            self.assertEqual([r["file"] for r in records],[str(p.resolve()) for p in episodes[:2]+[opening]])
            self.assertEqual(records[0]["role"],"corrective_expert_suffix")
            self.assertEqual(records[2]["frames"],33)
            self.assertEqual([r["job"]["id"] for r in records],[20001,20002,20003])
            base=[dict(job=dict(j,id=10000+j["id"],split="train"),file=str(rebuilt/f"base{i}.npz"))
                  for i,j in enumerate(lane)]
            save_json(rebuilt/"training_manifest.json",dict(examples=base))
            save_json(root/"protocol.json",dict(protocol="corrective_precontact_collection_v1",
                manifest_sha256=digest(rebuilt/"training_manifest.json"),
                rows=[dict(actor="actor1",status="requires_physical_recheck")]))
            acceptance=dict(actor="actor1",accepted=True,recordings=records,replayed_rows=checked,
                replay=dict(verified_recovery_transition_steps=PREFIX_STEPS),replayed_third_opening=aligned)
            save_json(folder/"acceptance.json",acceptance)
            save_json(root/"summary.json",[acceptance])
            view=root/"verified_corrective_examples.json"
            save_json(view,dict(protocol="verified_corrective_sequences_v2",examples=records,
                source_protocol_sha256=digest(root/"protocol.json"),summary_sha256=digest(root/"summary.json"),
                independently_replayed=True,not_merged_into_baseline=True,promoted=False))
            save_json(root/"finished.json",dict(attempted=1,verified=1,promoted=False,training_view_sha256=digest(view)))
            self.assertEqual(read_corrective(rebuilt,base,[],root),(load(view)["examples"],digest(view)))
            from audit_depth_grasp_late_recovery import LATE_BOUNDARIES, PROTOCOL as LATE_SELECTION
            late_root=Path(tmp)/"late"
            late_folder=late_root/folder.name
            (late_folder/"episodes").mkdir(parents=True)
            for p in episodes+[opening]:
                (late_folder/"episodes"/p.name).write_bytes(p.read_bytes())
            late=accepted_records(lane,result,checked,late_folder,aligned,late=True)
            self.assertEqual([x["job"]["id"] for x in late],[30001,30002,30003])
            late_protocol=dict(protocol="late_precontact_collection_v1",
                manifest_sha256=digest(rebuilt/"training_manifest.json"),terminal_source=True,
                allowed_boundaries=LATE_BOUNDARIES,rows=[dict(actor="actor1",status="requires_physical_recheck",
                    selection_protocol=LATE_SELECTION,expected_frames=[{}]*180,prefix_steps=180,
                    brake_handoff=True,planned_stop_before=193)])
            late_acceptance=dict(acceptance,recordings=late,replay=dict(verified_recovery_transition_steps=180,
                verified_recovery_handoff=dict(brake_ticks=2,settle_ticks=5,final_tracking_error_rad=.001,
                                              final_measured_speed_rad_s=.01)))
            def seal_late():
                save_json(late_root/"protocol.json",late_protocol)
                save_json(late_folder/"acceptance.json",late_acceptance)
                save_json(late_root/"summary.json",[late_acceptance])
                m=late_root/"verified_corrective_examples.json"
                save_json(m,dict(load(view),examples=late,source_protocol_sha256=digest(late_root/"protocol.json"),
                                 summary_sha256=digest(late_root/"summary.json")))
                save_json(late_root/"finished.json",dict(attempted=1,verified=1,promoted=False,training_view_sha256=digest(m)))
                return digest(m)
            late_sha=seal_late()
            self.assertEqual(read_recovery_views(rebuilt,base,[],root,late_root),
                             (records+late,digest(view),late_sha))
            with self.assertRaisesRegex(ValueError,"sealed collection"):
                read_corrective(rebuilt,base,[],late_root)
            late_protocol["terminal_source"]=False
            seal_late()
            with self.assertRaisesRegex(ValueError,"sealed late"):
                read_recovery_views(rebuilt,base,[],root,late_root)
            late_protocol["terminal_source"]=True
            late_acceptance["replay"]["verified_recovery_handoff"]["final_measured_speed_rad_s"]=.03
            seal_late()
            with self.assertRaisesRegex(ValueError,"bounded handoff"):
                read_recovery_views(rebuilt,base,[],root,late_root)
            with self.assertRaisesRegex(ValueError,"overlaps validation"):
                read_corrective(rebuilt,base,[dict(job=dict(level=2,column=1,id=8))],root)
            with self.assertRaisesRegex(ValueError,"uninterrupted"):
                accepted_records(lane,result,checked[:2],folder,aligned)
            with self.assertRaisesRegex(ValueError,"independently replayed opening"):
                accepted_records(lane,result,checked,folder,dict(aligned,frames=18))
            opening.write_bytes(b"changed corrected training example")
            with self.assertRaisesRegex(ValueError,"Corrective recording changed"):
                read_corrective(rebuilt,base,[],root)
            episodes[-1].write_bytes(b"changed after replay")
            with self.assertRaisesRegex(ValueError,"changed"):
                accepted_records(lane,result,checked,folder,aligned)
