import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from train_depth_grasp_dit import screen_full_replay, verified_recaptures


class VerifiedRecapturesTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.audit = root / "audit"
        self.audit.mkdir()
        self.report = root / "replayed.json"
        self.recording = root / "ep_007.npz"
        self.job = {"id": 7, "split": "train", "actor": "original"}
        self.train = [{"job": self.job}]
        (root / "progress.json").write_bytes(b"original outcome bytes")
        (self.audit / "summary.json").write_bytes(b"original audit bytes")
        self.recording.write_bytes(b"test fixture, mocked array validator")

    def replay_manifest(self):
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(protocol="guarded_training_replay_v1",
                    original_progress_sha256=sha(self.root / "progress.json"),
                    audit_summary_sha256=sha(self.audit / "summary.json"), attempted_ids=[7],
                    attempts=[{"id": 7, "result": "replay_verified"}],
                    records=[dict(job=self.job.copy(), file=str(self.recording), sha256=sha(self.recording),
                                  frames=300, status="accepted",
                                  replay=dict(frames=300, held_clear=True, state_depth_mask_aligned=True))])

    def load(self, manifest):
        self.report.write_text(json.dumps(manifest))
        with patch("assemble_depth_grasp_cohort.validate_episode"):
            return verified_recaptures(self.root, self.audit, self.report, self.train, {7})

    def test_admits_matching_replay_verified_episode(self):
        result = self.load(self.replay_manifest())
        self.assertEqual(list(result), [7])
        self.assertEqual(result[7]["job"], self.job)

    def test_rejects_changed_recording_or_job_identity(self):
        manifest = self.replay_manifest()
        manifest["records"][0]["job"]["actor"] = "other"
        with self.assertRaises(ValueError):
            self.load(manifest)
        manifest = self.replay_manifest()
        self.recording.write_bytes(b"already changed")
        with self.assertRaises(ValueError):
            self.load(manifest)

    def test_capture_success_without_independent_alignment_is_insufficient(self):
        manifest = self.replay_manifest()
        manifest["records"][0]["replay"]["state_depth_mask_aligned"] = False
        with self.assertRaises(ValueError):
            self.load(manifest)

    def test_full_screen_requires_motion_from_matched_idle_and_remaining_coverage(self):
        sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        train=[dict(job=dict(id=i,split="train",level=3,row=1),sha256=str(i),frames=20) for i in (4,7)]
        validation=[dict(job=dict(id=i,split="validation"),sha256=str(i)) for i in range(20,27)]
        report=self.root/"cert.json"
        report.write_text("certified originals and recaptures")
        (self.audit/"protocol.json").write_text(json.dumps(dict(
            protocol="recorded_full_action_guard_audit_v1",original_progress_sha256=sha(self.root/"progress.json"),
            replay_report_sha256=sha(report),training_ids=[4,7],validation_ids=list(range(20,27)))))
        (self.audit/"finished.json").write_text(json.dumps(dict(cases=9,train=2,validation=7)))
        affected=dict(id=7,split="train",sha256="7",outcome="future_stock_motion",initial_check=[{}],
                      max_pre_step_state_error=0.,first_future_motion=dict(error="move",step=6),
                      matched_idle=dict(same_start_stock=True,outcome="replay_verified",steps=6,first_future_motion=None))
        observed=[dict(id=i,split="validation",sha256=str(i),outcome="replay_verified") for i in range(20,27)]
        observed+=[dict(id=4,split="train",sha256="4",outcome="replay_verified",steps=20,
                        retained_through_exit=True),affected]

        def screen():
            (self.audit/"summary.json").write_text(json.dumps(observed))
            return screen_full_replay(self.root,self.audit,report,train,validation)[1]

        self.assertTrue(screen()["retrain"])
        self.assertEqual(screen()["kept_train_ids"],[4])
        affected["matched_idle"]["first_future_motion"]=dict(step=6)
        self.assertFalse(screen()["retrain"])
        affected["matched_idle"]["first_future_motion"]=None
        train[1]["job"]["row"]=3
        self.assertEqual(screen()["lost_strata"],[(3,3)])
        self.assertFalse(screen()["retrain"])
        affected.update(outcome="baseline_motion_only",retained_through_exit=True,
                        paired_action_vs_idle=dict(full_paired_steps=20,full_paired_substeps=100,first_difference=None))
        self.assertEqual(screen()["baseline_motion_ids"],[7])
        self.assertEqual(screen()["kept_train_ids"],[4,7])
        self.assertFalse(screen()["retrain"])
