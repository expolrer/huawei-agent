import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from queue_depth_grasp_retirement_timing import OUT, RETRY_OUT, RETRY_QUEUE, require_retry_source, stage_retry


class RetirementRetryTest(unittest.TestCase):
    @patch("queue_depth_grasp_joint_velocity.stage_pipeline")
    def test_retry_stages_only_two_modified_files_against_frozen_old_probe(self, stage):
        stage_retry("approved bundle")
        bundle,out,queue,parent,script,helpers,overlay,_=stage.call_args.args
        self.assertEqual((bundle,out,queue,parent),("approved bundle",RETRY_OUT,RETRY_QUEUE,OUT))
        self.assertIn(OUT,queue)
        self.assertEqual(queue[-1].name,"depth_grasp_pilot50_approach_launch_dit_v01")
        self.assertEqual((script,*helpers,*overlay),("queue_depth_grasp_retirement_timing.py",
                         "probe_depth_grasp_retirement_timing.py"))

    def test_selects_only_the_original_pre_replay_infrastructure_error(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            probe=path/"probe"
            probe.mkdir()
            candidate=dict(actor="tonic-row-2",first_context_sha256="bound")
            selected=dict(candidates=[candidate],training_records_written=0)
            attempt=dict(candidate=candidate,accepted=False,rejected_at="reference",replays={"reference":{}},
                         infrastructure_error="'ReplayCapture' object has no attribute 'trace'")

            def write(name,data):
                (path/name).write_text(json.dumps(data),encoding="utf-8")

            write("status.json",dict(phase="failed"))
            write("probe/protocol.json",dict(selected,seed=123))
            write("probe/summary.json",[attempt])
            with patch("queue_depth_grasp_retirement_timing.quiescent",return_value=True):
                receipt=require_retry_source(path,selected)
                self.assertEqual(set(receipt),{"protocol.json","summary.json"})
                self.assertTrue(all(len(x)==64 for x in receipt.values()))
                with self.assertRaisesRegex(ValueError,"original candidate"):
                    require_retry_source(path,dict(selected,candidates=[dict(candidate,actor="other")]))
                write("probe/summary.json",[dict(attempt,infrastructure_error="collision")])
                with self.assertRaisesRegex(ValueError,"physical rejection"):
                    require_retry_source(path,selected)
                write("probe/summary.json",[attempt])
                write("probe/finished.json",dict(verified=0))
                with self.assertRaisesRegex(ValueError,"completed probe"):
                    require_retry_source(path,selected)
            with patch("queue_depth_grasp_retirement_timing.quiescent",return_value=False):
                (probe/"finished.json").unlink()
                with self.assertRaisesRegex(ValueError,"quiescent"):
                    require_retry_source(path,selected)
