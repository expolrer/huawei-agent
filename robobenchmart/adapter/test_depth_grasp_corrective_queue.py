import json
from pathlib import Path
import tempfile
import unittest

from queue_depth_grasp_corrective import baseline_ready, sha


class CorrectiveQueueGateTest(unittest.TestCase):
    def test_capture_requires_the_terminal_relative_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp)
            (r/"fit").mkdir()
            (r/"comparison").mkdir()
            checkpoint=r/"fit/latest.pt"
            checkpoint.write_bytes(b"candidate")
            digest=sha(checkpoint.read_bytes())
            (r/"comparison/protocol.json").write_text(json.dumps(dict(
                protocol="full_combined_scene_observed_relative_dit_v1",all_fixed_stock_columns=True,
                lanes=list(range(36)),checkpoint_sha256=digest)))
            (r/"fit/finished.json").write_text(json.dumps(dict(candidate_sha256=digest,promoted=False,
                epochs=16,optimizer_updates=200)))
            final=r/"comparison/finished.json"
            final.write_text(json.dumps(dict(columns=35,promoted=False,learned_passes=0)))
            with self.assertRaisesRegex(ValueError,"complete relative-action baseline"):
                baseline_ready(r)
            final.write_text(json.dumps(dict(columns=36,promoted=False,learned_passes=2)))
            self.assertEqual(baseline_ready(r),2)
            checkpoint.write_bytes(b"different candidate")
            with self.assertRaisesRegex(ValueError,"complete relative-action baseline"):
                baseline_ready(r)
