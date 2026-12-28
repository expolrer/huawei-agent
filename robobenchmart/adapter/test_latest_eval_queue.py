import inspect
import json
from pathlib import Path
import tempfile
import unittest

import evaluate_latest_queue as queue


class EvaluationProtocolTests(unittest.TestCase):
    def test_all_five_items(self):
        self.assertEqual(set(queue.ITEMS), {'fanta','nivea','stars','nestle','slam'})

    def test_success_does_not_finish_group(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/'results_auto.jsonl').write_text(json.dumps(dict(seed=10,success=True,verified_full_success=True))+'\n')
            result=queue.group_summary(p,'auto',range(10,60))
            self.assertEqual(result['completed'],1)
            self.assertEqual(result['expected'],50)
            self.assertEqual(result['verified_full_successes'],1)

    def test_duplicate_results_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/'results_auto.jsonl').write_text('{"seed":10}\n{"seed":10}\n')
            with self.assertRaises(AssertionError):queue.group_summary(p,'auto',range(10,60))

    def test_formal_runner_has_no_success_early_stop(self):
        source=inspect.getsource(queue.main)
        self.assertNotIn('--stop-after-verified-success',source)
        self.assertIn("for count in [1,50]",source)
        self.assertIn("for mode in ['auto','oracle']",source)
        self.assertIn('GT audits never gate automatic policy actions',source)


if __name__=='__main__':unittest.main()
