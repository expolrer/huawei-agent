"""Regression checks for isolated, success-only terminal deferral."""
import unittest
from pathlib import Path

from release_review_rules import censored_candidate, derive_evaluator, stop_decision


class ReleaseRulesTests(unittest.TestCase):
    def decide(self, **updates):
        flags = dict(success=True, placed=True, released=False, verified=True,
                     drift=False, terminated=True, truncated=False, failed=False)
        flags.update(updates)
        return stop_decision(**flags)

    def test_success_held_continues(self):
        self.assertEqual(self.decide(), (False, 'success_termination_deferred'))

    def test_released_success_stops(self):
        self.assertEqual(self.decide(released=True), (True, 'success_with_release'))

    def test_unplaced_success_continues(self):
        self.assertFalse(self.decide(placed=False, released=True)[0])

    def test_failure_not_ignored(self):
        self.assertEqual(self.decide(failed=True), (True, 'environment_failure'))

    def test_unsuccessful_termination_not_ignored(self):
        self.assertEqual(self.decide(success=False), (True, 'environment_termination'))

    def test_truncation_not_ignored(self):
        self.assertEqual(self.decide(truncated=True), (True, 'environment_truncation'))

    def test_drift_not_ignored(self):
        self.assertEqual(self.decide(drift=True), (True, 'body_drift'))

    def test_ordinary_step_continues(self):
        self.assertEqual(self.decide(success=False, terminated=False), (False, 'continue'))

    def test_unverified_unchanged(self):
        self.assertTrue(self.decide(verified=False)[0])

    def test_censored_selection(self):
        row = dict(status='completed', success=True, environment_success=True,
                   body_lock_valid=True, grounded_target_released=False, steps=124)
        self.assertTrue(censored_candidate(row, 500))
        for field, value in [('status', 'exception'), ('steps', 500),
                             ('grounded_target_released', True), ('success', False)]:
            self.assertFalse(censored_candidate({**row, field: value}, 500))

    def test_derived_copy_compiles_without_original_edit(self):
        path = Path(__file__).with_name('selected_eval_current_source.txt')
        if not path.exists():
            self.skipTest('Local preserved evaluator source absent')
        original = path.read_text(encoding='utf-8')
        patched = derive_evaluator(original)
        self.assertNotEqual(original, patched)
        self.assertEqual(original, path.read_text(encoding='utf-8'))
        self.assertIn('terminal_reason=terminal_reason', patched)
        with self.assertRaises(ValueError):
            derive_evaluator(patched)


if __name__ == '__main__':
    unittest.main()
