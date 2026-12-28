"""Check the evaluator's actual stopping expression without importing a simulator."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


class FullOnlySearchTests(unittest.TestCase):
    def decision(self, *, full=False, stage=False, require_full=True, stop=True):
        tree = ast.parse(Path(__file__).with_name("eval_fixed_arm.py").read_text())
        conditions = [node.test for node in ast.walk(tree) if isinstance(node, ast.If)
                      and "args.stop_after_verified_success" in ast.unparse(node.test)]
        self.assertEqual(len(conditions), 1)
        expression = compile(ast.Expression(conditions[0]), "eval_stopping_condition", "eval")
        return eval(expression, {"args": SimpleNamespace(stop_after_verified_success=stop,
                                                         require_full_success=require_full),
                                 "result": {"verified_full_success": full, "verified_grasp_stage": stage}})

    def test_lift_never_stops_full_only_search(self):
        self.assertFalse(self.decision(stage=True))

    def test_full_success_stops_search(self):
        self.assertTrue(self.decision(full=True))

    def test_failure_continues(self):
        self.assertFalse(self.decision())

    def test_old_stage_behavior_is_explicitly_preserved(self):
        self.assertTrue(self.decision(stage=True, require_full=False))

    def test_unrequested_early_stop_is_disabled(self):
        self.assertFalse(self.decision(full=True, stop=False))


if __name__ == "__main__":
    unittest.main()
