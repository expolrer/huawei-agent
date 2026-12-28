import unittest
from pathlib import Path
from stall_diagnostic_metrics import stall_window, planned_cases, derive_stall_evaluator


class StallTests(unittest.TestCase):
    def rows(self):
        return [dict(held=True,placed=False,target_xyz=[0.,0.,1.],target_distance_m=.7) for _ in range(100)]

    def test_stationary_held_is_evidence_only(self):
        self.assertTrue(stall_window(self.rows())['stalled'])

    def test_transport_not_stall(self):
        rows=self.rows();rows[-1]=dict(rows[-1],target_xyz=[.1,0.,1.],target_distance_m=.6)
        self.assertFalse(stall_window(rows)['stalled'])

    def test_not_grasped_not_stall(self):
        self.assertFalse(stall_window([{**r,'held':False} for r in self.rows()])['stalled'])

    def test_placed_not_stall(self):
        self.assertFalse(stall_window([{**r,'placed':True} for r in self.rows()])['stalled'])

    def test_short_window_not_failure(self):
        self.assertFalse(stall_window(self.rows()[:20])['stalled'])

    def test_fixed_plan_no_random_seed_replacement(self):
        seeds=list(range(50));cases=planned_cases(seeds)
        self.assertEqual(len(cases),160)
        self.assertEqual(len({(c['seed'],c['chunk'],c['horizon']) for c in cases}),160)
        self.assertEqual({c['seed'] for c in cases},set(seeds))
        self.assertEqual(cases[0],dict(seed=0,chunk=16,horizon=500))
        with self.assertRaises(ValueError):planned_cases([0]*50)

    def test_derived_evaluator_compiles(self):
        path=Path(__file__).with_name('selected_eval_current_source.txt')
        if not path.exists():self.skipTest('No local pinned evaluator fixture')
        source=derive_stall_evaluator(path.read_text(encoding='utf-8'))
        self.assertIn('append_step(args.output',source)
        self.assertIn('stop_decision(',source)


if __name__=='__main__':unittest.main()
