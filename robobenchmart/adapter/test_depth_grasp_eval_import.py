"""Check the relative-action name binding without importing the simulator."""

from pathlib import Path
import symtable
import unittest

from recover_depth_grasp_eval_import import BAD, EVAL, fixed_source


class EvalImportTest(unittest.TestCase):
    def test_main_uses_the_module_constant_in_all_modes(self):
        data = Path(__file__).with_name(EVAL).read_bytes().replace(b'\r\n', b'\n')
        scope = symtable.symtable(data.decode(), EVAL, 'exec')
        main = next(child for child in scope.get_children() if child.get_name() == 'main')
        self.assertTrue(main.lookup('OBSERVED_RELATIVE').is_global())
        target = b'        from depth_grasp_target_observation import TARGET_OBSERVATION\n'
        old = data.replace(target, BAD + b'\n' + target, 1)
        self.assertEqual(fixed_source(old), data)
        with self.assertRaises(ValueError):
            fixed_source(data)
