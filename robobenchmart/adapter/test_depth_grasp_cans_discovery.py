import unittest

from audit_depth_grasp_cans_discovery import first_run


class ShortCanDiscoveryTest(unittest.TestCase):
    def test_dropout_resets_and_confirmation_is_not_backdated(self):
        self.assertEqual(first_run([True, True, False, True, True, True, False], 3), 5)
        self.assertIsNone(first_run([True, True, False, True], 3))
        self.assertEqual(first_run([True, False], 1), 0)
