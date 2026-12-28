import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation_setup import load_preparation_commands


class PreparationTests(unittest.TestCase):
    def test_reads_only_preparation_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.npz"
            commands = np.ones((4, 13), dtype=np.float32)
            np.savez(path, setup_actions=commands, seed=123, env_id="test",
                     scene_dir=directory, action=np.array([object()], dtype=object),
                     head_rgbm=np.array([object()], dtype=object))
            np.testing.assert_array_equal(
                load_preparation_commands(path, 123, "test", directory), commands)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_preparation_commands(path, 124, "test", directory)

    def test_rejects_invalid_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.npz"
            for commands in (np.zeros((4, 8)), np.full((4, 13), np.nan)):
                np.savez(path, setup_actions=commands, seed=123, env_id="test", scene_dir=directory)
                with self.assertRaises(ValueError):
                    load_preparation_commands(path, 123, "test", directory)


if __name__ == "__main__":
    unittest.main()
