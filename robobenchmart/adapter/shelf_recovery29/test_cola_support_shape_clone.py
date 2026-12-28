import unittest

import numpy as np

from cola_support_shape_clone import canonical_faces, deck_faces


class ShapeCloneTest(unittest.TestCase):
    def test_face_permutation_and_cyclic_shift_preserve_but_flips_do_not(self):
        verts = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]]
        original = canonical_faces(verts, [[0, 1, 2], [1, 2, 3]])
        self.assertEqual(original, canonical_faces(verts, [[3, 1, 2], [2, 0, 1]]))
        self.assertNotEqual(original, canonical_faces(verts, [[3, 2, 1], [2, 0, 1]]))

    def test_deck_partition_rejects_vertical_and_wrong_height_faces(self):
        verts = np.array([[0., 0., .6], [1., 0., .6], [1., 1., .6], [1., 1., .9],
                          [0., 0., .9], [1., 0., .9]])
        faces = [[0, 1, 2], [1, 2, 3], [3, 4, 5], [2, 2, 2]]
        np.testing.assert_array_equal(deck_faces(verts, faces, .6), [True, False, False, False])
