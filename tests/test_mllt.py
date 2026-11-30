import math
import unittest

from kaldi_rust import _native
from test_align_cli import fm, model


class MlltTest(unittest.TestCase):
    def test_weighted_stats_estimation_and_serialization(self):
        acoustic = _native._AlignmentModel(model(), 0, 0)
        stats = _native.MlltStats(1, 0.0)
        rows = b"\0B" + fm([[1], [2]])
        self.assertTrue(stats.accumulate(acoustic, rows, [[(1, 0.3), (2, 0.7)], [(1, 1)]]))
        encoded = stats.bytes()
        recovered = _native.MlltStats.read(encoded)
        self.assertEqual(recovered.bytes(), encoded)
        self.assertEqual(recovered.count, 2)
        self.assertAlmostEqual(recovered.estimate()[0][0], math.sqrt(2 / 5), places=6)
        self.assertFalse(stats.accumulate(acoustic, rows, [[]]))
        self.assertEqual(stats.bytes(), encoded)
        recovered.add(stats)
        self.assertEqual(recovered.count, 4)
        self.assertEqual(recovered.estimate(), stats.estimate())

    def test_linear_and_affine_composition(self):
        self.assertEqual(_native.compose_transforms([[2, 3]], [[1, 4]], False), [[2, 8, 3]])
        self.assertEqual(_native.compose_transforms([[2, 3]], [[1, 4]], True), [[2, 11]])
        self.assertEqual(_native.compose_transforms([[2]], [[1, 4]], False), [[2, 8]])
