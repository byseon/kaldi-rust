import unittest

from kaldi_rust import add_deltas, apply_cmvn


class FeatureTransforms(unittest.TestCase):
    def test_native_float_rounding_in_mean_normalization_and_deltas(self):
        stats = [[5., 3.], [9., 0.]]
        self.assertEqual(apply_cmvn([[0.]], stats), [[-1.6666667461395264]])
        frames = [[x] * 13 for x in (1.25, 17.2, -2.3, -7.14, 1.01)]
        middle = add_deltas(frames)[2]
        self.assertEqual((middle[13], middle[26]), (-2.4820003509521484, 0.030999936163425446))

    def test_delta_repeated_boundary(self):
        rows = [[1.0], [3.0], [5.0]]
        self.assertEqual(add_deltas(rows, order=2, window=1),
                         [[1.0, 1.0, 1.0], [3.0, 2.0, 0.0], [5.0, 1.0, -1.0]])
        single, = add_deltas([[4.0, 8.0]], order=1, truncate=1)
        self.assertEqual(single[0], 4.0)
        self.assertAlmostEqual(single[1], 0.0, delta=1e-7)

    def test_cmvn_roundtrip_and_dimension_skip(self):
        rows = [[2.0, 1.0], [6.0, 7.0]]
        stats = [[8.0, 8.0, 2.0], [40.0, 50.0, 0.0]]
        norm = apply_cmvn(rows, stats, norm_vars=True, skip_dims=[1])
        self.assertEqual(norm, [[-1.0, 1.0], [1.0, 7.0]])
        self.assertEqual(apply_cmvn(norm, stats, norm_vars=True, reverse=True, skip_dims=[1]), rows)
        with self.assertRaises(ValueError):
            apply_cmvn(rows, [[0.0, 0.0, 0.0]])
