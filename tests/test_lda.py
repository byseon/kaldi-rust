import unittest

from kaldi_rust import _native


class FeatureContextTest(unittest.TestCase):
    def test_asymmetric_context_clamps_to_edge_frames(self):
        self.assertEqual(_native.splice_frames([[1,2],[3,4],[5,6]],2,0),
                         [[1,2,1,2,1,2],[1,2,1,2,3,4],[1,2,3,4,5,6]])

    def test_transform_rows_project_and_last_column_adds_bias(self):
        self.assertEqual(_native.transform_frames([[2,3],[-1,1]], [[2,-1,5],[0,1,2]]),
                         [[6,5],[2,3]])
        self.assertEqual(_native.transform_frames([[4,2]], [[0,1]]), [[2]])
        with self.assertRaises(ValueError):
            _native.transform_frames([[4,2]], [[1]])
