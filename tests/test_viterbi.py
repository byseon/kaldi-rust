import unittest

import kaldi_rust


class ViterbiTest(unittest.TestCase):
    def test_graph_acoustics_transitions_and_final_cost(self):
        # First listed state is the start. Includes epsilon arcs at both ends,
        # an emitting self-loop, and two final states with different costs.
        fst = """9 4 0 71 1
                 4 4 1 0
                 4 5 2 0 0.25
                 5 2 0 72 -0.5
                 5 1.5
                 2 0.75"""
        path, score = kaldi_rust.viterbi_align(
            fst, [0, 1], [[-1, -20], [-15, -2]], acoustic_scale=0.5,
            transition_costs=[0.125, 0.375],
        )
        self.assertEqual(path, [1, 2])
        self.assertAlmostEqual(score, -(1 + 0.5 + 0.125 + 1 + 0.375 + 0.25 - 0.5 + 0.75))

    def test_beam_retries_only_full_transcript_paths(self):
        fst = "0 1 1 0\n0 2 2 0 5\n1 1 1 0\n2 3 2 0\n3"
        frames = [[0.0], [0.0]]
        with self.assertRaises(ValueError):
            kaldi_rust.viterbi_align(fst, [0, 0], frames, beam=1, retry_beam=0)
        self.assertEqual(kaldi_rust.viterbi_align(fst, [0, 0], frames, beam=1, retry_beam=10),
                         ([2, 2], -5))

    def test_empty_input_and_zero_cost_epsilon_cycle(self):
        self.assertEqual(kaldi_rust.viterbi_align("9 3 0 0 2\n3 9 0 0\n3 4", [], []),
                         ([], -6))
        with self.assertRaises(ValueError):
            kaldi_rust.viterbi_align("0 1 1 0\n1", [0], [])

    def test_rejects_negative_epsilon_cycles_and_invalid_inputs(self):
        for fst, pdfs, scores in [
            ("0 1 0 0 -2\n1 0 0 0 1\n1", [], []),
            ("0 1 2 0\n1", [0], [[0]]),
            ("0 1 1 0\n1", [1], [[0]]),
            ("0 1 1 0\n1", [0], [[0], [0, 1]]),
            ("0 1 1 0 nan\n1", [0], [[0]]),
            ("0 1 1 0\n1", [0], [[float("nan")]]),
        ]:
            with self.subTest(fst=fst), self.assertRaises(ValueError):
                kaldi_rust.viterbi_align(fst, pdfs, scores)
