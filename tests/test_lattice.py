import math
import unittest
from kaldi_rust import _native


class LatticeTest(unittest.TestCase):
    def test_branching_weights_posteriors_and_formats(self):
        states = [(None, [(1, 3, 0., 1., [1]), (1, 4, 1., 0., [2])]), ((0., 0., []), [])]
        for compact in (False, True):
            lat = _native.KaldiLattice.from_parts(0, states, compact)
            self.assertEqual(lat.best_path(0.1, 1., 0.), ([3], [1]))
            self.assertEqual(lat.best_path(2., 1., 0.), ([4], [2]))
            lat = _native.KaldiLattice.read(lat.bytes())
            self.assertEqual(lat.parts(), (0, states))
            post = dict(lat.posteriors(1., 1.)[0])
            self.assertEqual(post, {1: 0.5, 2: 0.5})
            self.assertEqual(lat.scaled(2., 1., 0.).best_path(), ([4], [2]))

    def test_decoder_retains_competing_words_and_alignments(self):
        import struct
        from test_align_cli import graph, fm, model
        # Add a second acoustically equivalent word-bearing exit.
        fst = bytearray(graph())
        fst[-40:-32] = struct.pack("<q", 3)
        fst.extend(struct.pack("<iifi", 2, 77, 0.5, 0))
        decoder = _native._GmmDecoder(model(), bytes(fst))
        lattice, final = decoder.raw_lattice(b"\0B" + fm([[0],[1],[2]]), 0.1, 16, 0, 1000, 0.5, 6, True, 25)
        self.assertTrue(final)
        self.assertEqual(lattice.best_path(0.1)[1], [1,1,2])
        _, states = lattice.parts()
        self.assertIn(77, [arc[1] for _, arcs in states for arc in arcs])
        phones = lattice.phone_determinize(decoder, 6, .1)
        self.assertEqual(phones.best_path(.1), lattice.best_path(.1))
        self.assertTrue(all(arc[1] in (0, 1, 77)
                            for _, arcs in phones.parts()[1] for arc in arcs))
        self.assertEqual(phones.determinize(6, .1).best_path(.1), lattice.best_path(.1))

    def test_determinization_merges_word_sequences_and_retains_best_alignment(self):
        states = [
            (None, [(1, 0, 0., 0., [1]), (2, 0, 0., 0., [3])]),
            (None, [(3, 7, 1., 1., [2]), (3, 8, 5., 0., [2])]),
            (None, [(3, 7, 0., 3., [4])]),
            ((0., 0., []), []),
        ]
        lat = _native.KaldiLattice.from_parts(0, states, False)
        det = lat.determinize(100., 0.1)
        self.assertEqual(det.best_path(.1), ([7], [3, 4]))
        self.assertEqual(lat.determinize(100., 2.).best_path(2.), ([7], [1, 2]))
        self.assertEqual([arc[1] for arc in det.parts()[1][0][1]], [7, 8])
        self.assertEqual([arc[1] for arc in det.pruned(3., .1).parts()[1][0][1]], [7])
        post, likelihood = det.forward_backward(.1)
        self.assertAlmostEqual(likelihood, math.log(math.exp(-.3) + math.exp(-5.)), places=6)
        self.assertAlmostEqual(dict(post[1])[4], 1. / (1. + math.exp(-4.7)), places=6)

    def test_compact_rescore_replaces_acoustic_cost_of_every_frame(self):
        from test_align_cli import fm, model
        states = [
            (None, [(1, 7, .4, 12., [1])]),
            (None, [(2, 0, 0., 20., [2])]),
            ((0., 0., []), []),
        ]
        raw = _native.KaldiLattice.from_parts(0, states, False)
        compact = raw.compacted()
        acoustic = _native._AlignmentModel(model(), 0., 0.)
        new = compact.rescore(acoustic, b"\0B" + fm([[0.], [2.]]), 0.)
        self.assertEqual(new.best_path(), ([7], [1, 2]))
        arcs = new.parts()[1][0][1]
        self.assertEqual(len(arcs), 1)
        self.assertAlmostEqual(arcs[0][2], .4)
        self.assertAlmostEqual(arcs[0][3], math.log(2. * math.pi) + 2., places=6)

    def test_negative_epsilon_cycle_is_reported(self):
        import struct
        from test_align_cli import fm, graph, model
        fst = bytearray(graph())
        fst[-40:-32] = struct.pack("<q", 3)
        fst.extend(struct.pack("<iifi", 0, 0, -1., 1))
        dec = _native._GmmDecoder(model(), bytes(fst))
        with self.assertRaisesRegex(ValueError, "epsilon cycle"):
            dec.raw_lattice(b"\0B" + fm([[0.]]), .1, 16., 0, 1000, .5, 6., True, 25)
