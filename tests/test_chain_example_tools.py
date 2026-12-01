import io
from pathlib import Path
import tempfile
import unittest

from kaldi_rust.chain_example_cli import copy_main, merge_main, shuffle_main
from kaldi_rust.chain_examples import iter_chain_batches
from test_chain_examples import example_bytes


class TestChainExampleTools(unittest.TestCase):
    def test_copy_shift_trim_shuffle_and_scp_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src, ark, scp, shuffled, merged = (d / p for p in ("raw", "copy", "copy.scp", "shuf", "mb"))
            record = example_bytes().split(b" ", 1)[1]
            src.write_bytes(b"".join(f"utt-{i}?lang=default ".encode() + record for i in range(5)))
            self.assertEqual(copy_main(["--frame-shift=-1", "--right-context=0", f"ark:{src}",
                                        f"ark,scp:{ark},{scp}"]), 0)
            self.assertEqual(shuffle_main(["--buffer-size=3", "--srand=4", f"scp:{scp}", f"ark:{shuffled}"]), 0)
            self.assertEqual(merge_main(["--multilingual-eg=true", "--minibatch-size=5=1:3/100=2",
                                         f"ark:{shuffled}", f"ark:{merged}"]), 0)
            output = list(iter_chain_batches(io.BytesIO(merged.read_bytes())))
            self.assertEqual([e.key for e in output], ["merged-0-3?lang=default", "merged-1-2?lang=default"])
            for e in output:
                self.assertEqual(e.output_name, "output-default")
                for f, rows, weights in zip(e.features, e.output_rows, e.deriv_weights):
                    self.assertEqual(f, [[1], [2], [3], [4], [5]])
                    self.assertEqual(rows, [2, 4])
                    self.assertEqual(weights, [1., 0.25])
                n = len(e.features)
                z, occ = e.numerator.forward_backward([0.] * (4*n), 2*n)
                indi, = iter_chain_batches(io.BytesIO(example_bytes()))
                z1, occ1 = indi.numerator.forward_backward([0.]*4, 2)
                self.assertAlmostEqual(z, n*z1)
                for a, b in zip(occ, occ1*n):
                    self.assertAlmostEqual(a, b)

    def test_copy_round_robin_and_discard_partial_minibatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src, a, b, out = (d / p for p in ("src", "a", "b", "out"))
            src.write_bytes(example_bytes() * 3)
            self.assertEqual(copy_main([f"ark:{src}", f"ark:{a}", f"ark:{b}"]), 0)
            self.assertEqual(a.read_bytes(), example_bytes() * 2)
            self.assertEqual(b.read_bytes(), example_bytes())
            self.assertEqual(merge_main(["--minibatch-size=4", f"ark:{src}", f"ark:{out}"]), 1)
            self.assertEqual(out.read_bytes(), b"")
            self.assertEqual(copy_main(["--left-context=0", "--right-context=0",
                                        f"ark:{src}", f"ark:{out}"]), 0)
            first = next(iter_chain_batches(io.BytesIO(out.read_bytes())))
            self.assertEqual(first.features, [[[2.], [3.], [4.]]])

    def test_get_egs_subsampling_padding_normalization_and_weights(self):
        import struct
        from kaldi_rust import _native
        from kaldi_rust.chain_example_cli import get_main
        from test_chain_examples import basic

        # Eight input frames, four subsampled labels. The normalizing
        # acceptor charges a different cost for every pdf.
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            features, sup, norm, egs, weights = (d / p for p in ("feat", "sup", "norm", "egs", "w"))
            features.write_bytes(b"u " + _native._encode_feature_matrix([[i] for i in range(8)], False, False, 1))
            weights.write_bytes(b"u [ 0.1 0.2 0.3 0.4 ]\n")
            norm.write_bytes(_native.fst_compile("0 0 1 0.5\n0 0 2 0.75\n0\n", "", "", "", True, True, False, False))
            entries = [(1, 0., 1), (2, 0., 2), (2, 0., 3), (1, 0., 4), (-1, 0., -1)]
            fst = (struct.pack("<Ii16si8s", 2125659606, 16, b"compact_acceptor", 8, b"standard")
                   + struct.pack("<iiQqqq6I", 2, 0, 0, 0, 5, 4, 0, 1, 2, 3, 4, 5)
                   + b"".join(struct.pack("<ifi", *arc) for arc in entries))
            sup.write_bytes(b"u \0B<Supervision> <Weight> " + struct.pack("<Bf", 4, 1.)
                            + b"<NumSequences> " + basic(1) + b"<FramesPerSeq> " + basic(4)
                            + b"<LabelDim> " + basic(2) + b"<End2End> F" + fst + b"</Supervision> ")
            self.assertEqual(get_main(["--num-frames=4", "--frame-subsampling-factor=2", "--long-key=true",
                                       "--left-context-initial=1", "--right-context-final=1", "--compress=false",
                                       f"--deriv-weights-rspecifier=ark:{weights}", str(norm),
                                       f"ark:{features}", f"ark,s,cs:{sup}", f"ark:{egs}"]), 0)
            first, second = iter_chain_batches(io.BytesIO(egs.read_bytes()))
            self.assertEqual([first.key, second.key], ["u-0-1-4-0-v1", "u-4-0-4-1-v1"])
            self.assertEqual(first.features, [[[0], [0], [1], [2], [3]]])
            self.assertEqual(second.features, [[[4], [5], [6], [7], [7]]])
            self.assertEqual(first.output_rows, [[1, 3]])
            self.assertEqual(second.output_rows, [[0, 2]])
            self.assertAlmostEqual(first.deriv_weights[0][0], 0.1)
            self.assertAlmostEqual(second.deriv_weights[0][1], 0.4)
            self.assertEqual(first.numerator.forward_backward([0.]*4, 2), (-1.25, [1., 0., 0., 1.]))
            self.assertEqual(second.numerator.forward_backward([0.]*4, 2), (-1.25, [0., 1., 1., 0.]))

    def test_preconditioning_uses_graph_posteriors_and_caps_singular_values(self):
        import math
        import struct
        from kaldi_rust import _native
        from kaldi_rust.chain_example_cli import acc_lda_main, transform_main
        from test_lda_training import unpack_stats

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            egs, raw, stats, transform = (d / p for p in ("egs", "init.raw", "stats", "lda.mat"))
            egs.write_bytes(example_bytes() * 8)
            raw.write_bytes(b"\0B<Nnet3> \ninput-node name=input dim=1\noutput-node name=output input=input\n\n"
                            b"<NumComponents> " + struct.pack("<Bi", 4, 0) + b"</Nnet3> ")
            self.assertEqual(acc_lda_main([str(raw), f"ark:{egs}", str(stats)]), 0)
            counts, sums, _ = unpack_stats(stats.read_bytes())
            second_pdf_prob = 1 / (1 + math.exp(1.2))
            self.assertAlmostEqual(counts[1], 8 * second_pdf_prob, places=5)
            self.assertAlmostEqual(sum(counts), 16, places=5)
            self.assertAlmostEqual(sum(s[0] for s in sums), 48, places=5)
            self.assertEqual(transform_main(["--within-class-factor=1", "--max-singular-value=.2",
                                             str(transform), str(stats)]), 0)
            row, = _native._decode_feature_matrix(transform.read_bytes())
            self.assertAlmostEqual(abs(row[0]), .2, places=6)
            self.assertAlmostEqual(row[1], -3*row[0], places=6)
