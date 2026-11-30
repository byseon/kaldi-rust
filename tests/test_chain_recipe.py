import contextlib
import gzip
import io
import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from kaldi_rust import ChainGraph, ChainTdnn, _native, write_matrix
from kaldi_rust.chain_training import main


TWO_PHONE_TOPOLOGY = """<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones>
<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
<State> 1 </State> </TopologyEntry> </Topology>"""


class ChainRecipeTest(unittest.TestCase):
    def test_independent_run_reloads_and_rejects_incomplete_supervision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data/train_500short"
            ali = root / "exp/mono"
            data.mkdir(parents=True)
            ali.mkdir(parents=True)
            model, tree = _native.initialize_mono(TWO_PHONE_TOPOLOGY, 2)
            (ali / "tree").write_bytes(tree)
            (ali / "final.mdl").write_bytes(model)
            (data / "utt2spk").write_text("a spk\nb spk\n")
            (data / "cmvn.scp").write_text("spk cmvn.mat\n")
            (data / "feats.scp").write_text("a a.mat\nb b.mat\n")
            first, second = [[-1., 1.]] * 4, [[1., -1.]] * 4
            write_matrix(root / "a.mat", first + second)
            write_matrix(root / "b.mat", second + first)
            write_matrix(root / "cmvn.mat", [[0., 0., 16.], [16., 16., 0.]], double_precision=True)
            rows = b"a 1 1 1 2 3 3 3 4\nb 3 3 3 4 1 1 1 2\n"
            (ali / "ali.1.gz").write_bytes(gzip.compress(rows))
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(root), str(root / "trained"), "--epochs", "3"])
            report = json.loads((root / "trained/result.json").read_text())
            self.assertEqual(report["processed_training_frames"], 48)
            self.assertGreater(report["reloaded_final_lf_mmi_per_frame"], report["initial_lf_mmi_per_frame"])
            self.assertNotEqual(report["sha256"]["final.raw"], report["sha256"]["initial.raw"])
            self.assertEqual(len(ChainTdnn.load(root / "trained/final.raw").scores(first)), 4)
            (ali / "ali.1.gz").write_bytes(gzip.compress(rows.splitlines(keepends=True)[0]))
            with self.assertRaisesRegex(ValueError, "missing alignment"):
                main([str(root), str(root / "failed")])
            self.assertFalse((root / "failed").exists())

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires the upstream chain tools")
    def test_phone_bigram_and_denominator_match_native(self):
        binaries = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        phones = [[1, 2, 1], [2, 2, 1, 1], [2, 1, 1, 2]]
        rust_lm = _native.chain_phone_lm(phones, 2, 2, 0)
        model, tree = _native.initialize_mono(TWO_PHONE_TOPOLOGY, 2)
        rust_den = _native.build_chain_den_fst(rust_lm, tree, model)
        with tempfile.TemporaryDirectory() as temp:
            wd = Path(temp)
            (wd / "tree").write_bytes(tree)
            (wd / "model").write_bytes(model)
            (wd / "phones").write_text("".join(f"utt{i} {' '.join(map(str, seq))}\n" for i, seq in enumerate(phones)))
            for exe, args in [
                ("chain-est-phone-lm", ["--ngram-order=2", "--no-prune-ngram-order=2", "ark:phones", "lm"]),
                ("chain-make-den-fst", ["tree", "model", "lm", "den", "normalizer"]),
            ]:
                subprocess.run([binaries / exe, *args], cwd=wd, capture_output=True, check=True)
            for rust, name in [(rust_lm, "lm"), (rust_den, "den")]:
                def arcs(raw):
                    return _native.fst_print(raw, "", "", "", True, False, True, "", " ", "", "").splitlines()
                self.assertEqual(arcs(rust), arcs((wd / name).read_bytes()))

            def path_weights(binary):
                states, start, arcs, finals = _native.chain_denominator_parts(binary, 2)
                initial = [-math.inf] * states
                initial[start] = 0
                graph = ChainGraph(states, 2, arcs, initial, finals)
                return graph.forward_backward([0.25, -1.5] * 11, 11)
            rust_mass, rust_post = path_weights(_native.chain_normalization_fst(rust_den, 2))
            ref_mass, ref_post = path_weights((wd / "normalizer").read_bytes())
            self.assertAlmostEqual(rust_mass, ref_mass, places=6)
            self.assertLess(max(abs(x-y) for x,y in zip(rust_post, ref_post)), 1e-6)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native chain-est-phone-lm")
    def test_ngram_pruning_and_ties(self):
        exe = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve() / "chain-est-phone-lm"
        rng = random.Random(76)
        phones = [[rng.randrange(1, 7) for _ in range(rng.randrange(8, 30))] for _ in range(45)]
        table = "".join(f"utt{i} {' '.join(map(str, seq))}\n" for i, seq in enumerate(phones)).encode()
        for order, keep, extra in [(4, 3, 0), (4, 2, 10), (3, 1, 30), (5, 4, 1000)]:
            with self.subTest(order=order, keep=keep, extra=extra):
                native = subprocess.run([exe, f"--ngram-order={order}", f"--no-prune-ngram-order={keep}",
                                         f"--num-extra-lm-states={extra}", "ark:-", "-"],
                                        input=table, capture_output=True, check=True).stdout
                rust = _native.chain_phone_lm(phones, order, keep, extra)
                def rows(fst):
                    return _native.fst_print(fst, "", "", "", True, False, True, "", " ", "", "")
                self.assertEqual(rows(rust), rows(native))


if __name__ == "__main__":
    unittest.main()
