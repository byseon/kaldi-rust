import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native, read_gmm_pdfs


TOPO = """<Topology> <TopologyEntry> <ForPhones> 1 3 </ForPhones>
<State> 0 <PdfClass> 0 <Transition> 0 0.6 <Transition> 1 0.4 </State>
<State> 1 </State> </TopologyEntry> </Topology>"""


class InitMonoTest(unittest.TestCase):
    def test_gaussian_initialization_and_phone_tying(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            for binary in (False, True):
                model, tree = _native.initialize_mono(TOPO, 2, binary=binary)
                self.assertEqual(tree.startswith(b"\0B"), binary)
                path.write_bytes(model)
                initial = read_gmm_pdfs(path)
                self.assertEqual(len(initial), 2)
                self.assertEqual(initial[1].means, [[1.0, 1.0]])
                self.assertEqual(initial[1].variances, [[1.0, 1.0]])
                model, _ = _native.initialize_mono(TOPO, 2, shared="3 1\n", binary=binary,
                                                    features=iter(([[2, -2]], [[4, 2]])))
                path.write_bytes(model)
                trained, = read_gmm_pdfs(path)
                self.assertEqual(trained.means, [[3, 0]])
                self.assertEqual(trained.variances, [[1, 4]])

    def test_validation(self):
        for kwargs in ({"shared": "1"}, {"shared": "1 3\n1"}, {"shared": ""},
                       {"features": []}, {"features": [[[1], [1]]]},
                       {"features": [[[1, 2], [3, 4]]]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _native.initialize_mono(TOPO, 1, **kwargs)
        for topo in (TOPO.replace("0.6", "-0.5"), TOPO.replace("1 0.4", "2 0.4"),
                     TOPO.replace("<State> 1", "<State> 8")):
            with self.assertRaises(ValueError):
                _native.initialize_mono(topo, 2)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native Kaldi tools")
    def test_native_reads_both_encodings(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "topo").write_text(TOPO)
            for binary in (True, False):
                model, tree = _native.initialize_mono(TOPO, 2, binary=binary)
                (root / "ours.mdl").write_bytes(model)
                (root / "ours.tree").write_bytes(tree)
                subprocess.run([native / "gmm-init-mono", "topo", "2", "ref.mdl", "ref.tree"],
                               cwd=root, capture_output=True, check=True)
                for name, utility in (("mdl", "gmm-info"), ("tree", "tree-info")):
                    expected = subprocess.run([native / utility, f"ref.{name}"], cwd=root,
                                              capture_output=True, check=True).stdout
                    actual = subprocess.run([native / utility, f"ours.{name}"], cwd=root,
                                            capture_output=True, check=True).stdout
                    self.assertEqual(actual, expected)
                    if binary:
                        self.assertEqual((root / f"ours.{name}").read_bytes(),
                                         (root / f"ref.{name}").read_bytes())

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the original mini-LibriSpeech monophone recipe")
    def test_native_recipe_model_and_tree(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        data = s5 / "data/train_500short/split5/1"
        lang = s5 / "data/lang_nosp"
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            # Use reference features to compare the complete initializer in isolation.
            for command in (
                ["apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                 f"scp:{data}/feats.scp", "ark:cmvn"],
                ["add-deltas", "ark:cmvn", "ark:delta"],
                ["subset-feats", "--n=10", "ark:delta", "ark:ten"],
            ):
                subprocess.run([native / command[0], *command[1:]], cwd=work,
                               capture_output=True, check=True)
            rust = subprocess.run([sys.executable, "-c", "from kaldi_rust.mono_cli import gmm_init_mono; gmm_init_mono()",
                                   f"--shared-phones={lang}/phones/sets.int", "--train-feats=ark,s,cs:cat ten |",
                                   lang / "topo", "39", "0.mdl", "tree"], cwd=work, capture_output=True)
            self.assertEqual(rust.returncode, 0, rust.stderr)
            for name in ("0.mdl", "tree"):
                actual = hashlib.sha256((work / name).read_bytes()).hexdigest()
                expected = hashlib.sha256((s5 / "exp/mono" / name).read_bytes()).hexdigest()
                self.assertEqual(actual, expected, name)
