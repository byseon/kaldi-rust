import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.lattice_cli import iter_lattices
from kaldi_rust.lattice_oracle_cli import main
from kaldi_rust.phone_cli import iter_alignments


class LatticeOracleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The zero-acoustic-cost transcript loses on word edits. Of the two
        # realizations of the winning words, the one with transition 5 is cheaper.
        self.lattice = _native.KaldiLattice.from_parts(0, [
            (None, [(1,10,0.,1.,[1]), (2,20,0.,0.,[2])]),
            (None, [(3,99,.5,0.,[4]), (3,99,0.,0.,[5])]),
            (None, [(4,30,0.,0.,[8])]),
            (None, [(4,30,0.,4.,[9])]),
            ((0.,0.,[]), []),
        ], False)
        self.lats = self.root / "lats"
        self.lats.write_bytes(b"utt " + self.lattice.bytes() + b"missing " + self.lattice.bytes())
        self.refs = self.root / "refs"
        self.refs.write_text("utt 10 99 30 40\n")

    def test_oracle_uses_edit_cost_then_recovers_the_weighted_path(self):
        words, errors, path = _native.lattice_oracle(self.lattice, [10,99,30,40], {99}, True)
        self.assertEqual(words, [10,30])
        self.assertEqual(errors, [0,1,0])
        self.assertEqual(path.best_path(), ([10,99,30], [1,5,9]))
        self.assertEqual(self.lattice.best_path(), ([20,30], [2,8]))
        self.assertIsNone(_native.lattice_oracle(_native.KaldiLattice.from_parts(0, [(None, [])]), [], set(), False))
        final = _native.KaldiLattice.from_parts(0, [((0.,0.,[]), [])])
        self.assertEqual(_native.lattice_oracle(final, [3,4], set(), False)[:2], ([], [0,2,0]))
        # Equal alignment strings and costs leave the original output word as
        # the secondary OpenFst sort key after wildcard relabeling.
        tied = _native.KaldiLattice.from_parts(0, [(None, [(1,99,0.,0.,[1]), (1,0,0.,0.,[1])]),
                                                    ((0.,0.,[]), [])])
        _, _, best = _native.lattice_oracle(tied, [], {99}, True)
        self.assertEqual(best.best_path(), ([], [1]))

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native lattice-oracle")
    def test_native_transcript_counts_and_path_on_ambiguous_lattices(self):
        oracle = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve() / "lattice-oracle"
        self.refs.write_text("unique 10 99 30 40\ntied 77 30\nempty \n")
        self.lats.write_bytes(b"unique "+self.lattice.bytes()+b"tied "+self.lattice.compacted().bytes()
                              +b"empty "+self.lattice.bytes()+b"missing "+self.lattice.bytes())
        syms = self.root / "words"
        syms.write_text("<eps> 0\nten 10\ntwenty 20\nthirty 30\nforty 40\nunknown 77\nnoise 99\n")
        wild = self.root / "wild"
        wild.write_text("noise \n")
        options = [f"--word-symbol-table={syms}", f"--wildcard-symbols-list={wild}"]
        def args(tag):
            return [*options, f"--write-lattices=ark:{self.root}/lat-{tag}", f"ark:{self.lats}",
                    f"ark:{self.refs}", f"ark:{self.root}/words-{tag}", f"ark:{self.root}/edit-{tag}"]
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            main(args("rust"))
        ref = subprocess.run([oracle,*args("ref")],check=True,capture_output=True).stderr.decode()
        for table in ["words","edit"]:
            self.assertEqual((self.root/f"{table}-rust").read_bytes(), (self.root/f"{table}-ref").read_bytes())
        words = dict(iter_alignments(f"ark:{self.root}/words-rust"))
        self.assertEqual(words["unique"], [10,30])
        self.assertIn(words["tied"], ([10,30],[20,30]))
        for (u,a),(v,b) in zip(iter_lattices(f"ark:{self.root}/lat-rust"),
                                iter_lattices(f"ark:{self.root}/lat-ref"), strict=True):
            self.assertEqual(u,v)
            self.assertEqual(a.parts(),b.parts())
        for line in log.getvalue().splitlines():
            if line.startswith(("Overall %WER", "unique (", "tied (", "Scored ")):
                self.assertIn(line,ref)
