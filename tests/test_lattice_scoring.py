import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.lattice_cli import iter_lattices
from kaldi_rust.phone_cli import iter_alignments


class LatticeScoring(unittest.TestCase):
    def test_branching_lattice_and_conversion(self):
        states = [(None, [(1, 3, 1., 2., [2,1]), (2,7,2.,1.,[3])]),
                  ((1.,0.,[4]), []), ((0.,0.,[4,5]), [])]
        obj = _native.KaldiLattice.from_parts(0, states, True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"lat").write_bytes(b"utt " + obj.bytes())
            bins = [Path(sys.executable).parent]
            if os.environ.get("KALDI_RUST_NATIVE_BIN"):
                bins.append(Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve())
            for folder in bins:
                def cmd(name, *args):
                    subprocess.run([folder/name, *args], cwd=root, capture_output=True, check=True)
                cmd("lattice-depth-per-frame", "ark:lat","ark:depth")
                self.assertEqual(next(iter_alignments(f"ark:{root}/depth"))[1], [2,2,2])
                cmd("lattice-scale", "--inv-acoustic-scale=2", "--lm2acoustic-scale=0.25",
                    "--write-compact=false", "ark:lat", "ark:raw")
                raw = next(iter_lattices(f"ark:{root}/raw"))[1]
                self.assertFalse(raw.compact)
                cmd("lattice-add-penalty", "--word-ins-penalty=0.5", "ark:raw", "ark:compact")
                cmd("lattice-best-path", "ark:compact", "ark:words", "ark:ali")
                self.assertEqual(next(iter_alignments(f"ark:{root}/words"))[1], [7])
                self.assertEqual(next(iter_alignments(f"ark:{root}/ali"))[1], [3,4,5])
