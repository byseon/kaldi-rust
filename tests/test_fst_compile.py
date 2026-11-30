import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from kaldi_rust import _native
from kaldi_rust.fst_compile_cli import fstcompile
from test_train_graph import read_graph


class CompileTest(unittest.TestCase):
    def test_dense_sparse_symbols_and_stable_pair_sort(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            i = d / "phones"
            o = d / "words"
            s = d / "states"
            i.write_text("k 17\np 3\n")
            o.write_text("a 9\nb 2\n")
            s.write_text("X 50\nY 9\n")
            arc_text = "X Y k b 1.5\nX Y p b 0.3\nX Y p a\nY\n"
            args = [arc_text, str(i), str(o), str(s)]
            data = _native.fst_compile(*args, False, False, False, False)
            self.assertEqual(len(read_graph(data)[1]), 2)
            sorted_fst = _native.fst_arc_sort(data, False)
            self.assertEqual([(a,b) for a,b,*_ in read_graph(sorted_fst)[1][0][1]],
                             [(3,2), (17,2), (3,9)])
            data = _native.fst_compile(*args, False, True, False, False)
            start, states = read_graph(data)
            self.assertEqual((start,len(states)), (50,51))
            self.assertEqual(states[9][0], 0.)
            self.assertEqual(states[50][0], math.inf)
            symbols = _native.fst_compile(*args, False, False, True, True)
            self.assertIn(b"phones", symbols)
            self.assertIn(b"words", symbols)
            infile, outfile = d/"a", d/"b"
            infile.write_text("7 9 17 2.5\n9\n")
            with patch("sys.argv", ["fstcompile", "--acceptor", str(infile), str(outfile)]):
                fstcompile()
            self.assertEqual(read_graph(outfile.read_bytes())[1][0][1], [(17,17,2.5,1)])
            native = os.environ.get("KALDI_RUST_NATIVE_BIN")
            if native:
                ref = subprocess.check_output([Path(native)/"fstcompile", f"--isymbols={i}",
                                              f"--osymbols={o}", f"--ssymbols={s}",
                                              "--keep_isymbols=true","--keep_osymbols=true"],
                                             input=arc_text.encode())
                self.assertEqual(ref[66:], symbols[66:])

    def test_syntax_rejected(self):
        for bad in ("1 2 3\n", "1 2 -4 0\n", "1 2 4 5 1 2\n"):
            with self.assertRaises(ValueError):
                _native.fst_compile(bad, "", "", "", False, False, False, False)

    def test_text_projection_and_embedded_labels(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            phone, word = d/"sym.p", d/"sym.w"
            phone.write_text("<eps> 0\nK 7\n")
            word.write_text("<eps> 0\nCAT 21\n")
            fst = _native.fst_compile("1 2 K CAT 1.23456789\n2\n", str(phone),str(word),"",
                                      False,False,True,True)
            text = lambda fst,numeric,acceptor: _native.fst_print(
                fst, "", "", "", numeric, acceptor, False, "", "\t", "", "")
            self.assertEqual(text(fst,False,True), b"0\t1\tK\tCAT\t1.23456788\n1\n")
            self.assertEqual(text(fst,True,False), b"0\t1\t7\t21\t1.23456788\n1\n")
            out = _native.fst_project(fst,True)
            self.assertEqual(text(out,False,True), b"0\t1\tCAT\t1.23456788\n1\n")
            self.assertEqual(text(_native.fst_project(fst,False),False,True), b"0\t1\tK\t1.23456788\n1\n")
