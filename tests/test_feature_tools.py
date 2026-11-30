"""Kaldi feature-tool fixtures for frame order, precision, and table I/O."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def fm(rows):
    return (b"\0BFM " + struct.pack("<BiBi", 4, len(rows), 4, len(rows[0]) if rows else 0)
            + b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows))


class FeatureToolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def run_tool(self, name, *args, data=b"", status=0):
        command = (f"from kaldi_rust.feature_tools_cli import {name}; "
                   f"raise SystemExit({name}())")
        result = subprocess.run([sys.executable, "-c", command, "--print-args=false", *args],
                                cwd=self.dir, input=data, capture_output=True)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout

    def test_selection_bounds_repetition_and_native_mixed_width_ranges(self):
        data = b"u [ " + b" ".join(str(i).encode() for i in range(13)) + b" ]\n"
        result = self.run_tool("select_feats", "3-1,0,0,12-4", "ark:-", "ark:-", data=data)
        self.assertEqual(result, b"u " + fm([[3, 2, 1, 0, 0, 1, 2, 3, 4]]))
        self.run_tool("select_feats", "13", "ark:-", "ark:-", data=data, status=1)
        self.run_tool("select_feats", "0", "ark:-", "ark:unused")
        self.assertFalse((self.dir / "unused").exists())

    def test_shift_single_offset_and_negative_subsampling(self):
        data = b"one " + fm([[1], [2], [3]]) + b"empty " + fm([])
        (self.dir / "feats").write_bytes(data)
        self.assertEqual(self.run_tool("shift_feats", "--shift=5", "feats:4", "-"), fm([[1]] * 3))
        self.assertEqual(self.run_tool("shift_feats", "--shift=-1", "--binary=false", "feats:4", "-"),
                         b" [\n  2 \n  3 \n  3 ]\n")
        result = self.run_tool("subsample_feats", "--n=-2", "ark:feats", "ark:-")
        self.assertEqual(result, b"one " + fm([[1], [1], [2], [2], [3], [3]]) + b"empty " + fm([]))
        self.assertEqual(self.run_tool("subsample_feats", "--n=2", "--offset=1", "ark:feats", "ark:-"),
                         b"one " + fm([[2]]))
        self.run_tool("subsample_feats", "--offset=20", "ark:feats", "ark:-", status=1)

    def test_paste_reordered_keys_and_vertical_concat(self):
        (self.dir / "other").write_bytes(b"second [ 8 ]\nfirst [ 9; 7 ]\n")
        first = b"first [ 1; 2; 3 ]\nmissing [ 0 ]\nsecond [ 4 ]\n"
        result = self.run_tool("paste_feats", "--length-tolerance=1", "ark:-", "ark:other",
                               "ark:-", data=first)
        self.assertEqual(result, b"first " + fm([[1, 9], [2, 7]]) + b"second " + fm([[4, 8]]))
        (self.dir / "rows").write_bytes(b" [ 9; 7 ]\n")
        result = self.run_tool("concat_feats", "other:7", "rows", "-")
        self.assertEqual(result, fm([[8], [9], [7]]))

    def test_matrix_copy_softmax_text_and_index_offsets(self):
        data = b"a [ 1 1 -1; -2 -2 -2 ]\nb [ 2 1 3 ]\n"
        self.run_tool("copy_matrix", "--apply-softmax-per-row=true", "ark:-", "ark,t,scp:out,idx",
                      data=data)
        text = (self.dir / "out").read_bytes()
        self.assertEqual(text, (b"a  [\n  0.4683105 0.4683105 0.06337894 \n"
                                b"  0.3333333 0.3333333 0.3333333 ]\n"
                                b"b  [\n  0.2447285 0.09003057 0.6652409 ]\n"))
        self.assertEqual((self.dir / "idx").read_text(), f"a out:2\nb out:{text.index(b'b ') + 2}\n")
        self.assertEqual(self.run_tool("matrix_dim", "scp:idx"), b"a\t2\t3\nb\t1\t3\n")
        self.assertEqual(self.run_tool("matrix_dim", "out:2"), b"2\t3\n")
        self.assertEqual(self.run_tool("copy_matrix", "--scale=2", "--apply-power=2", "-", "-",
                                      data=b" [ 2 -3 ]\n"), fm([[16, 36]]))

    def test_shifted_delta_native_boundary_and_rounding(self):
        data = b"u [ 1.25 0.32; 0.7 1.1; 2.3 3.4; 4.4 3.3; -2.2 1.1 ]\n"
        result = self.run_tool("add_deltas_sdc", "--num-blocks=2", "--block-shift=-2",
                               "--delta-window=2", "--truncate=1", "ark:-", "ark,t:-", data=data)
        self.assertEqual(result, (b"u  [\n  1.25 0.155 3.72529e-09 \n  0.7 0.735 -0.11 \n"
                                  b"  2.3 -0.32 0.155 \n  4.4 -1.03 0.735 \n  -2.2 -1.56 -0.32 ]\n"))
