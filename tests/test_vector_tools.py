"""Native Kaldi vector command conventions and multi-archive reductions."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def fv(values, double=False):
    tag, fmt = (b"DV ", "d") if double else (b"FV ", "f")
    return b"\0B" + tag + struct.pack("<Bi", 4, len(values)) + struct.pack(f"<{len(values)}{fmt}", *values)


class VectorToolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def command(self, name, *args, data=b"", status=0):
        code = f"from kaldi_rust.vector_tools_cli import {name}; raise SystemExit({name}())"
        result = subprocess.run([sys.executable, "-c", code, "--print-args=false", *args],
                                cwd=self.path, input=data, capture_output=True)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout

    def test_copy_and_scale_standalone_and_table(self):
        vec = fv([1.00000001, -4.5], double=True)
        self.assertEqual(self.command("copy_vector", "--scale=2", "--change_dim=3", "-", "-", data=vec),
                         fv([1, -4.5, 0]))
        self.assertEqual(self.command("vector_scale", "--scale=-2", "-", "-", data=vec), b" [ -2 9 ]\n")
        self.assertEqual(self.command("copy_vector", "--scale=3", "--change-dim=1", "ark:-", "ark:-",
                                      data=b"a " + vec + b"b  [ ]\n"), b"a " + fv([3]) + b"b " + fv([0]))
        self.command("copy_vector", "ark:-", "ark:-", status=1)
        self.command("vector_scale", "ark:-", "ark:-")

    def test_int_vectors_use_separate_standalone_and_table_formats(self):
        single = b"\0B\x04" + struct.pack("<iii", 2, -9, 17)
        table = b"u \0B\x04" + struct.pack("<iBiBi", 2, 4, -9, 4, 17)
        empty = b"v \0B\x04\0\0\0\0"
        self.assertEqual(self.command("copy_int_vector", "-", "-", data=b"[ -9 17 ]\n"), single)
        self.assertEqual(self.command("copy_int_vector", "--binary=false", "-", "-", data=single),
                         b"[ -9 17 ]\n")
        self.command("copy_int_vector", "ark:-", "ark,scp:data,idx", data=b"u -9 17\nv \n")
        self.assertEqual((self.path / "data").read_bytes(), table + empty)
        self.assertEqual(self.command("copy_int_vector", "scp:idx", "ark,t:-"), b"u -9 17 \nv \n")

    def test_sum_modes_rounding_growth_and_error_status(self):
        # The table-to-file reduction uses a double accumulator. The
        # file-to-file and corresponding-key table modes use float.
        data = b"a [ 16777216 ]\nb [ 1 ]\nc [ -16777216 ]\nd [ ]\n"
        self.assertEqual(self.command("vector_sum", "--average", "ark:-", "-", data=data),
                         b" [ 0.3333333 ]\n")
        self.assertEqual(self.command("vector_sum", "--binary", "ark:-", "-", data=data), fv([1]))
        self.assertEqual(self.command("vector_sum", "ark:-", "-", data=b"a [ ]\n", status=1), b" [ ]\n")
        for name, values in (("a", [16777216]), ("b", [1]), ("c", [-16777216, 7])):
            (self.path / name).write_bytes(fv(values))
        self.assertEqual(self.command("vector_sum", "a", "b", "c", "-"), b" [ 0 7 ]\n")
        self.command("vector_sum", "c", "a", "-", status=1)

        (self.path / "other").write_bytes(b"c [ -1 3 ]\na [ 9 ]\n")
        result = self.command("vector_sum", "--average", "ark:-", "ark:other", "ark,t:-",
                              data=b"a [ 1 ]\nb [ 2 ]\nc [ 3 ]\n")
        self.assertEqual(result, b"a  [ 10 ]\nb  [ 2 ]\nc  [ 3 ]\n")
        self.assertEqual(self.command("vector_sum", "ark:-", "ark:other", "ark,t:-",
                                      data=b"a [ 1 ]\nb [ 2 ]\n", status=1),
                         b"a  [ 10 ]\nb  [ 2 ]\n")
