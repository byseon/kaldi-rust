import struct
import os
import tempfile
import unittest
from pathlib import Path

from kaldi_rust import read_matrix, write_matrix


class MatrixIOTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "features.mat"

    def test_float_matrix_bytes(self):
        # Standalone FM header, two tagged int32 dimensions, then four float32s.
        expected = bytes.fromhex(
            "00 42 46 4d 20 04 02 00 00 00 04 02 00 00 00 "
            "00 00 80 3f 00 00 00 c0 00 00 00 3f 00 00 00 00"
        )
        rows = [[1.0, -2.0], [0.5, 0.0]]
        self.path.write_bytes(expected)
        self.assertEqual(read_matrix(self.path), rows)
        write_matrix(self.path, rows)
        self.assertEqual(self.path.read_bytes(), expected)

    def test_double_matrix_preserves_precision(self):
        rows = [[1.0 + 2**-50, -1.0, 0.25]]
        expected = b"\0BDM " + struct.pack("<BiBi3d", 4, 1, 4, 3, *rows[0])
        self.path.write_bytes(expected)
        self.assertEqual(read_matrix(self.path), rows)
        write_matrix(self.path, rows, double_precision=True)
        self.assertEqual(self.path.read_bytes(), expected)
        write_matrix(self.path, rows)
        self.assertEqual(read_matrix(self.path)[0][0], 1.0)

    def test_empty_matrix(self):
        write_matrix(self.path, [])
        self.assertEqual(self.path.read_bytes(), b"\0BFM " + struct.pack("<BiBi", 4, 0, 4, 0))
        self.assertEqual(read_matrix(self.path), [])

    def test_bad_shapes_preserve_destination(self):
        self.path.write_bytes(b"previous")
        for rows in ([[], []], [[1.0], [2.0, 3.0]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                write_matrix(self.path, rows)
            self.assertEqual(self.path.read_bytes(), b"previous")

    def test_rejects_malformed_or_unsupported_objects(self):
        header = b"\0BFM "
        dims = struct.pack("<BiBi", 4, 1, 4, 1)
        for data in (
            b"", b" [ 1 ]\n", b"utt " + header, b"\0BCM ", header,
            header + struct.pack("<BiBi", 1, 1, 4, 1),
            header + struct.pack("<BiBi", 4, -1, 4, 1),
            header + struct.pack("<BiBi", 4, 0, 4, 1),
            b"\0BDM " + struct.pack("<BiBi", 4, 2**31 - 1, 4, 2**31 - 1),
            header + dims + bytes(3), header + dims + bytes(5),
        ):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_matrix(self.path)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            read_matrix(self.path)

    @unittest.skipUnless(os.name == "posix", "requires POSIX symlinks")
    def test_replacing_symlink_target(self):
        target = self.path.with_name("target")
        target.write_bytes(b"previous")
        target.chmod(0o640)
        self.path.symlink_to(target)
        write_matrix(self.path, [[2.0]])
        self.assertTrue(self.path.is_symlink())
        self.assertEqual(read_matrix(target), [[2.0]])
        self.assertEqual(target.stat().st_mode & 0o777, 0o640)
