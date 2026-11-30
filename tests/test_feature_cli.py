import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kaldi_rust import read_matrix


# Native copy-feats binary output for rows [0,2],[2,4] (CM2 and CM3),
# and nine rows [i,10-i] for i=0..8 (CM).
CM2 = bytes.fromhex("0042434d3220000000000000804002000000020000000000ff7fff7fffff")
CM3 = bytes.fromhex("0042434d332000000000000080400200000002000000007f7fff")
CM = bytes.fromhex("0042434d2000000000000020410900000002000000000033339999cccc33336666ccccffff"
                   "0020406080a0c0e0ffffe0c0a08060402000")


def fm(rows):
    return (b"\0BFM " + struct.pack("<BiBi", 4, len(rows), 4, len(rows[0])) +
            b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows))


class FeatureTablesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def run_cli(self, function, *args, data=None):
        return subprocess.run(
            [sys.executable, "-c", f"from kaldi_rust.feature_cli import {function}; {function}()",
             *args], cwd=self.path, input=data, capture_output=True,
        )

    def test_copy_feats_stream_to_native_compressed_bytes_and_offsets(self):
        inp = b"one " + fm([[0, 2], [2, 4]]) + b"two " + fm([[i, 10-i] for i in range(9)])
        result = self.run_cli("copy_feats", "--compress=true", "--write-num-frames=ark,t:lens",
                              "ark:-", "ark,scp:out,idx", data=inp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.path / "out").read_bytes(), b"one " + CM2 + b"two " + CM)
        self.assertEqual((self.path / "idx").read_text(), f"one out:4\ntwo out:{8+len(CM2)}\n")
        self.assertEqual((self.path / "lens").read_text(), "one 2\ntwo 9\n")

    def test_cmvn_random_access_all_compression_formats(self):
        objects = [("one", CM3), ("two", CM), ("three", CM2), ("four", fm([[1, -3]]))]
        offset, scp = 0, []
        with (self.path / "features").open("wb") as f:
            for key, payload in objects:
                f.write(key.encode() + b" " + payload)
                offset += len(key) + 1
                scp.append(f"{key} features:{offset}")
                offset += len(payload)
        (self.path / "idx").write_text("\n".join(scp) + "\n")
        (self.path / "spk").write_text("spk three one two missing\nother four\n")
        result = self.run_cli("compute_cmvn_stats", "--spk2utt=ark:spk", "scp:idx", "ark,scp:stats,sidx")
        self.assertEqual(result.returncode, 0, result.stderr)
        for line, expected in zip((self.path / "sidx").read_text().splitlines(), [
            [[40.008, 66.008, 13], [212.191, 424.2545, 0]], [[1, -3, 1], [1, 9, 0]],
        ], strict=True):
            offset = int(line.rsplit(":", 1)[1])
            data = (self.path / "stats").read_bytes()[offset:offset+63]
            (self.path / "obj").write_bytes(data)
            for row, ref in zip(read_matrix(self.path / "obj"), expected):
                for x, y in zip(row, ref):
                    self.assertAlmostEqual(x, y, delta=0.0006)

    def test_truncated_archive_and_bad_offset_fail(self):
        bad = self.run_cli("copy_feats", "ark:-", "ark:out", data=b"one " + CM[:-1])
        self.assertNotEqual(bad.returncode, 0)
        (self.path / "input").write_bytes(b"one " + CM)
        (self.path / "idx").write_text("one input:5\n")
        bad = self.run_cli("copy_feats", "scp:idx", "ark:out")
        self.assertNotEqual(bad.returncode, 0)

    def test_precision_when_dequantizing_across_zero(self):
        # Golden float32 values from the arm64 native copy-feats binary.
        for fmt, codes, target in [
            (b"CM2", struct.pack("<H", 12345), -131.48121643066406),
            (b"CM3", bytes([123]), 28.512887954711914),
        ]:
            obj = b"\0B" + fmt + b" " + struct.pack("<ffii", -234, 544.234, 1, 1) + codes
            result = self.run_cli("copy_feats", "ark:-", "ark:-", data=b"x " + obj)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(struct.unpack("<f", result.stdout[-4:])[0], target)
