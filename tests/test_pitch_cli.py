"""Kaldi offline pitch extraction, post-processing and waveform-table fixtures."""
import array
from io import BytesIO
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

from kaldi_rust import _native
from kaldi_rust.feature_cli import _archive_records


def matrices(archive):
    return {key: _native._decode_feature_matrix(data) for key, data in _archive_records(BytesIO(archive))}


class PitchCommands(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def command(self, name, *args, data=b"", status=0):
        function = name.replace("-", "_")
        code = f"from kaldi_rust.pitch_cli import {function};raise SystemExit({function}())"
        proc = subprocess.run([sys.executable, "-c", code, "--print-args=false", *args],
                              input=data, capture_output=True, cwd=self.dir)
        self.assertEqual(proc.returncode, status, proc.stderr)
        return proc.stdout

    def waveform(self, name, fn, count, rate=16000):
        samples = array.array("h", (fn(i / rate) for i in range(count)))
        if sys.byteorder != "little":
            samples.byteswap()
        with wave.open(str(self.dir / name), "wb") as dst:
            dst.setparams((1, 2, rate, count, "NONE", ""))
            dst.writeframes(samples.tobytes())

    def test_reference_chirp_silence_short_and_process_rng(self):
        self.waveform("sil.wav", lambda t: 0, 16000)
        self.waveform("chirp.wav", lambda t: round(6000 * math.sin(2*math.pi*(130*t+32*t*t))
                                                   + 2000 * math.sin(2*math.pi*260*t)), 16000)
        self.waveform("short.wav", lambda t: 1, 100)
        (self.dir / "scp").write_text("silent sil.wav\nvoiced chirp.wav\nshort short.wav\n")
        raw = self.command("compute-kaldi-pitch-feats", "scp:scp", "ark:-")
        features = matrices(raw)
        self.assertEqual(features["silent"], [[0., 400.]] * 98)
        self.assertEqual(features["short"], [])
        for t, hz, nccf in [(0, 130.2254638671875, .998681188), (20, 141.04344177246094, .952023804),
                             (50, 135.5265655517578, .394205779), (97, 95.11173248291016, .844337404)]:
            self.assertEqual(features["voiced"][t][1], hz)
            self.assertAlmostEqual(features["voiced"][t][0], nccf, delta=5e-7)

        both = matrices(self.command("compute-and-process-kaldi-pitch-feats", "scp:scp", "ark:-"))
        separate = matrices(self.command("process-kaldi-pitch-feats", "ark:-", "ark:-", data=raw))
        self.assertEqual(both["short"], [])
        self.assertAlmostEqual(both["silent"][0][2], .164263576, places=6)
        self.assertAlmostEqual(separate["silent"][0][2], .083854020, places=6)
        self.assertAlmostEqual(both["voiced"][20][0], -.731415153, places=5)
        self.assertAlmostEqual(both["voiced"][20][1], .445828438, places=5)
        self.assertAlmostEqual(both["voiced"][20][2], -.0476945564, places=6)

    def test_packed_wave_archive_and_frame_delay(self):
        self.waveform("tone.wav", lambda t: round(8000 * math.sin(2*math.pi*150*t)), 8000, 8000)
        packed = b"u " + (self.dir / "tone.wav").read_bytes()
        raw = self.command("compute-kaldi-pitch-feats", "--sample-frequency=8000", "--snip-edges=false",
                           "ark:-", "ark:-", data=packed)
        features = matrices(raw)["u"]
        self.assertEqual(len(features), 100)
        delayed = matrices(self.command("process-kaldi-pitch-feats", "--add-pov-feature=false",
                                         "--add-normalized-log-pitch=false", "--add-delta-pitch=false",
                                         "--add-raw-log-pitch=true", "--delay=3", "ark:-", "ark:-", data=raw))["u"]
        self.assertEqual(len(delayed), 103)
        self.assertEqual(delayed[:4], [delayed[0]] * 4)
        for values, source in zip(delayed[3:], features, strict=True):
            self.assertAlmostEqual(values[0], math.log(source[1]), places=6)
        self.command("compute-kaldi-pitch-feats", "--frames-per-chunk=5", "ark:-", "ark:-", status=2)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires native Kaldi and mini LibriSpeech")
    def test_held_out_waveform_matches_native(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        data = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]) / "data/dev_clean_2/wav.scp"
        lines = data.read_text().splitlines()
        selected = [lines[i] for i in (0, len(lines) // 3, 2 * len(lines) // 3, -1)]
        (self.dir / "spk").write_text("\n".join(selected) + "\n")
        # Kaldi's multithreaded BLAS partitions long waveform-energy dot
        # products differently. Use its serial reference reduction for parity.
        native_env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
        for name in ("compute-kaldi-pitch-feats", "compute-and-process-kaldi-pitch-feats"):
            args = ["--print-args=false", "scp:spk", "ark:-"]
            ref = subprocess.run([native / name, *args], cwd=self.dir, env=native_env,
                                 check=True, capture_output=True)
            actual = matrices(self.command(name, *args))
            for key, frames in matrices(ref.stdout).items():
                for row, expected in zip(actual[key], frames, strict=True):
                    for a, b in zip(row, expected, strict=True):
                        self.assertAlmostEqual(a, b, delta=5e-5)
