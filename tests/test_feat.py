import math
import random
import unittest

import kaldi_rust


class MfccTest(unittest.TestCase):
    def test_mini_librispeech_against_native_reference(self):
        # Kaldi compute-mfcc-feats --use-energy=false --dither=0, from the
        # original mini-LibriSpeech reference build, on these PCM16 samples.
        rng = random.Random(314159)
        pcm = [rng.randrange(-10000, 10001) for _ in range(720)]
        expected = [
            [110.8144684, -35.0422478, -5.2813730, -8.8421001, -5.6501675,
             -3.2160184, -4.0424824, -6.8469896, -7.4285560, -5.8158112,
             -5.4506803, -4.8717847, 4.5388455],
            [110.9852142, -36.0605583, -2.5463934, -4.0301719, -4.6202779,
             -2.7706966, -4.4841275, -3.4097657, -2.6917822, -1.3446876,
             9.1711960, 3.4422083, -12.0330172],
            [111.2111206, -33.9686546, -7.6765747, -12.2108517, -12.7995481,
             -5.9942217, -0.9857000, -1.3541223, 0.1105733, -4.6382995,
             -6.6535168, -4.4166393, -3.9046614],
        ]
        actual = kaldi_rust.compute_mfcc(pcm, 16000, dither=0)
        self.assertEqual([len(row) for row in actual], [13, 13, 13])
        for row, reference in zip(actual, expected):
            for value, target in zip(row, reference):
                self.assertAlmostEqual(value, target, delta=0.001)
        energies = kaldi_rust.compute_mfcc(pcm, use_energy=True, dither=0)
        for row, energy, reference in zip(energies, [23.336420, 23.347881, 23.358376], actual):
            self.assertAlmostEqual(row[0], energy, delta=0.0001)
            self.assertEqual(row[1:], reference[1:])

    def test_tone_exercises_low_energy_fft_bins(self):
        # A narrow-band input reveals FFT rounding in the quieter mel bands.
        pcm = [round(17000 * math.sin(.13 * (i + 1))) for i in range(400)]
        [row] = kaldi_rust.compute_mfcc(pcm, dither=0)
        expected = [45.5306931, 52.7020950, 63.7068062, 18.6541862, -15.0278015,
                    -34.8995590, -47.3588028, -60.2539330, -56.6759148,
                    -45.3871994, -25.8972130, -12.4841213, 0.2191033]
        for actual, target in zip(row, expected):
            self.assertAlmostEqual(actual, target, delta=.001)

    def test_high_resolution_recipe(self):
        rng = random.Random(314159)
        pcm = [rng.randrange(-10000, 10001) for _ in range(400)]
        [row] = kaldi_rust.compute_mfcc(pcm, high_resolution=True, dither=0)
        # Same C++ reference using conf/mfcc_hires.conf.
        self.assertEqual(len(row), 40)
        for i, target in [(0, 141.5090332), (1, -47.6715393), (15, -1.0069083),
                          (36, -1.2797316), (39, 3.7373822)]:
            self.assertAlmostEqual(row[i], target, delta=0.001)

    def test_dither_changes_each_frame_and_is_repeatable_with_seed(self):
        pcm = [0] * 560
        default = kaldi_rust.compute_mfcc(pcm)
        self.assertEqual(len(default), 2)
        self.assertNotEqual(default[0], default[1])
        self.assertEqual(default, kaldi_rust.compute_mfcc(pcm, dither=1, seed=0))
        self.assertNotEqual(default, kaldi_rust.compute_mfcc(pcm, seed=1))
        silence = kaldi_rust.compute_mfcc(pcm, dither=0)
        self.assertEqual(silence[0], silence[1])
        self.assertAlmostEqual(silence[0][0], math.sqrt(23) * math.log(2**-23), delta=0.001)

    def test_default_cli_dither_advances_between_waveforms(self):
        import tempfile
        import wave
        from pathlib import Path
        from kaldi_rust.cli import _mfcc
        from kaldi_rust.feature_cli import iter_matrices
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            audio = folder / "silence.wav"
            with wave.open(str(audio), "wb") as output:
                output.setparams((1, 2, 16000, 1200, "NONE", "not compressed"))
                output.writeframes(bytes(2400))
            scp, ark = folder / "wav.scp", folder / "mfcc.ark"
            scp.write_text(f"a {audio}\nb {audio}\n")
            args = [f"scp:{scp}", f"ark:{ark}"]
            self.assertEqual(_mfcc(args), 0)
            first_run = ark.read_bytes()
            rows = dict(iter_matrices(f"ark:{ark}"))
            self.assertEqual([len(rows[k]) for k in ("a", "b")], [6, 6])
            # Native Darwin compute-mfcc-feats on these two instances of the
            # same WAV starts the second recording after six frame RNG seeds.
            for key, expected in [
                ("a", [6.1747875, -33.5369263, -8.9906168, -15.5176125]),
                ("b", [5.9387212, -32.9047318, -9.0856609, -7.4369712]),
            ]:
                for actual, reference in zip(rows[key][0], expected):
                    self.assertAlmostEqual(actual, reference, delta=0.0001)
            self.assertEqual(rows["a"], kaldi_rust.compute_mfcc([0] * 1200, use_energy=True))
            self.assertEqual(_mfcc(args), 0)
            self.assertEqual(ark.read_bytes(), first_run)

    def test_yesno_8khz_against_native_reference(self):
        rng = random.Random(314159)
        pcm = [rng.randrange(-10000, 10001) for _ in range(360)]
        features = kaldi_rust.compute_mfcc(pcm, 8000, dither=0)
        self.assertEqual([len(row) for row in features], [13, 13, 13])
        expected = [107.2387, -28.53358, -7.257073, -6.174859, -1.482864, -8.068107,
                    -6.090635, -0.7602243, -6.05721, 1.95049, 4.593863, 3.104508, -8.97333]
        for actual, reference in zip(features[0], expected):
            self.assertAlmostEqual(actual, reference, delta=0.001)

    def test_snips_partial_frames(self):
        for samples, frames in [(0, 0), (399, 0), (400, 1), (559, 1), (560, 2)]:
            self.assertEqual(len(kaldi_rust.compute_mfcc([0] * samples)), frames)

    def test_rejects_bad_audio_or_configuration(self):
        for pcm, rate, dither in [([], 44100, 1), ([], 16000, -1), ([], 16000, math.nan),
                                  ([math.nan], 16000, 0), ([math.inf], 16000, 0)]:
            with self.subTest(pcm=pcm, rate=rate, dither=dither), self.assertRaises(ValueError):
                kaldi_rust.compute_mfcc(pcm, rate, dither=dither)
