import math
import random
import unittest

import kaldi_rust


class MfccTest(unittest.TestCase):
    def test_mini_librispeech_against_native_reference(self):
        # C++ kaldi-native-fbank 1.23.3 OnlineMfcc with the recipe's settings
        # and dither=0, on these exact PCM16 samples. Three overlapping frames.
        rng = random.Random(314159)
        pcm = [rng.randrange(-10000, 10001) for _ in range(720)]
        expected = [
            [110.814461, -35.042229, -5.281356, -8.842105, -5.650185,
             -3.216018, -4.042496, -6.846999, -7.428561, -5.815806,
             -5.450702, -4.871802, 4.538853],
            [110.985207, -36.060547, -2.546408, -4.030177, -4.620255,
             -2.770700, -4.484146, -3.409717, -2.691751, -1.344682,
             9.171167, 3.442219, -12.032965],
            [111.211113, -33.968651, -7.676573, -12.210862, -12.799559,
             -5.994214, -0.985678, -1.354156, 0.110558, -4.638305,
             -6.653556, -4.416669, -3.904666],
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

    def test_high_resolution_recipe(self):
        rng = random.Random(314159)
        pcm = [rng.randrange(-10000, 10001) for _ in range(400)]
        [row] = kaldi_rust.compute_mfcc(pcm, high_resolution=True, dither=0)
        # Same C++ reference using conf/mfcc_hires.conf.
        self.assertEqual(len(row), 40)
        for i, target in [(0, 141.509018), (1, -47.671513), (15, -1.006886),
                          (36, -1.279725), (39, 3.737375)]:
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

    def test_snips_partial_frames(self):
        for samples, frames in [(0, 0), (399, 0), (400, 1), (559, 1), (560, 2)]:
            self.assertEqual(len(kaldi_rust.compute_mfcc([0] * samples)), frames)

    def test_rejects_bad_audio_or_configuration(self):
        for pcm, rate, dither in [([], 8000, 1), ([], 16000, -1), ([], 16000, math.nan),
                                  ([math.nan], 16000, 0), ([math.inf], 16000, 0)]:
            with self.subTest(pcm=pcm, rate=rate, dither=dither), self.assertRaises(ValueError):
                kaldi_rust.compute_mfcc(pcm, rate, dither=dither)
