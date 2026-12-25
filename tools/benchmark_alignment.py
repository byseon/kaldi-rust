"""Measure warm alignment latency and process peak RSS on macOS or Linux."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np
import soundfile as sf

from kaldi_rust import Aligner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    clip = Path(__file__).resolve().parents[1] / 'egs/colab/audio/1272-135031-0012.flac'
    audio, rate = sf.read(clip, dtype='int16')
    if rate != 16000 or audio.ndim != 1:
        parser.error('expected mono 16 kHz audio')
    with Aligner(args.model, language='en', g2p_engine='g2p_en', trim_cmvn=True,
                 max_concurrency=1, acoustic_threads=1) as aligner:
        aligner._model.archive.meta['features']['dither'] = 0
        print('seconds median_ms peak_MiB output_sha256')
        for repeats, calls in [(1, 22), (5, 13), (15, 5)]:
            wave = np.tile(audio, repeats)
            words = 'where is my brother now'.split() * repeats
            times, hashes = [], set()
            for _ in range(calls):
                start = perf_counter()
                result = aligner.align(wave, words)
                times.append((perf_counter() - start) * 1000)
                hashes.add(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest())
            if len(hashes) != 1:
                raise RuntimeError('alignment changed between calls')
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mib = rss / (1048576 if sys.platform == 'darwin' else 1024)
            print(f'{len(wave)/rate:.2f} {median(times[1:]):.2f} {mib:.0f} {hashes.pop()}')


if __name__ == '__main__':
    main()
