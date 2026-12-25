# Alignment performance

These measurements compare published 0.1.0a9 with the [0.1.0a10 implementation](https://github.com/byseon/kaldi-rust/pull/22)
on an Apple M4 Pro with Python 3.11. They cover warm monolingual alignment with
one active call and one acoustic thread. The Linux tests verify correctness.
They do not establish Linux throughput.

| Audio | a9 median | a10 median | a9 peak RSS | a10 peak RSS |
| --- | ---: | ---: | ---: | ---: |
| 2.04 s | 5.11 ms | 4.45 ms | 559 MiB | 561 MiB |
| 10.2 s | 37.65 ms | 29.24 ms | 801 MiB | 566 MiB |
| 30.6 s | 191.61 ms | 136.97 ms | 1,601 MiB | 614 MiB |

RSS is the process high-water mark including the model, Python and earlier
shorter cases. Repeating a short clip controls input variation but does not
represent a production duration distribution. JSON outputs matched for each
length. Plan service capacity with [concurrent workload measurements](deployment.md).

## Repeat the comparison

Use separate Python 3.11 environments for each version. Install the MFA and
English G2P extras, following the [NLTK setup](mfa.md). Run from the repository
root with the [English US ARPA v3.0.0 archive](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0).
Use a fresh process three times per version and take the median of each column.

```sh
uv pip install 'kaldi-rust[mfa,g2p-english]==0.1.0a9' soundfile
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python tools/benchmark_alignment.py english_us_arpa.zip
```

Repeat with `0.1.0a10`. The benchmark disables feature dithering for repeatability
and excludes the first call at each length. It uses a private model attribute for
this experiment. Production defaults are unchanged.

The decoder stores float32 scores in reusable blocks of 256 frames, expanding to
64 frames per worker above four workers. Path costs use float64. Traceback keeps a
predecessor and transition per reachable state per frame, so memory still grows
with recording and graph size. The 40-value dot product follows the model's input
dimension across languages. Other dimensions retain generic scoring.
