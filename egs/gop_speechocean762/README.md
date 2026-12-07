# Goodness of Pronunciation on SpeechOcean762

Compare the Rust `compute-gop` executable to upstream Kaldi on identical inputs, then compare the two pronunciation-scoring methods to expert phone-accuracy ratings on the official English test split. No model is fitted to the test ratings.

## Score a Kaldi archive

Install the core wheel from this revision in your uv project. The executable accepts the same six positional arguments as Kaldi. Alignments and posterior matrices must belong to the same model and frame clock.

```sh
uv run compute-gop --phone-map=phone-to-pure-phone.int final.mdl \
  ark:transitions.ark ark:phones-per-frame.ark scp:logpost.scp \
  ark,scp:gop.ark,gop.scp ark,scp:phone-features.ark,phone-features.scp
```

For linear probabilities add `--log-applied=false`. The first output contains the mapped target phone ID and GOP for each emitted phone segment. The second contains a vector per segment, keyed as `utterance.0`, `utterance.1`, etc. Each vector starts with the target phone ID, followed by all segment mean log phone posteriors and the target's differences from them. The transition alignment supplies boundaries, including between repeated phones. The frame phone alignment supplies the target IDs. Use an explicit two-column map for reproducible original-Kaldi comparisons. The pinned native executable aborts on a dimension mismatch without a map on our two-phone fixture. Rust includes phone ID zero in the inventory width, so an omitted map works as an identity mapping.

## Compare with human ratings

Use [SpeechOcean762](https://www.openslr.org/101/), both archives from the [Kaldi M13 release](https://kaldi-asr.org/models/m13), and the MFA `english_us_arpa` acoustic model. For the reference arm build the CPU Kaldi binaries at revision `e02e35f0254bb033fab73d1df99fc34123e31d56`. The runner calls them by their full paths. The Rust executable comes from the uv environment. Install the MFA-enabled wheel from this revision along with SciPy in that environment.

```sh
JOBS=8 uv run bash egs/gop_speechocean762/run.sh \
  /data/speechocean762 /models/exp/chain_cleaned/tdnn_1d_sp \
  /models/exp/nnet3_cleaned/extractor /models/english_us_arpa.zip \
  /src/kaldi /data/speechocean-gop-results
```

The reference run computes 40-dimensional MFCCs, extracts online i-vectors grouped by speaker, and uses the M13 TDNN-F `output-xent` log-softmax head with a three-frame subsampling factor. It force-aligns the corpus's canonical phone transcripts, merges stress and word-position variants, and runs both GOP binaries on the same matrices and alignments. Silence is included in the archive parity checks and omitted from the human-rating comparison. This uses the publicly released M13 chain model. The [original Kaldi example](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/gop_speechocean762) describes a non-chain TDNN.

The second arm uses the Rust multilingual aligner with the MFA English US ARPA GMM-HMM, the corpus's canonical word pronunciations and the 39 English base phones as competitors. Vowel competitors inherit the target stress, or stress 0 when unspecified. The output field `candidate_forward_gop` records the candidate's forward log-score gap per frame; the existing `gop` field is its compatibility alias. This arm aligns independently. The comparison measures the complete scoring pipelines, including their acoustic models and boundaries.

Each shard writes `ratings.csv` with an utterance ID, zero-based word and phone indices, the reference phone, its human rating and both scores. The script checks every test phone ID before computing pooled correlations in `report.json`; undefined scores are excluded pairwise and counted in the report. It checks native and Rust phone IDs, segment ordering, GOP values and every component of every feature vector. Dataset files, audio, models and generated matrices stay in the supplied directories.

## English test results

| Metric | Pearson r | Spearman ρ |
| --- | ---: | ---: |
| Kaldi posterior GOP, LibriSpeech M13 TDNN-F | 0.464 | 0.366 |
| Candidate-forward GOP, MFA English US ARPA | 0.299 | 0.246 |

The run with eight speaker-disjoint shards included all 2,500 test utterances from 125 speakers and all 47,369 rated phones. Rust and native Kaldi emitted the same 58,475 phone segments including silence. The maximum absolute difference was zero for GOP and for the components of the feature vectors on macOS arm64. Rank correlation uses average ranks for ties. Shard order and feature dither can affect the last digits of the MFA result. The English measurements cover phone scores; word-level and code-switched human correlations require their own evaluations.

## Multilingual evaluation

A tagged recording can supply a separate native phone inventory, acoustic model and frame clock for each language segment. Keep the original phone ID for scoring and attach IPA for joining annotations. Map frames to recording time before comparing boundaries across language changes. Evaluate human phone and word ratings per language and at language switches, holding speakers out of calibration. A word-level aggregation of posterior GOP needs its own definition and evaluation. The current candidate-forward method already scores whole word pronunciations directly. SpeechOcean762 provides English evidence.
