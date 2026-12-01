# Mini LibriSpeech chain2 on CPU

`run.sh` starts with the OpenSLR mini LibriSpeech corpus and ends with a six-layer TDNN, development word lattices, one-best transcripts and word error rates for `tgsmall` and `tglarge`. It runs Kaldi's original GMM recipe through stage 7, trains a 100-dimensional online i-vector extractor, and builds the context tree, LF-MMI examples and `tgsmall` decoding graph. The CPU trainer uses online natural-gradient updates by default.

## Run

Use a Bash/Perl/Python Unix environment and a `kaldi-rust` wheel containing the chain2 CPU commands. Set `PYTHON` to the wheel environment's interpreter or activate its virtual environment. Install a system SoX with WAV input/output and the `speed`, `rate` and `vol` effects, FLAC, GNU awk, `md5sum`, and the usual Unix text, compression and file utilities. GNU awk may be named `gawk` or `awk`. The initial data download uses curl or wget. On macOS, Homebrew provides `sox`, `flac`, `gawk` and `coreutils`. Put Coreutils' `libexec/gnubin` on `PATH` if `md5sum` is installed as `gmd5sum`. Use a system, python.org or Homebrew Python to create the environment.

Run from the kaldi-rust repository. The source checkout supplies the original scripts and language preparation. Use a new work directory, a writable download cache and absolute paths without whitespace. Keep the work directory on a volume with room for the full language models, features, lattices, examples and checkpoints.

```sh
git clone https://github.com/kaldi-asr/kaldi.git kaldi-source
git -C kaldi-source checkout e02e35f0254bb033fab73d1df99fc34123e31d56
export PYTHON="$PWD/.venv/bin/python"

./egs/mini_librispeech/chain2/run.sh --check "$PWD/kaldi-source" "$PWD/corpus" "$PWD/chain2-work"
./egs/mini_librispeech/chain2/run.sh "$PWD/kaldi-source" "$PWD/corpus" "$PWD/chain2-work"
```

`--check` verifies the script hashes, wheel entry points, external tools and inputs for the starting stage. The launcher resolves Kaldi and OpenFst command names against the installed wheel. It records the command environment in `chain2-work/egs/mini_librispeech/s5/path.sh` and `cmd.sh`.

## Restart

`--stage` and `--stop-stage` select an inclusive range. Reuse the same source, cache and work directory. For example, `--stage 5` starts with extractor training using the completed diagonal UBM. `--stage 23` resumes CPU training and decoding from the checked example and graph files. The training driver checks input fingerprints and resumes completed training jobs from their checkpoint manifests. To resume an existing GMM run, use `--stage 0 --resume-sat-stage N` with an original GMM stage from 3 through 7.

| Stage | Output |
| --- | --- |
| 0 | Original GMM stages 0–7, including `exp/tri3b`, its stage-6 training alignments, and the stage-7 pronunciation-weighted `data/lang_test_tgsmall` |
| 1–3 | Three-way speed perturbation, low-resolution MFCCs, SAT alignments, and 40-dimensional training and development MFCCs |
| 4–6 | PCA, 512-component diagonal UBM, ten extractor updates, training and development online i-vectors every ten frames |
| 10–12 | Chain phone topology, 75 alternate-pronunciation lattice archives, and the tree with frame subsampling factor 3 |
| 14–16 | Original 512-unit TDNN layer configuration, transition model, phone LM and denominator FST |
| 17–21 | Raw, processed and randomized examples, LDA preconditioning, and the initial acoustic model |
| 22 | `utils/mkgraph.sh --self-loop-scale 1.0` using `data/lang_test_tgsmall` and `exp/chain2/tree_sp` |
| 23 | Four training epochs over six scheduled iterations, combination, development decoding and strict word error scoring |
| 24 | Canonical `tgsmall` scoring and `tglarge` rescoring of development lattices |

The defaults allow four concurrent preparation jobs and two independent i-vector accumulation groups. Each group runs the upstream two processes with four threads each. `--training-jobs` defaults to two concurrent jobs, `--blas-threads` to one thread per job, and `--decode-threads` to four. `--optimizer sgd` runs plain minibatch SGD and writes its outputs to `training-cpu-sgd`. `--help` lists the controls.

## Results

The six-iteration Rust CPU run processed 20,174,720 supervised output frames in 21 jobs. All 1,089 dev-clean-2 recordings decoded. Direct WER was 17.56% (3,537 errors in 20,138 words). The tuned tgsmall WER was 17.55% (3,534 errors), and tglarge rescoring gave 12.59% (2,535 errors). Both scoring grids selected LM weight 10 and word insertion penalty 0.0 on the development set. [Run receipt](result.json) · [Scoring details](../../../docs/mini-librispeech.md#six-layer-cpu-training)

From `chain2-work/egs/mini_librispeech/s5`, the extractor is `exp/nnet3/extractor/final.ie`. The training and development vectors are `exp/nnet3/ivectors_train_clean_5_sp_hires/ivector_online.scp` and `exp/nnet3/ivectors_dev_clean_2_hires/ivector_online.scp`. The word graph is `exp/chain2/tree_sp/graph_tgsmall/HCLG.fst`.

The CPU outputs live in `exp/chain2/tdnn1a_sp/training-cpu`. `final.mdl` is the combined acoustic model. `dev.lat.gz`, `dev.hyp`, `log/wer.log` and `result.json` contain the development lattices, transcripts, strict WER and run metrics. Stage 24 writes the two language-model scores and their scoring grids under `canonical-scoring`, with a summary in `canonical-scoring/result.json`. Each preparation and training directory has its own job logs.
