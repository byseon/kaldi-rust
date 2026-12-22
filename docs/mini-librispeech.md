# mini-LibriSpeech CPU verification

The upstream recipe trains a recognizer on `train-clean-5` and tests it on `dev-clean-2`. Training starts with the shortest 500 utterances for monophones and then uses the full training split for context-dependent models. Testing uses 1,089 utterances with 20,138 reference words. Additional fixed-model inference comparisons use the full English LibriSpeech test-clean, test-other and dev-other splits. [Pinned recipe](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/mini_librispeech/s5/run.sh) · [OpenSLR 31 audio](https://www.openslr.org/31/) · [OpenSLR 11 language resources](https://www.openslr.org/11/)

## Wheel-only execution

The runner builds a command directory from the installed distribution's entry points. Missing executables declared by upstream fail immediately, including inside shell pipelines. The original Bash, Perl and Python scripts orchestrate the commands. FLAC decodes the audio. The Rust wheel also supplies the OpenFst commands used to build and validate language directories. The upstream Makefiles declare 518 unique Kaldi executables in 20 executable directories. This inventory measures command availability. Individual options, formats and algorithms need their own tests.

Development wheels ran stages 0–8, from dictionary and LM preparation, MFCCs and CMVN through monophone, delta-triphone, LDA+MLLT and speaker-adaptive training. Monophone, triphone, LDA+MLLT and speaker-adapted alignment each covered all 1,519 utterances and 1,909,193 frames. The incremental run preserved artifacts between stages when installing a wheel containing the next commands. Stage 8 constructed the SAT graph, decoded the full development split with fMLLR, and rescored the lattices. Rust SAT WER was 17.12% (small trigram), 15.35% (medium) and 12.91% (large), with 3,448, 3,092 and 2,599 word errors respectively over 20,138 words.

A fresh run of stages 0–8 using the same 0.1.0a2 wheel throughout exited successfully. Each Kaldi and OpenFst command used by the recipe was supplied by the wheel. The four training alignments each covered all 1,519 utterances. On the development set this run scored 17.25% (3,474 errors) with the small trigram, 15.82% (3,186) with the medium trigram and 12.97% (2,612) with the large trigram. These scores come from training and evaluating the models in that run. The fixed-model waveform comparisons below reuse one identical acoustic model across implementations.

| Split | Utterances | MFCC frames | Chapter-level speaker IDs |
| --- | ---: | ---: | ---: |
| train_clean_5 | 1,519 | 1,909,193 | 29 |
| dev_clean_2 | 1,089 | 730,948 | 38 |

The first controlled test fixed the decoding graph to a C++-built graph and exercised Rust training, feature processing and search. The follow-up started with the pronunciation dictionary, source ARPA, trained Rust model and tree, and also built the graph in Rust.

### Rebuild the word-search graph

Start with the prepared recipe directory `S5` and the downloaded small trigram. The lexicon builder starts with the disambiguated pronunciation text. The graph builder starts with an empty working directory, compiles the source ARPA, and invokes the pinned upstream shell script. Its PATH contains the installed wheel's 15 graph commands and the operating system's shell utilities. It records the input, model and graph hashes along with the invoked command names. Reusing the same acoustic model, held-out features and beam lets the scorer measure the effect of changing only the graph.

```sh
.venv/bin/python tools/rebuild_disambig_lexicon.py "$S5" "$PWD/target/rust-L.fst"
.venv/bin/python tools/build_mini_graphs.py --kaldi-root "$UPSTREAM" \
  --language "$S5/data/lang_nosp_test_tgsmall" --lexicon target/rust-L.fst \
  --arpa "$CORPUS/3-gram.pruned.3e-7.arpa.gz" \
  --model "$S5/exp/mono" --model "$S5/exp/tri1" --work target/rust-graphs
.venv/bin/python tools/decode_mini_gmm.py --data "$S5/data/dev_clean_2" \
  --model-dir target/rust-graphs/tri1 --acoustic-model tri1 --output-dir target/rust-tri1
```

The in-process Rust lexicon builder reads the prepared pronunciation text directly. The uniform-silence lexicon was byte-identical to the reference (39,556,198 bytes, SHA-256 `cafea7fe1ebb77e021e943d86d68162170ab4199a0ebf9340f81b9a4ef7790b6`).

The stage-7 silence-probability lexicon also matched a fresh reference compilation byte-for-byte (48,642,610 bytes). Pass `--word-dependent` to rebuild this dictionary.

The in-process Rust API `kaldi_rust.build_hclg` takes the two binary FSTs, tree, acoustic model and phone disambiguation IDs. It builds a static ConstFst without invoking the recipe or any external FST programs. See the [Python example](../README.md#supported-workflows).

| Rust-trained model | Rust HCLG size | Native graph WER | Rust graph WER | Identical held-out transcripts |
| --- | ---: | ---: | ---: | ---: |
| Monophone | 475,221,021 bytes | 10,081 / 20,138 (50.06%) | 10,081 / 20,138 (50.06%) | 1,089 / 1,089 |
| Delta triphone | 486,108,617 bytes | 6,155 / 20,138 (30.56%) | 6,155 / 20,138 (30.56%) | 1,089 / 1,089 |

All four runs used the same Rust decoder, features and fixed search settings (beam 10, acoustic scale 0.1). Each completed all 730,948 frames, with zero partial tracebacks. In those early builds the final HCLG hashes differed from the upstream files. In an exhaustive comparison of the preceding lexical-language graph (LG), all 1,876,241 reachable states, 4,849,156 arcs and 122,040 final states matched under renumbering, including every arc and final weight. The approximate-subset tie order during determinization mattered: an earlier build gave the same triphone WER but changed one utterance's transcription.

### What agreement with Kaldi establishes

The 1,089 development utterances were used to investigate a decoding difference. Their transcript agreement is a regression test. A static graph is built before processing any recordings. Rust implements the approximate-subset lookup of the pinned macOS Kaldi build. It uses the graph alone and runs independently of C++. A different C++ standard library can visit nearly equal subsets in a different order.

On a four-state test graph, two paths with unit weight emit the same word. When epsilon transitions rejoin, upstream Kaldi propagates one contribution twice. Its determinized graph has total mass 3 for that word, while enumerating the input paths yields 2. Rust reproduces the upstream result. Across 256 generated acyclic graphs and two kinds of weight arithmetic, the Rust and C++ path weights matched on all 512 comparisons. Both differed from independently summing input paths on 24 of the 256 log-weight graphs. [Graph tests](../tests/test_determinize_semantics.py)

For an unseen-audio graph comparison we froze the triphone model, both search graphs and the decoder before running all 2,620 recordings from the 40 speakers in LibriSpeech test-clean. The speakers and recordings had zero overlap with train-clean-5 and dev-clean-2. With the Rust feature extractor and decoder held fixed, the two graphs produced identical word IDs and transition IDs for all 2,620 recordings and 1,940,626 frames. Both had 15,373 word errors over 52,576 reference words and used partial traceback on 69 recordings. This comparison isolates graph construction. [OpenSLR 12](https://www.openslr.org/12/) · [Verification script](../tools/check_unseen_audio.py)

### Compare both recognizers from raw audio

The independent comparison supplies the same waveform, acoustic model, word symbols and options to two processes. Each process computes MFCCs, compresses them, accumulates and applies CMVN, adds deltas and decodes with its own graph. The comparison checks every recognized word ID and the acoustic transition ID at every frame. Each implementation also converts its own alignment to phone IDs and intervals. With `--word-boundary` it derives word timestamps from the recognized words, using its own linear lattice, word alignment and CTM commands. A nonzero exit status records any output mismatch.

On the initial 2,620-file test-clean run at `7741ce1`, independent C++ and Rust recognizers produced identical word sequences on 2,617 recordings and identical transition sequences on 2,591. The corrected Rust feature extractor implements Kaldi's split-radix FFT and float rounding. The GMM decoder computes natural-parameter scores with Kaldi's intermediate precision and visits tied tokens in the upstream HashList order. Across three native models and training/development features, 10,872,727 float32 likelihoods matched bit for bit. These changes were checked with generated inputs and development data.

The final comparison used one fixed Rust-trained delta-triphone GMM, the small trigram and the Apple Silicon CPU build of each recognizer. The word sequences, frame-by-frame transition IDs and CTM records (word or phone ID, start and duration) matched for every recording. The five feature archives also matched byte for byte on each split.

| LibriSpeech split | MFCC dither | Recordings | Word intervals | Phone intervals | Acoustic frames |
| --- | --- | ---: | ---: | ---: | ---: |
| test-clean | 0 | 2,620 | 52,906 | 202,101 | 1,940,626 |
| test-other | 0 | 2,939 | 50,645 | 187,061 | 1,917,680 |
| dev-other | CLI default | 2,864 | 49,325 | 183,894 | 1,838,524 |
| **Total** | | **8,423** | **152,876** | **573,056** | **5,696,830** |

The test-clean and test-other runs rechecked earlier discrepancies. We reserved dev-other until the wheel, acoustic model and both graphs were fixed. Its 33 speakers and 2,864 recordings had zero overlap with the training or previously evaluated splits. Both recognizers read the original waveforms in the same order and used the same chapter grouping for normalization. Neither received a transcript or candidates from the other recognizer. These measurements establish agreement with the pinned C++ build for this English GMM configuration. [LibriSpeech splits and checksums](https://www.openslr.org/12/) · [Waveform comparison](../tools/compare_waveform_decode.py)

```sh
.venv/bin/python tools/check_unseen_audio.py test-other.tar.gz target/test-other-audio \
  --split test-other --prepare-only \
  --exclude-data "$S5/data/train_clean_5" --exclude-data "$S5/data/dev_clean_2"
python3 tools/compare_waveform_decode.py \
  --wav-scp target/test-other-audio/wav.scp --spk2utt target/test-other-audio/spk2utt \
  --native-bin "$NATIVE_BIN" --rust-bin "$PWD/.venv/bin" --model "$MODEL" \
  --native-graph "$NATIVE_HCLG" --rust-graph "$RUST_HCLG" \
  --word-boundary "$S5/data/lang_nosp/phones/word_boundary.int" --output target/test-other-parity
```

For the final triphone graph, the Rust implementation distinguishes final weights from true epsilon transitions during encoding, preserves OpenFst's representative state during cyclic minimization, and sums log weights at the upstream intermediate precision. It keys each already-quantized weight by its exact value, including OpenFst's common identity for signed zero. A prior approximate lookup could merge distinct adjacent weights depending on the process's hash seed. A generated acceptor with 4,096 distinct weights tests this independently of any speech. The one-call `build_hclg` used for audio evaluation read only the two Rust-built FST inputs, the tree, the model and the phone disambiguation IDs. Four independent processes produced the same graph. Its 486,109,477 bytes exactly matched the separately built C++ graph (SHA-256 `17cd85d1254be0e3f48c48dfc8469ca63b5518547e640068096c42d60b8fd5a2`). [Graph regressions](../tests/test_graph_tools.py)

The graph directories must each contain the same word symbol table in `words.txt`. The default check disables dithering. Add `--default-dither` to use each CLI's ordinary noise setting. For a single WAV, provide a one-line `wav.scp` and a one-line `spk2utt`. A reference transcript is unnecessary for recognition or for comparing the outputs. [Comparison script](../tools/compare_waveform_decode.py) · [LibriSpeech audio and checksums](https://www.openslr.org/12/)

## Comparisons using reference artifacts

| Experiment | Inputs and coverage | Observed result |
| --- | --- | --- |
| MFCCs | 16 real utterances, 18,265 frames, dither disabled for the numeric comparison | An early build had matching dimensions and RMS difference at most 0.000085. The current MFCC tests reproduce all 271,042 coefficients exactly on six real and synthetic waveforms in the 13- and 40-coefficient presets. The default CLI carries its random stream across recordings and matches 26,680 native coefficients on multi-file tests with five configurations. |
| Archives and transforms | Native feature matrices, all seven compression modes, 67 speaker CMVN matrices | Compressed bytes and speaker statistics matched for the same input. On 9,781 frames, mean normalization and deltas had maximum absolute difference 0.00001526. |
| Language FSTs | Full disambiguated lexicon and both pruned trigram LMs | Native OpenFst accepted the lexicon with 1,176,707 states. The state and arc payloads of the small and medium grammars matched Kaldi byte for byte, covering 5,982,176 arcs. The complete large trigram compiled to an identical 796,104,128-byte constant ARPA (SHA-256 `83ec8397834b824818f7615e65942f22c9a444d170f9823c988b0e57135ab3db`). |
| Monophone initialization | Ten real feature matrices with 9,604 frames, the recipe topology and shared-phone sets | The binary initial model (82,556 bytes) and context-dependency tree (5,990 bytes) matched the reference byte for byte. |
| Triphone decision tree | Identical monophone alignments and features across the five training shards | The pooled 55 MiB tree statistics, learned 1,560-pdf tree and initial model matched Kaldi byte for byte. All 1,909,193 converted transition IDs matched. |
| LDA and MLLT | LDA on all five reference training shards using the recipe's random pruning. MLLT on a 12-utterance subset. | All five LDA statistic files matched byte for byte. The reduced transform matched after choosing the same eigenvector signs. Pruned MLLT statistics and the estimated matrix on the subset matched byte for byte. |
| GMM estimation | Final native monophone model, fixed alignments and features of 500 training utterances, 414,791 frames | Compared 999 weights, 38,961 means and 38,961 variances after one Rust EM update. Largest absolute differences were 0.000000916, 0.0000437 and 0.000551 respectively. Both updates kept transition parameters fixed. |
| Forced alignment | Same monophone model, five compiled graph archives, and native compressed MFCC and CMVN tables. Rust applied CMVN, added deltas, boosted silence and aligned all 500 utterances. | All 414,791 frame-level transition IDs matched the C++ aligner. Maximum difference in the printed utterance scores was 0.02. |
| Phone timestamps | Native SAT alignments from all 1,519 training utterances | Rust emitted 197,201 phone CTM records. IDs, start times and durations matched C++ byte for byte. This tests conversion of the same alignments. Human boundary accuracy requires independent annotations. |

Using the Rust-trained speaker-adapted model and its forced alignments, the upstream `steps/get_train_ctm.sh` recipe produced **52,766 word intervals** for 1,519 training utterances. `ali-to-phones --ctm-output=true` produced **196,945 phone intervals** for the same utterances. The native and Rust pipelines, given those same inputs, produced byte-identical CTM files. Intervals are measured from the beginning of each utterance on the model's 10 ms frame grid. These English alignments measure implementation parity; human-annotated boundaries are needed to measure timestamp error.

```sh
# Run from egs/mini_librispeech/s5 with the wheel's commands on PATH.
steps/get_train_ctm.sh --cmd run.pl data/train_clean_5 data/lang \
  exp/tri3b_ali_train_clean_5 exp/word-times
ali-to-phones --ctm-output=true exp/tri3b_ali_train_clean_5/final.mdl \
  'ark:gunzip -c exp/tri3b_ali_train_clean_5/ali.*.gz |' exp/phone-times.ctm
```

## Reproduce

Use the source tree at `e02e35f0254bb033fab73d1df99fc34123e31d56`. The runner checks the upstream `run.sh` SHA-256 before it prepares a new work directory. Set `UPSTREAM` to that source tree, `CORPUS` to the writable OpenSLR download cache and `NATIVE_BIN` to a reference binary directory for C++ comparisons. The cache is shared across runs. The full LM and intermediate graphs require several GiB.

```sh
uv build --wheel --out-dir target/recipe-wheels
uv venv
uv pip install --no-index --find-links target/recipe-wheels kaldi-rust
.venv/bin/python tools/run_mini_librispeech.py --backend rust \
  --kaldi-root "$UPSTREAM" --bin-dir .venv/bin --data "$CORPUS" \
  --work-dir target/mini-rust --stop-stage 8 --max-jobs 2
.venv/bin/python tools/run_mini_librispeech.py --backend rust \
  --kaldi-root "$UPSTREAM" --bin-dir .venv/bin --data "$CORPUS" \
  --work-dir target/mini-features --features-only --max-jobs 2
```

Ensure the upstream recipe's non-Kaldi utilities are available on PATH. For the Rust run use the wheel's graph tools, FLAC and the shell utilities expected by the recipe. Corpus downloads also require wget for files absent from the cache. For a C++ comparison, change the backend to `reference`, the binary directory to `"$NATIVE_BIN"` and choose a fresh work directory. Each run writes `run.log`, `result.json` and a per-command `cli-inventory.json`. The C++ LM rescoring wrapper in the pinned recipe expects an older OpenFst spelling for output projection. For OpenFst 1.8.4 the equivalent argument is `--project_type=output`.

To continue a full Rust run after installing another development wheel, repeat the original command with `--resume-stage N`, using the same work directory, backend and stop stage. The runner verifies earlier outputs, builds a fresh command directory, and saves the new log and inventory under `attempts/`.

Once the reference recipe has produced its GMMs, set `S5` to its `egs/mini_librispeech/s5` directory. These commands test model exchange and run the optional comparisons against the actual C++ tools.

```sh
PATH="$NATIVE_BIN:$PATH" .venv/bin/python tools/compare_gmm_training.py "$S5" \
  --output-model target/rust-mono-updated.mdl
PATH="$NATIVE_BIN:$PATH" KALDI_RUST_NATIVE_BIN="$NATIVE_BIN" \
  KALDI_RUST_MINI_LIBRISPEECH="$S5" .venv/bin/python -m unittest discover -s tests
```

## CPU training and decoding

The native reference binaries were Kaldi 5.5.1172 on macOS ARM64 at commit `f4007661023b98b8081fd875029f0dee62242fd1`. The pinned recipe revision changes only `src/configure` relative to that build. For the native reference we used the full vocabulary and official SLR11 language models, local jobs and a CPU concurrency limit. We built the 796,104,128-byte constant ARPA once and reused it after verifying that both language directories had identical word and OOV indices. These settings and the OpenFst projection flag adaptation are specific to the reference run.

The reference completed all four acoustic-model training passes (monophone, delta triphone, LDA+MLLT and speaker-adapted SAT) and the full stage-8 evaluation. Each SAT result is the minimum over the recipe's 33 LM-weight and insertion-penalty combinations, selected on this development set. The scoring tool required all 1,089 references and independently checked the word-error counts.

| Native SAT decoding and rescoring | WER | Errors / reference words | Insertions | Deletions | Substitutions |
| --- | ---: | ---: | ---: | ---: | ---: |
| tgsmall | 16.92% | 3,408 / 20,138 | 361 | 472 | 2,575 |
| tgmed | 15.40% | 3,102 / 20,138 | 354 | 403 | 2,345 |
| tglarge | 12.84% | 2,585 / 20,138 | 393 | 280 | 1,912 |

**Full-set Rust inference.** Starting with the native-trained speaker-independent alignment model, its LDA matrix and the HCLG graph, the wheel used Rust-extracted MFCCs and speaker statistics, applied CMVN, spliced and projected features, searched the graph, and scored all 1,089 utterances. It produced 4,899 word errors (612 insertions, 557 deletions and 3,730 substitutions), or **24.33% WER**. One utterance used a partial traceback. The C++ SI first-pass decoder produced 4,897 errors (24.32%) on its own features. The beam search, dithering and feature generation can differ. On identical features, Rust and native `gmm-decode-faster` agreed on all 83 words and 3,344 transition IDs across three utterances. See [the full-set inference script](../tools/decode_mini_gmm.py) for settings. The two-thread Rust run took 174 seconds starting with the feature archives; no latency comparison was performed.

The short CPU test below exercises the same `nnet3-chain-train2` binary used by stage 9. It uses eight real utterances from the monophone training data, a small time-delay network with a three-frame input window, and LF-MMI supervision. It checks the objective and verifies that the linear weights changed after training. On the CPU build it processed 34 minibatches, totaling 8,704 training frames after chunking. The number of aligned input frames was 8,675.

```sh
PATH="$NATIVE_BIN:$PATH" .venv/bin/python tools/check_cpu_chain.py "$S5" target/chain-check
```

The upstream stage-9 wrapper checks `cuda-compiled` before it prepares features. Its underlying trainer supports `--use-gpu no`. To run the full-size network on a CPU, the runner below creates a private recipe copy with the wrapper check removed and passes the CPU option to the trainer. The recipe needs SoX for the speed and volume perturbations and a writable volume for features, egs, models and lattices. Use a new work directory. [Upstream TDNN wrapper](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/mini_librispeech/s5/local/chain2/tuning/run_tdnn_1a.sh) · [Training jobs and GPU option](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/wsj/s5/steps/chain2/train.sh)

```sh
.venv/bin/python tools/run_cpu_tdnn.py "$S5" /path/to/mini-cpu-tdnn \
  --runtime-bin "$NATIVE_BIN" --jobs 2
```

The native CPU run completed training, model combination, decoding and rescoring. The recipe's four-epoch setting produced six iterations with 2, 3, 3, 4, 4 and 5 training jobs, or 3.5 passes over its expanded archives. All 21 jobs used CPU and processed 20,145,088 objective frames in total. The final 38,306,520-byte model scored all 1,089 development utterances, with 3,539 errors (17.57%) under tgsmall and 2,525 errors (12.54%) under tglarge. The Rust implementation of this schedule is described under [six-layer CPU training](#six-layer-cpu-training). The basic Rust TDNN experiment below uses a single spliced hidden layer.

In a separate model-interchange test, the native decoder loaded a monophone model after one Rust acoustic EM update and decoded the entire held-out set. At a fixed acoustic scale of 0.1, native and Rust strict scorers both measured **49.78% WER**, or 10,024 errors over 20,138 reference words (356 insertions, 2,710 deletions, 6,958 substitutions). This experiment uses a monophone acoustic model and a single operating point. The SAT scores come from the recipe's own tuning grid.


## Six-layer CPU training

The [Rust chain2 recipe](../egs/mini_librispeech/chain2/README.md) builds the prerequisites from the mini LibriSpeech training set. Its launcher uses the pinned upstream shell, Perl and Python scripts and resolves Kaldi command names to the installed wheel. The recorded chain2 evaluation continued from the completed Rust SAT stage. Three speed perturbations produced 4,557 training utterances from 1,519 recordings. The 40-dimensional MFCCs, 100-dimensional online i-vectors and lattice supervision yielded 41,566 chunks. Three chunks had no path through the normalization FST. The example writer logged each occurrence and retained their unnormalized supervision. The six-layer TDNN has 2,296 output PDFs and 9,325,536 parameters. Its initial model, supervision and pronunciation-weighted HCLG were built for this run. The graph SHA-256 was `c28e634b37085390dd7d1df82400a9a1a71e11ba35ee3b3cbea37e85b309e11c`.

The trainer uses Kaldi's six-iteration schedule, online natural-gradient updates, an LF-MMI output and an auxiliary cross-entropy head. Randomized ReLU self-repair and floating-point arithmetic can lead to different trained parameters. In a deterministic three-minibatch comparison from the same full-size initializer, the Rust and native parameter updates had cosine similarity 0.999974 and relative L2 difference 0.72%. The `heldout_subset` named by the upstream recipe overlaps training examples. The independent recognition evaluation uses dev-clean-2 instead.

For recognition, the Rust decoder searches HCLG using audio features and i-vectors. The references enter the coverage check and WER calculation. The direct decoder transcript has one fixed operating point. Stage 24 scales the acoustic costs as in the pinned recipe, scores 33 combinations of LM weights and word insertion penalties per language model, and selects the lowest development WER for each. The `tglarge` pass replaces the original language-model costs in the lattices. [Score computation](../tools/score_chain2_dev.py)

| Rust-trained model on dev-clean-2 | WER | Errors / words | Insertions | Deletions | Substitutions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct decoder output | 17.56% | 3,537 / 20,138 | 350 | 560 | 2,627 |
| tgsmall scoring grid | 17.55% | 3,534 / 20,138 | 347 | 638 | 2,549 |
| tglarge rescoring grid | 12.59% | 2,535 / 20,138 | 345 | 442 | 1,748 |

Both grids selected LM weight 10 and word insertion penalty 0.0 on dev-clean-2. All 1,089 utterances produced hypotheses. The 21 CPU jobs processed 20,174,720 supervised output frames in 77 minutes 9 seconds from the first job start to the last finish. The four-thread Rust decoder took 143.94 seconds. The model SHA-256 was `d2627faab8b5153d3d2b09813d5ae8f7b58f3dfe604e768f51b4be82e2fcc0fd`. [Machine-readable run receipt](../egs/mini_librispeech/chain2/result.json)

On the same final Rust model, HCLG, features and i-vectors, the independently source-built native decoder produced exactly the same word sequence for 1,087 of 1,089 utterances. Rust emitted COLOURED and HASSALL where native emitted COLORED and HASSELL. Direct WER was 3,537 errors in Rust and 3,536 in native. All alignment lengths matched, with five differing transition IDs out of 244,027. In a separate scoring comparison on the same Rust lattices, the source-built native scorer reproduced every winning word sequence for both tgsmall and tglarge.

## Rust chain TDNN training

The [basic recipe](../egs/mini_librispeech/chain/README.md) runs on CPU using the installed Rust wheel. It estimates a phone bigram, builds the denominator FST, normalizes a forced pdf sequence against that graph and trains a three-frame affine/ReLU/affine network. The fitted network can be reloaded for inference or another update. On eight aligned recordings, both implementations built the same phone LM arcs and the same 330-state, 1,131-arc denominator, including all final weights. Four OpenFst header bytes differed in each file.

A new run of the top-level shell driver started from the cached OpenSLR audio and language resources. All original stages 0–3 completed with wheel-provided Kaldi and OpenFst commands. The default TDNN recipe trained on 500 utterances for two epochs, 414,791 frames per epoch. The frame-averaged LF-MMI on this fixed training set increased from −1.402817 to −0.588534 after loading the saved network. This measures the training objective.

A second experiment trained for one epoch on all 1,519 recordings in `train_clean_5` using the Rust monophone alignments. It processed 1,909,193 frames. The training objective increased from −1.400343 before optimization to −0.553734 after reloading `final.raw`. This five-hour experiment used an earlier development build of 0.1.0a4 during implementation. The final wheel was retested on the default 500-recording recipe and against the native trainer.

For an independent check with multi-path numerator supervision, we used the original Kaldi example generator on eight real mini LibriSpeech recordings. It produced 272 chunks with 8,704 supervised frames. The wheel reads the context and output frame indexes and accumulates the LF-MMI and derivative for each example. The derivative comparison used the same initial model, examples, denominator graph and a leaky-HMM coefficient of 0.1 in both trainers.

| Independent calculation | Observation |
| --- | --- |
| Average LF-MMI on the fixed input model | Rust −0.534406 rounded, native −0.534406 as printed, over 8,704 frames |
| Single SGD update | Maximum absolute difference below 0.0000002 over all 10,815 weights and biases in the two updated networks |
| Acoustic scores from a Rust-exported network | Native `nnet3-compute` evaluated 159,639 scores on 1,257 real frames. Maximum absolute difference from Rust was 0.0000161. |

The wheel also ran both original trainer command lines, `nnet3-chain-train` and `nnet3-chain-train2`, on the reference binary input model and its 34 merged minibatches. Rust and native each printed −1.74645 over 8,704 supervised frames. The final models differ numerically after 34 updates. Comparing every weight and bias after loading both binary outputs through native `nnet3-copy` gave a maximum absolute difference of 0.000857 and an RMS difference of 0.0000281. These commands currently accept the supported single-input spliced affine/ReLU/affine topology.

With the original four-gram phone LM options and the same `den.fst`, the Rust normalization FST matched all 6,927 native text rows, including weights. In the full graph-building comparison, equivalent states can have different numeric IDs. An independent score check at four sequence lengths found a maximum denominator log-mass difference of 0.00000000000003 for the tested inputs.

The single-example step matched the effective learning rate by converting from Kaldi's sum derivative to the basic API's per-frame mean. These comparisons concern the acoustic network and the training criterion. Decoding WER for the original native stage-9 model is reported separately above.


To reproduce the native numerical comparison, prepare the eight-utterance fixture with `tools/check_cpu_chain.py` as described above. Use the installed wheel environment for both comparisons.

```sh
python tools/compare_chain_tdnn.py target/chain-check --native-bin "$NATIVE_BIN"
python tools/compare_chain_train_cli.py target/chain-check --native-bin "$NATIVE_BIN"
```
