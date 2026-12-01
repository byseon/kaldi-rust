# Montreal Forced Aligner

The wheel aligns one recording or an MFA corpus with a diagonal GMM or a matching chain TDNN. MFA 3.4.4 normalizes transcripts and loads the acoustic model. MFA and Kalpy build the pronunciation lexicon FST and map transcript tokens to word IDs. Rust compiles each fixed transcript and the lexicon into a transition-ID graph, scores acoustic frames and selects the alignment path. Kalpy converts the chosen transitions and words to intervals. Both commands export Praat TextGrids.

## Runtime

On native Apple Silicon macOS, the `mfa` extra and runtime launcher work with a CPython 3.12 uv environment. The first launch downloads ten pinned conda-forge binary archives (28.6 MB in total) and checks each SHA-256. No Conda installation, C++ compiler or existing Kaldi tree is needed.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install '/path/to/kaldi_rust-0.1.0a5-1-cp310-abi3-macosx_11_0_arm64.whl[mfa]'
kaldi-rust-mfa-runtime -- mfa version
kaldi-rust-mfa-align --help
```

For a temporary uv tool environment, use the same wheel with `uvx`.

```sh
uvx --python 3.12 --from '/path/to/kaldi_rust-0.1.0a5-1-cp310-abi3-macosx_11_0_arm64.whl[mfa]' \
  kaldi-rust-mfa-corpus-align corpus english.dict mini-mono.zip grids
```

The two project alignment commands prepare the private runtime on first use when Kalpy or Pynini is missing. Stock `mfa` commands use `kaldi-rust-mfa-runtime -- mfa …`. `python -m kaldi_rust.mfa_model` needs only the Rust wheel. The launcher makes the private bindings importable by the child process and puts the active Python environment’s command directory first on `PATH`. All eleven Kaldi/OpenFst commands that MFA checks at startup come from the Rust wheel, including `compute-and-process-kaldi-pitch-feats`, `lattice-oracle` and `fstcompile`. The native prefix contains shared libraries, Python bindings and notices.

The launcher caches downloads under `~/Library/Caches/kaldi-rust/mfa/packages` and publishes the verified runtime as a versioned directory under `runtimes`. Run `kaldi-rust-mfa-runtime` with no arguments to print that directory. It contains the artifact manifest, upstream licenses and package metadata under `notices/`. To reproduce the installation offline, copy the ten original `.conda` files into a local directory and use `kaldi-rust-mfa-runtime --offline --cache ./packages --runtime-dir ./runtime -- mfa version`. Together the packages supply Kalpy 0.10.6, Pynini 2.1.7, Kaldi 5.5.1172 CPU, OpenFst 1.8.4, libc++, OpenBLAS, CBLAS, LAPACK and the GCC/Fortran runtime. Each exact build, checksum and license is recorded in the wheel. [Package manifest](../python/kaldi_rust/mfa_runtime_lock.py)

On other platforms, use the wheel with an existing working MFA 3.4.4 Python runtime that includes Kalpy and Pynini. MFA imports the native `_kalpy` extension at startup. Kalpy 0.10.6 publishes a source distribution on PyPI, and Pynini 2.1.7's CPython 3.12 wheel targets Linux x86-64. [MFA installation](https://montreal-forced-aligner.readthedocs.io/en/latest/installation.html) · [Kalpy 0.10.6 files](https://pypi.org/project/kalpy-kaldi/0.10.6/#files) · [Pynini 2.1.7 files](https://pypi.org/project/pynini/2.1.7/#files)

## Stock MFA with a Rust-trained model

Use the `exp/mono` directory produced by the mini LibriSpeech training recipe. The export command preserves `final.mdl`, `tree` and `phones.txt` and adds MFA metadata for its 39-dimensional MFCC+deltas configuration. The pronunciation dictionary must use the model's stressed ARPAbet symbols, with the word and pronunciation separated by a tab. Stock `mfa align` discovers recordings and their corresponding `.lab` transcripts in the corpus directory.

```sh
python -m kaldi_rust.mfa_model /path/to/s5/exp/mono mini-mono.zip
kaldi-rust-mfa-runtime -- mfa align ./corpus ./english.dict ./mini-mono.zip ./stock-grids --single_speaker
```

Stock MFA uses Kalpy's GMM decoder in this command. The Rust contribution is model training and export. MFA and Kalpy execute the corpus workflow and produce the TextGrids. The original phone symbol IDs matter because position-dependent variants can be numbered differently by different lexicon builders. [MFA 3.4.4 alignment worker](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner/blob/v3.4.4/montreal_forced_aligner/alignment/multiprocessing.py)

## Single-recording Rust decoding

```sh
kaldi-rust-mfa-align recording.wav transcript.lab english.dict mini-mono.zip gmm.TextGrid
kaldi-rust-mfa-align recording.wav transcript.lab english.dict mini-mono.zip chain.TextGrid \
  --chain-model /path/to/chain/final.raw
```

In GMM mode, Kalpy extracts and transforms features according to the MFA acoustic archive. The command uses the speaker-independent alignment model (`final.alimdl` if supplied) and Rust computes the Gaussian likelihoods and the best path. The command also accepts an extracted MFA acoustic model directory.

With `--chain-model`, provide the **same transition-model pdf mapping, tree and phone inventory used to train the network**. Equal pdf counts alone cannot establish that the pdf indices mean the same thing. The command supports this repository's frame-subsampling-1, 13-input mini LibriSpeech CPU network. Rust computes MFCCs, mean and variance normalization, TDNN scores and the transcript-constrained Viterbi path. The frame shift is 10 ms. By default it computes CMVN over the recording. Use `--cmvn-stats speaker.cmvn` to supply a standalone Kaldi CMVN matrix accumulated over the speaker. The returned word IDs come from the winning graph arcs. [Training recipe](../egs/mini_librispeech/chain/README.md)

## Corpus Rust decoding

```sh
kaldi-rust-mfa-corpus-align ./corpus english.dict mini-mono.zip ./gmm-grids
kaldi-rust-mfa-corpus-align ./corpus english.dict mini-mono.zip ./chain-grids \
  --chain-model /path/to/chain/final.raw
```

The corpus command runs the installed MFA `align` workflow with a process-local Rust scoring worker. MFA manages corpus loading, lexical FST construction, the SQLite database and exports. Rust expands the lexicon and the fixed transcript into the context-dependent HMM graph. `--num_jobs` selects the number of threaded jobs. In chain mode the worker reads the original audio for each utterance, applies its channel and segment boundaries, builds speaker CMVN statistics and computes the 13-input network's frame scores. The selected MFA model and network must share transition and pdf IDs. The command isolates the GMM work directory and keys chain work directories by the network file's SHA-256. Stock MFA keeps its own work directory.

## Real-speech check

On macOS 26.6.2 arm64, a fresh uv CPython 3.12.12 environment installed the `0.1.0a5` wheel with the `mfa` extra. The launcher fetched the pinned packages into an empty home with the initial `PATH` restricted to `/usr/bin:/bin`. Stock `mfa version` returned `3.4.4`. Offline launches then reproduced the stock GMM and single-recording chain TextGrids byte for byte. A second offline installation from the same package cache ran the Rust corpus worker on all 202 frames and produced the same GMM TextGrid as stock MFA.

The library-only runtime was also tested with `PATH` containing only the wheel environment’s `bin`, `/usr/bin` and `/bin`. MFA’s `check_third_party()` accepted all eleven wheel commands. With that same path, stock MFA, the Rust corpus GMM and the Rust corpus chain worker each aligned both recordings below. All six TextGrids matched their respective reference runs byte for byte.

The held-out LibriSpeech `dev-clean-2` recording `1272-135031-0012` lasts 2.04 s. Its transcript is “Where is my brother now”. The table shows non-silence word intervals in seconds. Each GMM column had identical boundaries from stock `mfa align` and the single-recording Rust decoder. The chain column used the repository's 127-pdf TDNN trained on 1,519 utterances, with recording-level CMVN. [Official English ARPA v3.0.0 acoustic archive](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0)

| Word | Rust-trained monophone GMM | Official English ARPA GMM | Rust chain TDNN |
| --- | --- | --- | --- |
| where | 0.56–0.89 | 0.52–0.86 | 0.53–0.90 |
| is | 0.89–1.02 | 0.86–1.01 | 0.90–1.02 |
| my | 1.02–1.11 | 1.01–1.12 | 1.02–1.12 |
| brother | 1.11–1.43 | 1.12–1.42 | 1.12–1.42 |
| now | 1.43–1.85 | 1.42–1.89 | 1.42–1.84 |

The single-recording exporter includes the lexicon's `<eps>` intervals for leading and trailing silence. Stock corpus export uses blank intervals there. The measured boundaries cover this recording and model configuration.

A separate direct `uvx --python 3.12 --from '...whl[mfa]' kaldi-rust-mfa-corpus-align` run started with a new home and empty caches. uv downloaded CPython and installed 61 packages. The command prepared the private runtime and aligned two recordings of the same speaker, `1272-135031-0012` and `1272-135031-0014`. Their durations were 2.04 and 1.74 s. The Rust corpus GMM matched all eight stock word intervals. The corpus chain worker decoded 202 and 172 frames. All eight chain word intervals matched the single-recording decoder when supplied with the same speaker CMVN statistics independently computed from the two source recordings.

Fixed-transcript mode uses the Rust training-graph compiler on both the single-recording and corpus paths. MFA's optional interjection and cutoff-word verification graphs require a different input graph. The stock `mfa align` comparison uses its original Kalpy graph compiler and decoder.

On both held-out recordings, the Rust corpus GMM also produced byte-identical TextGrids to stock MFA with the official English US ARPA acoustic archive. The weighted transition-ID input graphs produced by the two compilers agreed in an OpenFst equivalence check (tolerance 0.001) for the two transcripts under both the monophone and ARPA models.

The installed release wheel also trained a new chain TDNN with `kaldi-rust-train-chain` on 16 mini LibriSpeech training utterances (14,614 frames per epoch, two CPU epochs). The reloaded model improved from −1.294888 to −0.876279 LF-MMI per frame. Packaging that training run's own monophone model and tree and passing the new `final.raw` to the corpus command produced TextGrids for both held-out recordings (202 and 172 frames).

## Multilingual alignment

Use `kaldi-rust-multilingual-align` from a wheel built from this checkout with the MFA runtime. It aligns one full recording and exports timestamps for each word and phone. In a UTF-8 text file, put a tag wherever the language changes. For example, a file named `transcript.txt` can contain:

```text
[ko] 안녕 [en] hello [fr] bonjour
```

```sh
kaldi-rust-multilingual-align recording.wav transcript.txt result.TextGrid
```

Each tag is a case-sensitive key. The CLI resolves short language tags (for example `ko`, `en`, `fr`, `de`, `ja`, `es`, and `zh`) or an exact installed MFA model ID, using MFA's configured acoustic and dictionary directories. For `zh`, the default pair is `mandarin_mfa` and `mandarin_china_mfa`. For `en`, both IDs are `english_us_arpa`. Install the pair once with `mfa model download acoustic MODEL_ID` and `mfa model download dictionary DICTIONARY_ID`. Alignment then runs offline. [Model installation example](../README.md#align-a-recording-with-language-tags)

Explicit `--model LANG=PATH` and `--dict LANG=PATH` take priority for that tag. For dictionary lookup, a same-basename `.dict` beside the selected model takes priority over the installed dictionary. For a JSON transcript with explicit pronunciations on every word of a language, only its acoustic model is needed. Models may use different phone symbols. Each dictionary must use its own model's inventory. The decoder currently reads diagonal GMM alignment models with mono-, bi- or triphone trees and a common frame grid. Individual model combinations may place switch boundaries differently because their acoustic likelihoods are trained independently. [MFA acoustic model catalog](https://mfa-models.readthedocs.io/en/latest/acoustic/index.html)

Tags apply across newlines until the next tag. With a single explicit `--model`, plain text works too. Supply dictionary tokens separated by whitespace for scripts without spaces. Tags can also touch a word, e.g. `[en]meeting[ko]을`, to switch at a suffix. The parser trims common sentence punctuation such as commas, periods and question marks at token edges. Out-of-dictionary forms use the installed G2P. To supply a specific pronunciation, use the per-word JSON format below. Tag with the model that represents the spoken pronunciation, including for loanwords.

Use `.TextGrid` for word, phone and language tiers in Praat (pauses are blank). Use `.json` for frame and second offsets, language-tagged words, their phones and separate silence intervals. Both outputs use one Viterbi alignment. Dictionary variants compete during alignment and no candidate forward scores are computed. Python callers can request the same result with `codeswitch.align_words(audio, words, models, dictionaries, score_candidates=False)`.

For multiple recordings, run `kaldi-rust-multilingual-align --batch recordings.jsonl`. The manifest supplies one audio, transcript or inline text, and output path per row. The process shares the loaded acoustic models and dictionary entries across recordings. [Batch example](../README.md#batch-alignment)

### Generate missing Korean pronunciations

Install the acoustic model and dictionary for each tag, then install a compatible G2P model for any tag that needs new pronunciations. For the four HiKE Korean–English test recordings (rows 20, 30, 44 and 81), the stock dictionaries cover every English word. Run these commands in an environment with the MFA native runtime active.

```sh
for model in korean_mfa english_us_arpa; do
  mfa model download acoustic "$model"
  mfa model download dictionary "$model"
done
mfa model download g2p korean_mfa
kaldi-rust-multilingual-align --batch recordings.jsonl
```

A HiKE manifest row looks like this:

```jsonl
{"audio":"hike-44.wav","text":"[en] this drama had solid [ko] 서사 [en] and great [ko] 연출","output":"hike-44.TextGrid"}
```

The three Korean out-of-dictionary forms were `감사합니다`, `서사` and `안녕하세요`. The aligner predicts one pronunciation for each distinct lowercased word within its tag before decoding. Each required G2P is opened once per tag and the predictions live in the alignment session. Supplied per-token pronunciations take priority, followed by dictionary entries, then G2P. Source dictionaries stay on disk as installed.

By default the G2P ID follows the selected acoustic archive basename (for Mandarin, `mandarin_china_mfa`). If your language has several regional G2Ps or your archive has a custom name, pass the desired compatible model with `--g2p TAG=/path/to/model.zip`. A missing model, an unsupported grapheme or a word with no prediction is reported with its tag and spelling. A dictionary-complete batch needs only the acoustic models and dictionaries.

### HiKE pronunciation and boundary comparison

For HiKE test rows 20, 30, 44 and 81, `[ko]` selected the `korean_mfa` acoustic model and `[en]` selected `english_us_arpa`. The tagged CLI used the same acoustic scale (0.1) for both models and an English per-frame offset of zero. The four recordings yielded 36 word intervals and 155 phone intervals. Repeating all four rows in one batch generated the same three missing Korean pronunciations once each. [HiKE dataset revision](https://huggingface.co/datasets/thetaone-ai/HiKE/tree/255609b24005e1fcce3f8b3a452260aaf2872cc9) · [Korean MFA G2P](https://mfa-models.readthedocs.io/en/latest/g2p/Korean/Korean%20MFA%20G2P%20model%20v3_0_0.html)

A separate experiment used g2pK2 0.0.3 for those three words and mapped its Hangul/jamo output to the MFA phone inventory. The mapping used `h` for ㅎ, `n` in 니, and short `ʌ` in 서. For 녀 in 안녕 it followed the MFA dictionary's `ɲ ʌ`. Both runs used the same acoustic features. All word boundaries matched. In 감사합니다, the boundary between ㅁ and ㄴ moved from 2.38 to 2.37 s. This was the only phone boundary that moved. To try a mapped pronunciation with the CLI, supply per-word JSON or a compatible pronunciation dictionary. The `--g2p` option takes an MFA G2P model archive.

In row 44, open the WAV and TextGrid together in Praat and zoom to **2.48–2.79 s**. The final `ɐ` of 서사 received 10 ms and the initial `AE1` of *and* received 300 ms. Both the official `sʰ ʌː sʰ ɐ` and the mapped `sʰ ʌ sʰ ɐ` gave a boundary at 2.49 s.

With both outer edges fixed, a sweep tested all 30 feasible splits at 10 ms intervals and optimized the HMM state paths for each split. The 2.52 s split ranked second. Relative to 2.49 s, it gained 1.95 in transition log score and lost 3.44 in scaled acoustic log score, for a net loss of 1.49. Lowering the Korean acoustic scale to 0.09 in this diagnostic moved the optimum to 2.65 s. These candidate times illustrate sensitivity to model weighting on one recording. A human reference boundary would be needed to estimate timing error.

## Korean–English alignment with two pretrained GMMs

`kaldi-rust-codeswitch-align` takes a full recording, a UTF-8 JSON transcript, and a model and MFA-format dictionary for each language. Install a wheel built from this checkout with the MFA runtime described above. Tag each word with the language whose acoustic model should score it. This example uses English ARPA phone symbols.

```json
[
  {"word": "안녕하세요", "lang": "ko", "pronunciations": ["ɐ n ɲ ʌ ŋ h ɐ sʰ e j o"]},
  {"word": "how", "lang": "en"},
  {"word": "can", "lang": "en"},
  {"word": "i", "lang": "en"},
  {"word": "get", "lang": "en", "phone_alternatives": {"T": ["D"]}},
  {"word": "to", "lang": "en"},
  {"word": "광화문", "lang": "ko"}
]
```

```sh
kaldi-rust-codeswitch-align recording.wav words.json result.json \
  --ko-model korean_mfa.zip --ko-dict korean_mfa.dict \
  --en-model english_us_arpa.zip --en-dict english_us_arpa.dict
```

A dictionary with the same basename beside its model is discovered automatically (for example, `korean_mfa.zip` and `korean_mfa.dict`). A language can also get all of its pronunciations directly from the transcript. By default all listed dictionary pronunciations compete using their pronunciation weights. Per-token `pronunciations` replaces the dictionary entry with equally weighted alternatives and also handles out-of-vocabulary forms. Use the exact dictionary phone symbols. For switches inside a whitespace-delimited token, supply separately tagged lexical units.

The aligner extracts full-recording features with each speaker-independent MFA model. Both models must use a matching frame grid. It compiles the allowed HMM paths with their own context tree, transition probabilities and GMM pdfs. It preserves neighboring phone context within a language, resets context across languages, and allows a pause at each word boundary. A pause uses the preceding language's silence model, or the first language's model at onset. The current graph uses equal pause/skip entry weights. Pronunciation scores and output intervals use half-open frame spans. Times are in seconds from the start of the file.

- **Alignment.** One Viterbi search covers the recording. Each word contains its model language, aligned phone intervals, and the zero-based index of the selected dictionary or supplied candidate. Optional silence intervals appear separately. The default acoustic scale is 0.1. A relative English likelihood offset can be supplied via `--en-frame-bias` if calibrated on annotated switch boundaries. The default is zero.
- **Word scores.** On the chosen word interval, the forward algorithm sums all HMM paths for each candidate with the same external phone context. `forward_log_score` uses unscaled acoustic log likelihoods and trained HMM transition probabilities. `delta_from_best` subtracts the best candidate's score on that interval. Neither score includes dictionary priors, alignment bias, or human-rating calibration. An impossible candidate has JSON `null` for both scores.
- **Phone scores.** Optional `phone_alternatives` requests a second comparison on the selected phone's own interval, with its neighbors and word position held fixed. In the example above, each aligned `T` in *get* receives forward scores for `T` and `D` under the English model. The request does not change which pronunciation wins the word alignment.

The example transcript corresponds to HiKE test row 30, ID `26894647-2302-418f-92b9-8824498b3d34`, revision `255609b24005e1fcce3f8b3a452260aaf2872cc9`. HiKE provides recordings and transcripts for Korean–English ASR. The word language tags and out-of-dictionary pronunciation in this example were supplied for the alignment. [HiKE dataset](https://huggingface.co/datasets/thetaone-ai/HiKE) · [Korean model](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-korean_mfa-v3.0.0) · [English ARPA model](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0)
