# Montreal Forced Aligner

The wheel aligns one recording or an MFA corpus with a diagonal GMM or a matching chain TDNN. MFA 3.4.4 normalizes transcripts and loads the acoustic model. MFA and Kalpy build the pronunciation lexicon FST and map transcript tokens to word IDs. Rust compiles each fixed transcript and the lexicon into a transition-ID graph, scores acoustic frames and selects the alignment path. Kalpy converts the chosen transitions and words to intervals. Both commands export Praat TextGrids.

## Runtime

Install the `[mfa]` extra with CPython 3.11–3.13 on Apple Silicon macOS 26+
or Linux x86_64 with glibc 2.28+. The extra installs official MFA 3.4.4,
Kalpy 0.10.7 and pgvector. Linux obtains Pynini 2.1.7 from PyPI. Compatible
macOS wheels include Pynini and OpenFst even without the extra. Kalpy requires
a libc++ symbol missing from macOS 15.8.3.

Use a fresh environment when upgrading from 0.1.0a6, which also owned `mfa`.
For a uv project, follow the [project setup](../README.md#1-install-the-wheel-and-mfa)
and use the `uv run` examples below. To test local wheels from the repository
root, activate a virtual environment as shown here and omit `uv run` in later
examples so project synchronization does not replace the installed wheel.

```sh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --only-binary :all: --find-links ./dist 'kaldi-rust[mfa]==0.1.0a10'
mfa version
rust-mfa --version
rust-mfa align ./corpus english.dict english_us_arpa.zip ./grids
```

The official `mfa align` uses upstream alignment. On minimal Linux systems it
requires the system `sqlite3` command. The Rust corpus worker can import
intervals with Python's sqlite3 module when that command is absent.
Use `mfa model download` for models and dictionaries.

| Rust command | Equivalent long command |
| --- | --- |
| `rust-mfa align` | `kaldi-rust-mfa-corpus-align` |
| `rust-mfa align-one` | `kaldi-rust-mfa-align` |
| `rust-mfa multilingual` | `kaldi-rust-multilingual-align` |

### Build the MFA wheel

From the repository root with Rust and uv, build the ABI3 core first.
On an Apple Silicon Mac with Xcode command-line tools, use a new build directory.
Omit the final Python version to build all three macOS wheels.

```sh
uv build --wheel --python 3.11 --out-dir dist
./tools/build_mfa_macos.sh target/mfa-native-build dist 3.11
```

On Linux x86_64 the ABI3 wheel is sufficient.

```sh
uvx --with ziglang==0.13.0 maturin build --release --zig --target x86_64-unknown-linux-gnu --compatibility manylinux_2_28 --out dist
```

## Previous release verification (0.1.0a6)

On Apple Silicon macOS 26.6.2 with CPython 3.12.12, a new uv environment with an empty download cache installed 0.1.0a6 using `uv pip install 'kaldi-rust[mfa]'` against public PyPI. `mfa version` returned 3.4.4. The ordinary `mfa align` command aligned LibriSpeech utterances 1272-135031-0012 and 1272-135031-0014 with the English US ARPA acoustic model. The worker logs reported two transcript graphs compiled in Rust and two Rust GMM alignments. The two TextGrids matched the stock MFA reference byte for byte, including all eight word intervals and 24 phone intervals. [PyPI release](https://pypi.org/project/kaldi-rust/0.1.0a6/) · [Publishing run](https://github.com/byseon/kaldi-rust/actions/runs/46585089136)

## Single-recording Rust decoding

```sh
uv run rust-mfa align-one recording.wav transcript.lab english.dict mini-mono.zip gmm.TextGrid
uv run rust-mfa align-one recording.wav transcript.lab english.dict mini-mono.zip chain.TextGrid \
  --chain-model /path/to/chain/final.raw
```

In GMM mode, Kalpy extracts and transforms features according to the MFA acoustic archive. The command uses the speaker-independent alignment model (`final.alimdl` if supplied) and Rust computes the Gaussian likelihoods and the best path. The command also accepts an extracted MFA acoustic model directory.

With `--chain-model`, provide the **same transition-model pdf mapping, tree and phone inventory used to train the network**. Equal pdf counts alone cannot establish that the pdf indices mean the same thing. The command supports this repository's frame-subsampling-1, 13-input mini LibriSpeech CPU network. Rust computes MFCCs, mean and variance normalization, TDNN scores and the transcript-constrained Viterbi path. The frame shift is 10 ms. By default it computes CMVN over the recording. Use `--cmvn-stats speaker.cmvn` to supply a standalone Kaldi CMVN matrix accumulated over the speaker. The returned word IDs come from the winning graph arcs. [Training recipe](../egs/mini_librispeech/chain/README.md)

## Corpus Rust decoding

```sh
uv run rust-mfa align ./corpus english.dict mini-mono.zip ./gmm-grids
uv run rust-mfa align ./corpus english.dict mini-mono.zip ./chain-grids \
  --chain-model /path/to/chain/final.raw
```

The corpus command runs the installed MFA `align` workflow with a process-local Rust scoring worker. MFA manages corpus loading, lexical FST construction, the SQLite database and exports. Rust expands the lexicon and the fixed transcript into the context-dependent HMM graph. `--num_jobs` selects the number of threaded jobs. In chain mode the worker reads the original audio for each utterance, applies its channel and segment boundaries, builds speaker CMVN statistics and computes the 13-input network's frame scores. The selected MFA model and network must share transition and pdf IDs. The command isolates the GMM work directory and keys chain work directories by the network file's SHA-256. Stock MFA keeps its own work directory.

## Real-speech check

For 0.1.0a7, `rust-mfa align` generated byte-identical TextGrids across CPython
3.11, 3.12 and 3.13 on Apple Silicon macOS 26 and Linux x86_64 for the
[walkthrough recording](../egs/colab/audio/1272-135031-0012.flac). The official
`mfa align` result on macOS with Python 3.11 matched all six files.

Before the CLI split, a clean CPython 3.12 environment installed the packaged aligner with uv and public PyPI dependencies. Plain `mfa align` processed LibriSpeech recordings `1272-135031-0012` and `1272-135031-0014` with the pretrained English US ARPA GMM and a local dictionary. The debug log recorded two Rust-compiled graphs and 204 and 174 Rust-aligned frames. An independent run of upstream MFA using its Kalpy aligner produced two byte-identical TextGrids, covering eight words and 24 phones. Both runs used a single speaker and the same upstream model and feature pipeline.

The following measurements document earlier model and workflow tests.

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

An earlier wheel verification with the original corpus command started with a new home and empty caches. uv downloaded CPython and installed 61 packages. The command prepared the private runtime and aligned two recordings of the same speaker, `1272-135031-0012` and `1272-135031-0014`. Their durations were 2.04 and 1.74 s. The Rust corpus GMM matched all eight stock word intervals. The corpus chain worker decoded 202 and 172 frames. All eight chain word intervals matched the single-recording decoder when supplied with the same speaker CMVN statistics independently computed from the two source recordings.

Fixed-transcript mode uses the Rust training-graph compiler on both the single-recording and corpus paths. MFA's optional interjection and cutoff-word verification graphs require a different input graph. The stock `mfa align` comparison uses its original Kalpy graph compiler and decoder.

On both held-out recordings, the Rust corpus GMM also produced byte-identical TextGrids to stock MFA with the official English US ARPA acoustic archive. The weighted transition-ID input graphs produced by the two compilers agreed in an OpenFst equivalence check (tolerance 0.001) for the two transcripts under both the monophone and ARPA models.

The installed release wheel also trained a new chain TDNN with `kaldi-rust-train-chain` on 16 mini LibriSpeech training utterances (14,614 frames per epoch, two CPU epochs). The reloaded model improved from −1.294888 to −0.876279 LF-MMI per frame. Packaging that training run's own monophone model and tree and passing the new `final.raw` to the corpus command produced TextGrids for both held-out recordings (202 and 172 frames).

## Multilingual alignment

Use `rust-mfa multilingual` after installing the `[mfa]` extra. It aligns one full recording and exports timestamps for each word and phone. In a UTF-8 text file, put a tag wherever the language changes. For example, a file named `transcript.txt` can contain:

```text
[ko] 안녕 [en] hello [fr] bonjour
```

```sh
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid
```

Each tag is a case-sensitive key. The CLI resolves short language tags (for example `ko`, `en`, `fr`, `de`, `ja`, `es`, and `zh`) or an exact installed MFA model ID, using MFA's configured acoustic and dictionary directories. For `zh`, the default pair is `mandarin_mfa` and `mandarin_china_mfa`. For `en`, both IDs are `english_us_arpa`. Install the pair once with `mfa model download acoustic MODEL_ID` and `mfa model download dictionary DICTIONARY_ID`. Alignment then runs offline. [Model installation example](../README.md#align-a-recording-with-language-tags)

Explicit `--model LANG=PATH` and `--dict LANG=PATH` take priority for that tag. For dictionary lookup, a same-basename `.dict` beside the selected model takes priority over the installed dictionary. For a JSON transcript with explicit pronunciations on every word of a language, only its acoustic model is needed. Models may use different phone symbols. Each dictionary must use its own model's inventory. The decoder currently reads diagonal GMM alignment models with mono-, bi- or triphone trees and a common frame shift. Input audio files may use any sample rate because Kalpy resamples them to 16000 Hz before MFCC extraction, so `kaldi_rust.codeswitch` alignment rejects acoustic models that explicitly request a non-16000 Hz extraction sample rate (`sample_frequency`) in both homogeneous and mixed edge-window setups. Homogeneous models that omit `sample_frequency` use Kalpy's 16000 Hz default, models that mix reflected and complete edge windows must explicitly specify 16000 Hz, and the effective frame shift is derived from the integer 16000 Hz sample hop in both modes. When all models use complete windows, their window lengths must match. Individual model combinations may place switch boundaries differently because their acoustic likelihoods are trained independently. [MFA acoustic model catalog](https://mfa-models.readthedocs.io/en/latest/acoustic/index.html)

Tags apply across newlines until the next tag. With a single explicit `--model`, plain text works too. Supply dictionary tokens separated by whitespace for scripts without spaces. Tags can also touch a word, e.g. `[en]meeting[ko]을`, to switch at a suffix. The parser trims common sentence punctuation such as commas, periods and question marks at token edges. Out-of-dictionary forms use the installed G2P. To supply a specific pronunciation, use the per-word JSON format below. Tag with the model that represents the spoken pronunciation, including for loanwords.

Use `.TextGrid` for word, phone and language tiers in Praat (pauses are blank). Use `.json` for frame and second offsets, language-tagged words, their phones and separate silence intervals. Both outputs use one Viterbi alignment. By default, dictionary variants compete during alignment and no candidate forward scores are computed; Python callers can request the same unscored result with `codeswitch.align_words(audio, words, models, dictionaries, score_candidates=False)`. To opt in to fixed-interval word and phone pronunciation scoring on JSON or TextGrid output, pass `--score-candidates` or `--candidate-weighting uniform|prior` ([Opt-in pronunciation scoring](#opt-in-pronunciation-scoring)).

For multiple recordings, run `rust-mfa multilingual --batch recordings.jsonl`. The manifest supplies one audio, transcript or inline text, and output path per row. The process shares the loaded acoustic models and dictionary entries across recordings. [Batch example](../README.md#batch-alignment)

### Generate missing Korean pronunciations

Install the acoustic model and dictionary for each tag, then install a compatible G2P model for any tag that needs new pronunciations. For the four HiKE Korean–English test recordings (rows 20, 30, 44 and 81), the stock dictionaries cover every English word. Run these commands in an environment with the MFA native runtime active.

```sh
for model in korean_mfa english_us_arpa; do
  uv run mfa model download acoustic "$model"
  uv run mfa model download dictionary "$model"
done
uv run mfa model download g2p korean_mfa
uv run rust-mfa multilingual --batch recordings.jsonl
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

### Per-language G2P engines

By default, `rust-mfa multilingual` resolves each non-manual token from the tag's MFA dictionary and falls back to MFA G2P (`mfa`) on dictionary misses. It also supports four optional external G2P engines (`espeak-ng`, `g2pk2`, `epitran`, and `g2p_en`) that can be set globally or per language tag. When an explicit external engine is configured for a tag, **every non-manual token** of that tag uses that engine, even if the word is in a dictionary.

| Engine | Wheel extra | Supported languages / acoustic models | Notes |
| --- | --- | --- | --- |
| `mfa` (default) | `[mfa]` | Installed MFA models with a compatible G2P archive | Uses the tag's MFA dictionary first, then MFA G2P on misses. Override the local archive path per tag with `--g2p TAG=PATH`. |
| `espeak-ng` | `[mfa,g2p-espeak]` | French (`fr` / `french_mfa`), Spanish (`es` / `spanish_mfa`), Korean (`ko` / `korean_mfa`) | Uses `phonemizer` with `espeakng-loader`, which bundles the eSpeak NG engine, shared library, and data files. |
| `g2pk2` | `[mfa,g2p-korean]` | Korean (`ko` / `korean_mfa`) | Applies Korean phonological rules (such as liaison and nasalization) and maps output to `korean_mfa` phones. Requires `python-mecab-ko` and its MeCab dictionary on a supported OS, plus NLTK `cmudict`. |
| `g2p_en` | `[mfa,g2p-english]` | English (`en` / `english_us_arpa`) | Produces stressed ARPAbet and supports context-dependent pronunciations. |
| `epitran` | `[mfa,g2p-epitran]` | Spanish (`es` / `spanish_mfa`, `spa-Latn` only) | Preserves compound IPA symbols (such as `tʃ`, `t̪`, `d̪`). Unsupported language–script combinations fail with an explicit error. |

#### English with g2p_en

Install the English extra and provision NLTK data before offline use. The upstream `g2p_en` package may try to download missing resources on import.

```sh
uv pip install 'kaldi-rust[mfa,g2p-english]==0.1.0a10'
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

Select `--g2p-engine en=g2p_en` with the `english_us_arpa` acoustic model, or pass `g2p_engines={'en': 'g2p_en'}` to `alignment_session`. No MFA English dictionary is required. The adapter phonemizes each contiguous English span in one call for part-of-speech context. It groups expanded forms such as “21” back into one source word interval and fails if boundaries cannot be reconciled. Homograph accuracy depends on the backend and its POS tagger. Supply explicit pronunciations for tokens without pronounceable English text.

For monolingual timestamps, pass `acoustic_threads=4` and `score_candidates=False`
to `align_words` or to the callable returned by `alignment_session`. This keeps
frame scores inside Rust and uses exact Viterbi search. The worker count includes
the caller and accepts integers from 1 through 32. Start with one worker per
available CPU divided by concurrent alignments. Leave `acoustic_threads` unset
for mixed languages, frame bias, quiet-pause weighting or pronunciation scoring.
The original path remains the default.

#### Serving multiple recordings with one model

See the [deployment guide](deployment.md) for queueing and worker sizing and
the [benchmark](performance.md) for memory use by recording length.

Create one `Aligner` per worker at startup. Calls to `align` can overlap on
that same instance. The language, acoustic model and pronunciation source
are set by the caller. This example uses English.

```python
from kaldi_rust import Aligner

aligner = Aligner(
    model_path, language="en", g2p_engine="g2p_en", trim_cmvn=True,
    max_concurrency=2, acoustic_threads=2,
)
# For each request, pass a WAV path or mono 16 kHz PCM16 or normalized float samples.
result = aligner.align(audio, ["I", "have", "read"])
# At worker shutdown, or use a context manager.
aligner.close()
```

For dictionary mode, pass `language="fr", dictionary=path` with the matching
acoustic model. The dictionary is read once. For unknown words, supply token
objects such as `{"word": "name", "pronunciations": ["..."]}` with valid model
phones. External engines accept an optional `g2p_voice` when supported.
Use `align_words` for mixed languages or candidate scores.

Each call owns its features, pronunciation spans, graph, scores and traceback.
The native HMM is shared. Cached phonemizers are guarded per engine. Extra
callers wait when `max_concurrency` recordings are active. `close()` rejects
new and waiting calls and waits for active work before releasing resources.
Size the concurrency and acoustic thread limits together. Longer recordings
increase per-request memory even with shared weights.

The lower-level `alignment_session` also accepts `cache_spans=False` to avoid
retaining sentences, and an optional caller-owned `HmmCache` to share frozen
weights across sessions. A single `Aligner` handles both choices internally.

#### Setup in a fresh uv environment

The MFA runtime targets Apple Silicon macOS 26+ and Linux x86_64 with glibc 2.28+ on CPython 3.11–3.13. In a new project directory, install kaldi-rust with `[mfa]` plus whichever G2P extras you need (verified runtime versions: CPython 3.12.12, `espeakng-loader` 0.2.4, `g2pk2` 0.0.3, `epitran` 1.35.3):

```sh
uv init --python '>=3.11,<3.14'
uv add 'kaldi-rust[mfa,g2p-espeak,g2p-korean,g2p-epitran]==0.1.0a10'
```

You can also install only the extra you need alongside `mfa` (for example `[mfa,g2p-espeak]`, `[mfa,g2p-korean]`, or `[mfa,g2p-epitran]`). When using `g2pk2`, download NLTK's `cmudict` corpus once before running offline:

```sh
uv run python -m nltk.downloader cmudict
```

Download the stock MFA acoustic models for the languages you plan to align. A pronunciation dictionary is only needed for tags left on the default `mfa` workflow—tags routed to an external engine (such as Spanish with `espeak-ng` or `epitran`, French with `espeak-ng`, or Korean with `g2pk2` or `espeak-ng`) need only their acoustic model:

```sh
uv run mfa model download acoustic french_mfa
uv run mfa model download acoustic spanish_mfa
uv run mfa model download acoustic korean_mfa
uv run mfa model download acoustic english_us_arpa
uv run mfa model download dictionary english_us_arpa
```

#### CLI options and behavior

- `--g2p-engine NAME` sets the default G2P engine (`mfa`, `espeak-ng`, `g2pk2`, `epitran`, or `g2p_en`) for tags without a tag-specific override.
- `--g2p-engine TAG=NAME` (repeatable) selects the G2P engine for a specific language tag (for example, `--g2p-engine ko=g2pk2` or `--g2p-engine ko=espeak-ng`). It can be combined with a global default or used alone while leaving other tags on `mfa`.
- `--g2p-voice TAG=VOICE` selects an engine voice or dialect for a tag (for example, `es=es-419` or `fr=fr-fr` with `espeak-ng`).
- `--g2p TAG=PATH` remains available to point the default `mfa` engine at a specific local MFA G2P model archive for that tag.

The same default engine, per-tag override, voice selection, precedence rules, and error checks apply in both the CLI and the Python multilingual alignment interface.

- **Precedence:** Explicit per-token pronunciations in JSON input **always win**, taking priority over both dictionaries and any configured G2P engine. For all other (non-manual) tokens:
  - **No explicit external engine (default `mfa`):** Look up the tag's MFA dictionary first, then fall back to MFA G2P on dictionary misses.
  - **Explicit external engine (`espeak-ng`, `g2pk2`, `epitran`, or `g2p_en`):** Every non-manual token of that tag uses the selected external engine, even if the word is in a dictionary. Dictionary lookup is bypassed and no dictionary file is needed for that tag (for example, no Spanish dictionary is needed with `espeak-ng` or `epitran`).
- **Span processing and word boundaries:** External engines process contiguous same-tag non-manual text as a sentence/span while preserving input word order and word boundaries for alignment timestamps. Spans break at recording boundaries, language-tag changes, and tokens with explicit manual pronunciations. If span output produces ambiguous or mismatched word boundaries, alignment fails with an explicit error.
- **Native MFA phone normalization and limits:** External IPA or Hangul outputs are normalized to the target acoustic model's native MFA phone alphabet (such as `french_mfa`, `spanish_mfa`, or `korean_mfa`) so that model can score them. This normalization does not create a universal IPA alphabet and does not erase alternate pronunciations—explicit per-token alternatives (and dictionary variants on default `mfa` tags) remain intact, and symbol mapping does not eliminate speaker pronunciation variation. Selecting an external G2P engine does not by itself solve forced-alignment timing accuracy, which still depends on the acoustic model, speaking variation, acoustic scaling, and cross-language weighting. Unknown engine names, missing optional extras, unsupported language–script combinations, or symbols that cannot be mapped to the target acoustic model's phone inventory fail with an error naming the tag, word, or symbol.
- **Outputs:** By default, `.TextGrid` output keeps the backward-compatible `words`, `phones`, and `language` tiers unchanged; passing `--ipa` adds a `phones_ipa` tier while preserving those tiers ([Optional IPA display](#optional-ipa-display)). `.json` output records a per-word `pronunciation_source` field with one of the literal values `explicit`, `dictionary`, `mfa`, `espeak-ng`, `g2pk2`, `epitran`, or `g2p_en`, and adds IPA fields only when `--ipa` is passed.

#### Examples

Monolingual French (transcript tagged `[fr] ...`) with eSpeak NG (only the `french_mfa` acoustic model is needed):

```sh
uv run rust-mfa multilingual french.wav french.txt french.json \
  --g2p-engine espeak-ng \
  --g2p-voice fr=fr-fr
```

Monolingual Spanish (transcript tagged `[es] ...`) with the `spanish_mfa` acoustic model (no Spanish dictionary is needed when using `espeak-ng` or `epitran`):

```sh
# eSpeak NG (Latin American Spanish voice)
uv run rust-mfa multilingual spanish.wav spanish.txt spanish.json \
  --g2p-engine espeak-ng \
  --g2p-voice es=es-419

# Epitran (maps es to spa-Latn; spa-Latn only)
uv run rust-mfa multilingual spanish.wav spanish.txt spanish.json \
  --g2p-engine epitran
```

Mixed Korean–English (transcript tagged `[en] ... [ko] ...`) with `korean_mfa` and `english_us_arpa`, routing every non-manual Korean token (as contiguous `[ko]` spans) to `g2pk2` or `espeak-ng` while leaving `[en]` on the default MFA dictionary and MFA G2P fallback:

```sh
# Korean spans via g2pK2; inspect per-word pronunciation_source in JSON
uv run rust-mfa multilingual mixed.wav mixed.txt mixed.json \
  --g2p-engine ko=g2pk2

# Korean spans via eSpeak NG; export backward-compatible Praat TextGrid
uv run rust-mfa multilingual mixed.wav mixed.txt mixed.TextGrid \
  --g2p-engine ko=espeak-ng
```

To use several engines in one recording, mark each language switch in one transcript (for example, `[fr] bonjour [es] buenos días [ko] 안녕하세요`) and pass a comma-separated list to `--g2p-engine`. The corresponding acoustic models must be installed:

```sh
uv run rust-mfa multilingual recording.wav transcript.txt output.json \
  --g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2
```

You can also mix a global default with per-tag overrides in one option (for example, `--g2p-engine espeak-ng,ko=g2pk2`) or repeat `--g2p-engine` flags. The same `--g2p-engine` and `--g2p-voice` options also apply to `--batch recordings.jsonl`.

### Verification on recorded speech

A fresh uv project on Apple Silicon macOS 26 ran the multilingual CLI from the locally built CPython 3.12 wheel with MFA 3.4.4, phonemizer 3.6.0, espeakng-loader 0.2.4, g2pk2 0.0.3 and Epitran 1.35.3. The checks covered transcript word order, pronunciation source, each phone’s membership in its acoustic model, and contiguous positive-duration phone intervals within each word. The mixed g2pK2 TextGrid matched the JSON word, phone and language tiers.

| Recording | Pronunciation choice | Words | Phones |
| --- | --- | ---: | ---: |
| FLEURS fr_fr, 10531118780197997906 | French eSpeak NG | 23 | 74 |
| FLEURS es_419, 10040732815262830552 | Spanish eSpeak NG | 34 | 159 |
| FLEURS es_419, 10040732815262830552 | Spanish Epitran | 34 | 159 |
| FLEURS ko_kr, 10171268745771502507 | Korean g2pK2 | 8 | 48 |
| FLEURS ko_kr, 11382229272924817304 | Korean eSpeak NG | 16 | 118 |
| HiKE test row 20 | Korean g2pK2, English dictionary | 5 | 24 |
| HiKE test row 20 | Korean eSpeak NG, English dictionary | 5 | 24 |
| HiKE test row 20 | Default MFA for both tags | 5 | 24 |

One 27.96-second WAV assembled from the French, Spanish and Korean FLEURS clips above was aligned with three engines in one CLI invocation. Its 23 French words used eSpeak NG, its 34 Spanish words used Epitran and its eight Korean words used g2pK2. All 281 phone intervals belonged to their tagged words. The separate HiKE row is a naturally code-switched utterance.

On the eight-word Korean recording, a manual pronunciation at the fourth word split g2pK2 input into two calls containing three and four words. Every other word used g2pK2, including dictionary entries. On HiKE row 20 the default MFA path reproduced the word and phone frame boundaries of the published 0.1.0a6 wheel. An additional Spanish run used the acoustic archive and Epitran in an empty MFA model store.

The same eight-word Korean input produced six eSpeak word groups. The CLI rejected that input before writing intervals. The table records structural and regression checks. Timing accuracy against human labels requires a separate evaluation.

[FLEURS recordings](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) · [HiKE recordings](https://huggingface.co/datasets/thetaone-ai/HiKE/tree/255609b24005e1fcce3f8b3a452260aaf2872cc9)

## Korean–English alignment with two pretrained GMMs

`kaldi-rust-codeswitch-align` takes a full recording, a UTF-8 JSON transcript, and a model and MFA-format dictionary for each language. Install the `[mfa]` extra as described above. Tag each word with the language whose acoustic model should score it. This example uses English ARPA phone symbols.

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
uv run kaldi-rust-codeswitch-align recording.wav words.json result.json \
  --ko-model korean_mfa.zip --ko-dict korean_mfa.dict \
  --en-model english_us_arpa.zip --en-dict english_us_arpa.dict \
  --candidate-weighting uniform
```

A dictionary with the same basename beside its model is discovered automatically (for example, `korean_mfa.zip` and `korean_mfa.dict`). A language can also get all of its pronunciations directly from the transcript. By default all listed dictionary pronunciations compete using their pronunciation weights. Per-token `pronunciations` replaces the dictionary entry with equally weighted alternatives and also handles out-of-vocabulary forms. Use the exact dictionary phone symbols. For switches inside a whitespace-delimited token, supply separately tagged lexical units.

The aligner extracts full-recording features with each speaker-independent MFA model. Both models use the same frame shift. It compiles the allowed HMM paths with their own context tree, transition probabilities and GMM pdfs. It preserves neighboring phone context within a language, resets context across languages, and allows a pause at each word boundary. A pause uses the preceding language's silence model, or the first language's model at onset. The current graph uses equal pause/skip entry weights. Pronunciation scores and output intervals use half-open frame spans. Times are in seconds from the start of the file.

- **Alignment.** One Viterbi search covers the recording. Each word contains its model language, aligned phone intervals, and the zero-based index (`aligned_candidate`) of the selected dictionary or supplied candidate. Optional silence intervals appear separately. The default acoustic scale is 0.1. A relative English likelihood offset can be supplied via `--en-frame-bias` if calibrated on annotated switch boundaries. The default is zero.
- **Word scores.** On the chosen word interval, the forward algorithm sums all HMM paths for each deduplicated candidate with the same external phone context. Each candidate keeps raw `forward_log_score` (unscaled acoustic log likelihoods plus trained HMM transition log probabilities), raw `delta_from_best` (unweighted difference from the best finite candidate), and stored `prior`, and adds `relative_probability` and `forward_log_score_delta_per_frame` (with compatibility aliases `candidate_forward_gop` and `gop`). Each word interval also reports `frame_count`, `candidate_weighting` (`uniform` by default, or `prior` via `--candidate-weighting prior`), and `comparison_status`.
- **Phone scores.** Every aligned phone is scored on its own fixed interval with its neighbors and word position held fixed. When `phone_alternatives` is supplied (for example, `T` vs `D` in *get*), the aligned phone appears first in `candidates` followed by the declared competitors; phones without `phone_alternatives` are still scored as singletons (`comparison_status: "no_competitor"`, `relative_probability: 1.0`, `forward_log_score_delta_per_frame: null`). Phone intervals always report `"candidate_weighting": "uniform"` because phones have no supplied priors. Phone scoring does not change which pronunciation wins the word alignment. See [Opt-in pronunciation scoring](#opt-in-pronunciation-scoring) for formulas, edge cases, and interpretation limits.

The example transcript corresponds to HiKE test row 30, ID `26894647-2302-418f-92b9-8824498b3d34`, revision `255609b24005e1fcce3f8b3a452260aaf2872cc9`. HiKE provides recordings and transcripts for Korean–English ASR. The word language tags and out-of-dictionary pronunciation in this example were supplied for the alignment. [HiKE dataset](https://huggingface.co/datasets/thetaone-ai/HiKE) · [Korean model](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-korean_mfa-v3.0.0) · [English ARPA model](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0)

## Optional IPA display

`rust-mfa multilingual` supports an optional `--ipa` flag for tagged transcripts in builds that include this feature. It uses the same MFA runtime and optional G2P extras as the alignment command. [Per-language G2P engines](#per-language-g2p-engines)

IPA conversion is a one-to-one display step applied after forced alignment. Alignment still runs on each acoustic model's native phone inventory, so word and phone boundaries, frame spans, and native phone symbols are unchanged whether or not `--ipa` is passed. Omitting `--ipa` preserves the default outputs.

```sh
# Tagged transcript with default MFA workflow (TextGrid)
printf '%s\n' '[ko] 안녕 [en] hello [fr] bonjour' > transcript.txt
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid --ipa

# Four-language tagged transcript with comma-separated --g2p-engine (JSON)
printf '%s\n' '[en] brother [fr] bonjour [es] hola [ko] 안녕' > mixed.txt
uv run rust-mfa multilingual recording.wav mixed.txt result.json \
  --g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2 \
  --ipa
```

The aligner matches the loaded speech phone inventory against the tables below after Unicode NFC normalization. Renaming a model or sharing it across transcript tags preserves its mapping.

| Matched inventory | Post-alignment IPA display |
| --- | --- |
| `english_us_arpa` | One-to-one ARPAbet-to-IPA mapping with lexical stress displayed directly on the vowel interval (for example, `AH0` → `ə`, `AH1` → `ˈʌ`). |
| `french_mfa` | Native IPA phone symbols emitted in Unicode NFC. |
| `spanish_mfa` | Native IPA phone symbols emitted in Unicode NFC. |
| `korean_mfa` | Native IPA phone symbols emitted in Unicode NFC. |
| `japanese_mfa` | MFA v3 inventory with 83 phones, including vowel devoicing and mora length. |
| `mandarin_mfa` | MFA v3 inventory with 142 phones. A vowel and its tone contour occupy one interval. The test used the Mainland Mandarin dictionary. |
| `it_vxc_acoustic17` | VoxCommunis Italian inventory with 60 phones. Geminates and affricates retain the model's interval boundaries. |
| Unrecognized inventory | JSON records a null inventory ID and null IPA labels. The source phone labels remain available. |

- **JSON (`.json`):** Each word entry includes the matched inventory ID in `phone_model`, and each phone entry keeps its raw `phone` symbol alongside `ipa`. For unknown phones, special symbols (such as `<eps>`, `sil`, and `spn`), or unrecognized inventories, `ipa` is `null` while `phone` retains the raw symbol.
- **TextGrid (`.TextGrid`):** Keeps the existing `words`, `phones`, and `language` tiers unchanged and adds a `phones_ipa` tier on the same phone intervals. Unknown phones (including phones from unrecognized inventories) are displayed as `⟨raw⟩`, and inter-word silence intervals remain blank.

**Verification on recorded speech.** In a fresh Python 3.12 uv project on Apple Silicon, the candidate wheel and the preceding G2P implementation produced identical default JSON for the recordings below. With IPA enabled, removing just the display fields recovered the same JSON, including every start and end frame. The Praat raw and IPA tiers also had identical interval boundaries.

| Recording | G2P selection | Words | Phones |
| --- | --- | ---: | ---: |
| LibriSpeech `1272-135031-0012` | English dictionary | 5 | 15 |
| FLEURS French | eSpeak NG | 23 | 74 |
| FLEURS Spanish | Epitran | 34 | 159 |
| FLEURS Korean | g2pK2 | 8 | 48 |
| HiKE test row 20, “here is your change 감사합니다” | English dictionary, Korean g2pK2 | 5 | 24 |

In a separate 27.96-second WAV constructed by joining the three FLEURS recordings, the single option `--g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2` preserved all 65 word intervals and 281 phone intervals when IPA was enabled. These checks measure boundary preservation. [FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) · [HiKE](https://huggingface.co/datasets/thetaone-ai/HiKE/tree/255609b24005e1fcce3f8b3a452260aaf2872cc9)

### Italian, Mandarin Chinese and Japanese

For Italian, download the matched [VoxCommunis acoustic archive](https://huggingface.co/datasets/pacscilab/VoxCommunis/resolve/9d46ab87ab1a20770637e388823545ce61848511/acoustic_models/it_vxc_acoustic17.zip) and [Italian pronunciation dictionary](https://huggingface.co/datasets/pacscilab/VoxCommunis/resolve/9d46ab87ab1a20770637e388823545ce61848511/lexicons/italian.dict). Keep both files together and pass their paths explicitly. The older MFA catalog archive `italian_cv` v2.0.0 lacks the `phones.txt` symbol table required by this aligner.

```sh
uv run rust-mfa multilingual italian.wav italian.txt italian.TextGrid \
  --model it=it_vxc_acoustic17.zip --dict it=italian.dict --ipa
```

For Japanese and Mainland Mandarin, install the published models and dictionaries once in the same MFA environment.

```sh
uv run mfa model download acoustic japanese_mfa
uv run mfa model download dictionary japanese_mfa
uv run mfa model download acoustic mandarin_mfa
uv run mfa model download dictionary mandarin_china_mfa
uv run rust-mfa multilingual recording.wav words.txt output.json --ipa
```

The tagged text reader splits on whitespace. Supply the intended word boundaries in Chinese and Japanese, for example `[zh] 地球 上 [ja] 興味 を`. Word timestamps follow these supplied tokens. The tests below used the model dictionaries with every token present.

| FLEURS dev recording | Words | Phones |
| --- | ---: | ---: |
| Italian `it_it/10165734210172752151.wav` | 15 | 74 |
| Mandarin `cmn_hans_cn/10291819997967779677.wav` | 19 | 63 |
| Japanese `ja_jp/10339149383603832153.wav` | 17 | 60 |

The supplied tagged transcripts were:

```text
[it] nel giro di due ore sono esplose altre tre bombe nelle vicinanze degli edifici governativi
[zh] 亚马逊 河 也 是 地球 上 最 宽 的 河流 有些 河 段 的 宽度 可 达 六 英里
[ja] 興味 を そそら れる 村 を 三十 分 ほど 散策 する の は 価値 が あり ます
```

Each recording produced the same start and end frames with IPA enabled or disabled. The raw and IPA Praat tiers also matched interval by interval. A separate 45.54-second recording constructed by joining English, French, Spanish, Korean, Japanese and Mandarin speech preserved all 106 word intervals and 419 phone intervals. The complete file with Italian also aligned (53.46 seconds, 121 words and 493 phones).

### Align Italian alongside the other six languages

Use a tagged transcript, the VoxCommunis Italian archive and its matching dictionary. The other tags resolve to their installed models. For example, this command routes French, Spanish and Korean words through their configured G2P engines and uses the dictionaries for the remaining tags.

```sh
uv run rust-mfa multilingual mixed.wav tagged.txt mixed.TextGrid \
  --model it=it_vxc_acoustic17.zip --dict it=italian.dict \
  --g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2 --ipa
```

All seven verified archives extract a 25 ms window every 10 ms at 16 kHz. The Italian model uses complete windows, with the first center at 12.5 ms. The other models reflect samples at the recording edges, with the first center at 5 ms. The decoder uses the latter timeline for mixed recordings. It scores each model’s native feature row nearest to the requested time and uses the closest available row at either edge. For mixed edge settings, the decoder subtracts a recording-level constant from each model’s log likelihoods before joint Viterbi decoding. The constant is the median of the best graph-active emission at each frame. This reduces the effect of different model score baselines when choosing language boundaries. Pronunciation candidate scoring uses the original acoustic likelihoods. Italian on its own keeps its native frame count. [Kaldi frame extraction](https://github.com/kaldi-asr/kaldi/blob/master/src/feat/feature-window.cc)

The CS-FLEURS Read test used original bilingual recordings from six language pairs, including two Italian–English recordings. Each was aligned on its own. Their original PCM samples were then concatenated in the order listed below and the seven-language WAV was aligned in one call (34.26 seconds, 82 words and 330 phones). The language tags and Chinese and Japanese token boundaries were supplied. This file contains read code-switching within clips and speaker changes at the joins.

| Source recording | Seconds | Words | Phones |
| --- | ---: | ---: | ---: |
| `ita_1839_SC` | 6.06 | 12 | 46 |
| `fra_1755_MW` | 3.66 | 10 | 38 |
| `kor_1755_KC` | 4.20 | 8 | 47 |
| `jpn_1700_SS` | 5.04 | 16 | 43 |
| `spa_1908_KR` | 5.52 | 11 | 59 |
| `cmn_1908_PP` | 4.20 | 13 | 40 |
| `ita_1957_SC` | 5.58 | 12 | 57 |

JSON and Praat reported the same word, raw-phone and IPA interval boundaries. Adding IPA preserved the complete unannotated alignment. The recording transcripts provide the word sequence. They do not include manually labeled phone boundary times. [CS-FLEURS Read test recordings and transcripts](https://huggingface.co/datasets/byan/cs-fleurs/tree/0cdbf166c5517ae4b6eb1c54248522eedec53017/read/test)

A second 7-language WAV reordered the clips and substituted a different Italian–English recording (`ita_1908_SC`). The decoder only received the tagged text in both runs. The source WAV boundaries give an independent check on clip membership. For finer timing, the table compares each interval with its single-clip alignment shifted to its position in the combined WAV. Those reference alignments are estimates.

| CS-FLEURS recording | Words / phones | Words outside their source clip | Absolute word boundary difference (95th percentile) | Absolute phone boundary difference (95th percentile) |
| --- | ---: | ---: | ---: | ---: |
| Original order, 34.26 s | 82 / 330 | 0 | 29 ms | 20 ms |
| Reordered, 35.40 s | 81 / 362 | 0 | 30 ms | 20 ms |

The largest word boundary difference across these two comparisons was 410 ms. Phone comparisons used matching pronunciation sequences (330 and 362 intervals). Some MFA feature configurations add random dither or pitch noise. Processing earlier files in the same batch can therefore shift a boundary relative to a fresh process.

<details>
<summary>Reproduce the CS-FLEURS recording and transcript</summary>

Download the following original WAV files from the pinned Read test split and place them in a directory together. Run this Python script there. It copies the 16 kHz mono PCM samples in order. The aligner receives the resulting WAV and tagged transcript. Source clip times are used only for evaluation.

```python
from pathlib import Path
import wave

clips = [
    ("ita_1839_SC", "[it] pensa alla [en] ski route [it] come a un percorso simile a quello [en] hiking"),
    ("fra_1755_MW", "[fr] une [en] bomb [fr] a explosé devant le bureau du [en] governor general"),
    ("kor_1755_KC", "[en] bomb [ko] 한 발이 [en] governor general [ko] 집무실 밖에서 폭발했다"),
    ("jpn_1700_SS", "[ja] 海 の 下 は [en] thinner [ja] で 高地 の 下 は [en] thicker [ja] に なっ て い ます"),
    ("spa_1908_KR", "[es] es un método importante para diferenciar entre ciertos [en] verbs [es] y objetos"),
    ("cmn_1908_PP", "[zh] 这 是 一 个 重要 的 方法 来 区分 某些 [en] verbs [zh] 和 宾语"),
    ("ita_1957_SC", "[it] lui ha detto che le speculazioni sono solo [en] political [it] chiacchiere e idiozie"),
]

with wave.open("mixed.wav", "wb") as output:
    output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    for name, _ in clips:
        with wave.open(name + ".wav", "rb") as source:
            assert source.getparams()[:3] == (1, 2, 16000)
            output.writeframes(source.readframes(source.getnframes()))

Path("tagged.txt").write_text(" ".join(line for _, line in clips), encoding="utf-8")
```

</details>

### Single-speaker greetings and long pauses

The public video below shows one speaker greeting viewers in 50 languages. The complete audio was resampled to 16 kHz and aligned in one run. The input supplied seven native target models, the original sequence of greetings, and approximate pronunciations in the English acoustic model for the 43 other greetings. No video timestamps were passed to the decoder. This tests a sequence of isolated words with pauses. The source does not document whether its producer edited any takes. [Original video and greeting sequence](https://www.youtube.com/watch?v=ygqRyEme9HE)

For clips with quiet padding, pass `--trim-cmvn` to the multilingual aligner or
`trim_cmvn=True` to `align_words` or the callable returned by `alignment_session`.
This opt-in setting estimates normalization statistics between the first and last
samples exceeding 0.002 in absolute amplitude (full scale 1), retaining 20 ms
of context on either side. Internal pauses and all original decoding frames are
preserved. Empty activity or a window shorter than 100 ms uses full-recording
statistics. This fixed threshold may miss soft speech or include background noise.
The default remains full-recording normalization.

For recordings with long, quiet gaps, pass `--detect-quiet-pauses` to the multilingual aligner. It measures energy on the recording timeline and favors pause states during sustained low-energy runs of at least 200 ms. Word and pronunciation constraints continue to apply. This is an optional adjustment for audio in which pauses stand out above the background variation.

| Target | Word | Start (s) | End (s) |
| --- | --- | ---: | ---: |
| `ko` | 안녕하세요 | 0.54 | 1.18 |
| `en` | hello | 1.80 | 2.20 |
| `ja` | こんにちは | 2.91 | 3.48 |
| `es` | hola | 7.64 | 8.01 |
| `it` | ciao | 12.09 | 12.46 |
| `fr` | bonjour | 17.94 | 18.23 |
| `zh` | 你好 | 28.49 | 28.84 |

All seven word midpoints fell on the corresponding on-screen language cards. The 39 target phone intervals agreed across JSON and Praat. For Italian *ciao*, the default run placed the final vowel through 13.23 s, extending into a quiet gap. With pause detection the vowel ended at 12.46 s. The video supplies independent word labels but no human phone-boundary annotations.

## Opt-in pronunciation scoring

Use `--score-candidates` with JSON or TextGrid output to compare pronunciations on the word and phone intervals chosen by the aligner. For example, save this transcript as `words.json` to compare two pronunciations of *read* and contrast the vowels on the aligned phone interval.

```json
[{"lang":"en","word":"read","pronunciations":["R IY1 D","R EH1 D"],"phone_alternatives":{"IY1":["EH1"],"EH1":["IY1"]}}]
```

```sh
uv run rust-mfa multilingual recording.wav words.json scores.json --score-candidates
```

Each scored word and phone records its `frame_count`, `candidate_weighting`, `comparison_status`, and ordered `candidates`. For a word, `aligned_candidate` identifies the chosen pronunciation. For a phone, the aligned phone comes first. Word candidates come from the dictionary, G2P, or explicit pronunciations. To compare a phone with another phone, supply that competitor in `phone_alternatives`. The same JSON format works for every row of a scored batch.

For candidate *i*, let *fᵢ* be its unscaled acoustic and HMM transition forward log-score on the fixed interval. The default `uniform` weighting gives each candidate weight 1. Passing `--candidate-weighting prior` enables scoring and uses each stored dictionary pronunciation weight once for word probabilities. Phone probabilities always use equal weights. The weighting option affects only the comparison on the already aligned frames.

- **Relative probability** is the softmax of `fᵢ + ln(weightᵢ)` over the supplied candidates.
- **Forward log-score delta per frame** (`forward_log_score_delta_per_frame`; compatibility aliases `candidate_forward_gop` and `gop`) is `(fᵢ − best_f) / frame_count`, in natural-log units per frame, where `best_f` is the best finite unweighted forward log-score on the same interval (including the candidate itself). The word calculation uses its entire pronunciation on the word interval.
- Both scores depend on which competitors you supply. Human-rating calibration requires separate evaluation.

The multilingual aligner scores candidate HMM paths. For posterior-based phone scores from Kaldi neural network outputs, use the separate [`compute-gop` command and evaluation recipe](../egs/gop_speechocean762/README.md).

| Finite candidates | `comparison_status` | Relative probability | `forward_log_score_delta_per_frame` |
| --- | --- | --- | --- |
| Two or more | `comparable` | Sums to 1, impossible candidates receive 0 | Best is 0. Impossible candidates and zero-frame intervals receive `null`. |
| One | `no_competitor` | 1 for the feasible candidate, 0 for others | `null` |
| Zero | `no_finite_candidates` | `null` | `null` |

In Python, `codeswitch.align_words(..., score_candidates=True, candidate_weighting="uniform")` uses the same scoring path. Both this API and `kaldi-rust-codeswitch-align` enable scoring by default. The multilingual CLI enables scoring on request. For a reproducible comparison with expert annotations, see the [SpeechOcean762 evaluation instructions](../tools/README.md).


### Export the same scores to a table or Praat

The multilingual CLI selects the format from the output extension. CSV and TSV enable candidate scoring automatically. For JSON or Praat, add `--score-candidates`. Add `--candidate-weighting prior` to use dictionary weights for word probabilities in any scored format.

```sh
uv run rust-mfa multilingual recording.wav words.json scores.csv --utterance-id take-01
uv run rust-mfa multilingual recording.wav words.json scores.TextGrid --score-candidates --utterance-id take-01
```

For an exact comparison across formats, align once to JSON and export the saved scores. This also preserves the original frame boundaries when an acoustic model uses random feature dither.

```sh
uv run rust-mfa multilingual recording.wav words.json scores.json --score-candidates --utterance-id take-01
```

```python
import json
from pathlib import Path
from kaldi_rust.multilingual_align import write_result

scores = json.loads(Path("scores.json").read_text(encoding="utf-8"))
for suffix in ("csv", "tsv", "TextGrid"):
    write_result(scores, Path(f"scores.{suffix}"))
```

Each table row represents one candidate on one word or phone interval. Join formats by `utterance_id` and `word_id`, adding `phone_id` for phones and the zero-based `candidate_index` for candidates. Repeated words and phones have distinct interval IDs. The default utterance ID is the input audio filename without its final extension. In a batch manifest, set `utterance_id` explicitly for recordings with the same basename. When converting an older scored JSON file that lacks an ID, pass the same `utterance_id` to each `write_result` call to keep the exports linked.

The candidate phone sequence is a JSON array inside a quoted table cell. CSV and TSV append `forward_log_score_delta_per_frame` after the existing `gop` column and accept older saved score JSON files (including `gop`-only files). An empty numeric cell corresponds to JSON `null`. A numeric zero represents a computed score. Praat retains the ordinary alignment tiers and adds `word_scores` and `phone_scores`. Each labeled interval contains a compact JSON record with its identifiers, candidate list and scores (including `forward_log_score_delta_per_frame` on new outputs). Pauses appear as blank intervals. To inspect the aligned candidate directly, read the legacy numeric `word_gop`, `phone_gop`, `word_relative_probability`, and `phone_relative_probability` tiers (kept for compatibility). Undefined values appear as gaps.
