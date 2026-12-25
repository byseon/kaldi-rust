# Run a Kaldi recipe

For a wheel-only run, start with **mini LibriSpeech**. Its data preparation, GMM training, graph building, alignment and decoding through stage 8 have a recorded reproduction. The launcher resolves Kaldi command names against the selected wheel and records missing commands and output checks in the work directory. For the six-layer chain2 TDNN, use the [CPU training and decoding recipe](../egs/mini_librispeech/chain2/README.md). [Wheel results and reproduction details](mini-librispeech.md)

From the kaldi-rust checkout, point `KALDI_ROOT` at the upstream source. For a new source tree, run these once.

```sh
mkdir -p target
git clone https://github.com/kaldi-asr/kaldi.git target/kaldi-source
git -C target/kaldi-source checkout --detach e02e35f0254bb033fab73d1df99fc34123e31d56
export KALDI_ROOT="$PWD/target/kaldi-source"
```

Activate an environment with the built wheel installed. The runner needs Unix shell tools, Bash, Perl, Python and FLAC for this recipe. Use an empty output location and a separate writable directory for the upstream audio and language resources. The staged acceptance run needs substantial disk space for graphs and lattices. [Mini LibriSpeech resources](https://www.openslr.org/31/) · [Language models](https://www.openslr.org/11/)

```sh
python tools/kaldi_recipe.py rust mini_librispeech/s5 \
  --data "$PWD/target/kaldi-data" --work-dir "$PWD/target/mini-gmm-run" --max-jobs 2
```

Add `--features-only` and choose a fresh work directory for a shorter first run. Use `--bin-dir /path/to/venv/bin` to select a different wheel installation. To see every missing and provided command name, run the following against the same installation.

```sh
python tools/kaldi_recipe.py commands
```

The pinned upstream Makefiles declare 518 names, including conditional build targets. CMake adds `apply-cmvn-online-cuda`, bringing the combined inventory to 519. Version 0.1.0a4 installed 84 original names. Version 0.1.0a5 installed 121. Version 0.1.0a10 installs 152, leaving 367. The [command inventory](kaldi-commands.md) lists every missing program by directory. Regenerate it with `commands --format markdown` or use `commands --missing` for tab-separated results. The wheel also ships separate OpenFst and project-specific commands.

Command names measure packaging coverage. The [nnet3 model tools](../src/tdnn/README.md) handle the basic spliced affine/ReLU/affine TDNN used by the example. The pitch commands process complete recordings, and `lattice-oracle --write-lattices` extracts paths from acyclic lattices. Individual recipes may require other models or options. In a guard test, a native Kaldi installation was on PATH while two wheel launchers were hidden. The feature stage exited with code 1 and recorded both missing commands, `compute-mfcc-feats` and `copy-feats`.

## Try other recipes with the wheel

Use `rust` with any listed recipe ID. The launcher creates a fresh `--work-dir` from the **pinned Git revision**, or from the verified release archive supplied with `--source-archive`. It copies upstream scripts and Makefiles, creates private `src/*bin` and `tools/openfst/bin` command directories, and sets the recipe to use local jobs. The installed wheel handles the commands it provides. Missing Kaldi/OpenFst programs record their names and fail, including when the upstream shell ignores their exit status. `result.json` records the driver status and commands used. `run.log` contains the upstream diagnostics.

Use `--script NAME` for an alternate driver, then `--` to pass its native arguments. Each recipe still requires its own corpus, models and site-specific tools. When provided for a general recipe, `--data` is available as `KALDI_RECIPE_DATA`. Pass corpus arguments expected by the original driver as well. For example, this attempts the Zeroth-Korean recipe against an existing database.

```sh
python tools/kaldi_recipe.py rust zeroth_korean/s5 --work-dir "$PWD/target/zeroth-run" \
  -- --db-dir "/path/to/zeroth/db" --nj 2
```

Generic execution runs trusted upstream scripts. Its private PATH preserves installed corpus utilities and shadows the executable names declared by Kaldi plus the inventoried OpenFst tools. It replaces the selected recipe's top-level `path.sh` and `cmd.sh`. For instance, TED-LIUM's `s5_r2_wsj/path.sh` names a developer's absolute Kaldi diarization build. Recipes or user-supplied commands that directly invoke site-specific binaries require individual review. A zero upstream exit code alone leaves recipe outputs unverified. [TED-LIUM site configuration](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/tedlium/s5_r2_wsj/path.sh)

## Run the upstream native driver

The `reference` mode dispatches the selected driver in its upstream recipe directory. Use a dedicated working checkout with native Kaldi and its required tools configured. Set the corpus paths and job runner according to the upstream recipe's README, `path.sh` and `cmd.sh`. Some drivers remove previous `data`, `exp` or feature directories, download assets, or submit cluster jobs. The example below first lists the available drivers and previews the command.

```sh
python3 tools/kaldi_recipe.py list
python3 tools/kaldi_recipe.py list zeroth_korean/s5
python3 tools/kaldi_recipe.py reference --dry-run zeroth_korean/s5 --stage 0 --nj 4
python3 tools/kaldi_recipe.py reference zeroth_korean/s5 --stage 0 --nj 4
```

Zeroth-Korean includes a roughly 10 GB speech, lexicon and language-model archive. The pinned recipe requires Morfessor and enables chain training by default. It covers monolingual Korean. [Upstream driver](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/zeroth_korean/s5/run.sh) · [Zeroth-Korean dataset](https://www.openslr.org/40/)

Select a nondefault driver with `--script` before the recipe ID. Everything after the ID goes to the driver, including option values with spaces. The launcher returns its exit status. For example, the Api.ai recipe requires a separate pretrained model and 16 kHz mono input.

```sh
python3 tools/kaldi_recipe.py list apiai_decode/s5
python3 tools/kaldi_recipe.py reference --script download-model.sh apiai_decode/s5
python3 tools/kaldi_recipe.py reference --script recognize-wav.sh apiai_decode/s5 "/path/to/recording.wav"
```

### Train a small recognizer with YesNo

The Hebrew YesNo corpus contains sixty 8 kHz recordings from one speaker. The pinned recipe enumerates every file in its input directory. For a 30/30 split, copy only the WAV files from the archive into the recipe. In a fresh native checkout with Kaldi and OpenFst configured, run the following from kaldi-rust. [YesNo data](https://www.openslr.org/1/) · [Upstream driver](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/yesno/s5/run.sh)

```sh
yesno_cache=$(mktemp -d)
curl -fL https://www.openslr.org/resources/1/waves_yesno.tar.gz -o "$yesno_cache/waves.tar.gz"
tar -xzf "$yesno_cache/waves.tar.gz" -C "$yesno_cache"
mkdir "$KALDI_ROOT/egs/yesno/s5/waves_yesno"
cp "$yesno_cache"/waves_yesno/*.wav "$KALDI_ROOT/egs/yesno/s5/waves_yesno/"
python3 tools/kaldi_recipe.py reference yesno/s5
python tools/kaldi_recipe.py rust yesno/s5 --data "$yesno_cache/waves_yesno" \
  --work-dir "$PWD/target/yesno-rust-run"
```

Kaldi 5.5.1172 on macOS ARM64 trained a monophone model, built the decoding graph and scored all 30 test recordings. The best score was **2.08% WER**, five insertions across 240 words. The downloaded archive SHA-256 was `c3f49e0cca421f96b75b41640749167b52118f232498667ca7a5f9416aef8e73`. With the original archive's two README files also in the input directory, the upstream split assigned 31 recordings to training and 29 to testing after data cleanup, yielding 0/232 errors. The Rust 0.1.0a4 wheel trained and decoded the same 30/30 WAV-only split with **1.67% WER**, four insertions across 240 words. Its run used 44 wheel commands, produced per-utterance alignments and bootstrap scoring, and recorded zero missing executables. Both recognizers trained their own models. The Rust bootstrap estimate was 1.68%, with a 95% interval of 0.13–3.23% using the Darwin reference random draw order. On BSD sed, the launcher updates the private upstream scoring helper to use POSIX whitespace classes.

## Coverage of the catalog

The catalog covers **103 corpus directories and 143 recipe-version paths** at the pinned revision. Of these, 126 have a top-level `run.sh`. The launcher exposes 211 drivers, including top-level `run*.sh` and `run*.py`, the Api.ai scripts, Babel multilingual's documented driver and the two nested `run.sh` files. Shared `steps`, `utils` and tuning scripts are invoked by their parents. Listings from a different local checkout reflect that checkout's files. [Pinned upstream examples](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56/egs)

Three pinned drivers fail `bash -n`: `ami/s5b/run.sh`, `gp/s1/run.sh` and `librispeech/s5/fairseq_ltlm/recipes/run.sh`. Their parent directories are listed so users can inspect the scripts and alternatives. Other entries have distinct requirements such as LDC corpus access, pretrained models, legacy Python, CUDA or auxiliary language tools. The native launcher provides access to those upstream scripts. Training and scoring across the catalog have not been verified. [Upstream corpus guidance](https://github.com/kaldi-asr/kaldi/blob/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/README.txt)

## Pinned recipe versions

Combine a corpus name with a version to obtain the launcher's recipe ID, for example `ami/s5c`. Run `list CORPUS/VERSION` for driver names. The wheel recipe evidence covers `mini_librispeech/s5` and `yesno/s5`.

| Corpus | Versions and demos |
| --- | --- |
| `aidatatang_200zh` | `s5` |
| `aishell` | `s5`, `v1` |
| `aishell2` | `s5` |
| `ami` | `s5`, `s5b`, `s5c` |
| `an4` | `s5` |
| `apiai_decode` | `s5` |
| `aspire` | `s5` |
| `aurora4` | `s5` |
| `babel` | `s5`, `s5b`, `s5c`, `s5d` |
| `babel_multilang` | `s5` |
| `bentham` | `v1` |
| `bn_music_speech` | `v1` |
| `callhome_diarization` | `v1`, `v2` |
| `callhome_egyptian` | `s5` |
| `casia_hwdb` | `v1` |
| `chime1` | `s5` |
| `chime2` | `s5` |
| `chime3` | `s5` |
| `chime4` | `s5_1ch`, `s5_2ch`, `s5_6ch` |
| `chime5` | `s5`, `s5b` |
| `chime6` | `s5_track1`, `s5_track2`, `s5b_track1`, `s5b_track2`, `s5c_track2` |
| `cifar` | `v1` |
| `cl_english` | `v1` |
| `cmu_cslu_kids` | `s5` |
| `cnceleb` | `v1`, `v2` |
| `commonvoice` | `s5` |
| `csj` | `s5` |
| `dihard_2018` | `v1`, `v2` |
| `fame` | `s5`, `v1`, `v2` |
| `farsdat` | `s5` |
| `fisher_callhome_spanish` | `s5` |
| `fisher_english` | `s5` |
| `fisher_swbd` | `s5` |
| `formosa` | `s5` |
| `gale_arabic` | `s5`, `s5b`, `s5c`, `s5d` |
| `gale_mandarin` | `s5` |
| `gigaspeech` | `s5` |
| `gop_speechocean762` | `s5` |
| `gp` | `s1`, `s5` |
| `heroico` | `s5` |
| `hi_mia` | `v1`, `w1` |
| `hkust` | `s5` |
| `hub4_english` | `s5` |
| `hub4_spanish` | `s5` |
| `iam` | `v1`, `v2` |
| `iban` | `s5` |
| `icsi` | `s5` |
| `ifnenit` | `v1` |
| `libri_css` | `s5_css`, `s5_mono` |
| `librispeech` | `s5` |
| `lre` | `v1` |
| `lre07` | `v1`, `v2` |
| `madcat_ar` | `v1` |
| `madcat_zh` | `v1` |
| `malach` | `s5` |
| `mandarin_bn_bc` | `s5` |
| `material` | `s5` |
| `mgb2_arabic` | `s5` |
| `mgb5` | `s5` |
| `mini_librispeech` | `s5` |
| `mobvoi` | `v1` |
| `mobvoihotwords` | `v1` |
| `multi_cn` | `s5` |
| `multi_en` | `s5` |
| `nsc` | `s5` |
| `opensat20` | `s5` |
| `ptb` | `s5` |
| `reverb` | `s5` |
| `rimes` | `v1` |
| `rm` | `s5` |
| `sad_rats` | `s5` |
| `sitw` | `v1`, `v2` |
| `snips` | `v1` |
| `spanish_dimex100` | `s5` |
| `spgispeech` | `s5` |
| `sprakbanken` | `s5` |
| `sprakbanken_swe` | `s5` |
| `sre08` | `v1` |
| `sre10` | `v1`, `v2` |
| `sre16` | `v1`, `v2` |
| `svhn` | `v1` |
| `swahili` | `s5` |
| `swbd` | `s5`, `s5b`, `s5c` |
| `tedlium` | `s5`, `s5_r2`, `s5_r2_wsj`, `s5_r3` |
| `thchs30` | `s5` |
| `tidigits` | `s5` |
| `timit` | `s5` |
| `tunisian_msa` | `s5` |
| `uw3` | `v1` |
| `voxceleb` | `v1`, `v2` |
| `voxforge` | `gst_demo`, `online_demo`, `s5` |
| `vystadial_cz` | `online_demo`, `s5`, `s5b` |
| `vystadial_en` | `online_demo`, `s5` |
| `wenetspeech` | `s5` |
| `wsj` | `s5` |
| `xbmu_amdo31` | `s5` |
| `yesno` | `s5` |
| `yomdle_fa` | `v1` |
| `yomdle_korean` | `v1` |
| `yomdle_russian` | `v1` |
| `yomdle_tamil` | `v1` |
| `yomdle_zh` | `v1` |
| `zeroth_korean` | `s5` |
