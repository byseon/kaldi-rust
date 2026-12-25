# kaldi-rust

[![PyPI release](https://img.shields.io/pypi/v/kaldi-rust?include_prereleases)](https://pypi.org/project/kaldi-rust/)
[![Linux wheel CI](https://github.com/byseon/kaldi-rust/actions/workflows/build-linux-wheel.yml/badge.svg?branch=main)](https://github.com/byseon/kaldi-rust/actions/workflows/build-linux-wheel.yml)
[![PyPI publish workflow](https://github.com/byseon/kaldi-rust/actions/workflows/publish-pypi.yml/badge.svg?branch=main)](https://github.com/byseon/kaldi-rust/actions/workflows/publish-pypi.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/byseon/kaldi-rust/blob/main/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byseon/kaldi-rust/blob/main/egs/colab/word_alignment.ipynb)

Use kaldi-rust from Python or the command line to align speech with a transcript, train Kaldi acoustic models, and decode recordings.

[Changelog](https://github.com/byseon/kaldi-rust/blob/main/CHANGELOG.md) · [Serving an Aligner](https://github.com/byseon/kaldi-rust/blob/main/docs/deployment.md) · [Performance and reproduction](https://github.com/byseon/kaldi-rust/blob/main/docs/performance.md)

On an M4 Pro, compact alignment reduced median latency from 192 to 137 ms and process peak memory from 1,601 to 614 MiB for a 30.6-second repeated English clip. The [benchmark](https://github.com/byseon/kaldi-rust/blob/main/docs/performance.md) compares a9 and a10 with one acoustic thread.

[![Praat waveform for “Where is my brother now?” with word and phone boundaries.](docs/images/praat.png)](docs/images/praat.png)

The yellow box marks *brother* (1.12–1.42 s). Listen to the full recording, then [play just the word *brother* in Colab](https://colab.research.google.com/github/byseon/kaldi-rust/blob/main/egs/colab/word_alignment.ipynb).

<a name="한국어-사용-안내"></a>

<details>
<summary><strong>한국어 사용 안내</strong> · 설치, 음성 정렬, CPU·GPU 학습 예제 펼치기</summary>

“Where is my brother now?”를 듣고 *brother*가 어디서 시작하는지 짐작해 보세요. Colab에서 실행하면 파형 위에 다섯 단어의 경계가 표시됩니다. 단어 하나를 골라 다시 듣거나 Praat용 TextGrid를 내려받을 수 있습니다. [Colab에서 단어 정렬 예제 열기](https://colab.research.google.com/github/byseon/kaldi-rust/blob/main/egs/colab/word_alignment.ipynb)

[버전별 변경 이력](https://github.com/byseon/kaldi-rust/blob/main/CHANGELOG.md) · [서버 배포 가이드](https://github.com/byseon/kaldi-rust/blob/main/docs/deployment.md) · [성능 측정과 재현 방법](https://github.com/byseon/kaldi-rust/blob/main/docs/performance.md)

### MFA 설치

Apple Silicon Mac(macOS 26 이상)과 Linux x86_64(glibc 2.28 이상)에서 CPython 3.11~3.13을 지원합니다. 저장소 밖에 새 프로젝트를 만드세요.

```sh
mkdir mfa-demo
cd mfa-demo
uv init --python '>=3.11,<3.14'
uv add 'kaldi-rust[mfa]==0.1.0a10'
uv run mfa version
```

`uv run mfa version`은 `3.4.4`를 표시합니다. `uv add`는 의존성을 `pyproject.toml`에 등록하고 `uv.lock`을 작성한 뒤 설치까지 마칩니다. 프로젝트를 공유할 때는 이 두 파일과 `.python-version`을 함께 커밋하세요. 프로젝트를 받은 사람은 같은 플랫폼에서 `uv sync`로 잠금 파일에 기록된 버전을 설치할 수 있습니다.

음성과 전사, 발음 사전, 음향 모델을 준비한 뒤 같은 디렉터리에서 실행하세요.

```sh
uv run rust-mfa align corpus english.dict english_us_arpa.zip grids --num_jobs 1 --single_speaker
```

Rust가 발음 그래프를 만들고 정렬하면 MFA가 단어와 음소의 시간 구간을 TextGrid에 기록합니다. [녹음·전사 준비부터 TextGrid 출력까지](#align-speech-with-montreal-forced-aligner)

공식 MFA는 `mfa align`, Rust 정렬은 `rust-mfa align`으로 실행합니다. [배포 파일 안의 고지 위치와 원문](https://github.com/byseon/kaldi-rust/blob/main/docs/licensing.md#notices-in-the-published-macos-mfa-wheel)

### 녹음 한 개를 언어 태그로 정렬하기

위에서 만든 `mfa-demo` 프로젝트 디렉터리에서 실행하세요. 다음 명령은 예제에 쓰는 세 언어의 모델과 한국어 G2P를 설치합니다.

```sh
for model in korean_mfa english_us_arpa french_mfa; do
  uv run mfa model download acoustic "$model"
  uv run mfa model download dictionary "$model"
done
uv run mfa model download g2p korean_mfa
```

녹음 내용을 UTF-8 텍스트로 적고, **언어가 바뀌는 곳에만** 태그를 붙입니다. 아래는 `recording.wav`에 “안녕 hello bonjour”가 들어 있는 경우입니다. 두 번째 명령에서 출력 확장자를 `.json`으로 바꾸면 같은 방식으로 정렬한 시간을 프로그램에서 읽을 수 있습니다.

```sh
printf '%s\n' '[ko] 안녕 [en] hello [fr] bonjour' > transcript.txt
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid
```

- **모델 선택**. `[ko]`는 `korean_mfa`, `[en]`은 `english_us_arpa`, `[fr]`은 `french_mfa`를 선택합니다. 태그는 대소문자를 구분하며 줄이 바뀌어도 다음 태그까지 유지됩니다. `[english_mfa]`처럼 설치된 모델 ID를 직접 써도 됩니다. 함께 쓰는 음향 모델은 이 디코더가 읽을 수 있는 GMM-HMM이어야 하고 프레임 간격이 맞아야 합니다. [모델 호환 조건](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#multilingual-alignment)
- **단어 구분**. 일본어·중국어 등은 사전에서 찾을 단위로 띄어 씁니다. `[en]meeting[ko]을`처럼 한 어절의 접미사 앞에서도 모델을 바꿀 수 있습니다. 조사처럼 분리한 단위도 해당 언어의 사전에 있거나 발음을 직접 지정해야 합니다.
- **경로 지정**. 한 언어만 다른 모델로 처리하려면 명령 끝에 `--model en=/path/to/model.zip --dict en=/path/to/lexicon.dict`를 붙입니다. 사전만 바꿀 때는 `--dict`만 써도 됩니다. 명시한 사전, 모델 옆의 같은 이름인 `.dict`, MFA 저장소의 사전 순서로 찾습니다. `--model`을 하나만 명시하면 단일 언어 전사는 태그를 생략할 수 있습니다.
- **사전에 없는 단어**. 한국어는 `uv run mfa model download g2p korean_mfa`로 G2P 모델을 한 번 설치합니다. 정렬기가 태그별 미등록 어절의 최상위 발음을 자동 생성합니다. 같은 태그에서 반복되는 어절은 배치 전체에서 한 번만 생성하며, 결과는 메모리에서 재사용합니다. 사전에 있는 단어는 기존 발음과 가중치를 사용합니다. 다른 호환 모델은 `--g2p ko=/path/to/model.zip`로 지정합니다. [한국어 G2P 실행 예시](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#generate-missing-korean-pronunciations)
- **언어 전환 경계**. 태그 정렬기는 각 언어에 음향 가중치 `0.1`을 쓰고 영어 프레임당 보정값은 `0.0`으로 둡니다. 서로 다른 언어의 모음이 이어질 때는 Praat에서 경계를 확인하세요. HiKE의 ‘서사 and’는 ‘서사’의 발음 후보를 바꿔도 경계가 2.49초였습니다. [HiKE 발음·경계 비교](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#hike-pronunciation-and-boundary-comparison)
- **단어별 발음 직접 지정**. 입력을 단어별 JSON 배열로 바꾸고 해당 단어에 모델의 음소 기호로 `pronunciations`를 지정합니다. 그 언어의 모든 단어에 발음을 넣었다면 해당 언어의 사전을 생략할 수 있습니다.

예를 들어 아래 전사를 `words.json`으로 저장한 뒤 `uv run rust-mfa multilingual recording.wav words.json result.json`을 실행합니다. 이 예제의 녹음 내용은 “안녕 hello”입니다.

```json
[
  {"lang":"ko","word":"안녕","pronunciations":["ɐ n ɲ ʌ ŋ"]},
  {"lang":"en","word":"hello"}
]
```

**Praat에서 확인하려면** WAV와 TextGrid를 열고 두 객체를 함께 선택한 뒤 **View & Edit**를 누릅니다. `words`는 단어, `phones`는 음소, `language`는 각 단어에 적용한 언어입니다. 무음은 빈 구간으로 보입니다. JSON에서는 `words[].phones`에 음소별 시간이, `silence`에 무음 구간이 들어갑니다. `start`와 `end`는 녹음 시작부터의 초 단위 시간이고, 프레임 범위는 `start_frame` 이상 `end_frame` 미만입니다.

`--ipa`를 추가하면 Praat의 `phones_ipa` 티어에서 영어·프랑스어·스페인어·이탈리아어·중국어(보통화)·한국어·일본어 음소를 IPA로 볼 수 있습니다. 이탈리아어는 VoxCommunis 모델과 사전을 직접 지정합니다. 이탈리아어와 나머지 여섯 언어를 한 녹음에 함께 쓸 수 있습니다. 단어 사이에 긴 휴지가 있는 녹음에는 `--detect-quiet-pauses`를 추가할 수 있습니다. 예를 들어 영어 모음 `AH0`은 `ə`, `AH1`은 `ˈʌ`로 표시됩니다. JSON에서는 음소마다 원래 기호 `phone`과 표시용 `ipa`를 함께 읽을 수 있습니다. [지원하는 모델과 표기 규칙](docs/mfa.md#optional-ipa-display)

```sh
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid --ipa
uv run rust-mfa multilingual recording.wav transcript.txt result.json \
  --g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2 --ipa
```

### 여러 녹음을 배치로 정렬하기

`recordings.jsonl`에 **한 줄당 녹음 하나**를 적습니다. 각 줄에는 `audio`와 고유한 `output` 경로가 필요합니다. 전사는 `text`에 바로 적거나 `transcript`로 외부 텍스트·JSON 파일을 지정합니다. 두 필드 중 하나만 사용합니다. 상대 경로의 기준은 JSONL 파일이 있는 디렉터리입니다.

```jsonl
{"audio":"clips/01.wav","text":"[ko] 안녕 [en] hello","output":"grids/01.TextGrid"}
{"audio":"clips/02.wav","transcript":"clips/02.txt","output":"timings/02.json"}
```

```sh
uv run rust-mfa multilingual --batch recordings.jsonl
```

전체 전사에서 언어 태그와 필요한 단어를 먼저 모읍니다. 서로 다른 음향 모델은 각각 한 번만 열고, 각 사전도 배치에 필요한 단어를 찾기 위해 한 번만 읽습니다. 이후 녹음을 순서대로 처리하고 각 녹음에 등장하는 언어에 대해서만 음향 특징을 계산합니다. `--model`과 `--dict`는 배치 전체에 적용됩니다. 목록이나 모델 설정 오류는 정렬을 시작하기 전에 보고될 수 있습니다. 개별 녹음 정렬 중 오류가 나면 그 지점에서 멈추며 이미 저장한 결과는 남습니다.

### 독립 Kaldi 도구 설치와 CPU·GPU 학습

0.1.0a10 기본 wheel은 Apple Silicon Mac(macOS 11 이상)과 x86_64 Linux(glibc 2.28 이상)에서 CPython 3.10 이상을 지원합니다. uv가 PyPI에서 환경에 맞는 wheel을 설치하므로 Rust 컴파일러나 소스 코드는 필요하지 않습니다. [PyPI 패키지](https://pypi.org/project/kaldi-rust/)

```sh
uv venv --python 3.12 .venv-kaldi
source .venv-kaldi/bin/activate
uv pip install kaldi-rust
compute-mfcc-feats --help
kaldi-rust-train-chain --help
```

Linux에서 NVIDIA GPU를 쓰려면 드라이버가 설치된 환경에서 다음 명령으로 PyTorch를 설치하고 GPU 이름을 확인하세요.

```sh
uv pip install --torch-backend=auto 'kaldi-rust[torch]'
python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

Apple Silicon에서는 기본 설치로 Metal(wgpu)을 쓸 수 있습니다. PyTorch MPS를 쓰려면 같은 환경에서 `uv pip install 'kaldi-rust[torch]'`를 실행하세요.

특징과 모노폰 정렬을 준비한 mini LibriSpeech `s5` 디렉터리로 짧은 CUDA 학습을 실행합니다.

```sh
kaldi-rust-train-chain /path/to/s5 exp/chain-cuda \
  --gpu-backend torch --torch-device cuda --limit 8 --epochs 2
```

0.1.0a5는 Google Colab의 NVIDIA Tesla T4에서 두 에포크 동안 총 17,350프레임을 처리하고 저장된 모델을 다시 불러왔습니다. [CUDA 검증 결과와 설치 조건](#linux-with-nvidia-cuda) · [CPU와 Metal 학습 명령](#training-commands)

</details>

## Installation

Prebuilt core wheels support standard CPython 3.10+ on Apple Silicon (macOS 11+) and x86_64 Linux (glibc 2.28+). Run the command for your task in an active virtual environment.

| Task | Platform | Install |
| --- | --- | --- |
| Kaldi tools and CPU training | Apple Silicon or Linux x86_64 | `uv pip install kaldi-rust` |
| Basic chain TDNN on Metal (wgpu) | Apple Silicon | `uv pip install kaldi-rust` |
| Basic chain TDNN on CUDA (PyTorch) | Linux x86_64 with an NVIDIA driver | `uv pip install --torch-backend=auto 'kaldi-rust[torch]'` |
| Corpus alignment with official MFA 3.4.4 | CPython 3.11–3.13 on Apple Silicon macOS 26+ or Linux x86_64 (glibc 2.28+) | `uv pip install 'kaldi-rust[mfa]'` |

## Contents

- **Align speech** · [First recording to TextGrid](#align-speech-with-montreal-forced-aligner) · [Language tags](#align-a-recording-with-language-tags) · [JSONL batches](#batch-alignment)
- **Train and decode** · [Standalone tools](#install-the-standalone-kaldi-tools) · [CPU and GPU training](#train-a-chain-tdnn-on-cpu-or-gpu) · [Six-layer CPU recipe](#train-and-decode-mini-librispeech-on-cpu)
- **Reference** · [Supported workflows](#supported-workflows) · [Compatibility milestones](#compatibility-milestones) · [Related implementations](#related-implementations) · [Recognition experiments](#speech-recognition-experiments) · [License](#license)

## Align speech with Montreal Forced Aligner

Align “Where is my brother now?” with a pretrained English GMM and export word and phone boundaries as a Praat TextGrid. To hear the recording, see all five words on the waveform, and play *brother* on its own, [open the Colab example](https://colab.research.google.com/github/byseon/kaldi-rust/blob/main/egs/colab/word_alignment.ipynb).

MFA reads the corpus and exports the TextGrid. kaldi-rust compiles the transcript graph and aligns it against acoustic scores. The following four steps run the example locally.

### 1. Install the wheel and MFA

The MFA extra targets **CPython 3.11–3.13 on Apple Silicon macOS 26+ or Linux x86_64 with glibc 2.28+**. Create a new project outside the kaldi-rust checkout. uv can fetch the requested Python version. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
mkdir mfa-demo
cd mfa-demo
uv init --python '>=3.11,<3.14'
uv add 'kaldi-rust[mfa]==0.1.0a10'
uv run mfa version
```

`uv run mfa version` prints `3.4.4`. The extra installs official MFA, Kalpy and their dependencies. Use `mfa align` for upstream alignment. `uv run rust-mfa align` uses the Rust aligner. [Runtime details](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#runtime)

`uv add` records the dependency in `pyproject.toml`, writes `uv.lock`, and installs it in the project environment. When you share this project, include both files and `.python-version`. On another supported computer, run `uv sync` in the project directory to install the locked versions. [uv project guide](https://docs.astral.sh/uv/guides/projects/)

### 2. Prepare a recording and transcript

Run the remaining steps from the `mfa-demo` project directory. These commands download the Mini LibriSpeech development archive (126 MB), extract one 2.04-second recording, and write its transcript. [Mini LibriSpeech on OpenSLR](https://www.openslr.org/31/)

```sh
mkdir -p corpus/1272
clip=1272-135031-0012
curl -fL -o dev-clean-2.tar.gz https://www.openslr.org/resources/31/dev-clean-2.tar.gz
tar -xOf dev-clean-2.tar.gz "LibriSpeech/dev-clean-2/1272/135031/$clip.flac" > "corpus/1272/$clip.flac"
printf '%s\n' 'where is my brother now' > "corpus/1272/$clip.lab"
```

For your own recordings, put each speaker in a subdirectory of `corpus/`. Pair each WAV or FLAC file with a plain-text transcript of what was said, for example `corpus/alex/greeting.wav` and `corpus/alex/greeting.lab`.

### 3. Get the acoustic model and dictionary

Download MFA's English (US) ARPA v3.0.0 acoustic model. Leave the ZIP intact. The dictionary below covers all five words and includes alternative pronunciations for “is” and “where”. Each entry uses a tab between the word and its space-separated ARPAbet phones. [Acoustic model release](https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_us_arpa-v3.0.0)

```sh
curl -fL -o english_us_arpa.zip \
  https://github.com/MontrealCorpusTools/mfa-models/releases/download/acoustic-english_us_arpa-v3.0.0/english_us_arpa.zip

printf '%b\n' \
  'brother\tB R AH1 DH ER0' \
  'is\tIH0 Z' 'is\tIH1 Z' \
  'my\tM AY1' \
  'now\tN AW1' \
  'where\tHH W EH1 R' 'where\tW EH1 R' > english.dict
```

For a different transcript, supply pronunciations for its words using the acoustic model's phone set. For another language, use a dictionary and acoustic model for that language.

### 4. Run alignment and read the TextGrid

Pass the corpus directory, pronunciation dictionary, acoustic model ZIP, and output directory in that order. The Rust corpus command uses GMM scoring by default.

```sh
uv run rust-mfa align corpus english.dict english_us_arpa.zip grids --num_jobs 1 --single_speaker
```

Open the exported `.TextGrid` alongside the recording in Praat to inspect the `words` and `phones` tiers, or print the word intervals in seconds with the installed Python environment.

```sh
uv run python - <<'PYTHON'
from pathlib import Path
from praatio import textgrid

path = Path("grids/1272/1272-135031-0012.TextGrid")
grid = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
print(path)
for start, end, word in grid.getTier("words").entries:
    print(f"{start:.2f}  {end:.2f}  {word}")
PYTHON
```

The script prints the TextGrid path followed by the start time, end time, and word for each interval.

```text
grids/1272/1272-135031-0012.TextGrid
0.52  0.86  where
0.86  1.01  is
1.01  1.12  my
1.12  1.42  brother
1.42  1.89  now
```

For multiple speakers, keep the per-speaker directories and omit `--single_speaker`. To align with the project's basic chain TDNN, add `--chain-model /path/to/final.raw` and supply the MFA archive with the transition model, tree and phone IDs used to train that network. The MFA guide also covers model export and the single-recording command. [MFA guide](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md)

### Align a recording with language tags

Run these commands from the same uv project. The platform wheel provides the alignment commands and the upstream model manager.

Next, download one acoustic model and matching dictionary for each language in your recordings. For Korean, US English and French, run the following once. Subsequent alignments use the local MFA store.

```sh
for model in korean_mfa english_us_arpa french_mfa; do
  uv run mfa model download acoustic "$model"
  uv run mfa model download dictionary "$model"
done
```

Write the words in the order they are spoken. Each tag applies until the next one and can touch a word, as in `[en]meeting[ko]을`.

```sh
printf '%s\n' '[ko] 안녕 [en] hello [fr] bonjour' > transcript.txt
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid
```

Tags are case-sensitive. `[ko]`, `[en]` and `[fr]` select the three installed models above. A tag can also be an exact model ID such as `[english_mfa]`. Separate the words as they appear in the dictionary, including for scripts without spaces. If you supply a single `--model`, plain untagged text also works.

To override one language, append `--model en=/path/to/model.zip --dict en=/path/to/lexicon.dict`. Other tags still use the installed models. You can override just the dictionary. Lookup uses the explicit dictionary first, then a same-basename `.dict` beside the model, then the installed dictionary for that model.

By default, missing words use MFA G2P: install the matching model once (for example, `uv run mfa model download g2p korean_mfa`). In this default MFA mode, the aligner automatically generates the top pronunciation for each distinct missing word per tag and reuses it throughout the batch in memory, while known words keep their dictionary pronunciations and weights. Use `--g2p ko=/path/to/model.zip` for a compatible custom MFA G2P model. [Worked Korean G2P example](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#generate-missing-korean-pronunciations)

For per-tag G2P overrides, pass one or more comma-separated bindings (for example, `--g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2`, or `--g2p-engine espeak-ng,ko=g2pk2` to combine a global default with exceptions; repeating `--g2p-engine` also works). `--g2p-engine ko=g2pk2` runs g2pK2 on whole contiguous Korean spans, including known words. With the optional `g2p-english` extra, `--g2p-engine en=g2p_en` generates stressed ARPAbet for every English word without an explicit pronunciation (`english_us_arpa` acoustic model). Unconfigured tags still use the dictionary first, then fall back to MFA G2P for missing words. [Per-language G2P engines](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#per-language-g2p-engines)

The tagged aligner uses acoustic scale `0.1` for both languages and an English per-frame offset of `0.0`. If two vowels meet at a language switch, inspect the boundary in Praat. In the HiKE check, changing the pronunciation of *서사* left its boundary with *and* at 2.49 s. [HiKE pronunciation and boundary comparison](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#hike-pronunciation-and-boundary-comparison)

To set a pronunciation explicitly, save a per-word array as `words.json` and pass it in place of `transcript.txt`. The example uses Korean MFA symbols for the first word. The English word uses its dictionary entry.

```json
[
  {"lang":"ko","word":"안녕","pronunciations":["ɐ n ɲ ʌ ŋ"]},
  {"lang":"en","word":"hello"}
]
```

For Praat, open the recording and `result.TextGrid`, select both objects and choose **View & Edit**. The three tiers are `words`, `phones` and `language`. For machine-readable timestamps, name the output `result.json`. Each word has a language, start and end in seconds, half-open frame offsets and nested phone intervals. Pauses are listed under `silence`. For word and phone pronunciation scores, choose CSV or TSV output, or add `--score-candidates` to JSON or TextGrid output. [Score export examples](docs/mfa.md#export-the-same-scores-to-a-table-or-praat) [Multilingual alignment and model compatibility](https://github.com/byseon/kaldi-rust/blob/main/docs/mfa.md#multilingual-alignment)

Pass `--ipa` to view English, French, Spanish, Italian, Mandarin Chinese, Korean and Japanese phone intervals in Praat. Italian uses an explicit VoxCommunis model and dictionary. The Italian model can share a recording with the other six languages. For recordings with long quiet gaps, add `--detect-quiet-pauses`. The `phones_ipa` tier uses the same boundaries as `phones`. For example, English `AH0` is displayed as `ə` and `AH1` as `ˈʌ`. JSON includes both `phone` and `ipa` for each interval. [Supported inventories and display conventions](docs/mfa.md#optional-ipa-display)

```sh
uv run rust-mfa multilingual recording.wav transcript.txt result.TextGrid --ipa
uv run rust-mfa multilingual recording.wav transcript.txt result.json \
  --g2p-engine fr=espeak-ng,es=epitran,ko=g2pk2 --ipa
```

#### Batch alignment

To align a reading prompt and an ASR hypothesis independently on the same WAV, see [paired transcript alignment](docs/transcript-alignment.md). For a target-only error detector and its English and Korean evaluation, see the [blind scoring recipe](egs/gop_speechocean762/BLIND.md).

Save the following as `recordings.jsonl`, with one JSON object per recording and a distinct output path on each line. Use UTF-8. Use `text` for inline tagged words or `transcript` for a tagged text or per-word JSON file. Paths in the manifest are relative to its directory.

```jsonl
{"audio":"clips/01.wav","text":"[ko] 안녕 [en] hello","output":"grids/01.TextGrid"}
{"audio":"clips/02.wav","transcript":"clips/02.txt","output":"timings/02.json"}
```

```sh
uv run rust-mfa multilingual --batch recordings.jsonl
```

The command reads the transcripts first, loads each distinct acoustic model once, and scans each needed dictionary once for the batch vocabulary. It processes recordings sequentially and computes features only for the language tags in each recording. Models stay in memory until the batch finishes. Each completed output is written separately. If alignment fails on a recording, processing stops and the files already written remain available. Manifest and resource errors can be reported before any recording is processed. The same `--model` and `--dict` overrides apply to the whole batch.

## Install the standalone Kaldi tools

Install the prebuilt wheel from PyPI on Apple Silicon (macOS 11+) or x86_64 Linux (glibc 2.28+). The 0.1.0a10 core wheels support CPython 3.10 or newer. Run these commands in any directory. [PyPI package](https://pypi.org/project/kaldi-rust/)

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install kaldi-rust
compute-mfcc-feats --help
```

To make the commands available across projects, use uv's isolated tool environment.

```sh
uv tool install --python 3.12 kaldi-rust
kaldi-rust-train-chain --help
```

To rebuild from source, install a Rust toolchain and run `uv build --wheel`. The wheel contains the Rust extension and Kaldi-style executable entry points. A matching prebuilt wheel installs with uv or pip without a compiler, a Kaldi installation or Conda. The checked-in wheels target CPython 3.10 and newer.

## Train a chain TDNN on CPU or GPU

### Apple Silicon macOS

On **Apple Silicon macOS**, the [GPU-enabled wheel](https://pypi.org/project/kaldi-rust/#files) includes native Metal training through wgpu. Install it from PyPI in a Python environment and check that the trainer lists `--gpu-backend`.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install kaldi-rust
kaldi-rust-train-chain --help
```

To train with PyTorch MPS in the same environment, install the wheel's optional `torch` extra.

```sh
uv pip install 'kaldi-rust[torch]'
```

The GPU training measurements below used build 1 of version 0.1.0a5.

### Linux with NVIDIA CUDA

Use the [Linux x86_64 wheel](https://pypi.org/project/kaldi-rust/#files) on a glibc-based distribution (glibc 2.28 or newer). The wheel contains the compiled Rust extension. PyTorch supplies the CUDA runtime for training. Start on the GPU machine with a working NVIDIA driver and a recent version of uv. Create an environment and let uv select PyTorch for the installed driver. [uv and PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

```sh
nvidia-smi
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --only-binary :all: --torch-backend=auto 'kaldi-rust[torch]'
python -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"; print(torch.cuda.get_device_name(0), torch.version.cuda)'
```

With features and monophone alignments in a prepared mini LibriSpeech `s5` directory, run a short training job.

```sh
kaldi-rust-train-chain /path/to/s5 exp/chain-cuda \
  --gpu-backend torch --torch-device cuda --limit 8 --epochs 2
```

The command requires a CUDA device and prints its name. A successful run writes `exp/chain-cuda/final.raw` and records the device in `exp/chain-cuda/result.json`. If the device check fails, confirm the driver can see the GPU and select a compatible CUDA build of PyTorch. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

**Verified on Google Colab.** In a fresh CPython 3.13 environment on an NVIDIA Tesla T4, `uv pip install --torch-backend=auto 'kaldi-rust[torch]'` installed kaldi-rust `0.1.0a5` and PyTorch `2.15.0+cu132` (CUDA 13.2). The mini LibriSpeech command processed 17,350 frames across two epochs in 5.57 seconds. After reloading `final.raw`, the LF-MMI objective per frame improved from −1.239693 to −0.924909.

### Training commands

Given a prepared mini LibriSpeech `s5` directory, choose one of these commands. Each writes its trained Kaldi model to `final.raw` in the experiment directory.

| Training device | Command |
| --- | --- |
| CPU (default) | `kaldi-rust-train-chain /path/to/s5 exp/chain-cpu` |
| Native Rust with wgpu (Metal or Vulkan) | `kaldi-rust-train-chain /path/to/s5 exp/chain-wgpu --gpu-backend wgpu` |
| NVIDIA GPU with PyTorch CUDA | `kaldi-rust-train-chain /path/to/s5 exp/chain-cuda --gpu-backend torch --torch-device cuda` |
| Apple GPU with PyTorch MPS | `kaldi-rust-train-chain /path/to/s5 exp/chain-mps --gpu-backend torch --torch-device mps` |

The basic TDNN trainer sends forward and backward matrix multiplications to the selected GPU. The LF-MMI graph calculation runs on CPU. Check the training log or the `device` field in `result.json` to see which device ran. An explicit backend requires a usable GPU. Add `--use-gpu=optional` to allow a CPU fallback when the device is unavailable. Native Metal and PyTorch MPS were exercised on an Apple M4 Pro. [GPU training results](https://github.com/byseon/kaldi-rust/blob/main/egs/mini_librispeech/chain/README.md#selecting-a-device)

The shell recipe accepts the same training options. For an existing mini LibriSpeech `s5` experiment with features and monophone alignments, run it from the checkout.

```sh
. .venv/bin/activate
./egs/mini_librispeech/chain/run.sh /path/to/s5 exp/chain_tdnn
```

From a pinned upstream source checkout and a download cache, the full driver prepares the data and alignments with the Rust wheel and then trains the network.

```sh
./egs/mini_librispeech/run.sh /path/to/kaldi-source /path/to/corpus /path/to/new-experiment
```

The default recipe trained on 500 real utterances over two epochs. The frame-averaged LF-MMI increased from −1.402817 to −0.588534 after reloading the Kaldi-readable raw network. The [chain guide](https://github.com/byseon/kaldi-rust/blob/main/egs/mini_librispeech/chain/README.md) covers settings, supported example formats and a short eight-recording run. The [benchmark](https://github.com/byseon/kaldi-rust/blob/main/docs/mini-librispeech.md) distinguishes this basic architecture from upstream stage 9.

## Train and decode mini LibriSpeech on CPU

The chain2 recipe trains a six-layer TDNN on `train-clean-5` with 40-dimensional MFCCs, online speaker i-vectors, LF-MMI and auxiliary cross-entropy. It decodes `dev-clean-2` with a Rust-built word graph. Reference transcripts are used to check coverage and to score the decoder output. The recipe reports one-best WER and two language-model scoring grids.

The Rust-trained model scored **17.56% WER** on the direct output, **17.55%** on the `tgsmall` grid and **12.59%** after `tglarge` rescoring across all 1,089 development recordings (20,138 reference words). [Results and settings](https://github.com/byseon/kaldi-rust/blob/main/docs/mini-librispeech.md#six-layer-cpu-training)

From the kaldi-rust checkout with its wheel installed, run the following with the pinned Kaldi source scripts, a download directory and a new work directory. [Prerequisites and restart instructions](https://github.com/byseon/kaldi-rust/blob/main/egs/mini_librispeech/chain2/README.md)

```sh
./egs/mini_librispeech/chain2/run.sh /path/to/kaldi-source /path/to/corpus /path/to/chain2-work
```

## Supported workflows

The wheel has run the original mini-LibriSpeech recipe through monophone, delta-triphone, LDA+MLLT and speaker-adaptive GMM training on CPU. Monophone, triphone and LDA+MLLT alignments each cover all 1,519 training utterances. The Rust graph tools compile a pronunciation lexicon and ARPA trigram into a word-search HCLG for the wheel's trained models. The acceptance runner guards the Kaldi command names so an installed C++ executable cannot silently supply a missing Rust command. See the [CPU results and reproduction commands](https://github.com/byseon/kaldi-rust/blob/main/docs/mini-librispeech.md).

| Function | Implemented surface |
| --- | --- |
| Feature extraction and storage | MFCCs, compressed and uncompressed binary feature archives, SCP offsets, per-speaker CMVN, normalization and delta features. |
| Language models and graphs | ARPA backoff grammars, constant ARPA compilation, lexicon disambiguation, transcript-to-HMM training graph compilation, HCLG word-search graph construction and FST stochasticity checks. |
| Chain TDNN training | LF-MMI numerator and denominator forward–backward, phone n-gram estimation, denominator and normalization FSTs, frame and minibatch training, and online natural-gradient training for the six-layer mini LibriSpeech TDNN with an auxiliary cross-entropy head. |
| Acoustic model training | Monophone initialization, phonetic clustering and decision trees, Gaussian mixture splitting, transition and acoustic re-estimation, context-dependent alignment conversion, spliced features, LDA, MLLT and fMLLR. |
| Alignment and recognition | Transcript-constrained Viterbi alignment, word and phone CTM intervals, GMM word recognition using the graph’s pronunciation lexicon and language model, word lattices, language-model rescoring and word-error scoring. |

The [command inventory](https://github.com/byseon/kaldi-rust/blob/main/docs/kaldi-commands.md) tracks individual Kaldi programs, and the [recipe catalog](https://github.com/byseon/kaldi-rust/blob/main/docs/recipes.md) lists tested upstream workflows. The original YesNo driver also trained and decoded with the wheel on 8 kHz audio. The catalog includes the exact split, scoring and invoked commands. [YesNo and other upstream drivers](https://github.com/byseon/kaldi-rust/blob/main/docs/recipes.md)

The wheel built from this revision provides 152 of the 519 inventoried Kaldi command names. Other nnet3 architectures, chain recipes and online recognition workflows still need implementation and testing. The native CPU reference and wheel results are reported separately in the [benchmark](https://github.com/byseon/kaldi-rust/blob/main/docs/mini-librispeech.md).

With a prepared static lexicon and grammar, the Python API builds the word-search graph in memory. Its inputs and output use Kaldi and OpenFst binary formats.

```python
from pathlib import Path
from kaldi_rust import build_hclg

lang = Path("data/lang_test_tgsmall")
model = Path("exp/tri1")
graph = build_hclg(
    (lang / "L_disambig.fst").read_bytes(),
    (lang / "G.fst").read_bytes(),
    (model / "tree").read_bytes(),
    (model / "final.mdl").read_bytes(),
    list(map(int, (lang / "phones/disambig.int").read_text().split())),
)
Path("HCLG.fst").write_bytes(graph)
```

With a fixed English triphone GMM, the Rust-built graph matched the 486,109,477-byte C++ graph byte for byte. Starting from the audio, both recognizers independently produced identical word sequences and word and phone timestamps for all 8,423 LibriSpeech recordings tested. Of these, the 2,864 dev-other recordings were held aside until the wheel and graphs were fixed. [Waveform comparison and full counts](https://github.com/byseon/kaldi-rust/blob/main/docs/mini-librispeech.md#compare-both-recognizers-from-raw-audio)

The Linux CI job summary reports Python line coverage for the installed wheel. [Test results and coverage](https://github.com/byseon/kaldi-rust/actions/workflows/build-linux-wheel.yml?query=branch%3Amain)

## Compatibility milestones

The initial upstream reference is [Kaldi at e02e35f](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56). Compatibility is measured at the file, command, and workflow levels. For each command, compare accepted inputs and options, output artifacts, exit status, and numerical results against that reference.

| Area | Evidence needed |
| --- | --- |
| I/O and features | Exchange binary and text objects, keyed archives, SCP offsets, and compressed features in both directions with upstream. Compare MFCC, filterbank, CMVN, and delta outputs on fixed audio. |
| Classical training and decoding | Run a small reproducible recipe from audio and transcripts through monophone and context-dependent GMM-HMM training, speaker adaptation, graph construction, decoding, and forced alignment. Exchange acoustic models, trees, alignments, graphs, and lattices with upstream at intermediate stages. |
| Remaining toolkit | Inventory the executables and options in the pinned tree. Cover remaining model families, including additional nnet3 architectures and full upstream chain training, online and batch decoding, language modeling, speaker workflows, and CPU/GPU behavior. Record unsupported commands and numerical tolerances. |
| Python and distribution | Test wheels in clean supported environments without system Kaldi, Conda, or a compiler. Exercise MFA's actual Kalpy calls and selected ESPnet recipes. Test joint installation and representative workflows for pinned versions of both applications. |

ESPnet2 makes Kaldi optional. Joint installation and execution with ESPnet remain a separate integration target. [ESPnet installation](https://github.com/espnet/espnet/blob/master/doc/installation.md)

## Related implementations

A November 2026 search of public GitHub repositories, crates.io, and PyPI identified several projects with narrower scopes than full Kaldi compatibility.

- [utter](https://github.com/pyscape/utter) implements streaming recognition with Vosk/Kaldi models in Rust and ships Python bindings.
- [kaldi-fbank](https://github.com/ryaningli/kaldi-fbank) implements Kaldi-compatible filterbank features in Rust. [rustfst](https://github.com/garvys-org/rustfst) implements weighted finite-state transducer operations in Rust.
- [kaldi-hmm-gmm](https://github.com/csukuangfj/kaldi-hmm-gmm) exposes C++ HMM-GMM training and decoding to Python and provides a potential reference for future comparisons.

## Speech recognition experiments

The [SpeechOcean762 scoring recipe](egs/gop_speechocean762/README.md) compares the Rust `compute-gop` command with native Kaldi and evaluates posterior GOP (`kaldi_gop`) and `forward_log_score_delta_per_frame` against expert phone ratings. For training and held-out results, see [Train and compare pronunciation scorers](egs/gop_speechocean762/STAGE14.md).

The second project goal is to use the port to train and evaluate ASR on utterances that switch between Korean and English, returning word and phone intervals. Evaluate transcript recognition, phone and word boundaries on known transcripts, and the full pipeline on recognized transcripts separately. Use human-annotated boundaries for alignment accuracy and upstream Kaldi output for implementation parity.

## License

Original kaldi-rust code is licensed under Apache 2.0. Kaldi, OpenFst and other third-party contributions retain their applicable licenses and notices. The wheel includes the project license and third-party notices. [Apache 2.0 license](https://github.com/byseon/kaldi-rust/blob/main/LICENSE) · [Distribution and attributions](https://github.com/byseon/kaldi-rust/blob/main/docs/licensing.md)

MFA and Kalpy are installed from PyPI. The macOS alignment wheels include Pynini and OpenFst. [Notice locations in the published wheel](https://github.com/byseon/kaldi-rust/blob/main/docs/licensing.md#notices-in-the-published-macos-mfa-wheel)
