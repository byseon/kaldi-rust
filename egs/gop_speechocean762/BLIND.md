# Detect pronunciation errors from audio and a reading prompt

This recipe scores every aligned target phone. For a phone consuming `n` frames, its error score is `−forward_log_score / n` from the fixed MFA HMM and the first dictionary pronunciation of each known word. The Korean run uses g2pK2 on target words missing from the dictionary. A larger score means poorer fit. The score is in natural-log units per frame. Alignment and inference use the recording, prompt and fixed language resources. The evaluator reads human annotations after inference.

```mermaid
flowchart LR
    D["blind_data.py: prepare dev & test splits"] --> PM["prompts.jsonl (audio + prompt only)"]
    D --> GL["Dev & test gold labels (held out)"]
    PM --> SC["blind_score.py via kaldi-rust-mfa-runtime"]
    FX["Fixed acoustic model + first-pronunciation dictionary"] --> SC
    SC --> SS["scores.jsonl (all aligned phones + failures)"]
    SS --> EV["blind_eval.py (separate per language)"]
    GL --> EV
    EV --> TH["Tune max-F1 threshold on dev, freeze for test"]
    TH --> OUT["OUTPUT.json (metrics, frozen threshold, coverage)"]
```

## Reproduce the comparison

Use the [fresh uv environment for transcript alignment](../../docs/transcript-alignment.md), the recipe directory from this checkout, and the English and Korean MFA acoustic models and dictionaries. Set `recipe`, `work`, `EN_CORPUS`, `EN_MODEL`, `EN_DICT`, `KO_MODEL` and `KO_DICT` to absolute paths.

```sh
uv run python "$recipe/blind_data.py" english "$EN_CORPUS" "$work/en" --per-speaker 1
```

For Korean, first prepare the six local [M3.4 probe directories](STAGE14.md#run-the-korean-probe-locally). Pass each validation label ZIP and its corresponding probe directory, in the same order, on every run. The manifests and per-recording predictions contain private corpus identifiers and paths.

```sh
uv run python "$recipe/blind_data.py" korean "$work/ko" --dictionary "$KO_DICT" \
  --group "$LABELS1" "$PROBE1" --group "$LABELS2" "$PROBE2" \
  --group "$LABELS3" "$PROBE3" --group "$LABELS4" "$PROBE4" \
  --group "$LABELS5" "$PROBE5" --group "$LABELS6" "$PROBE6"
```

Score all prompts, then calibrate and evaluate each language separately.

```sh
for lang in en ko; do
  set --
  model="$EN_MODEL"
  dictionary="$EN_DICT"
  if [ "$lang" = ko ]; then model="$KO_MODEL"; dictionary="$KO_DICT"; set -- --g2p-engine ko=g2pk2; fi
  data="$work/$lang"
  for split in dev test; do
    uv run kaldi-rust-mfa-runtime -- python "$recipe/blind_score.py" \
      "$data/$split.prompts.jsonl" "$data/$split.scores.jsonl" \
      --model "$lang=$model" --dict "$lang=$dictionary" "$@"
  done
  uv run python "$recipe/blind_eval.py" \
    "$data/dev.scores.jsonl" "$data/dev.gold.jsonl" \
    "$data/test.scores.jsonl" "$data/test.gold.jsonl" "$data/report.json"
done
```

The threshold maximizes development-set F1 for each language. Evaluation applies it to held-out speakers. English labels flag expert phone accuracy below 2 in SpeechOcean762. Korean labels mark one site per utterance in matched substitution and control pairs selected for M3.4. The balanced sample supports a comparison on these sites. Estimating a false-alert rate in ordinary learner speech needs a representative corpus with independently annotated errors.


## Measured held-out results

Each language used its own development threshold. English used the first utterance by ID per speaker from the official training split for development and the same selection rule on the official test split. Korean kept each matched pair together, including all pairs connected by a shared speaker. The 45 development pairs covered 69 speakers. The 90 test pairs covered 150 different speakers.

| Held-out set | Evaluated sites / annotated sites | Detected errors | False alarms on controls | F1 | AP | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, 125 speakers | 1,648 / 2,469 | 292 / 292 | 1,354 / 1,356 | 0.301 | 0.196 | 0.500 |
| Korean, 150 speakers | 180 / 180 | 78 / 90 | 61 / 90 | 0.681 | 0.720 | 0.697 |

On English the threshold flagged almost every scored phone. Three utterances with out-of-dictionary words accounted for 51 unevaluated sites. A further 770 sites fell in words where the dictionary and annotated phone sequences differed after removing stress. On Korean the test data contained equal numbers of errors and controls by design. These results measure a target-only acoustic baseline with high false-alarm rates. They cover phone-level flags and do not identify the substitute phone or validate insertion and deletion detection.

For reproducibility, retain the generated utterance order. The verified MFA acoustic archives specify MFCC dithering. A different batch order can change acoustic likelihoods. In the fixed order an independent scoring pass reproduced all 25,600 aligned Korean phone scores across development and test. Only the 270 annotated sites entered the evaluation.

[Thresholds, confusion matrices, class coverage and model hashes](blind-results.json) · [SpeechOcean762](https://www.openslr.org/101/) · [AI Hub Korean learner corpus](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=505)
