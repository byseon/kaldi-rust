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
    "$data/test.scores.jsonl" "$data/test.gold.jsonl" "$data/report.json" --max-dev-fpr 0.01
done
```

The evaluator selects two thresholds per language on development speakers. One maximizes F1 and one limits false alarms. Both stay fixed for held-out speakers. English labels flag expert phone accuracy below 2 in SpeechOcean762. Korean labels mark one site per utterance in matched substitution and control pairs selected for M3.4. The balanced sample supports a comparison on these sites. Estimating a false-alert rate in ordinary learner speech needs a representative corpus with independently annotated errors.


## Measured held-out results

Each language used its own development threshold. English used the first utterance by ID per speaker from the official training split for development and the same selection rule on the official test split. Korean kept each matched pair together, including all pairs connected by a shared speaker. The 45 development pairs covered 69 speakers. The 90 test pairs covered 150 different speakers.

| Held-out set | Evaluated sites / annotated sites | Detected errors | False alarms on controls | F1 | AP | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, 125 speakers | 1,648 / 2,469 | 292 / 292 | 1,354 / 1,356 | 0.301 | 0.196 | 0.500 |
| Korean, 150 speakers | 180 / 180 | 78 / 90 | 61 / 90 | 0.681 | 0.720 | 0.697 |

On English the threshold flagged almost every scored phone. Three utterances with out-of-dictionary words accounted for 51 unevaluated sites. A further 770 sites fell in words where the dictionary and annotated phone sequences differed after removing stress. On Korean the test data contained equal numbers of errors and controls by design. These results measure a target-only acoustic baseline with high false-alarm rates. They cover phone-level flags and do not identify the substitute phone or validate insertion and deletion detection.

### Comparing a target phone with its strongest alternative

Pass `--score-method best-alternative-margin` to `blind_score.py` to score substitutions. For each aligned phone, the scorer keeps the frame interval, neighboring phone context and word position fixed. It scores the target and each competing speech phone from the same acoustic model with the HMM forward algorithm. The error score is

```text
(best alternative forward log-likelihood − target forward log-likelihood) / frame count
```

For example, over 10 frames a target score of −440 and a strongest alternative score of −430 give a margin of +1.0. If the target scores −420 on those frames, the margin is −1.0. A positive margin favors an alternative. The threshold for issuing a warning is selected on development speakers. The field `best_alternative_phone` records the model's hypothesis.

The English model declares 69 speech symbols (39 base phones). Other stress variants of the target vowel are excluded as competitors because the English evaluation pools stress. All stress variants of other phones can compete. The Korean model declares 108 speech symbols. Its length and articulation distinctions are preserved. Candidate selection uses model metadata and the target transcript.

To reproduce both operating points, run the scoring loop above once with its default settings. Repeat it with `--score-method best-alternative-margin`, writing the second pass to `$data/$split.margin.jsonl`. For each language, run the same evaluator on the margin files:

```sh
uv run python "$recipe/blind_eval.py" \
  "$data/dev.margin.jsonl" "$data/dev.gold.jsonl" \
  "$data/test.margin.jsonl" "$data/test.gold.jsonl" \
  "$data/margin-report.json" --max-dev-fpr 0.01
```

Both methods scored the same 1,648 English and 180 Korean annotated test sites. Each method used its own language-specific threshold, fixed at a 1% development false-alarm budget. An error score strictly above that threshold triggers a warning.

| Held-out set | Score | Errors detected | False alarms | Precision | Recall | Observed false-alarm rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Target likelihood | 6 / 292 | 9 / 1,356 | 40.00% | 2.05% | 0.66% |
| English | Best alternative margin | 9 / 292 | 12 / 1,356 | 42.86% | 3.08% | 0.88% |
| Korean | Target likelihood | 8 / 90 | 0 / 90 | 100.00% | 8.89% | 0.00% |
| Korean | Best alternative margin | 42 / 90 | 3 / 90 | 93.33% | 46.67% | 3.33% |

English precision rose by 2.86 percentage points and recall by 1.03 points. Three additional detections came with three additional false alarms in aggregate. Korean recall rose by 37.78 points and precision fell by 6.67 points. Both Korean thresholds produced zero warnings on the 45 development controls. On new speakers the margin exceeded the 1% target. The balanced Korean probe measures performance at selected substitution and control sites. Its precision depends on that sampling design.

The independent target-only run reproduced the earlier report. The target score computed during the margin run also matched on every aligned phone. Each language’s `best_alternative_margin` entry includes both cutoffs and confusion matrices. [Aggregate results](blind-results.json)

### Limiting warnings on correct phones

Use `--max-dev-fpr 0.01` on the evaluator to set an empirical false-alarm budget of one warning per 100 scored normal phones on development speakers. This additional operating point uses only the development negatives to set the cutoff. The maximum-F1 result above remains available. A new speaker population can have a different false-alarm rate.

| Development false-alarm budget | English false alarms | English errors found | Korean false alarms | Korean errors found |
| --- | ---: | ---: | ---: | ---: |
| 1% | 9 / 1,356 (0.66%) | 6 / 292 (2.05%) | 0 / 90 (0%) | 8 / 90 (8.89%) |
| 5% | 63 / 1,356 (4.65%) | 22 / 292 (7.53%) | 10 / 90 (11.11%) | 30 / 90 (33.33%) |

In English, 6 of the 15 warnings at the 1% budget corresponded to a labeled error (40% precision). A low false-alarm rate per normal phone can still produce many incorrect warnings as a share of all warnings.

The Korean development set contains 45 scored controls. A 1% budget therefore permits zero development false alarms. The 90 held-out controls give an initial check, with substantial uncertainty about the true rate. Counts in the table describe scored sites. Coverage and the positive/negative criteria are the same as above.

**Comparison with published detectors.** On the 1,648 scored English test phones, 292 had an average accuracy rating below 2. Only 52 of those phones carried an explicit `mispronunciations` annotation in the corpus authors’ extended `resource/scores.json`. Treating only the explicitly marked sites as positive gave this score an AUROC of 0.573 and an AP of 0.040 on the same subset. Expert grading and the presence of a transcribed error are different endpoints. The HMamba study reports 64.35% precision, 63.41% recall and 63.85% F1 for mispronunciation detection on the SpeechOcean762 test set, using learned speech features, canonical phones and a supervised detection objective. Comparing models directly requires the same utterances, labels, handling of unaligned sites and evaluation code. [Dataset annotation guide](https://github.com/jimbozhang/speechocean762/blob/main/README.md) · [HMamba, Table 3](https://aclanthology.org/2025.naacl-long.98/)

An English diagnostic on those same 1,648 sites subtracted each target phone’s median score on correctly graded development phones. We pooled ARPAbet stress variants and used the global development median for phones with fewer than ten controls. Thirty phone types had sufficient controls. Test AUROC increased from 0.500 to 0.549 and AP from 0.196 to 0.235 for the rating-below-2 endpoint. Phone-specific score scales explain part of the poor ranking. The operating points above use the original raw score.

For reproducibility, retain the generated utterance order. The verified MFA acoustic archives specify MFCC dithering. A different batch order can change acoustic likelihoods. In the fixed order an independent scoring pass reproduced all 25,600 aligned Korean phone scores across development and test. Only the 270 annotated sites entered the evaluation.

[Thresholds, confusion matrices, class coverage and model hashes](blind-results.json) · [SpeechOcean762](https://www.openslr.org/101/) · [AI Hub Korean learner corpus](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=505)
