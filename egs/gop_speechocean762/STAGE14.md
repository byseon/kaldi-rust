# Training phone pronunciation scorers

Given a recording and its expected words, how much does learning from expert scores improve a phone score? This recipe compares raw Kaldi GOP, two supervised Kaldi stage 14 models and MixGoP on the **same reference phone in the same recording**. It uses the official SpeechOcean762 training and test speakers.

```mermaid
flowchart LR
    A["Recording + expected words"] --> B["TDNN-F forced alignment"]
    B --> C["One interval per reference phone"]
    B --> D["Rust compute-gop"]
    D --> R["Raw posterior GOP"]
    D --> E["Scalar GOP"]
    D --> F["Vector of phone evidence"]
    E --> P["Per-phone quadratic regression"]
    F --> S["Per-phone support vector regression"]
    H["Expert ratings on training phones"] --> P
    H --> S
    A --> W["Frozen WavLM, layer 24"]
    W --> X["Embedding at interval center"]
    C --> X
    X --> G["Per-phone Gaussian mixture"]
    R --> T["Score the same held-out phone IDs"]
    P --> T
    S --> T
    G --> T
```

[한국어 안내와 실행 예제](STAGE14.ko.md)

## What changed after training?

![Agreement and error-detection results on the same English test phones](stage14-comparison.png)

| Method | Pearson | Spearman | Error AUROC | Error AP |
| --- | ---: | ---: | ---: | ---: |
| Raw posterior GOP | 0.464 | 0.366 | 0.716 | 0.415 |
| Quadratic · continuous | 0.438 | 0.281 | 0.690 | 0.424 |
| Quadratic · rounded | 0.346 | 0.270 | 0.663 | 0.304 |
| SVR · continuous | 0.569 | 0.324 | 0.725 | 0.463 |
| SVR · rounded | 0.534 | 0.385 | 0.647 | 0.337 |
| MixGoP · full | 0.469 | 0.331 | 0.730 | 0.435 |
| MixGoP · diagonal | 0.037 | 0.275 | 0.691 | 0.314 |
| HMM forward delta | 0.299 | 0.246 | 0.662 | 0.315 |

Continuous SVR increased Pearson from 0.464 to 0.569. The paired 95% interval for the increase was [0.086, 0.122] across 1,000 bootstrap draws of whole test speakers (seed 762). Its Spearman rank correlation decreased. The quadratic mapping also lowered Pearson. Rounding changes both ranking and error-detection performance.

**One phone, end to end.** On test token `001120013:1:0`, the intended /K/ received an expert grade of 0. The raw GOP was −7.275. The quadratic regressor predicted 0.253 and SVR predicted 0.012. Both become grade 0 under Kaldi's rounding rule. Scores in their original units and the same measurements after excluding /ZH/ are in the [machine-readable results](stage14-results.json).

The rebuilt native Kaldi GOP and Rust GOP archives were byte-identical on each of eight training and eight test shards, including all 84 feature components. Evaluating the original Kaldi training functions on the same ordered inputs and random seeds reproduced both continuous predictions on every test token with maximum absolute difference 0. The independent MixGoP check ran the authors' center-frame pooling and GMM fitting on our split and aligned intervals. All 94,445 training and test vectors matched element for element. The diagonal and full log densities each matched on all 47,369 test tokens (maximum absolute difference 0).

The full mixture outperformed the diagonal approximation on all four English metrics. Removing the 19 /ZH/ tokens changed the full model's Pearson from 0.469 to 0.468 and AUROC from 0.730 to 0.730 after rounding. The low pooled Pearson for the diagonal model persisted (0.022 without /ZH/). Per-phone log densities use different scales and the estimates for poorly sampled phones can be extreme.

## Run it with uv

Start from a checkout containing this recipe. Create a separate uv project so the optional research packages stay with the experiment. Supply the core kaldi-rust wheel built for your platform. To reproduce the native archive comparison, you also need the pinned CPU Kaldi build, both M13 model archives, and SpeechOcean762. The [archive walkthrough](README.md#compare-with-human-ratings) links those downloads. If you already have the paired `train.npz` and `test.npz` files, start at step 2 with the same uv environment.

```sh
# From the root of the kaldi-rust checkout
recipe="$PWD/egs/gop_speechocean762"
uv init --bare --python 3.12 pronunciation-lab
cd pronunciation-lab
uv python pin 3.12
uv add /path/to/kaldi_rust.whl \
  'numpy==2.2.6' 'scipy==1.15.3' 'scikit-learn==1.6.1' \
  'imbalanced-learn==0.13.0' joblib
uv add 'torch==2.8.0' 'transformers==4.57.1' 'soundfile==0.13.1' threadpoolctl
uv sync
```

**1. Align both splits and read the Rust GOP archives.** Set the five paths below for your machine. Use separate output directories for train and test. The two NPZ files preserve the audio paths, phone boundaries, 84 input features and expert labels.

```sh
corpus=/path/to/speechocean762
tdnn=/path/to/exp/chain_cleaned/tdnn_1d_sp
extractor=/path/to/exp/nnet3_cleaned/extractor
kaldi=/path/to/kaldi
work="$PWD/results"
mkdir -p "$work"
for split in train test; do
  SPLIT="$split" GOP_ONLY=1 JOBS=8 uv run bash "$recipe/run.sh" \
    "$corpus" "$tdnn" "$extractor" "$kaldi" "$work/archive-$split"
  uv run python "$recipe/stage14_data.py" "$corpus" "$split" \
    "$work/archive-$split" "$tdnn/final.mdl" "$kaldi" "$work/$split.npz"
done
```

**2. Run the recipe in one command.** From the same uv project, use either command below. The default finishes after both regressors. The `full` and `diag` modes also extract WavLM, fit a Gaussian mixture for each phone and produce a matched report.

```sh
uv run bash "$recipe/run_stage14.sh" "$work/train.npz" "$work/test.npz" "$work/kaldi"
uv run bash "$recipe/run_stage14.sh" "$work/train.npz" "$work/test.npz" "$work/all" full
```

**Run the component commands individually** if you want to inspect the intermediate predictions or reuse the embeddings across mixture types.

**Train the two Kaldi regressors and predict held-out ratings.** The training command fits a separate model for each of the 39 phones. Prediction also works on feature archives without expert scores. Only load joblib models you trust.

```sh
uv run python "$recipe/stage14.py" fit "$work/train.npz" "$work/stage14.joblib" --seed 0
uv run python "$recipe/stage14.py" predict "$work/stage14.joblib" "$work/test.npz" "$work/stage14.csv"
```

**3. Extract WavLM once, then compare scores on the same rows.** This downloads the frozen model on first use. Use the same model and revision for both splits. Extraction can resume from a checkpoint. Full covariance fits and releases one phone model at a time. A diagonal alternative is faster and saves reusable per-phone models.

```sh
revision=c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c
for split in train test; do
  uv run python "$recipe/mixgop.py" extract "$work/$split.npz" "$work/emb-$split.npz" \
    --model microsoft/wavlm-large --revision "$revision" --layer 24 --threads 3
done
uv run python "$recipe/mixgop_full.py" "$work/train.npz" "$work/emb-train.npz" \
  "$work/test.npz" "$work/emb-test.npz" "$work/full.csv" --threads 2
uv run python "$recipe/stage14_compare.py" "$work/test.npz" "$work/stage14.csv" \
  "$work/full.csv" "$work/full-report"
uv run python "$recipe/mixgop.py" fit "$work/train.npz" "$work/emb-train.npz" \
  "$work/diag.joblib" --threads 2
uv run python "$recipe/mixgop.py" predict "$work/diag.joblib" "$work/test.npz" \
  "$work/emb-test.npz" "$work/diag.csv" --threads 2
uv run python "$recipe/stage14_compare.py" "$work/test.npz" "$work/stage14.csv" \
  "$work/diag.csv" "$work/diag-report"
```

Open `report.json` for pooled metrics or `predictions.csv` for an individual phone. To include the earlier HMM forward-score experiment, pass `--forward-shards /path/to/completed-test-shards` to the comparison command. The join checks the identity of each scored token.

## What each number means

| Method | What is fitted? | Meaning of one phone score |
| --- | --- | --- |
| Raw GOP | Fixed LibriSpeech M13 TDNN-F | Difference between the target phone's mean log posterior and the highest competing phone's mean log posterior. Higher is better. |
| Stage 14 polynomial | A quadratic curve per phone, with balanced training labels | Maps a scalar GOP to an expert accuracy grade. A single GOP can imply different grades for different phones. |
| Stage 14 SVR | An RBF support vector regressor per phone | Uses the full vector of phone log posteriors and log ratios. Kaldi also adds correctly pronounced *other* phones as synthetic zero-grade examples during training. |
| MixGoP | A Gaussian mixture per reference phone over frozen WavLM embeddings | Log density of the observed embedding under the target phone model. The number has no fixed range. |

Kaldi fits the regressors on expert scores clipped and rounded to 0, 1 or 2. At inference we retain the continuous regressor output and also report the upstream clipped, rounded grade. For example, a prediction of 1.63 becomes grade 2. For correlation, the reference remains the original expert average, which can be fractional. Rounding introduces ties, so we report both outputs.

## Comparison protocol

- **English split.** The official train set contains 2,500 utterances, 125 speakers and 47,076 lexical phones. The official test set contains 2,500 utterances, a different 125 speakers and 47,369 phones. Silence contributes to the alignment time axis. Only rated lexical phones enter the evaluation.
- **Identity.** Each observation has a stable key consisting of the original utterance ID and zero-based word and phone indices. Missing rows, extra rows or ambiguous keys invalidate a comparison. Score direction is consistently higher for better pronunciation.
- **MixGoP reference population.** Apply the authors' utterance-total cutoff of 9 inside the official training split. This selects 466 utterances and 8,204 phone tokens before rare-phone handling. No /ZH/ occurs in those utterances. To cover all test phones, include the two /ZH/ tokens with full expert phone credit from the training split. This gives 8,206 references. The two additional references use phone-level supervision. With 32 requested components, /ZH/, /OY/ and /JH/ have only 2, 7 and 27 reference tokens respectively. Excluding /ZH/ from evaluation retains 47,350 tokens. Each mixture uses at most 32 components, 512 references and one initialization. References are sorted by token key before seeded sampling. The published study used a different train/test definition and reported an utterance-level association. Here the primary endpoint is phone-level on the official test speakers.
- **Metrics.** Pearson measures linear association with fractional expert accuracy. Spearman measures agreement in ranking. For the binary diagnostic, any expert average below 2 defines a less-than-full-credit phone. AP (average precision) has a no-skill baseline equal to that class's prevalence, 18.73% on this test set. A sub-perfect rating may reflect a small deviation or disagreement among raters.

## What did the CPU run cost?

Apple M4 Pro, 12 physical cores, 24 GiB unified memory, macOS arm64, Python 3.12. The archive runner used eight jobs, WavLM used three intra-op threads per split, and the density models used two threads. Some phases ran alongside independent verification. Wall times therefore include contention. CPU time is user plus system time from `/usr/bin/time -lp`; RSS is its reported per-process maximum, not the sum of simultaneous workers. The pinned WavLM-large checkpoint is about 1.2 GB.

| Phase | Wall (s) | CPU (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Build training alignments and both GOP archives | 92.4 | 306.8 | 519 |
| Build test alignments and both GOP archives | 98.9 | 297.8 | 295 |
| Fit both Kaldi regressors | 11.8 | 6.8 | 347 |
| Predict with both Kaldi regressors | 11.5 | 6.5 | 212 |
| Extract training WavLM embeddings | 1493.2 | 1429.2 | 2618 |
| Extract test WavLM embeddings | 1467.9 | 1342.6 | 2393 |
| Fit diagonal mixtures | 2.2 | 4.2 | 354 |
| Predict with diagonal mixtures | 1.0 | 1.0 | 598 |
| Fit and score full mixtures | 73.7 | 109.2 | 1452 |

## Korean learner recordings

AI Hub 505 contains Korean read-aloud prompts, transcriptions and sentence-level proficiency labels. For a diagnostic pair, take a learner whose transcription differs in one word and another speaker who reads the same prompt as written. Require the two dictionary pronunciations to differ at a single phone. Score the intended phone at the same word position in each recording. For example, a change from written *아* to transcribed *이* would suggest a vowel contrast. This is an example of pair selection; the comparison still depends on the transcriber's spelling and the alignment.

```mermaid
flowchart LR
    P["Same Korean reading prompt"] --> A["Case: transcription changes one phone in the dictionary pronunciation"]
    P --> B["Control: different speaker, matching transcription"]
    A --> I["Align the intended word in each recording"]
    B --> I
    I --> M["Does the control get a higher target score?"]
```

The labels support a transcription-based substitution test. For both training and evaluation the probe uses the same first-listed Korean MFA dictionary pronunciation for known words. It sends out-of-dictionary words to g2pk2. Keeping the dictionary forms matters for contrasts such as long vowels. A precise diagnosis of partial devoicing, distorted vowels or a phone boundary needs independent phonetic annotation. The Korean experiment uses locally licensed recordings. Publish aggregate counts and metrics; keep audio, transcripts, speaker IDs, model inputs and per-token predictions in the private work directory. [AI Hub 505](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=505)

### Run the Korean probe locally

Use a uv project with the MFA-enabled wheel for your platform, the `g2p-korean` dependencies, and the Korean MFA acoustic model and dictionary. The [alignment setup](../../README.md) covers the runtime and model installation. In each group, supply the AI Hub validation *label* and *audio* ZIPs. To train a mixture, also supply the two training ZIPs from that group. The script extracts just the recordings it scores into its output directory.

```sh
# Example for a group with both training and validation releases
uv run kaldi-rust-mfa-runtime -- python "$recipe/korean_probe.py" \
  "$val_labels" "$val_audio" "$ko_model" "$ko_dictionary" "$work/ko-en" \
  --train-labels "$train_labels" --train-wavs "$train_audio" --train-limit 150 --limit 45
```

Run once per first-language group, each with its own output directory. For groups with validation archives only, omit the two training arguments. Each group's `report.json` summarizes pair selection, missing alignments and HMM metrics. The private `probe.csv` records both candidate scores and their margin for each recording. During pooled preparation, `labels.csv` retains every matched pair for the HMM comparison. The MixGoP evaluation archive contains pairs whose target phone has at least two eligible training references. See `coverage.json` for the included and excluded counts.

### Reading substitutions in real speech

In the six validation groups we found 135 usable case–control pairs (270 recordings, 219 speakers, 28 intended phones). With the same dictionary pronunciation policy in training and evaluation, the intended-minus-transcribed HMM margin was higher in 125 controls, equal in 1 and lower in 9. The tie-adjusted paired win rate was **93.0%**. Negative margin detected the transcription-defined cases with AUROC **0.903** and average precision **0.913**. The matched sample contains 50% cases by construction.

| First-language group | Matched pairs | Control scored higher | Ties |
| --- | ---: | ---: | ---: |
| Vietnamese | 21 | 21 | 0 |
| English | 6 | 6 | 0 |
| Japanese | 29 | 28 | 0 |
| Chinese | 33 | 26 | 1 |
| Thai | 18 | 18 | 0 |
| Other | 28 | 26 | 0 |

An independent rerun selected the same 270 recordings and produced the same paired-win count and AUROC. Individual HMM margins varied across the two runs (median absolute difference 0.010 and maximum 1.738 score units per frame). The table reports the checked-in recipe run.

The rival phone comes from the recorded transcription. At screening time a system that only has the prompt must choose its own rivals. These matched measurements characterize this particular contrast and selection procedure. They cannot estimate an error rate in spontaneous Korean or a correlation with expert phone grades. [Aggregate Korean results](korean-probe-results.json)

### Transferring the frozen encoder to Korean

![Counts of matched Korean pairs by score direction](korean-comparison.png)

We selected 450 training recordings from 416 speakers across the English-, Japanese- and Chinese-first-language cohorts. All had the high sentence proficiency tag and a transcription matching the prompt. The training archive contains 43,382 aligned phones, covering 84 symbols. Speaker and utterance overlap with validation were zero. The high-proficiency flag marks eligible reference recordings. It does not give their individual phones an expert grade.

We froze the same WavLM-large encoder used for English and fitted **new Korean phone mixtures**. No English SVR grades were transferred. Every selected validation pair was eligible under the common Korean inventory.

| Score on the intended phone | Coverage (pairs) | Control higher | Ties | Paired win | Error AUROC | Error AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HMM intended minus transcribed rival | 135 | 125 | 1 | 93.0% | 0.903 | 0.913 |
| HMM target minus best supplied candidate | 135 | 107 | 21 | 87.0% | 0.877 | 0.876 |
| MixGoP, full covariance | 135 | 122 | 0 | 90.4% | 0.890 | 0.873 |

The HMM margin uses the alternative phone named by the transcription. MixGoP scores the intended phone alone. This difference in the information supplied to each scorer matters when interpreting their ranking on these selected substitutions.

To reproduce the pooled comparison, prepare separate output directories for the six groups, then run the commands below. The prepared Korean archives carry no human phone grades, so use the density model directly.

```sh
ko="$work/korean-comparison"
uv run python "$recipe/korean_compare.py" prepare "$ko" \
  "$work/ko-vi" "$work/ko-en" "$work/ko-ja" "$work/ko-zh" "$work/ko-th" "$work/ko-other"
for split in train test; do
  uv run python "$recipe/mixgop.py" extract "$ko/$split.npz" "$ko/emb-$split.npz" \
    --model microsoft/wavlm-large --revision "$revision" --threads 3
done
uv run python "$recipe/mixgop_full.py" "$ko/train.npz" "$ko/emb-train.npz" \
  "$ko/test.npz" "$ko/emb-test.npz" "$ko/full.csv" --threads 2
uv run python "$recipe/korean_compare.py" report "$ko" "$ko/full.csv"
```

## Implementations used as references

- **Kaldi** documents the chain of executable stages. Its stage 14 training and evaluation scripts define our rounding, resampling and synthetic negatives. [SpeechOcean762, stage 14](https://github.com/kaldi-asr/kaldi/tree/e02e35f0254bb033fab73d1df99fc34123e31d56/egs/gop_speechocean762/s5/local)
- **MixGoP** separates feature extraction and per-phone density estimation. We use the SpeechOcean WavLM layer, the interval midpoint and the target phone log density from its reference code. [NAACL paper](https://aclanthology.org/2025.naacl-long.132/) · [Author implementation](https://github.com/juice500ml/acoustic-units-for-ood/tree/eec838ffe40e6fb4271b5463cedb5446df0964b4)
- **GOPT** separates scripts that build features from scripts that train and evaluate models. We follow that documentation pattern so the same input archive can be reused for several scorers. [GOPT repository](https://github.com/YuanGongND/gopt)

The stage 14 adaptation retains the original 2021 Xiaomi Corporation notice (Junbo Zhang and Yongqing Wang) in the training script. The Kaldi, MixGoP and kaldi-rust code use Apache 2.0. The model and dataset providers give their own terms on their download pages.
