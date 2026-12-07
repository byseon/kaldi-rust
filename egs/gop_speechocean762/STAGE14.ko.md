# 음소별 발음 점수 학습과 검증

음성 파일과 읽을 문장이 주어졌을 때, 각 음소의 발음이 사람이 매긴 점수와 얼마나 일치하는지 확인하는 레시피입니다. Kaldi stage 14는 기존 TDNN-F 음향 모델을 고정하고 그 출력에 음소별 회귀 모델을 학습합니다. MixGoP는 같은 음소 구간의 중앙에서 WavLM 벡터를 얻고, 그 벡터가 목표 음소의 훈련 발음 분포에서 얼마나 흔한지 점수로 반환합니다.

![동일한 영어 테스트 음소에서 점수 방법 비교](stage14-comparison.png)

**영어.** SpeechOcean762의 학습 화자 125명과 별도의 테스트 화자 125명을 사용했습니다. 테스트 음소 47,369개에서 사람 평점과의 Pearson 상관은 원시 GOP 0.464, 2차 회귀 0.438, 연속 SVR 0.569, 완전 공분산 MixGoP 0.469였습니다. SVR의 Spearman은 0.324로 원시 GOP의 0.366보다 낮았습니다. 예를 들어 테스트 음소 `001120013:1:0`의 /K/에 전문가는 0점을 줬고, 원시 GOP는 −7.275, SVR은 0.012를 냈습니다. Kaldi 방식으로 반올림하면 0점입니다.

**직접 실행.** [uv 환경 설정과 입력 준비](STAGE14.md#run-it-with-uv)를 마친 뒤, 같은 프로젝트에서 다음 명령을 실행하세요. `recipe`는 이 레시피의 디렉터리이고 `work`는 준비한 NPZ 파일이 있는 디렉터리입니다.

```sh
uv run bash "$recipe/run_stage14.sh" "$work/train.npz" "$work/test.npz" "$work/kaldi"
uv run bash "$recipe/run_stage14.sh" "$work/train.npz" "$work/test.npz" "$work/all" full
```

첫 명령의 `stage14.csv`에는 원시 GOP와 두 회귀 모델의 연속값·반올림값이 들어갑니다. 두 번째 명령의 `full-report/predictions.csv`에서 동일한 음소의 MixGoP도 확인할 수 있습니다. 사람 평점은 0–2이고 MixGoP는 로그 밀도이므로, 점수 크기 자체를 직접 비교하려면 보정이 필요합니다.

![한국어 학습자 녹음에서 대조군과 전사 대치 사례를 짝지어 비교](korean-comparison.png)

**한국어.** AI Hub 505에서 제시문과 전사가 한 단어에서 달라지고 사전 발음도 한 음소만 바뀐 사례를 골랐습니다. 같은 문장을 읽고 전사가 일치한 다른 화자를 대조군으로 짝지었습니다. 한국어 학습 발화 450개로 별도 음소 분포를 학습했으며 평가 화자와 겹치지 않습니다. 평가 135쌍에서 HMM의 목표–대안 음소 점수차는 대조군 125승·동률 1쌍이었고, MixGoP는 대조군 122승·동률 0쌍이었습니다. HMM에는 전사로 확인한 경쟁 음소를 제공했습니다. 이 평가의 정답은 전사에서 관찰된 대치이므로 전문가 음소 평점과의 상관은 별도 자료가 필요합니다.

[한국어 실행 예제와 지표](STAGE14.md#korean-learner-recordings) · [영어 집계 JSON](stage14-results.json) · [한국어 집계 JSON](korean-probe-results.json)
