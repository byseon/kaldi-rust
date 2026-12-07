#!/usr/bin/env bash
set -euo pipefail
split=${SPLIT:-test}
gop_only=${GOP_ONLY:-0}
if [[ "$split" != "train" && "$split" != "test" ]]; then
  echo "SPLIT must be 'train' or 'test', got '$split'." >&2
  exit 2
fi
if [[ "$gop_only" != "0" && "$gop_only" != "1" ]]; then
  echo "GOP_ONLY must be '0' or '1', got '$gop_only'." >&2
  exit 2
fi
if [[ "$split" != "test" && "$gop_only" != "1" ]]; then
  echo "SPLIT=$split requires GOP_ONLY=1 (MFA summary only validates the test split)." >&2
  exit 2
fi
absolute() { python -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
if [[ "$gop_only" == "1" && $# == 5 ]]; then
  corpus=$(absolute "$1")
  model=$(absolute "$2")
  extractor=$(absolute "$3")
  mfa_model=""
  up=$(absolute "$4")
  out=$(absolute "$5")
elif [[ $# == 6 ]]; then
  corpus=$(absolute "$1")
  model=$(absolute "$2")
  extractor=$(absolute "$3")
  mfa_model=""
  if [[ "$gop_only" != "1" ]]; then
    mfa_model=$(absolute "$4")
  fi
  up=$(absolute "$5")
  out=$(absolute "$6")
else
  echo "usage: [SPLIT=train|test] [GOP_ONLY=0|1] $0 SPEECHOCEAN762 M13_TDNN_DIR M13_EXTRACTOR_DIR [MFA_ENGLISH_ZIP] KALDI_ROOT WORK_DIR" >&2
  exit 2
fi
if [[ -f "$out/split" ]]; then
  existing_split=$(tr -d '[:space:]' < "$out/split")
  if [[ "$existing_split" != "$split" ]]; then
    echo "Output directory '$out' already belongs to split '$existing_split'; refusing to overwrite with '$split'." >&2
    exit 2
  fi
fi
recipe=$(cd "$(dirname "$0")" && pwd)
jobs=${JOBS:-4}
# Resolve the wheel command before invoking any upstream Kaldi binaries.
rust=$(command -v compute-gop)
native=$up/src/bin/compute-gop
if [[ "$native" -ef "$rust" ]]; then
  echo 'Activate the uv project containing the kaldi-rust wheel before running the recipe.' >&2
  exit 2
fi
python "$recipe/prepare.py" --split "$split" "$corpus" "$model" "$extractor" "$out" "$jobs"
perl "$up/egs/gop_speechocean762/s5/local/remove_phone_markers.pl" "$model/phones.txt" "$out/pure.txt" "$out/map"
"$up/src/nnet3bin/nnet3-am-copy" --raw=true \
  '--edits=remove-output-nodes name=output;rename-node old-name=output-xent new-name=output;remove-orphans' \
  "$model/final.mdl" "$out/xent.raw"
run_shard() (
  dir="$out/$1"
  cd "$dir"
  "$up/src/bin/compile-train-graphs-without-lexicon" "--read-disambig-syms=$out/disambig" \
    "$model/tree" "$model/final.mdl" ark:words ark:word-phones ark:graphs
  "$up/src/featbin/compute-mfcc-feats" "--config=$up/egs/librispeech/s5/conf/mfcc_hires.conf" \
    scp:wav.scp "ark,scp:$dir/feats,$dir/feats.scp"
  "$up/src/online2bin/ivector-extract-online2" "--config=$out/ivec.conf" \
    ark:spk2utt scp:feats.scp "ark,scp:$dir/ivecs,$dir/ivecs.scp"
  "$up/src/nnet3bin/nnet3-compute" --use-gpu=no --frame-subsampling-factor=3 --online-ivector-period=10 \
    --online-ivectors=scp:ivecs.scp "$out/xent.raw" scp:feats.scp ark:logpost
  "$up/src/bin/align-compiled-mapped" --acoustic-scale=0.1 --self-loop-scale=0.1 --transition-scale=1 \
    --beam=10 --retry-beam=40 "$model/final.mdl" ark:graphs ark:logpost ark:ali
  "$up/src/bin/ali-to-phones" --per-frame=true "$model/final.mdl" ark:ali ark:phones
  inputs=("--phone-map=$out/map" "$model/final.mdl" ark:ali ark:phones ark:logpost)
  "$native" "${inputs[@]}" ark:native.gop ark:native.features
  "$rust" "${inputs[@]}" ark:rust.gop ark:rust.features
  if [[ "$gop_only" != "1" ]]; then
    kaldi-rust-mfa-runtime -- "$(command -v python)" "$recipe/compare.py" score \
      "$corpus" "$mfa_model" "$dir" > parity.json
  fi
)
pids=()
for ((i=0; i<jobs; i++)); do
  run_shard "$i" > "$out/$i/run.log" 2>&1 & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status != 0 ]]; then
  echo "A shard failed. See $out/*/run.log." >&2
  exit 1
fi
if [[ "$gop_only" != "1" ]]; then
  python "$recipe/compare.py" summary "$out" "$jobs" "$corpus" | tee "$out/report.json"
fi
