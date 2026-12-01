#!/usr/bin/env bash
# Prepare the CPU chain2 trainer's examples with the original mini_librispeech
# component configuration and steps/chain2 scripts. Run from the recipe's s5.
set -euo pipefail
first=${1:-14}
last=${2:-21}
dir=exp/chain2/tdnn1a_sp
tree_dir=exp/chain2/tree_sp
lat_dir=exp/chain2/tri3b_train_clean_5_sp_lats
data=data/train_clean_5_sp_hires
ivectors=exp/nnet3/ivectors_train_clean_5_sp_hires
. ./path.sh
. ./cmd.sh

stage() { [[ $first -le $1 && $1 -le $last ]]; }

if stage 14; then
    mkdir -p "$dir/configs" "$dir/init"
    leaves=$(tree-info "$tree_dir/tree" | awk '/^num-pdfs/ {print $2}')
    # Read the pinned recipe's xconfig verbatim and substitute its three variables.
    python3 - "$dir" "$leaves" <<'PY'
from pathlib import Path
import sys
folder, leaves = sys.argv[1:]
recipe = Path("local/chain2/tuning/run_tdnn_1a.sh").read_text()
start = "cat <<EOF > $dir/configs/default.xconfig\n"
config = recipe.split(start, 1)[1].split("\nEOF\n", 1)[0] + "\n"
if not leaves.isdecimal() or int(leaves) <= 0:
    raise ValueError("tree-info returned no PDF count")
xent_regularize = 0.1
config = config.replace("$num_leaves", leaves).replace("$dir", folder)
config = config.replace("$learning_rate_factor", str(0.5 / xent_regularize))
Path(folder, "configs/default.xconfig").write_text(config)
PY
    steps/nnet3/xconfig_to_configs.py --xconfig-file "$dir/configs/default.xconfig" --config-dir "$dir/configs"
fi
if stage 15; then
    copy-transition-model "$tree_dir/final.mdl" "$dir/init/default_trans.mdl"
    nnet3-info "$dir/configs/ref.raw" > "$dir/configs/context.info"
    awk 'BEGIN { print "frame_subsampling_factor 3"; print "langs default" }
        /^left-context:/ {print "model_left_context", $2}
        /^right-context:/ {print "model_right_context", $2}' "$dir/configs/context.info" > "$dir/init/info.txt"
fi
if stage 16; then
    mkdir -p "$dir/den_fsts/log"
    cp "$tree_dir/tree" "$dir/default.tree"
    $train_cmd "$dir/den_fsts/log/make_phone_lm_default.log" chain-est-phone-lm --num-extra-lm-states=2000 \
        'ark:gunzip -c exp/tri3b/ali.*.gz | ali-to-phones exp/tri3b/final.mdl ark:- ark:- |' "$dir/den_fsts/default.phone_lm.fst"
    $train_cmd "$dir/den_fsts/log/make_den_fst.log" chain-make-den-fst "$dir/default.tree" "$dir/init/default_trans.mdl" \
        "$dir/den_fsts/default.phone_lm.fst" "$dir/den_fsts/default.den.fst" "$dir/den_fsts/default.normalization.fst"
fi
if stage 17; then
    left=$(awk '$1=="model_left_context" {print $2}' "$dir/init/info.txt")
    right=$(awk '$1=="model_right_context" {print $2}' "$dir/init/info.txt")
    [[ -n $left && -n $right ]]
    steps/chain2/get_raw_egs.sh --cmd "$train_cmd" --max-jobs-run "${CHAIN2_EGS_JOBS:-4}" --lang default \
        --cmvn-opts "--norm-means=false --norm-vars=false" \
        --left-context "$((left+3/2+5))" --right-context "$((right+3/2+5))" \
        --frame-subsampling-factor 3 --alignment-subsampling-factor 3 --frames-per-chunk 140,100,160 \
        --online-ivector-dir "$ivectors" "$data" "$dir" "$lat_dir" "$dir/raw_egs"
fi
if stage 18; then
    steps/chain2/process_egs.sh --cmd "$train_cmd" --num-repeats 1 "$dir/raw_egs" "$dir/processed_egs"
fi
if stage 19; then
    # BSD cp -r source/ dest copies the contents directly into dest. The
    # original process_egs.sh expects GNU cp's source-directory semantics.
    if [[ ! -d $dir/processed_egs/misc ]]; then
        cp -R "$dir/raw_egs/misc" "$dir/processed_egs/misc"
    fi
    steps/chain2/randomize_egs.sh --frames-per-job 3000000 "$dir/processed_egs" "$dir/egs"
fi
if stage 20; then
    archives=("$dir"/egs/train.*.scp)
    [[ -f ${archives[0]} ]]
    steps/chain2/compute_preconditioning_matrix.sh --cmd "$train_cmd" --nj "${#archives[@]}" \
        "$dir/configs/init.raw" "$dir/egs" "$dir"
fi
if stage 21; then
    $train_cmd "$dir/log/add_first_layer.log" nnet3-init --srand=0 "$dir/configs/init.raw" \
        "$dir/configs/final.config" "$dir/init/default.raw"
    $train_cmd "$dir/log/init_mdl.log" nnet3-am-init "$dir/init/default_trans.mdl" \
        "$dir/init/default.raw" "$dir/init/default.mdl"
fi
