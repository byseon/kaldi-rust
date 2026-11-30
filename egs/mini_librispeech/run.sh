#!/usr/bin/env bash
# Prepare mono alignments with the wheel and train the basic CPU chain TDNN.
set -euo pipefail
if [[ $# -lt 3 || ${1:-} = --help ]]; then
  echo "Usage: $0 KALDI_SOURCE DOWNLOAD_CACHE NEW_WORK_DIR [chain training options]" >&2
  if [[ ${1:-} = --help ]]; then exit 0; fi
  exit 2
fi
source_dir=$1
cache=$2
work=$3
shift 3
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
bin=$("$python" -c 'import sysconfig; print(sysconfig.get_path("scripts"))')
"$python" "$here/../../tools/run_mini_librispeech.py" --backend rust --kaldi-root "$source_dir" \
  --bin-dir "$bin" --data "$cache" --work-dir "$work" --stop-stage 3
exec "$here/chain/run.sh" "$work/egs/mini_librispeech/s5" "$work/exp/chain_tdnn" "$@"
