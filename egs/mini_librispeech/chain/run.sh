#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python3}" -m kaldi_rust.chain_training "$@"
