#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
run="${TRAIN_OUTPUT:-runs/lfm3_continuation_tts_from10k}"
if (( $# == 0 )); then
  set -- smoke 12000
fi
exec bash scripts/eval_spokenqa.sh "$@" --run "$run"
