#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TRAIN_OUTPUT="${TRAIN_OUTPUT:-outputs/lfm3_nu_dialogue}"
export TRAIN_STEPS="${TRAIN_STEPS:-1000}"
if [[ -e "$TRAIN_OUTPUT/train.log" && " $* " != *" --resume "* ]]; then
  echo "Choose a fresh TRAIN_OUTPUT or pass --resume CHECKPOINT" >&2
  exit 1
fi
exec bash scripts/train_emliaduplex_spokenqa_full.sh \
  --nu-dialogue --continuation-tts --num-codebooks 8 --save-every 500 \
  --assistant-only-weight 0 --text-mask-probability 0 "$@"
