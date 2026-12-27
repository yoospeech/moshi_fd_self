#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export TRAIN_OUTPUT="${TRAIN_OUTPUT:-runs/lfm3_emilia_spokenqa_pretrained_head_adaptive_pad}"
exec bash scripts/train_emliaduplex.sh \
  --dataset "${QA_ROOT:-/home/ysw/Documents/DB/EmiliaDuplex/validation/qa}" \
  --emiliaduplex-language en \
  --audio-loss-weight 0 --text-loss-weight 1 --text-only-fraction 0 \
  --exclude-assistant-audio --text-mask-probability 0 \
  --adaptive-pad-weight --steps 14000 "$@"
