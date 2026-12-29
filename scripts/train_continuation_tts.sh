#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TRAIN_OUTPUT="${TRAIN_OUTPUT:-runs/lfm3_continuation_tts_from10k}"
export TRAIN_STEPS="${TRAIN_STEPS:-12000}"
resume="${TRAIN_RESUME:-runs/lfm3_emilia_spokenqa_full_joint_audio/checkpoint_00010000.pt}"
exec bash scripts/train_emliaduplex_spokenqa_full.sh \
  --resume "$resume" --continuation-tts --assistant-only-weight 0 \
  --resume-text-mask-probability 0 "$@"
