#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export TRAIN_OUTPUT="${TRAIN_OUTPUT:-runs/lfm3_emilia_spokenqa_overfit32_joint_audio}"
export OVERFIT_DATA_DIR="${OVERFIT_DATA_DIR:-runs/lfm3_emilia_spokenqa_overfit32/overfit_data}"

exec bash scripts/train_emliaduplex_spokenqa_overfit.sh \
  --no-exclude-assistant-audio --audio-loss-weight 0.1 --steps 1000 "$@"
