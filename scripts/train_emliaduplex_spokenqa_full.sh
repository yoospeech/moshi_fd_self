#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Set these paths for the training server.
export TRAIN_PYTHON="${TRAIN_PYTHON:-/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python}"
export QA_ROOT="${QA_ROOT:-/home/ysw/Documents/DB/EmiliaDuplex/validation/qa}"
model_path="${SPOKENQA_MODEL:-/home/ysw/Documents/eee/moshi_fd_self/models/LFM3-1.7B}"
export TRAIN_OUTPUT="${TRAIN_OUTPUT:-runs/lfm3_emilia_spokenqa_full_joint_audio}"

# Batch sizes are per GPU.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TRAIN_NPROC="${TRAIN_NPROC:-1}"
batch_size="${TRAIN_BATCH_SIZE:-4}"
extraction_batch_size="${TRAIN_EXTRACTION_BATCH_SIZE:-$batch_size}"
grad_accum="${TRAIN_GRAD_ACCUM:-1}"
steps="${TRAIN_STEPS:-50000}"
text_loss_weight="${TRAIN_TEXT_LOSS_WEIGHT:-1.0}"
audio_loss_weight="${TRAIN_AUDIO_LOSS_WEIGHT:-0.1}"

exec bash scripts/train_emliaduplex_spokenqa.sh \
  --model "$model_path" \
  --batch-size "$batch_size" --extraction-batch-size "$extraction_batch_size" \
  --grad-accum "$grad_accum" --steps "$steps" \
  --no-exclude-assistant-audio --adaptive-pad-weight \
  --text-loss-weight "$text_loss_weight" --audio-loss-weight "$audio_loss_weight" \
  "$@"
