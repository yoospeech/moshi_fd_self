#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
output="${TRAIN_OUTPUT:-runs/lfm3_emilia_spokenqa_aligned_assistant_from10k}"
resume="${TRAIN_RESUME:-runs/lfm3_emilia_spokenqa_full_joint_audio/checkpoint_00010000.pt}"
mkdir -p "$output"
"${TRAIN_PYTHON:-/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python}" -u -m full_duplex.aligned_assistant_text \
  --resume "$resume" --output "$output" --steps "${TRAIN_STEPS:-12000}" \
  --dataset "${QA_ROOT:-/home/ysw/Documents/DB/EmiliaDuplex/validation/qa}" --emiliaduplex-language en \
  --disable-lfm3-triton --online-extraction --alignment-model CohereLabs/cohere-transcribe-2.0 \
  --alignment-language en --batch-size 4 --extraction-batch-size 4 --grad-accum 1 \
  --assistant-only-weight "${ASSISTANT_ONLY_WEIGHT:-0.2}" --text-only-fraction 0 --resume-text-mask-probability 0 --text-mask-probability 0 --gradient-checkpointing --mimi-chunk-seconds 1 \
  --learning-rate 2e-4 --temporal-learning-rate 2e-5 --optimizer adamw --num-workers 0 \
  --min-duration 5 --max-duration 150 --valid-ratio 0.001 --valid-every 500 --valid-batches 4 \
  --log-every 1 --save-every 1000 "$@" 2>&1 | tee -a "$output/train.log"
