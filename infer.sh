#!/bin/bash

shopt -s nullglob
run_dir="${INFER_RUN_DIR:-runs/lfm3_emilia_en_moshi_alignment_audio_0.1_text_1.0}"
checkpoints=("$run_dir"/checkpoint_*.pt)
if (( ${#checkpoints[@]} == 0 )); then
  echo "No checkpoint found in $run_dir" >&2
  exit 1
fi

NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=4 \
/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python -u infer_full_duplex.py \
  --checkpoint "${checkpoints[-1]}" \
  --audio outputs_a_0.1_text_1.0/offline_lfm3_emilia/input.wav \
  --user-channel 0 \
  --duration-seconds 14 \
  --repeat-penalty 1.0 \
  --device cuda \
  --disable-lfm3-triton \
  --output outputs/my_inference/result.json
