#!/bin/bash

NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO OMP_NUM_THREADS=4 \
/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python -u infer_full_duplex.py \
  --checkpoint runs/lfm3_emilia_en_moshi_alignment/checkpoint_00006000.pt \
  --audio outputs.org/offline_lfm3_emilia/input.wav \
  --user-channel 0 \
  --duration-seconds 14 \
  --repeat-penalty 3 \
  --device cuda \
  --disable-lfm3-triton \
  --output outputs/my_inference/result.json