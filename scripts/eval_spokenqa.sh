#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO
python_bin="${TRAIN_PYTHON:-/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python}"
exec "$python_bin" -m full_duplex.spokenqa_eval "$@"
