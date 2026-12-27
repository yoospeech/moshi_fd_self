#!/usr/bin/env bash
set -euo pipefail

export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH=1
export USE_HUB_KERNELS=NO
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

output="${TRAIN_OUTPUT:-runs/lfm3_emilia_en_moshi_alignment}"
data_args=(
  --dataset "/home/ysw/Documents/DB/EmiliaDuplex/validation"
  --emiliaduplex-language en
)

# Explicit CLI sources replace the default input.
for arg in "$@"; do
  case "${arg%%=*}" in
    --dataset|--manifest|--emiliaduplex-root|--otospeech-root)
      data_args=()
      break
      ;;
  esac
done

train_args=(
  "${data_args[@]}"
  --model models/LFM3-1.7B
  --disable-lfm3-triton

  # Online alignment
  --online-extraction
  --alignment-model CohereLabs/cohere-transcribe-2.0
  --alignment-language en

  # Batching and memory
  --extraction-batch-size 8
  --batch-size 8
  --grad-accum 2
  --text-only-fraction 0.5
  --gradient-checkpointing
  --mimi-chunk-seconds 1

  # Depth Transformer
  --depformer-dim 1024
  --depformer-heads 16
  --depformer-layers 4
  --depformer-ffn-dim 4096
  --num-codebooks 4

  # Loss weights
  --audio-loss-weight 0.5
  --text-loss-weight 0.5
  --semantic-loss-weight 100
  --text-padding-weight 0.5

  # Optimization
  --learning-rate 2e-4
  --temporal-learning-rate 2e-5
  --optimizer adamw
  --steps 100000
  --num-workers 0

  # Recording duration in seconds
  --min-duration 5
  --max-duration 150

  # Validation and checkpoints
  --valid-ratio 0.001
  --valid-every 500
  --valid-batches 4
  --log-every 1
  --save-every 1000
  --output "$output"
)

mkdir -p "$output"
"${TRAIN_PYTHON:-/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python}" \
  -u -m torch.distributed.run --standalone --nproc_per_node="${TRAIN_NPROC:-1}" \
  train_full_duplex.py "${train_args[@]}" "$@" 2>&1 | tee -a "$output/train.log"
