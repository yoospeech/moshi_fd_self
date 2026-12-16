#!/usr/bin/env bash
# Resident per-rank Cohere + Mimi + trainable model; no CPU offload.
# Run from the repository root. Override environment variables as needed.
set -euo pipefail
train_python="${TRAIN_PYTHON:-/data/util/anaconda3/envs/moshi_tiny/bin/python}"
train_model="${TRAIN_MODEL:-/home/speech/Documents/workspace/moshi_fd_self/models/SmolLM2-135M}"
train_manifest="${TRAIN_MANIFEST:-train_data/dailytalk.audio_paths.jsonl}"
train_data_args=(--manifest "$train_manifest")
for train_arg in "$@"; do
  case "$train_arg" in
    --dataset|--dataset=*|--otospeech-root|--otospeech-root=*|--manifest|--manifest=*)
      train_data_args=()
      break
      ;;
  esac
done
train_output="${TRAIN_OUTPUT:-runs/resident_ddp_online}"
train_model_args=()
if [[ "$train_model" == *LFM3* || "$train_model" == *lfm3* ]]; then
  train_model_args+=(--disable-lfm3-triton)
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH="${NO_CUDA_GRAPH:-1}"
export USE_HUB_KERNELS=NO
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$train_output"
"$train_python" -u -m torch.distributed.run --standalone \
  --nproc_per_node="${NUM_GPUS:-2}" train_full_duplex.py \
  "${train_data_args[@]}" --model "$train_model" "${train_model_args[@]}" \
  --online-extraction --alignment-model "${ALIGNMENT_MODEL:-CohereLabs/cohere-transcribe-2.0}" \
  --alignment-language "${ALIGNMENT_LANGUAGE:-en}" \
  --extraction-batch-size "${EXTRACTION_BATCH_SIZE:-2}" \
  --batch-size "${TRAIN_BATCH_SIZE:-1}" --grad-accum "${GRAD_ACCUM:-4}" \
  --text-only-fraction "${TEXT_ONLY_FRACTION:-0.5}" --gradient-checkpointing \
  --mimi-chunk-seconds 1 \
  --depformer-dim 128 --depformer-heads 4 --depformer-layers 2 \
  --depformer-ffn-dim 512 --num-codebooks 4 \
  --audio-loss-weight 0.1 --text-loss-weight 1 --semantic-loss-weight 100 \
  --text-padding-weight 0.5 --learning-rate 2e-4 --temporal-learning-rate 2e-5 \
  --optimizer "${OPTIMIZER:-adamw}" \
  --steps "${TRAIN_STEPS:-100000}" --num-workers "${NUM_WORKERS:-2}" \
  --min-duration "${MIN_DURATION:-5}" --max-duration "${MAX_DURATION:-200}" \
  --valid-ratio 0.05 --valid-every 500 --valid-batches 4 \
  --log-every 1 --save-every "${SAVE_EVERY:-1000}" --output "$train_output" "$@" \
  2>&1 | tee -a "$train_output/train.log"
