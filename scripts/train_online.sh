#!/usr/bin/env bash
# Resident per-rank Cohere + Mimi + trainable model; no CPU offload.
# Run from the repository root. Override environment variables as needed.
set -euo pipefail
train_python="${TRAIN_PYTHON:-/data/util/anaconda3/envs/moshi_tiny/bin/python}"
train_model="${TRAIN_MODEL:-/home/speech/Documents/workspace/moshi_fd_self/models/SmolLM2-135M}"
if [[ -z "${TRAIN_PYTHON:-}" && ! -x "$train_python" ]]; then
  train_python=python3
fi
if [[ -z "${TRAIN_MODEL:-}" && ! -d "$train_model" ]]; then
  train_model=models/SmolLM2-135M
fi
train_manifest="${TRAIN_MANIFEST:-train_data/dailytalk.audio_paths.jsonl}"
train_data_args=(--manifest "$train_manifest")
if [[ -n "${EMILIADUPLEX_ROOT:-}" ]]; then
  train_data_args=(--emiliaduplex-root "$EMILIADUPLEX_ROOT"
                   --emiliaduplex-language "${EMILIADUPLEX_LANGUAGE:-en}")
fi
for train_arg in "$@"; do
  case "$train_arg" in
    --emiliaduplex-root|--emiliaduplex-root=*|--dataset|--dataset=*|--otospeech-root|--otospeech-root=*|--manifest|--manifest=*)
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
visible_gpus="$("$train_python" -c 'import torch; print(torch.cuda.device_count())')"
num_gpus="${NUM_GPUS:-$visible_gpus}"
if (( num_gpus < 1 )); then
  echo "No CUDA GPU is visible to $train_python" >&2
  exit 1
fi
if (( num_gpus > visible_gpus )); then
  echo "NUM_GPUS=$num_gpus exceeds the $visible_gpus visible CUDA GPU(s)" >&2
  exit 1
fi
export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH="${NO_CUDA_GRAPH:-1}"
export USE_HUB_KERNELS=NO
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$train_output"
"$train_python" -u -m torch.distributed.run --standalone \
  --nproc_per_node="$num_gpus" train_full_duplex.py \
  "${train_data_args[@]}" --model "$train_model" "${train_model_args[@]}" \
  --online-extraction --alignment-model "${ALIGNMENT_MODEL:-CohereLabs/cohere-transcribe-2.0}" \
  --alignment-language "${ALIGNMENT_LANGUAGE:-en}" \
  --extraction-batch-size "${EXTRACTION_BATCH_SIZE:-2}" \
  --batch-size "${TRAIN_BATCH_SIZE:-2}" --grad-accum "${GRAD_ACCUM:-4}" \
  --text-only-fraction "${TEXT_ONLY_FRACTION:-0.5}" --gradient-checkpointing \
  --mimi-chunk-seconds 1 \
  --depformer-dim 1024 --depformer-heads 16 --depformer-layers 4 \
  --depformer-ffn-dim 4096 --num-codebooks 4 \
  --audio-loss-weight 0.1 --text-loss-weight 1 --semantic-loss-weight 100 \
  --text-padding-weight 0.5 --learning-rate 2e-4 --temporal-learning-rate 2e-5 \
  --optimizer "${OPTIMIZER:-adamw}" \
  --steps "${TRAIN_STEPS:-100000}" --num-workers "${NUM_WORKERS:-0}" \
  --min-duration "${MIN_DURATION:-5}" --max-duration "${MAX_DURATION:-200}" \
  --valid-ratio 0.001 --valid-every 500 --valid-batches 4 \
  --log-every 1 --save-every "${SAVE_EVERY:-1000}" --output "$train_output" "$@" \
  2>&1 | tee -a "$train_output/train.log"
