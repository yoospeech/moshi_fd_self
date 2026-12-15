#!/usr/bin/env bash
# Run from the project root. Requires the moshi_tiny environment.
set -euo pipefail
demo_python="${DEMO_PYTHON:-/data/util/anaconda3/envs/moshi_tiny/bin/python}"
demo_model="${DEMO_MODEL:-models/SmolLM2-135M}"
demo_extraction_batch="${EXTRACTION_BATCH_SIZE:-8}"
demo_train_batch="${TRAIN_BATCH_SIZE:-2}"
demo_model_args=()
if [[ "$demo_model" == *LFM3* || "$demo_model" == *lfm3* ]]; then
  demo_model_args+=(--disable-lfm3-triton)
fi
export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH="${NO_CUDA_GRAPH:-1}"
export USE_HUB_KERNELS=NO
export PYTORCH_ALLOC_CONF=expandable_segments:True

"$demo_python" -m torch.distributed.run --standalone --nproc_per_node=2 \
  train_full_duplex.py \
  --manifest train_data/dailytalk.audio_paths.jsonl \
  --online-extraction --extraction-batch-size "$demo_extraction_batch" --alignment-language en \
  --alignment-cpu-offload \
  --model "$demo_model" "${demo_model_args[@]}" --batch-size "$demo_train_batch" --grad-accum 1 \
  --steps 4 --data-limit 20 --crop-seconds 6 --num-workers 0 \
  --depformer-dim 128 --depformer-heads 4 --depformer-layers 2 \
  --depformer-ffn-dim 512 --valid-every 4 --valid-batches 1 \
  --log-every 1 --save-every 4 --output runs/online_ddp_smoke

"$demo_python" infer_full_duplex.py \
  --checkpoint runs/online_ddp_smoke/checkpoint_00000004.pt \
  --audio /data/db/daily-talk-contiguous/data_stereo/0.wav \
  --max-seconds 6 --tail-seconds 0 --device cuda --greedy "${demo_model_args[@]}" \
  --output outputs/online_smoke_demo.json
