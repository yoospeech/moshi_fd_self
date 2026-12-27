#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export TRAIN_OUTPUT="${TRAIN_OUTPUT:-runs/lfm3_emilia_spokenqa_overfit32}"
data_dir="${OVERFIT_DATA_DIR:-${TRAIN_OUTPUT}/overfit_data}"
source_dir="${QA_ROOT:-/home/ysw/Documents/DB/EmiliaDuplex/validation/qa}"
model_dir="${SPOKENQA_MODEL:-/home/ysw/Documents/eee/moshi_fd_self/models/LFM3-1.7B}"
python_bin=/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python

if [[ ! -s "$data_dir/qa.parquet" || ! -s "$data_dir/items.json" ]]; then
  "$python_bin" scripts/prepare_spokenqa_overfit.py "$source_dir" "$data_dir"
fi

QA_ROOT="$data_dir" exec bash scripts/train_emliaduplex_spokenqa.sh \
  --model "$model_dir" --emiliaduplex-use-turn-text \
  --batch-size 4 --extraction-batch-size 4 --grad-accum 1 \
  --valid-ratio 0.03 --min-words 1 --min-words-per-second 0 \
  --max-words-per-second 10 --min-speech-coverage 0 --max-speech-coverage 1 \
  --steps 300 --valid-every 100 --save-every 100 "$@"
