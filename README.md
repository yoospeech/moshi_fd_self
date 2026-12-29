# Moshi Full-Duplex Fine-Tuning with EmiliaDuplex

[SpokenQA 실험 결과](docs/spokenqa-results.md) · [검증 계획](docs/spokenqa-evaluation.md) · [Continuation + TTS](docs/continuation-tts.md)

Train a model to generate assistant speech and text while listening to a user.
This guide uses English EmiliaDuplex conversations, an LFM3-1.7B text backbone
and a Moshi Depth Transformer. The trainer reads stereo FLAC directly from
Parquet. No WAV export or JSONL manifest is required for training.

| EmiliaDuplex input | Training role |
| --- | --- |
| Channel 0 · user | Mimi audio tokens provide context. The model does not predict this channel. |
| Channel 1 · assistant | Mimi audio tokens and Cohere-aligned text are the prediction targets. |

Both channels are resampled together to 24 kHz. Frozen Mimi and Cohere models
run on each training rank. The trainable model predicts text and four audio
codebooks at 12.5 frames per second.

## 1. Install

Run these commands from the repository root in a Python 3.11+ environment
with matching CUDA builds of PyTorch and TorchAudio.

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install --no-deps -e thirdparty/moshi/moshi
```

The Moshi package has different dependency limits from this project's
Transformers stack, so install it with `--no-deps`. The example uses AdamW.
For optional 8-bit AdamW, install `requirements-8bit.txt` as well.

## 2. Select the English QA data

The running command passes `~/Documents/DB/EmiliaDuplex/validation` to
the loader. It searches recursively and reads the English rows from the
Parquet files under `validation/qa/`.

```bash
export EMILIADUPLEX_ROOT="$HOME/Documents/DB/EmiliaDuplex/validation"
export EMILIADUPLEX_LANGUAGE=en
find "$EMILIADUPLEX_ROOT" -type f -name '*.parquet' | wc -l
```

**The directory name and the training split are separate.** This experiment
uses the corpus's `validation/qa` files for both training and internal validation.
Keep a separate evaluation set if you need an independent benchmark.

The loader filters by language and duration before splitting. New runs group
rows by `parent_session_id`, falling back to `session_id` when missing. The
launcher holds out 0.1% of groups, with at least one group on each side.
See [data preparation](docs/data.md) for the schema and other datasets.

## 3. Train on one GPU

Keep the exports from step 2 for sample generation. Edit the Python and dataset
paths in `scripts/train_emliaduplex.sh` for your machine. All four launchers
use `models/LFM3-1.7B` relative to the repository root. When the model is
missing, rank 0 downloads `LiquidAI/LFM3-1.7B` from Hugging Face into that
directory. Use a fresh output directory for a new experiment. See
[per-dataset launchers](docs/data.md#dataset-launchers) for the other inputs.

```bash
export TRAIN_OUTPUT=runs/lfm3_emilia_en_moshi_alignment

bash scripts/train_emliaduplex.sh
```

| Setting | Effect |
| --- | --- |
| Extraction batch 4, training batch 4, accumulation 2 | Up to 8 examples per optimizer update on one GPU |
| Text-only fraction 0.5 | Two examples per full microbatch keep text targets without audio conditioning or audio loss |
| Depth Transformer | Dimension 1024, 16 heads, 4 layers, FFN dimension 4096 |
| Validation and saving | Validate every 500 microsteps for up to 4 batches. Save every 1,000 microsteps at an optimizer boundary. |

The launcher uses LFM3-1.7B, Cohere Transcribe 2, one GPU, AdamW, and a 5–150
second duration filter. It enables the PyTorch convolution fallback for LFM3. Cohere
transcribes the assistant channel by default. To align the supervised assistant
turn text instead, append `--emiliaduplex-use-turn-text` to the launch command.

The reference command uses audio loss weight 0.1, text loss weight 1.0,
semantic codebook weight 100 and text padding weight 0.5. See the
[full running command and environment](docs/training.md#running-emiliaduplex-command).
New runs from this checkout apply session-based splitting, alignment quality
filters and 30% masking of eligible text inputs.

## 4. Monitor and resume

The running job writes to the `moshi_fd_self_align` checkout.

```bash
LIVE_RUN="$HOME/Documents/eee/moshi_fd_self_align/runs/lfm3_emilia_en_moshi_alignment"
tail -n 5 "$LIVE_RUN/train.log"
tensorboard --logdir "$LIVE_RUN/tensorboard"
```

To continue an existing checkpoint from the running job in this checkout, use
[the migration instructions](docs/training.md#migrate-the-running-emiliaduplex-checkpoint).
For checkpoints created by this checkout, append `--resume PATH` to the
original launch command. Keep the same data, batch settings and GPU count.

## 5. Generate a response from a held-out conversation

For the single-source run above, export the user channel from the first
held-out row. This example reads the same filtered index used by training.
Run it after `split.json` exists, with the same environment as steps 2–3.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

import soundfile as sf
from full_duplex.emiliaduplex import EmiliaDuplexDataset

run = Path(os.environ["TRAIN_OUTPUT"])
split = json.loads((run / "split.json").read_text())
data = EmiliaDuplexDataset(
    os.environ["EMILIADUPLEX_ROOT"], None, text_padding_id=0, text_epad_id=1,
    language=os.environ["EMILIADUPLEX_LANGUAGE"],
    min_duration=float(os.environ.get("MIN_DURATION", "5")),
    max_duration=float(os.environ.get("MAX_DURATION", "150")),
)
assert len(data) == split["sources"][0]["size"], "Check the dataset and filters"
item = data[split["valid_indices"][0]]
sf.write(run / "user.wav", item["waveform"].numpy(), data.sample_rate)
print(item["id"], run / "user.wav")
PY
```

Choose an existing checkpoint and keep its `config.json` alongside it.
The following command takes the first 14 seconds of the mono user track,
padding shorter inputs with silence.

```bash
NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO \
python infer_full_duplex.py \
  --checkpoint "$TRAIN_OUTPUT/checkpoint_00001000.pt" \
  --audio "$TRAIN_OUTPUT/user.wav" --user-channel 0 \
  --duration-seconds 14 --device cuda --disable-lfm3-triton --greedy \
  --output "$TRAIN_OUTPUT/response.json"
```

`response.json` contains assistant text and token events. **The output WAV
reverses the EmiliaDuplex channel order.** In `response.wav`, channel 0 is
the generated assistant and channel 1 is the input user.

## Further reading

- [Training and checkpoint settings](docs/training.md)
- [Model architecture, timing and losses](docs/architecture.md)
- [Inference and microphone demo](docs/inference.md)
- [Troubleshooting](docs/troubleshooting.md)

Run regression tests with `python -m unittest discover -s tests -v`.
