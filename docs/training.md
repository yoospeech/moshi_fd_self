# Training guide

[README](../README.md) · [Data](data.md) · [Architecture](architecture.md) · [Troubleshooting](troubleshooting.md)

Run from the repository root. Install the project first; the examples below
use `python` from the activated environment, not a machine-specific Conda path.

## Text input masking

Training fixes the masking probability at 30% per eligible Temporal input text
token (independent random draws, not an exact 30% quota per batch). The selected
text embeddings are zeroed, without replacing token IDs with PAD or changing
attention masks. PAD, EPAD, INIT, absent frames and tokenizer special tokens
(including EOS) are protected. Original text targets, loss masks/weights,
Depth text conditioning and audio inputs/targets are unchanged. Temporal states
still reflect the corrupted context. Validation and inference disable masking.
The configuration records the probability and protected token IDs. Old configs
without these fields remain loadable. This is a local regularization experiment,
not a claim to reproduce the paper's unspecified masking details. It is distinct
from `--text-only-fraction`, which removes audio from selected examples.

## Resident online DDP

Each rank places the trainable model, frozen Mimi, and frozen Cohere on its
local GPU. Only the trainable objective is wrapped in DDP. WAV loading occurs
in DataLoader workers; Cohere extraction executes in the training process.
Do not pass `--mimi-device` in DDP. CPU offload is optional and is not used by
the resident launcher.

For the small Depth configuration tested on two RTX 3070 8GB GPUs:

```bash
TRAIN_PYTHON="$(command -v python)" \
TRAIN_MODEL=models/SmolLM2-135M \
TRAIN_MANIFEST=train_data/dailytalk.audio_paths.jsonl \
TRAIN_OUTPUT=runs/resident_ddp_online \
ALIGNMENT_MODEL=CohereLabs/cohere-transcribe-2.0-nano \
OPTIMIZER=adamw8bit \
EXTRACTION_BATCH_SIZE=2 TRAIN_BATCH_SIZE=2 GRAD_ACCUM=4 \
bash scripts/train_online.sh
```

This starts a new run with all duration-eligible manifest rows and full-length recordings; it
does not resume a previous checkpoint. A 100,000-microstep run is the launcher
default, not a convergence recommendation or a completed benchmark.

The launcher uses Depth dimension 1024, 16 heads, four layers, FFN 4096 and a validation ratio of 0.001.
The raw training CLI defaults are 1024, 16 heads, six layers, FFN 4096.
Keep different architectures in separate output directories. LFM3-1.7B can be
selected with `TRAIN_MODEL=models/LFM3-1.7B`; the launcher adds
`--disable-lfm3-triton`. That larger resident setup has not been validated on
these 8GB GPUs.

## Batch and update accounting

Three independent controls matter:

| Control | Meaning | Resident launcher default |
| --- | --- | --- |
| `--extraction-batch-size` / `EXTRACTION_BATCH_SIZE` | Recordings accumulated for Cohere, per rank | 2 |
| `--batch-size` / `TRAIN_BATCH_SIZE` | Examples in one forward/backward microbatch, per rank | 2 |
| `--grad-accum` / `GRAD_ACCUM` | Microsteps per optimizer update | 4 |

The extraction size must be a positive multiple of training batch size. An
extraction batch of two can feed two training microbatches of one. It does not
itself multiply the effective optimization batch.

For full microbatches:

```text
effective examples/update = world_size × training_batch_size × grad_accum
```

| GPUs | Train batch/rank | Accumulation | Effective examples/update |
| --- | --- | --- | --- |
| 2 | 1 | 4 | 8 |
| 2 | 2 | 2 | 8 |
| 2 | 2 | 4 | 16 |

Moving from batch 1 to batch 2 while preserving effective batch 8 requires
accumulation 4→2. It can still increase peak memory. Accumulation reduces the
microbatch requirement, not model or optimizer state memory. Short final
batches can have fewer examples, so the formula is nominal rather than exact
for every update.

`--steps` counts microsteps, not optimizer updates. With accumulation 4,
100,000 microsteps normally mean 25,000 updates. A final partial accumulation
is also stepped. Logging, validation, checkpoint names, and save intervals use
microstep counts.

## Launcher controls

All variables below are accepted by `scripts/train_online.sh`:

| Variable | Default / effect |
| --- | --- |
| `TRAIN_PYTHON`, `TRAIN_MODEL` | Override the server paths. If absent, the launcher falls back to `python3` and `models/SmolLM2-135M` |
| `TRAIN_MANIFEST` | `train_data/dailytalk.audio_paths.jsonl` |
| `EMILIADUPLEX_ROOT` | If set, read EmiliaDuplex Parquet directly instead of `TRAIN_MANIFEST` |
| `EMILIADUPLEX_LANGUAGE` | `en` when using `EMILIADUPLEX_ROOT`. Explicit `--dataset` sources use all languages unless filtered with `--emiliaduplex-language`. |
| `TRAIN_OUTPUT` | `runs/resident_ddp_online` |
| `CUDA_VISIBLE_DEVICES`, `NUM_GPUS` | Use visible GPUs; launcher defaults to one process per visible GPU and checks the requested count |
| `EXTRACTION_BATCH_SIZE`, `TRAIN_BATCH_SIZE`, `GRAD_ACCUM` | `2`, `2`, `4` |
| `NUM_WORKERS` | `0` by default; avoids forking DataLoader workers after CUDA model initialization |
| `TEXT_ONLY_FRACTION` | `0.5` (set to 0 for batch size 1) |
| `OPTIMIZER` | `adamw`; explicitly choose `adamw8bit` for the tested resident 8GB setup |
| `ALIGNMENT_LANGUAGE` | `en`; individual rows may override it |
| `ALIGNMENT_MODEL` | Launcher fallback: `CohereLabs/cohere-transcribe-2.0`; explicitly select Nano as above. The direct Python CLI defaults to Nano. |
| `TRAIN_STEPS`, `SAVE_EVERY` | `100000`, `1000` microsteps |
| `NUM_WORKERS`, `OMP_NUM_THREADS` | `0`, `4` |
| `MIN_DURATION`, `MAX_DURATION` | `5`, `200` seconds; exclude files outside this inclusive range |

The launcher also enables gradient checkpointing, roughly one-second Mimi
streaming chunks, allocator expandable segments, and compatibility settings
for the tested Python 3.14 environment. It appends console output to
`TRAIN_OUTPUT/train.log`. Use a fresh output directory for a new experiment.

For one GPU, set `NUM_GPUS=1 CUDA_VISIBLE_DEVICES=0`. The launcher still uses
torchrun with a single process. Effective batch then changes accordingly.

## Explicit CLI and short validation run

This verifies resident online extraction on full recordings, including a real
optimizer update. It is not the synthetic `--smoke-test` path:

```bash
CUDA_VISIBLE_DEVICES=0,1 NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO \
OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True \
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  train_full_duplex.py \
  --manifest train_data/dailytalk.audio_paths.jsonl \
  --model models/SmolLM2-135M \
  --online-extraction --alignment-language en --extraction-batch-size 2 \
  --batch-size 1 --grad-accum 4 --text-only-fraction 0 \
  --gradient-checkpointing --mimi-chunk-seconds 1 --optimizer adamw8bit \
  --depformer-dim 128 --depformer-heads 4 --depformer-layers 2 \
  --depformer-ffn-dim 512 \
  --steps 4 --data-limit 20 --num-workers 0 \
  --valid-every 4 --valid-batches 1 --log-every 1 --save-every 4 \
  --output runs/resident_ddp_adamw8bit_test
```

For production runs, omit `--data-limit` and `--crop-seconds`. Check segmentation,
label quality, and split independence in [data preparation](data.md). Online
mode applies duration bounds before splitting; legacy coverage/word filters
remain specific to sidecar mode.

## Optimizer and model loading

`--optimizer adamw` uses PyTorch AdamW. `--optimizer adamw8bit` uses bitsandbytes
and requires CUDA plus `requirements-8bit.txt`. Model weights retain their
precision; large optimizer states are quantized. Smaller tensors retain FP32
states. Both choices preserve Temporal LR `2e-5`, new-module LR `2e-4`, betas
`(0.9, 0.95)`, and weight decay `0.1`.

Known missing Temporal paths `models/SmolLM2-135M` and `models/LFM3-1.7B` are
downloaded by rank 0; other ranks wait. LFM3 remote code is trusted by default
unless overridden. Cohere defaults to `CohereLabs/cohere-transcribe-2.0-nano` and is
loaded via Transformers/Hugging Face cache. Mimi resolves from Kyutai unless
`--mimi-checkpoint` is supplied. Prepare downloads before a long offline run.

New runs initialize lexical text output rows from the pretrained causal LM,
not a random projection. PAD/EPAD remain new rows. Loading an existing dialogue
checkpoint overwrites this initialization with its saved text head; a running
training process is not changed by editing initialization code. Preserve old
runs and use a new output directory to train from the new initialization.

## Metrics and validation

| Console field | What it measures |
| --- | --- |
| `loss` | Total weighted text + audio objective |
| `assistant_text` | PAD-weighted assistant text cross-entropy |
| `assistant_audio` | Semantic-weighted assistant codebook cross-entropy |
| `assistant_np_accuracy` | Assistant token accuracy excluding PAD, including EPAD |
| `assistant_all_accuracy` | Accuracy including PAD; silence can dominate |
| `assistant_rq_accuracy_1..4` | Assistant codebook accuracy, q0/semantic first |
| `audio_acc` | Validation mean accuracy over assistant codebooks |

Use non-PAD accuracy and generated samples alongside loss. Non-PAD accuracy
includes EPAD, so it is not a pure word accuracy, WER, or CER measurement.
Codebook accuracy alone does not establish speech quality.

The current rank-0 validation uses acoustic context on all examples. DDP
training metrics are averaged across ranks at log intervals. The legacy manifest uses a seeded row split. Registered datasets use session groups.
Resume keeps the saved split.

```bash
tensorboard --logdir runs/resident_ddp_online/tensorboard
```

## Resume training

Append `--resume PATH` to the original training command and keep the original
data sources, optimizer type, batch settings, seed, filters and rank count.
Use the same software and unchanged source files. The training target is
absolute. With a checkpoint at 7,000 and `--steps 100000`, the next microstep
is 7,001. Training after the last completed checkpoint must be repeated.

```bash
TRAIN_OUTPUT=runs/continued TRAIN_STEPS=100000 \
bash scripts/train_online.sh --dataset /data/behavior-sd/train \
  --resume runs/original/checkpoint_00007000.pt
```

Rank 0 atomically replaces each checkpoint after an optimizer update. A save
due partway through gradient accumulation waits for the next completed update.
The file contains the model configuration, weights, optimizer (including saved
learning rates), split, epoch, shuffled index order, per-rank offset and PyTorch
RNG state. It also includes the remaining accepted indices and text targets
from a partially consumed extraction batch. Workers may re-read that audio,
but the trainer skips examples already used and does not repeat ASR for the
pending targets. Prefetched samples do not advance the saved cursor.

The loader checks the ordered dataset metadata and training settings on resume.
It does not hash audio payloads. Changing hardware or nondeterministic model
operations can still affect future filtering and training. Use a separate output
directory when branching from an earlier checkpoint. Do not run two writers
against one output directory.

### Migrate the old single-GPU EmiliaDuplex run

The original `to_server_duplexemiliat` files contain no sampler cursor or RNG
state. Keep the original `config.json` and `split.json` beside the checkpoint.
For the first epoch only, `--legacy-emilia-order` estimates the original
PyTorch shuffle using the original seed and loader initialization. It assumes
one GPU, equal extraction and training batch sizes, unchanged dataset order,
no rejected rows after extraction, and a completed accumulation window.
The original order cannot be verified from those files. The legacy path keeps
the original alignment behavior and reads the saved masking configuration.

For the English LFM3 run, set `OLD_RUN` to the original output directory and
activate the original Python environment. Select a completely written file.

```bash
TRAIN_PYTHON="$(command -v python)" NUM_GPUS=1 \
EMILIADUPLEX_ROOT="$HOME/Documents/DB/EmiliaDuplex/validation" \
EMILIADUPLEX_LANGUAGE=en EXTRACTION_BATCH_SIZE=4 TRAIN_BATCH_SIZE=4 \
GRAD_ACCUM=2 MAX_DURATION=150 TRAIN_STEPS=100000 \
TRAIN_OUTPUT=runs/lfm3_emilia_continued \
bash scripts/train_online.sh --disable-lfm3-triton \
  --resume "$OLD_RUN/checkpoint_00007000.pt" --legacy-emilia-order
```

At step 7,000 this skips 28,000 of the 59,624 shuffled training rows. Subsequent
checkpoints store the actual order and cursor. Omit `--legacy-emilia-order`
when resuming one of those checkpoints. The next epoch uses the new sampler.

## What has been verified

After disabling Mimi CUDA Graph capture, the Nano configuration completed
32 microsteps on two RTX 3070 8GB GPUs, including eight AdamW8bit updates,
validation/checkpoint saving at steps 16 and 32, and continued training after
the intermediate validation. It used the full 5–45s-filtered DailyTalk
manifest (2,161 eligible recordings), extraction batch 2, training batch 1,
accumulation 4, and no CPU offload. Training total loss changed from 14.6917
to 11.7958; final one-microbatch validation loss was 11.2194. Non-PAD text
accuracy remained zero. This is a stability check, not a convergence claim
or a full-epoch/long-run guarantee.

The following historical smoke used the larger `cohere-transcribe-2.0` model,
before Nano became the default. It is not a Nano benchmark or proof of
long-run memory stability.

On 2026-12-15, two RTX 3070 8GB GPUs completed resident online extraction batch
2/rank, train batch 1/rank, accumulation 4, full recordings from a 20-row subset,
one AdamW8bit update, validation, and checkpoint saving. Validation total loss
was `14.4495`; non-PAD text accuracy was zero. This establishes execution only.

A separate four-step test used six-second crops and Cohere CPU offload with
ordinary AdamW, then generated a six-second stereo sample. It did not produce
meaningful dialogue. Neither test establishes long-run convergence or quality
on a 300-hour corpus.
