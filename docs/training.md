# Training guide

[README](../README.md) · [Data](data.md) · [Architecture](architecture.md) · [Troubleshooting](troubleshooting.md)

Run from the repository root. Install the project first; the examples below
use the English EmiliaDuplex QA split and the LFM3-1.7B backbone.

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
local GPU. DDP wraps the trainable objective. The data loader decodes
EmiliaDuplex stereo FLAC from Parquet and Cohere runs in the training process.
The reference configuration keeps Mimi and Cohere on the rank's GPU.

```bash
bash scripts/train_emliaduplex.sh
```

The reference setup uses one GPU, extraction and training batches of four,
gradient accumulation of two, and AdamW. The Depth Transformer uses dimension
1024, 16 heads, four layers, FFN 4096 and four codebooks. Validation holds out
0.1% of eligible session groups. Use a fresh output directory for a new run.

## Running EmiliaDuplex command

The live process was launched from
`/home/ysw/Documents/eee/moshi_fd_self_align` at revision `b7e2332`.
This example adapts the command observed on 2026-12-18 to use the repository-relative
model directory. Run it from the repository root.
The current checkout's launchers use the same arguments by default, with a
dataset-specific source and output path for each corpus.

```bash
NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO \
OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True \
/home/ysw/Documents/anaconda3/envs/moshi_finetune/bin/python \
  -u -m torch.distributed.run --standalone --nproc_per_node=1 \
  train_full_duplex.py \
  --emiliaduplex-root /home/ysw/Documents/DB/EmiliaDuplex/validation \
  --emiliaduplex-language en \
  --model models/LFM3-1.7B \
  --disable-lfm3-triton --online-extraction \
  --alignment-model CohereLabs/cohere-transcribe-2.0 --alignment-language en \
  --extraction-batch-size 4 --batch-size 4 --grad-accum 2 \
  --text-only-fraction 0.5 --gradient-checkpointing --mimi-chunk-seconds 1 \
  --depformer-dim 1024 --depformer-heads 16 --depformer-layers 4 \
  --depformer-ffn-dim 4096 --num-codebooks 4 \
  --audio-loss-weight 0.1 --text-loss-weight 1 --semantic-loss-weight 100 \
  --text-padding-weight 0.5 --learning-rate 2e-4 --temporal-learning-rate 2e-5 \
  --optimizer adamw --steps 100000 --num-workers 0 \
  --min-duration 5 --max-duration 150 \
  --valid-ratio 0.001 --valid-every 500 --valid-batches 4 \
  --log-every 1 --save-every 1000 --output runs/lfm3_emilia_en_moshi_alignment
```

The running revision used a seeded row split with 59,624 training and 60
validation rows. Fresh runs in this checkout use session-based splitting,
alignment quality filters and 30% text input masking. Use the running revision
when the original training behavior is required.

## Batch and update accounting

Three independent controls matter:

| Control | Meaning | EmiliaDuplex launcher default |
| --- | --- | --- |
| `--extraction-batch-size` | Recordings accumulated for Cohere, per rank | 4 |
| `--batch-size` | Examples in one forward/backward microbatch, per rank | 4 |
| `--grad-accum` | Microsteps per optimizer update | 2 |

The extraction size must be a positive multiple of training batch size. An
extraction batch of two can feed two training microbatches of one. It does not
itself multiply the effective optimization batch.

For full microbatches:

```text
effective examples/update = world_size × training_batch_size × grad_accum
```

| GPUs | Train batch/rank | Accumulation | Effective examples/update |
| --- | --- | --- | --- |
| 1 | 4 | 2 | 8 |
| 2 | 2 | 2 | 8 |
| 2 | 2 | 4 | 16 |

Moving from batch 1 to batch 2 while preserving effective batch 8 requires
accumulation 4→2. It can still increase peak memory. Accumulation reduces the
microbatch requirement, not model or optimizer state memory. Short final
batches can have fewer examples, so the formula is nominal rather than exact
for every update.

`--steps` counts microsteps, not optimizer updates. With accumulation 2,
100,000 microsteps normally mean 50,000 updates. A final partial accumulation
is also stepped. Logging, validation, checkpoint names, and save intervals use
microstep counts.

## Launcher controls

Edit the training options directly in the script you run. Each launcher has its own copy of the EmiliaDuplex settings.
The Python and model paths point to the reference machine. The launcher uses
one GPU. Append CLI options to override individual settings for one run.
Use `TRAIN_OUTPUT` to select the directory for checkpoints and `train.log`.

## Short training run

Run a few microsteps on EmiliaDuplex with a separate output directory. This
exercises online extraction, an optimizer update, validation and checkpoint saving.

```bash
TRAIN_OUTPUT=runs/lfm3_emilia_en_smoke \
bash scripts/train_emliaduplex.sh --steps 2 --save-every 2 \
  --extraction-batch-size 1 --batch-size 1 --text-only-fraction 0 \
  --data-limit 64 --valid-every 2 --valid-batches 1
```

Omit `--data-limit` for full-corpus training.

## Optimizer and model loading

`--optimizer adamw` uses PyTorch AdamW. `--optimizer adamw8bit` uses bitsandbytes
and requires CUDA plus `requirements-8bit.txt`. Model weights retain their
precision; large optimizer states are quantized. Smaller tensors retain FP32
states. Both choices preserve Temporal LR `2e-5`, new-module LR `2e-4`, betas
`(0.9, 0.95)`, and weight decay `0.1`.

The missing reference Temporal model at `models/LFM3-1.7B` is
downloaded by rank 0; other ranks wait. LFM3 remote code is trusted by default
unless overridden. The launcher uses `CohereLabs/cohere-transcribe-2.0`, which is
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
tensorboard --logdir runs/lfm3_emilia_en_moshi_alignment/tensorboard
```

## Resume training

Append `--resume PATH` to the original training command and keep the original
data sources, optimizer type, batch settings, seed, filters and rank count.
Use the same software and unchanged source files. The training target is
absolute. With a checkpoint at 7,000 and `--steps 100000`, the next microstep
is 7,001. Training after the last completed checkpoint must be repeated.

```bash
TRAIN_OUTPUT=runs/continued \
bash scripts/train_emliaduplex.sh \
  --resume runs/lfm3_emilia_en_moshi_alignment/checkpoint_00007000.pt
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

### Migrate the running EmiliaDuplex checkpoint

The running revision stores checkpoints without a sampler cursor or RNG
state. Keep the original `config.json` and `split.json` beside the checkpoint.
For the first epoch only, `--legacy-emilia-order` estimates the original
PyTorch shuffle using the original seed and loader initialization. It assumes
one GPU, equal extraction and training batch sizes, unchanged dataset order,
no rejected rows after extraction, and a completed accumulation window.
The original order cannot be verified from those files. The legacy path keeps
the original alignment behavior and reads the saved masking configuration.

Use a completely written checkpoint and a separate output directory.

```bash
LIVE_RUN="$HOME/Documents/eee/moshi_fd_self_align/runs/lfm3_emilia_en_moshi_alignment"
TRAIN_OUTPUT=runs/lfm3_emilia_continued \
bash scripts/train_emliaduplex.sh \
  --resume "$LIVE_RUN/checkpoint_00008000.pt" --legacy-emilia-order
```

At step 8,000 this skips 32,000 of the 59,624 shuffled training rows. Subsequent
checkpoints store the actual order and cursor. Omit `--legacy-emilia-order`
when resuming one of those checkpoints. The next epoch uses the new sampler.

## Earlier verification

The earlier DailyTalk stability test used SmolLM2, a smaller Depth Transformer,
Cohere Nano and 8-bit AdamW on two RTX 3070 GPUs. It completed 32 microsteps
and saved validation checkpoints at steps 16 and 32. Treat those measurements
as specific to that setup when sizing the EmiliaDuplex LFM3 run.
