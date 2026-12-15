# Moshi Full-Duplex Fine-Tuning

Experimental speech-to-speech training with user audio as context and paired
assistant text and audio as targets. A pretrained text backbone supplies the
Temporal Transformer; Moshi supplies the audio embeddings and Depth Transformer.
This is not fine-tuning a complete pretrained Moshi dialogue checkpoint.

The current workflow accepts stereo WAV paths, extracts assistant word timing
online with frozen Cohere Transcribe 2 Nano, encodes both channels with frozen Mimi,
and updates the assistant text/audio model. Each DDP rank owns its models.

## Install

Use Python 3.11+ and a matching CUDA-enabled PyTorch/TorchAudio installation.
Run commands from the repository root with your training environment activated.

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install --no-deps -e thirdparty/moshi/moshi
# Optional; used by the 8GB example below.
python -m pip install -r requirements-8bit.txt
```

Moshi is installed with `--no-deps` because its package dependency limits differ
from this project's Transformers stack. Cohere uses Transformers and the
Hugging Face model cache; it does not require a submodule.

## Prepare data

One recording per JSONL line. Default channels are assistant=0, user=1.

```jsonl
{"audio_path": "/datasets/dialogue/0001.wav"}
{"audio_path": "/datasets/dialogue/0002.wav"}
```

No transcript, duration, or turn boundaries are required. The checked-in
`train_data/dailytalk.audio_paths.jsonl` contains machine-specific absolute
paths; replace them for another machine. See [data preparation](docs/data.md).

## Start training

Two-GPU resident-model setup, using the small Depth configuration tested on
RTX 3070 8GB GPUs. Set paths for your environment:

```bash
TRAIN_PYTHON="$(command -v python)" \
TRAIN_MODEL=models/SmolLM2-135M \
TRAIN_MANIFEST=train_data/dailytalk.audio_paths.jsonl \
ALIGNMENT_MODEL=CohereLabs/cohere-transcribe-2.0-nano \
OPTIMIZER=adamw8bit \
EXTRACTION_BATCH_SIZE=2 TRAIN_BATCH_SIZE=1 GRAD_ACCUM=4 \
bash scripts/train_online.sh
```

The launcher defaults to 100,000 microsteps and keeps Cohere and Mimi on each
rank's GPU. The verified run completed four microsteps, one optimizer update,
validation, and checkpoint saving; a 100,000-step run is not yet validated.
See [training](docs/training.md) before starting a large corpus.

## Generate a sample

Use a checkpoint that exists; `00001000` below means microstep 1,000.

```bash
NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO CUDA_VISIBLE_DEVICES=0 \
python infer_full_duplex.py \
  --checkpoint runs/resident_ddp_online/checkpoint_00001000.pt \
  --audio /datasets/dialogue/0001.wav \
  --max-seconds 6 --tail-seconds 2 --device cuda --greedy \
  --output outputs/sample.json
```

Outputs are assistant text/events and a stereo WAV: assistant=0, user=1.
See [inference](docs/inference.md) for decoding and model-path overrides.

## Documentation

| Topic | Contents |
| --- | --- |
| [Data](docs/data.md) | Channels, manifests, online alignment, legacy sidecars |
| [Training](docs/training.md) | DDP, extraction batch, accumulation, metrics, checkpoints |
| [Architecture](docs/architecture.md) | Temporal/Depth model, timing, targets, losses |
| [Inference](docs/inference.md) | Generation, output schema, smoke demo |
| [Troubleshooting](docs/troubleshooting.md) | Memory, 8-bit optimizer, streaming Mimi, environment |

Regression checks: `python -m unittest discover -s tests -v`.
