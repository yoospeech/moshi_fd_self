# Inference and sample generation

[README](../README.md) · [Training](training.md) · [Architecture](architecture.md)

Inference encodes the selected user waveform with frozen Mimi, force-feeds its
codebooks, generates assistant text **and audio**, and decodes assistant
codebooks into a waveform. Cohere and alignment sidecars are not needed.

## Run a short sample

Run from the repository root after installing the project. Choose an existing
checkpoint from your run:

```bash
CUDA_VISIBLE_DEVICES=0 NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO \
python infer_full_duplex.py \
  --checkpoint runs/resident_ddp_online/checkpoint_00001000.pt \
  --audio /datasets/dialogue/0001.wav \
  --user-channel 1 --duration-seconds 8 \
  --device cuda --greedy \
  --output outputs/sample.json
```

The adjacent `config.json` is loaded automatically. If the stored Temporal path
belongs to another machine, add `--model models/SmolLM2-135M` (or the same
backbone used in training). Do not substitute a different architecture.
The model checkpoint is memory-mapped on CPU before its weights are loaded.

For LFM3 on a machine where its Triton convolution cannot compile, add
`--disable-lfm3-triton`. This option is LFM3-specific and should not be included
in a SmolLM2 command.

## Decoding controls

| Option | Meaning |
| --- | --- |
| `--user-channel` | Input channel; default 1 for stereo user audio |
| `--duration-seconds` | Total audio duration in seconds, defaulting to the input length |
| `--repeat-penalty` | Subtract from previously seen word-start logits after the same word. Defaults to 0. The local launcher uses 3. |
| `--greedy` | Argmax decoding; ignores temperature and top-k |
| `--text-temperature`, `--text-top-k` | Text sampling; defaults 0.7 and 25 |
| `--audio-temperature`, `--audio-top-k` | Codebook sampling; defaults 0.8 and 250 |
| `--seed` | Sampling seed; default 42 |
| `--mimi-device` | Optional codec device distinct from the generation model |
| `--audio-output` | Override WAV path; otherwise the JSON path with `.wav` |

For a mono user WAV, select `--user-channel 0`. Mono with the default channel
also falls back to channel 0 with a warning. Input is resampled to Mimi's
24kHz clock. For a 14-second session, `--duration-seconds 14` supplies silence
after a shorter file ends or truncates a longer file. This controls audio
duration independently of processing speed.

Without `--greedy`, text and audio are sampled independently using their
configured temperatures/top-k. Text and audio generation continue through every
input frame, including optional silence.
PAD, EPAD and any sampled EOS do not stop generation. Only the final
acoustic delay flush forces text to PAD.

### Repetition penalties (WAV CLI and microphone server)

Both entry points accept these optional controls, including with greedy decoding:

```bash
--text-repetition-penalty 1.1 --text-repetition-window 64 \
--audio-repetition-penalty 1.02 --audio-repetition-window 16
```

These are experimental comparison settings, not tuned quality recommendations.
Both penalties default to `1.0` (disabled), preserving previous decoding.
Values must be finite and at least 1; windows must be positive integers.
Repeated positive logits are divided by the penalty, negative logits multiplied,
before temperature/top-k/argmax. A token is penalized once regardless of its
frequency in the window. History uses only already-generated tokens.

Text history counts ordinary tokens, excluding PAD, EPAD, EOS and INIT.
Each assistant audio codebook has its own history of generated tokens over
the last 16 frames by default (1.28 seconds at 12.5Hz). User audio and forced
startup/flush tokens are not penalized or added to histories. Audio penalties
can suppress legitimate silence/sustained sounds; enable only for A/B listening.
Every microphone connection starts with fresh histories. WAV output JSON records
all four settings under `decoding`; WebSocket `ready` also includes them.

The text rule follows Moshi's Rust multistream implementation. Audio repetition
penalties are a repository-specific experiment, not an upstream Moshi default.

## Output contract

The stereo WAV contains generated assistant speech on channel 0 and the selected
user waveform, including any added silence, on channel 1. It is 24kHz and is trimmed or
padded to the session length.

| JSON field | Meaning |
| --- | --- |
| `checkpoint_step` | Training microstep stored in the checkpoint |
| `assistant_text`, `transcript.assistant_text` | Readable generated text |
| `channels.assistant_text.events` | Text tokens/PAD/EPAD with frame and time |
| `stream_order`, `delay_pattern` | Actual stream layout and interleaving |
| `decoding` | Sampling configuration and seed |
| `turns` | One assistant summary spanning first/last lexical event |

`turns` is a summary of generated text timing, not diarization or recovered
conversation turns. No user transcript is produced. For four codebooks, the
delay pattern is `[0, 0, 1, 1, 1, 0, 1, 1, 1]`.

## End-to-end smoke demo

```bash
DEMO_PYTHON="$(command -v python)" \
DEMO_MODEL=models/SmolLM2-135M \
bash scripts/demo_online.sh
```

This separate script expects the checked-in DailyTalk paths to exist. It trains
four microsteps on six-second crops with Cohere CPU offload and ordinary AdamW,
then runs checkpoint inference. It writes under `runs/online_ddp_smoke` and
`outputs/online_smoke_demo.*`; rerunning it reuses those locations.
`EXTRACTION_BATCH_SIZE` and `TRAIN_BATCH_SIZE` override its default 8 and 2.
This demo is not the resident long-training launcher.

The flow follows the Mimi encode/generate/decode API pattern in
[Kyutai's Moshi examples](https://github.com/kyutai-labs/moshi/tree/main/moshi),
using this repository's custom Temporal/Depth checkpoint. Upstream pretrained
Moshi checkpoints and `LMGen` are not drop-in substitutes for this model.

## Limits to interpreting a sample

The WAV CLI uses the Temporal KV cache by default; `--no-kv-cache` selects
the full-prefix reference loop. Both the WAV CLI and microphone server stream Mimi frame by frame.

## Local microphone demo

```bash
CUDA_VISIBLE_DEVICES=0 NO_TORCH_COMPILE=1 NO_CUDA_GRAPH=1 USE_HUB_KERNELS=NO \
python demo_server.py \
  --checkpoint runs/resident_ddp_online/checkpoint_00060000.pt
```

Open http://127.0.0.1:8998 and click Start (시작). Use headphones. The demo
Settings panel loads the server's defaults and allows per-session overrides
for both penalties, both windows and greedy/sampling decoding. Changes apply
when Start is clicked; controls are locked while connected and unlocked after
Stop. Browser overrides do not modify server defaults. Penalties are limited
to 1–10 and windows to 1–4096 in the web demo, with server-side validation.
The status line shows the settings actually acknowledged by the server.

The demo
requires a browser supporting a 24kHz AudioContext. Remote microphone access
requires HTTPS or an SSH port forward to localhost; the server binds only
localhost by default. There is no public tunnel or authentication.

Only one session is accepted at a time. Each connection resets Temporal KV
cache, delayed audio buffers and Mimi streaming state. Sessions default to
60 seconds (`--max-session-seconds`), with the model context as a hard limit.
Greedy decoding is the default; `--sample` enables sampling. Cohere is not
loaded. User audio arrives as float32 PCM, assistant audio returns as float32
PCM, both at 24kHz. The acoustic delay introduces one frame of output startup.
The browser ends a session if inference falls more than roughly 2 seconds
behind input, rather than accumulating unbounded lag. This is a minimal
single-user demo, not the upstream Moshi server or a production service.

For a headless WebSocket check against a running server:

```bash
python scripts/test_demo_server.py \
  --audio /data/db/daily-talk-contiguous/data_stereo/0.wav
```

This saves the generated waveform and reports wall time / generated duration
(real-time factor). It does not test browser microphone permissions, physical
audio playback, or subjective speech quality.

The CLI reads the file into memory and processes one Mimi frame at a time
(80 ms at 12.5 Hz). Each step encodes user audio and advances the Temporal
model with its cache. Mimi decodes each assistant frame as soon as all its
codebooks are available. The CLI prints words at EPAD boundaries during generation and
writes the complete JSON and stereo WAV at the end.

The initial token already precedes the first user frame in this model's
training sequence, so the loop consumes each input frame once. It pads a
partial final frame, flushes delayed codebooks and trims the WAV to the
session length. The cache grows with the sequence. File inference does
not guarantee real-time playback.

Checkpoints must have compatible `text_context_mode`, codebook count, and
delay pattern. Old five-stream/text-only checkpoints cannot be loaded as the
current nine-stream model. A model trained with audio loss disabled does not
have a validated assistant audio generator. Very short smoke training is
expected to yield poor text and audio even when the pipeline works.
