# Data preparation

[README](../README.md) · [Training](training.md) · [Architecture](architecture.md)

## Recording contract

One sample is a conversation on a shared time axis. Training requires separate
user and assistant channels, with silence preserved between utterances. Default
mapping is assistant channel 0 and user channel 1; channel indices are zero-based.
Do not average stereo to mono or independently trim the channels. Doing so loses
speaker separation or changes the response timing the model is learning.

`sphn` loads training audio at 24kHz. Cohere receives the assistant channel
resampled to 16kHz. Durations and frame counts come from the loaded waveform.
Mono input is supported for inference, not for this paired training loader.

## Online JSONL

The only required field is `audio_path`:

```jsonl
{"audio_path": "/datasets/dialogue/0001.wav"}
{"audio_path": "stereo/0002.wav", "language": "en"}
```

Relative paths resolve against the JSONL directory, not the shell working
directory. Optional fields:

| Field | Meaning | Default |
| --- | --- | --- |
| `assistant_text` | Full assistant-channel transcript for forced alignment | ASR transcription |
| `language` | Cohere language code for this recording | `--alignment-language`, otherwise automatic |
| `assistant_channel` | Assistant waveform and audio target channel | `0` |
| `user_channel` | User audio context channel | `1` |

`duration`, `user_text`, and `turns` are not used by the online loader. A legacy
`path` key is accepted as a fallback; use `audio_path` for new datasets.

```json
{
  "audio_path": "stereo/0003.wav",
  "assistant_text": "The complete assistant speech across this recording.",
  "language": "en",
  "assistant_channel": 0,
  "user_channel": 1
}
```

Known text must cover the assistant channel only and retain utterance order.
An absent or blank `assistant_text` selects transcription with word timestamps.
The pipeline derives the assistant text timeline from these timestamps; it
does not require turn labels or perform speaker diarization.

## What online extraction does

Workers load WAVs. The parent training process accumulates
`--extraction-batch-size` recordings, then runs Cohere on the rank's GPU.
Samples with known text use encoder alignment; samples without text use
generation plus alignment logits. A mixed extraction batch therefore makes
separate model calls for those two groups. Long recordings may also be split
internally by the Cohere processor and reassembled on the original timeline.

Prepared examples are split into training microbatches and discarded after use.
Transcripts and word timing are regenerated on later epochs. Only model weights
use the Hugging Face disk cache; there is no transcript cache in this path.
Existing JSON sidecars and `user_hyp` fields are ignored.

At 12.5Hz, consecutive word BPE pieces can collide. Online mode shifts lexical
pieces to later free frames instead of dropping a sample. This can move text
targets away from the original acoustic word start; inspect this behavior on
fast speech and languages with many BPE pieces per word.

## Corpus checks before long training

Online mode applies `--min-duration` and `--max-duration` before the
train/validation split. Defaults are 5 and 200 seconds, inclusive. File lengths
are probed with `sphn.durations`; the waveform is not loaded into training
tensors during this scan. A manifest `duration` is not trusted in place of the
actual file length. Missing/unreadable lengths fail early with the file path.
The log reports retained hours and the number rejected by duration.

`--max-duration 45` excludes recordings over 45 seconds; it does not truncate
or subdivide them. Feed existing segmentation outputs into the manifest if
you want those segments trained individually. Filtering is based on the file
length before smoke cropping. `--data-limit` selects the first N candidate
rows before this filter. Reported hours account for smoke cropping when used.

Online mode still does not apply legacy word-rate, timestamp-coverage, or
lexical-collision rejection filters.

The online loader itself does not subdivide recordings. Prepare reasonably
bounded conversation segments using your existing data pipeline. Keep both
channels on the same sample boundaries, retain response context, and avoid
cutting through words. A single very long recording can exhaust memory even
with a small batch. Preserve overlaps when they occur naturally.

Check channel identity, missing/corrupt files, clipping, silence-only channels,
and transcription errors. ASR output is a pseudo-label, not a human reference.
Evaluate timing and transcription quality on a small manually checked sample.

The current trainer randomly splits rows into train and validation sets. It
does not enforce speaker, session, or source-dialogue separation. Prevent
duplicate/adjacent segments of the same conversation from leaking across
evaluation splits; grouped evaluation requires additional split handling.

`--data-limit` and `--crop-seconds` are smoke controls, not corpus preparation.
Cropping with a nonempty full-length `assistant_text` is rejected.

## Legacy sidecar mode

Without `--online-extraction`, the loader expects this different schema:

```jsonl
{"path": "data_stereo/406.wav", "duration": 12.34}
```

The adjacent `data_stereo/406.json` must contain assistant word alignments:

```json
{"alignments": [["Hello", [2.3, 2.7], "SPEAKER_MAIN"]]}
```

The sidecar's entire alignment list is treated as the assistant target; the
speaker string is not used to select a role. Defaults from the training CLI
retain 5–200s recordings, at least five words, 0.5–2.5 words/s, valid timestamps,
5–80% coverage, and no BPE collision. The strict collision filter differs from
online shifting.

`scripts/transcribe_user_hyp.py` is a separate legacy user-channel utility.
It expects `path` and produces `user_hyp`/user sidecars; it is not part of the
current assistant-target online training path.

## otoSpeech full-duplex 280h

Install the project as described in the README, including requirements.txt.
Accept the [dataset access conditions](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h)
with the account used on the training server. Run from the repository root.

```bash
hf auth login
python -m scripts.check_otospeech
```

The check downloads only `data/train/shard-000150.tar` (about 127 MB) into
the Hugging Face cache. To use an existing shard offline, pass the tar path
as the first argument. It reports session and clip counts, decodes every
retained clip with two workers, checks sample counts and finite values, and
prints per-channel RMS. It loads no models. Use `--num-workers 0` to debug
without shared memory.

For training, point at a local directory of uncompressed tar shards containing
at least two usable sessions. A single tar path also works when it contains
enough sessions. Example for one training step with online transcription:

```bash
python train_full_duplex.py --otospeech --manifest /datasets/otospeech/data/train \
  --min-duration 5 --max-duration 45 --batch-size 1 --extraction-batch-size 1 \
  --text-only-fraction 0 --steps 1 --output runs/otospeech_check
```

Each FLAC is paired with its same-stem JSON inside the tar. The loader reads
48 kHz stereo headers to index the audio, excludes redacted intervals from
both channels, and divides each remaining span into consecutive clips.
A tail shorter than the minimum is discarded. Cuts can fall within words.
Set the maximum explicitly as the training CLI defaults to 200 seconds.
`--data-limit` counts source sessions before filtering. The validation ratio
applies to unique session IDs, so clip counts can differ from that ratio.

The assistant role defaults to channel 0 and the user to channel 1. These
roles are assigned for training. Use `assistant_channel=1` in Python to swap.
The loader resamples both channels to 24 kHz. Use `collate_raw_audio` with
`OnlineExtractionBatches` to generate the missing word timestamps and call
`collate_dailytalk`. The CLI enables this automatically with `--otospeech`.
