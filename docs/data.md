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

## Select online data by path

Pass one homogeneous training folder per `--dataset`. For example,

```bash
bash scripts/train_online.sh --dataset /data/EmiliaDuplex/validation
bash scripts/train_online.sh --dataset /data/behavior-sd/train --dataset /data/otospeech/train
```

Each adapter recognizes its own input. EmiliaDuplex reads Parquet, Behavior-SD
reads FLAC with SODA sidecars, and otoSpeech reads extracted FLAC or uncompressed
TAR shards. DailyTalk accepts a JSONL file, a folder with one JSONL, or prepared
stereo WAVs. Raw mono utterances require pairing first. To override detection,
pass `--dataset TYPE=PATH`. Run `python train_full_duplex.py --help` for names.

All adapters supply synchronized 24 kHz waveforms to the same alignment,
filtering, Mimi and training code. Each source needs a stable session key.
The split groups by corpus and session across folders, including both otoSpeech
formats. DailyTalk uses `session_id` when provided and the resolved audio path
otherwise. Distinct files from the same conversation need a shared ID.

To add a dataset, subclass `AlignedAudioDataset` with a unique
`dataset_name="..."`, implement `matches(path)`, `session_group(index)` and
the raw audio sample contract as in `behavior_sd.py`, then import the class
in `full_duplex/datasets.py`. Keep format-specific options in the adapter.

## EmiliaDuplex Parquet input

`--dataset emiliaduplex=/data/EmiliaDuplex/validation` reads the
`qa/**/*.parquet` files directly. Install the updated `requirements.txt` first.
Add `--emiliaduplex-language en` to retain English rows only. The resident
training launcher defaults to English when using `EMILIADUPLEX_ROOT`.
Use it with `--online-extraction`; no WAV export or JSONL manifest is needed.
The loader scans duration metadata, then reads embedded stereo FLAC from the
selected row group on demand. EmiliaDuplex channel 0 is the user and channel 1
is the assistant. Both are resampled together from 16 kHz to 24 kHz, with
their shared timing and overlaps preserved. The row language is passed to
Cohere. By default Cohere transcribes the assistant audio. Add
`--emiliaduplex-use-turn-text` to force-align the concatenated supervised
assistant turn texts instead; check transcript fidelity before using this mode.

Example:

```bash
python train_full_duplex.py \
  --dataset emiliaduplex=/data/EmiliaDuplex/validation \
  --online-extraction --max-duration 200 --output runs/emiliaduplex
```

Repeat `--dataset` to combine sources. The trainer groups windows by
`parent_session_id` (or `session_id` when the parent ID is missing)
before splitting. At least two eligible sessions are required.
`--emiliaduplex-root PATH` remains available for single-source runs.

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

At 12.5Hz, consecutive word BPE pieces can collide. Online mode follows the
moshi-finetune default interleaver: a new word replaces any unfinished pieces
from the previous word. Text stays within the recording's audio frame count.
Inspect dropped pieces on fast speech and languages with many BPE pieces per word.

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

Online mode checks word counts, word rate and speech coverage after alignment.
Overlapping subword pieces follow the fixed-clock policy described above.

The JSONL loader does not subdivide recordings. Prepare reasonably
bounded conversation segments using your existing data pipeline. Keep both
channels on the same sample boundaries, retain response context, and avoid
cutting through words. A single very long recording can exhaust memory even
with a small batch. Preserve overlaps when they occur naturally.

Check channel identity, missing/corrupt files, clipping, silence-only channels,
and transcription errors. ASR output is a pseudo-label, not a human reference.
Evaluate timing and transcription quality on a small manually checked sample.

The legacy `--manifest` path randomly splits rows into train and validation sets. It
does not enforce speaker, session, or source-dialogue separation. Prevent
duplicate/adjacent segments of the same conversation from leaking across
evaluation splits by using `--dataset` with session IDs.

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
