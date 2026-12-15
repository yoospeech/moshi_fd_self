"""Full-duplex audio datasets and aligned assistant response targets."""

from __future__ import annotations

import json
import math
import tarfile
from pathlib import Path
from typing import Any

import sphn
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class TextAlignmentCollision(ValueError):
    """Two lexical tokens cannot fit on the same fixed text timeline."""


class DailyTalkDataset(Dataset[dict[str, Any]]):
    """Read target speech and word-level alignments from DailyTalkContiguous.

    Audio tokenization intentionally happens after collation so frozen Mimi can
    run online on the training device.
    """

    def __init__(
        self,
        manifest: str | Path,
        tokenizer: PreTrainedTokenizerBase,
        *,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
        text_padding_id: int,
        text_epad_id: int,
        user_channel: int = 1,
        assistant_channel: int = 0,
        min_duration: float = 5.0,
        max_duration: float = 45.0,
        min_words: int = 5,
        min_words_per_second: float = 0.5,
        max_words_per_second: float = 2.5,
        min_speech_coverage: float = 0.05,
        max_speech_coverage: float = 0.8,
    ) -> None:
        self.manifest = Path(manifest)
        self.root = self.manifest.parent
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.user_channel = user_channel
        self.assistant_channel = assistant_channel
        with self.manifest.open(encoding="utf-8") as handle:
            raw_entries = [json.loads(line) for line in handle if line.strip()]
        self.original_size = len(raw_entries)
        self.entries = []
        self.rejected: dict[str, int] = {
            "duration": 0,
            "words": 0,
            "words_per_second": 0,
            "alignment": 0,
            "speech_coverage": 0,
            "text_collision": 0,
        }
        for entry in raw_entries:
            duration = float(entry["duration"])
            if not min_duration <= duration <= max_duration:
                self.rejected["duration"] += 1
                continue
            audio_path = Path(entry["path"])
            if not audio_path.is_absolute():
                audio_path = self.root / audio_path
            # The assistant-side transcript is the response target, i.e.
            # the model's inner-monologue text stream.  The current sidecar
            # schema stores its timestamped words under ``alignments``.
            inner_monologue_alignments = json.loads(
                audio_path.with_suffix(".json").read_text(encoding="utf-8")
            )["alignments"]
            word_count = len(inner_monologue_alignments)
            if word_count < min_words:
                self.rejected["words"] += 1
                continue
            words_per_second = word_count / duration
            if not min_words_per_second <= words_per_second <= max_words_per_second:
                self.rejected["words_per_second"] += 1
                continue
            intervals = []
            invalid = False
            for _word, timestamps, _speaker in inner_monologue_alignments:
                start, end = map(float, timestamps)
                if start < 0 or end < start or end > duration + 0.25:
                    invalid = True
                    break
                intervals.append((max(0.0, start), min(duration, end)))
            if invalid:
                self.rejected["alignment"] += 1
                continue
            intervals.sort()
            merged: list[list[float]] = []
            for start, end in intervals:
                if not merged or start > merged[-1][1]:
                    merged.append([start, end])
                else:
                    merged[-1][1] = max(merged[-1][1], end)
            speech_coverage = sum(end - start for start, end in merged) / duration
            if not min_speech_coverage <= speech_coverage <= max_speech_coverage:
                self.rejected["speech_coverage"] += 1
                continue
            try:
                self._aligned_text_stream(
                    inner_monologue_alignments,
                    max(1, math.ceil(duration * self.frame_rate)),
                )
            except TextAlignmentCollision:
                self.rejected["text_collision"] += 1
                continue
            self.entries.append(
                {
                    **entry,
                    "inner_monologue_alignments": inner_monologue_alignments,
                }
            )
        self.filtered_hours = sum(float(entry["duration"]) for entry in self.entries) / 3600
        if not self.entries:
            raise ValueError(f"empty manifest: {self.manifest}")

    def __len__(self) -> int:
        return len(self.entries)

    def _word_tokens(self, word: str) -> list[int]:
        # Preserve SmolLM2's word-boundary BPE form for every aligned word.
        return self.tokenizer.encode(" " + word, add_special_tokens=False)

    def _aligned_text_stream(
        self, alignments: list[Any], frame_length: int, *, shift_collisions: bool = False
    ) -> torch.Tensor:
        """Build the assistant response timeline on the audio clock."""
        def render() -> torch.Tensor:
            tokens = [self.text_padding_id] * frame_length
            # Track lexical pieces separately. PAD and EPAD may be replaced by
            # a lexical token; only lexical/lexical overlap is a collision.
            lexical = [False] * frame_length

            def ensure(position: int) -> None:
                if position >= len(tokens):
                    extension = position + 1 - len(tokens)
                    tokens.extend([self.text_padding_id] * extension)
                    lexical.extend([False] * extension)

            ordered = sorted(alignments, key=lambda item: float(item[1][0]))
            for word, timestamps, _speaker in ordered:
                pieces = self._word_tokens(str(word))
                if not pieces:
                    continue
                desired_start = max(0, round(float(timestamps[0]) * self.frame_rate))
                # Moshi's t_i=1 special case: EPAD occupies the first frame and
                # the lexical pieces move one frame to the right.
                word_start = 1 if desired_start == 0 else desired_start
                if shift_collisions:
                    while any(lexical[word_start : word_start + len(pieces)]):
                        word_start += 1
                ensure(word_start + len(pieces) - 1)
                if any(lexical[word_start : word_start + len(pieces)]):
                    raise TextAlignmentCollision(
                        f"assistant-text BPE pieces collide at frame {word_start}"
                    )
                epad_position = word_start - 1
                # Moshi equation (5): insert EPAD at t_i - 1 unless doing so
                # would overwrite a lexical token from the previous word.
                if not lexical[epad_position]:
                    tokens[epad_position] = self.text_epad_id
                for offset, token in enumerate(pieces):
                    position = word_start + offset
                    tokens[position] = token
                    lexical[position] = True
            return torch.tensor(tokens, dtype=torch.long)

        return render()

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        audio_path = Path(entry["path"])
        if not audio_path.is_absolute():
            audio_path = self.root / audio_path
        wav, _ = sphn.read(audio_path, sample_rate=self.sample_rate)
        if wav.ndim == 1:
            raise ValueError(f"{audio_path}: feedback-audio training requires stereo audio")
        user_channel = int(entry.get("user_channel", self.user_channel))
        assistant_channel = int(entry.get("assistant_channel", self.assistant_channel))
        if user_channel == assistant_channel:
            raise ValueError(f"{audio_path}: user and assistant channels must differ")
        for channel in (user_channel, assistant_channel):
            if not 0 <= channel < wav.shape[0]:
                raise ValueError(f"{audio_path}: missing channel {channel}")
        waveform = torch.from_numpy(wav[user_channel]).float().clamp(-1.0, 1.0)
        assistant_waveform = torch.from_numpy(wav[assistant_channel]).float().clamp(-1.0, 1.0)
        samples_per_frame = self.sample_rate / self.frame_rate
        frame_length = max(1, math.ceil(waveform.numel() / samples_per_frame))
        assistant_text_tokens = self._aligned_text_stream(
            entry["inner_monologue_alignments"],
            frame_length,
        )
        return {
            "id": audio_path.stem,
            "waveform": waveform,
            "assistant_waveform": assistant_waveform,
            "assistant_text_tokens": assistant_text_tokens,
            "audio_frame_length": frame_length,
            "assistant_text_frame_length": assistant_text_tokens.numel(),
        }


class OnlineAudioDataset(DailyTalkDataset):
    """Load stereo audio only; extraction runs in the parent training process."""

    def __init__(self, manifest, tokenizer, *, text_padding_id, text_epad_id,
                 limit=None, crop_seconds=None, min_duration=5.0, max_duration=200.0):
        if limit is not None and limit < 1:
            raise ValueError('data-limit must be positive')
        if crop_seconds is not None and crop_seconds <= 0:
            raise ValueError('crop-seconds must be positive')
        if not (math.isfinite(min_duration) and math.isfinite(max_duration)
                and 0 <= min_duration <= max_duration and max_duration > 0):
            raise ValueError('duration limits must satisfy 0 <= min-duration <= max-duration > 0')
        self.manifest = Path(manifest).resolve()
        self.root = self.manifest.parent
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.user_channel, self.assistant_channel = 1, 0
        self.crop_seconds = crop_seconds
        with self.manifest.open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        self.original_size = len(rows)
        candidates = rows[:limit] if limit else rows
        paths = []
        for entry in candidates:
            path = Path(entry.get('audio_path', entry.get('path', '')))
            paths.append(path if path.is_absolute() else self.root / path)
        # Scan file metadata before splitting/sampling so all ranks build the
        # same index set. Never skip samples inside __getitem__ under DDP.
        durations = sphn.durations([str(path) for path in paths])
        self.entries = []
        self.rejected = {'duration': 0}
        for entry, path, duration in zip(candidates, paths, durations, strict=True):
            if duration is None or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f'{path}: cannot determine a valid audio duration')
            if not min_duration <= duration <= max_duration:
                self.rejected['duration'] += 1
                continue
            self.entries.append({**entry, 'duration': float(duration)})
        self.filtered_hours = sum(
            min(entry['duration'], crop_seconds) if crop_seconds else entry['duration']
            for entry in self.entries
        ) / 3600
        if not self.entries:
            raise ValueError(f'empty online manifest after duration filtering: {self.manifest}')

    def __getitem__(self, index):
        entry = self.entries[index]
        if self.crop_seconds and entry.get('assistant_text'):
            raise ValueError('crop-seconds cannot be used with full-length assistant_text')
        path = Path(entry.get('audio_path', entry.get('path', '')))
        if not path.is_absolute():
            path = self.root / path
        wav, _ = sphn.read(path, sample_rate=self.sample_rate)
        if wav.ndim != 2 or wav.shape[0] < 2:
            raise ValueError(f'{path}: stereo audio is required')
        if self.crop_seconds:
            wav = wav[:, :round(self.crop_seconds * self.sample_rate)]
        user = int(entry.get('user_channel', 1))
        assistant = int(entry.get('assistant_channel', 0))
        if user == assistant or min(user, assistant) < 0 or max(user, assistant) >= wav.shape[0]:
            raise ValueError(f'{path}: invalid channel mapping')
        return {
            'id': str(path), 'waveform': torch.from_numpy(wav[user]).float().clamp(-1, 1),
            'assistant_waveform': torch.from_numpy(wav[assistant]).float().clamp(-1, 1),
            'text': entry.get('assistant_text'), 'language': entry.get('language'),
        }


class OtoSpeechDataset(DailyTalkDataset):
    """Index local otoSpeech-full-duplex-280h .tar shards for online ASR.

    Pass a tar file or a directory containing shards. Use collate_raw_audio
    followed by OnlineExtractionBatches, which calls collate_dailytalk after
    transcription. Duration limits apply to clips, limit to source sessions.
    """

    source_rate = 48000

    def __init__(
        self, manifest: str | Path, tokenizer: PreTrainedTokenizerBase, *,
        text_padding_id: int, text_epad_id: int, assistant_channel: int = 0,
        min_duration: float = 5.0, max_duration: float = 45.0,
        limit: int | None = None, crop_seconds: float | None = None,
    ) -> None:
        import soundfile as sf

        if assistant_channel not in (0, 1):
            raise ValueError("assistant_channel must be 0 or 1")
        if limit is not None and limit < 1:
            raise ValueError("data-limit must be positive")
        if not (0 <= min_duration <= max_duration and math.isfinite(max_duration)
                and max_duration * self.source_rate >= 1):
            raise ValueError("invalid clip duration limits")
        if crop_seconds is not None and not (math.isfinite(crop_seconds)
                                              and crop_seconds * self.source_rate >= 1):
            raise ValueError("invalid crop-seconds")
        self.manifest = Path(manifest).resolve()
        self.tokenizer = tokenizer
        self.text_padding_id, self.text_epad_id = text_padding_id, text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.assistant_channel, self.user_channel = assistant_channel, 1 - assistant_channel
        self.entries = []
        self.rejected = {"channels": 0, "duration": 0, "redacted": 0}
        self.original_size = 0
        minimum = max(1, math.ceil(min_duration * self.source_rate))
        maximum = math.floor(max_duration * self.source_rate)
        shards = (sorted(self.manifest.rglob("*.tar")) if self.manifest.is_dir()
                  else [self.manifest])
        for shard in shards:
            with tarfile.open(shard, "r:") as archive:
                members = {m.name: m for m in archive if m.isfile()}
                for name, member in members.items():
                    if not name.endswith(".flac"):
                        continue
                    self.original_size += 1
                    with archive.extractfile(members[name[:-5] + ".json"]) as stream:
                        meta = json.load(stream)
                    with archive.extractfile(member) as stream:
                        info = sf.info(stream)
                    if info.samplerate != self.source_rate:
                        raise ValueError(f"{name}: expected 48 kHz audio")
                    if info.channels != 2:
                        self.rejected["channels"] += 1
                    else:
                        spans = self._clean_spans(meta, info.frames)
                        if not spans:
                            self.rejected["redacted"] += 1
                        for start, stop in spans:
                            for offset in range(start, stop, maximum):
                                length = min(maximum, stop - offset)
                                if length < minimum:
                                    self.rejected["duration"] += 1
                                    continue
                                if crop_seconds is not None:
                                    length = min(length, round(crop_seconds * self.source_rate))
                                self.entries.append({
                                    "session_id": meta["session_id"], "language": meta["language"],
                                    "shard": shard, "member": member, "offset": offset,
                                    "length": length, "duration": length / self.source_rate,
                                })
                    if self.original_size == limit:
                        break
            if self.original_size == limit:
                break
        if not self.entries:
            raise ValueError(f"no usable otoSpeech clips in {self.manifest}")
        self.filtered_hours = sum(row["duration"] for row in self.entries) / 3600

    @classmethod
    def _clean_spans(cls, meta, frames):
        """Return half-open sample intervals, rounding redactions outwards."""
        muted = []
        for segment in meta["redacted_segments"]:
            start, end = float(segment["start_sec"]), float(segment["end_sec"])
            if not (0 <= start <= end and math.isfinite(end)):
                raise ValueError(f"invalid redaction in {meta['session_id']}")
            muted.append((math.floor(start * cls.source_rate), math.ceil(end * cls.source_rate)))
        spans = []
        cursor = 0
        for start, end in sorted(muted):
            if cursor < min(start, frames):
                spans.append((cursor, min(start, frames)))
            cursor = max(cursor, end)
        if cursor < frames:
            spans.append((cursor, frames))
        return spans

    def __getitem__(self, index: int) -> dict[str, Any]:
        import soundfile as sf
        from torchaudio.functional import resample

        row = self.entries[index]
        # TarInfo carries the byte offset, so workers can seek independently.
        with tarfile.open(row["shard"], "r:") as archive:
            with archive.extractfile(row["member"]) as stream, sf.SoundFile(stream) as audio:
                audio.seek(row["offset"])
                pcm = audio.read(row["length"], dtype="float32", always_2d=True)
        if len(pcm) != row["length"]:
            raise ValueError(f"short FLAC read in {row['session_id']}")
        wav = resample(torch.from_numpy(pcm.T), self.source_rate, self.sample_rate).clamp_(-1, 1)
        return {
            "id": f"{row['session_id']}:{row['offset']}",
            "waveform": wav[self.user_channel],
            "assistant_waveform": wav[self.assistant_channel],
            "text": None, "language": row["language"],
        }


def collate_raw_audio(batch):
    return batch


def collate_dailytalk(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_samples = max(item["waveform"].numel() for item in batch)
    max_assistant_text_frames = max(item["assistant_text_frame_length"] for item in batch)
    waveforms = torch.zeros(len(batch), 1, max_samples, dtype=torch.float32)
    assistant_waveforms = torch.zeros(len(batch), 1, max_samples, dtype=torch.float32)
    assistant_text_tokens = torch.full(
        (len(batch), max_assistant_text_frames), -1, dtype=torch.long
    )
    for index, item in enumerate(batch):
        sample_length = item["waveform"].numel()
        waveforms[index, 0, :sample_length] = item["waveform"]
        assistant_waveforms[index, 0, :sample_length] = item["assistant_waveform"]
        assistant_text_tokens[index, : item["assistant_text_frame_length"]] = item[
            "assistant_text_tokens"
        ]
    return {
        "waveforms": waveforms,
        "assistant_waveforms": assistant_waveforms,
        "assistant_text_tokens": assistant_text_tokens,
        "audio_frame_lengths": torch.tensor(
            [item["audio_frame_length"] for item in batch], dtype=torch.long
        ),
        "assistant_text_frame_lengths": torch.tensor(
            [item["assistant_text_frame_length"] for item in batch], dtype=torch.long
        ),
        "ids": [item["id"] for item in batch],
    }
