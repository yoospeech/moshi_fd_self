"""DailyTalk user audio and aligned assistant response targets."""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import sphn
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from .filtering import AlignmentFilter


class TextAlignmentCollision(ValueError):
    """Two lexical tokens cannot fit on the same fixed text timeline."""


class AlignedAudioDataset(Dataset[dict[str, Any]]):
    """Read target speech and word-level alignments from DailyTalkContiguous.

    Audio tokenization intentionally happens after collation so frozen Mimi can
    run online on the training device.
    """

    registry = {}
    root_arg = None
    session_namespace = None
    supports_crop = False

    @classmethod
    def source_alias(cls, args):
        return getattr(args, cls.root_arg) if cls.root_arg else None

    def __init_subclass__(cls, *, dataset_name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if dataset_name is not None:
            if not dataset_name or dataset_name in AlignedAudioDataset.registry:
                raise ValueError(f"invalid or duplicate dataset name: {dataset_name!r}")
            AlignedAudioDataset.registry[dataset_name] = cls

    @staticmethod
    def matches(path):
        """Opt in to path-only selection by recognizing the source format."""
        return False

    @staticmethod
    def add_arguments(parser):
        """Declare optional dataset-specific CLI flags."""

    @staticmethod
    def validate_arguments(args, selected):
        """Reject invalid options before loading the model."""

    @staticmethod
    def dataset_options(args):
        return {}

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
        self.alignment_filter = AlignmentFilter(
            min_duration, max_duration, min_words, min_words_per_second,
            max_words_per_second, min_speech_coverage, max_speech_coverage,
        )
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
            reason, _tokens = self.filter_alignments(inner_monologue_alignments, duration)
            if reason:
                self.rejected[reason] += 1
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

    def filter_alignments(self, alignments, duration):
        """Shared legacy/online acceptance, including strict BPE collisions."""
        reason = self.alignment_filter.rejection_reason(alignments, duration)
        if reason:
            return reason, None
        try:
            tokens = self._aligned_text_stream(
                alignments, max(1, math.ceil(duration*self.frame_rate)),
            )
        except TextAlignmentCollision:
            return 'text_collision', None
        return None, tokens

    def prepare_aligned_sample(self, item, alignments):
        """Raw dataset contract -> accepted training item (or rejection reason)."""
        duration = item['waveform'].numel()/self.sample_rate
        reason = self.alignment_filter.rejection_reason(alignments, duration)
        if reason:
            return reason, None
        frames = max(1, math.ceil(duration*self.frame_rate))
        if getattr(self, "nu_dialogue", False):
            try:
                tokens = self._nu_text_stream(alignments, frames)
            except TextAlignmentCollision:
                return "text_overflow", None
        else:
            tokens = self._moshi_text_stream(alignments, frames)
        return None, {**item, 'assistant_text_tokens':tokens,
                      'audio_frame_length':frames, 'assistant_text_frame_length':tokens.numel()}

    def _nu_text_stream(self, alignments, frame_length):
        """Interpolate word times, then schedule whole-transcript tokens on Mimi's clock."""
        words = []
        starts = []
        for word, times, _ in sorted(alignments, key=lambda item: float(item[1][0])):
            # Like nu-dialogue, include the leading space in the next word's duration.
            piece = (" " if words else "") + word.strip()
            start, end = map(float, times)
            words.append(piece)
            starts.extend(start + (end - start) * i / len(piece) for i in range(len(piece)))

        tokens = [self.text_padding_id] * frame_length
        if not words:
            return torch.tensor(tokens, dtype=torch.long)
        encoded = self.tokenizer("".join(words), add_special_tokens=False,
                                 return_offsets_mapping=True)
        cursor = 0
        for token, (begin, end) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
            if not 0 <= begin < end <= len(starts):
                raise ValueError(f"Invalid tokenizer character span {(begin, end)}")
            frame = max(cursor, math.floor(starts[begin] * self.frame_rate))
            if frame >= frame_length:
                # Keep the audio clock fixed and never train on silently truncated text.
                raise TextAlignmentCollision("transcript exceeds available audio frames")
            if frame > cursor:
                tokens[frame - 1] = self.text_epad_id
            tokens[frame] = token
            cursor = frame + 1
        return torch.tensor(tokens, dtype=torch.long)

    def _moshi_text_stream(self, alignments: list[Any], frame_length: int) -> torch.Tensor:
        """Match moshi-finetune's default fixed-clock word interleaver."""
        tokens = [self.text_padding_id] * frame_length
        pending: deque[int] = deque()
        last_word_end = -1
        def encode_word(word: str) -> list[int]:
            if getattr(self, "word_prefix_space", False):
                return self._word_tokens(word)
            return self.tokenizer.encode(word, add_special_tokens=False)

        words = [
            (encode_word(str(word).strip()),
             float(times[0]), float(times[1]))
            for word, times, _speaker in sorted(alignments, key=lambda item: float(item[1][0]))
            if float(times[0]) < float(times[1])
        ]
        index = 0
        for frame in range(frame_length):
            while index < len(words) and words[index][1] * self.frame_rate < frame + 1:
                pieces, _start, end = words[index]
                pending = deque(pieces)  # New word replaces unfinished previous word.
                last_word_end = int(end * self.frame_rate)
                index += 1
            if pending:
                if frame > 0 and tokens[frame - 1] == self.text_padding_id:
                    tokens[frame - 1] = self.text_epad_id
                tokens[frame] = pending.popleft()
            elif frame <= last_word_end:
                tokens[frame] = self.text_padding_id
        return torch.tensor(tokens, dtype=torch.long)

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


DailyTalkDataset = AlignedAudioDataset  # Backward-compatible legacy import.


class OnlineConversationDataset(AlignedAudioDataset, dataset_name="dailytalk"):
    """Load stereo audio only; extraction runs in the parent training process."""

    supports_crop = True

    @staticmethod
    def matches(path):
        if path.is_file():
            return path.suffix == ".jsonl"
        if any(path.glob("*.jsonl")):
            return True
        wav = next(path.rglob("*.wav"), None)
        if wav is None or wav.with_suffix(".flac").exists():
            return False
        import soundfile as sf
        return sf.info(wav).channels == 2

    def session_group(self, index):
        entry = self.entries[index]
        if entry.get("session_id") is not None:
            return str(entry["session_id"])
        return str((self.root / entry.get("audio_path", entry.get("path", ""))).resolve())

    def __init__(self, manifest, tokenizer, *, text_padding_id, text_epad_id,
                 limit=None, crop_seconds=None, min_duration=5.0, max_duration=200.0,
                 min_words=5, min_words_per_second=.5, max_words_per_second=2.5,
                 min_speech_coverage=.05, max_speech_coverage=.8):
        if limit is not None and limit < 1:
            raise ValueError('data-limit must be positive')
        if crop_seconds is not None and crop_seconds <= 0:
            raise ValueError('crop-seconds must be positive')
        if not (math.isfinite(min_duration) and math.isfinite(max_duration)
                and 0 <= min_duration <= max_duration and max_duration > 0):
            raise ValueError('duration limits must satisfy 0 <= min-duration <= max-duration > 0')
        self.manifest = Path(manifest).resolve()
        if self.manifest.is_dir():
            manifests = list(self.manifest.glob("*.jsonl"))
            if len(manifests) > 1:
                raise ValueError(f"{self.manifest}: specify one JSONL manifest")
            if manifests:
                self.manifest = manifests[0]
        self.root = self.manifest if self.manifest.is_dir() else self.manifest.parent
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.user_channel, self.assistant_channel = 1, 0
        self.crop_seconds = crop_seconds
        self.alignment_filter = AlignmentFilter(
            min_duration, max_duration, min_words, min_words_per_second,
            max_words_per_second, min_speech_coverage, max_speech_coverage,
        )
        if self.manifest.is_dir():
            rows = [{"audio_path": str(path)} for path in sorted(self.root.rglob("*.wav"))]
        else:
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


OnlineAudioDataset = OnlineConversationDataset  # Existing manifests/APIs still work.


def collate_raw_audio(batch):
    return batch


def make_audio_loader(dataset, *, batch_size, online=True, sampler=None,
                      shuffle=False, num_workers=0, pin_memory=False):
    """Common loader/collate construction for every dataset adapter."""
    from torch.utils.data import DataLoader
    # Avoid inheriting active PyTorch/codec thread pools in worker processes.
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      multiprocessing_context="spawn" if num_workers else None,
                      generator=torch.Generator().manual_seed(0),
                      collate_fn=collate_raw_audio if online else collate_dailytalk)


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


def __getattr__(name):
    # The original to_server API exported the TAR adapter here.
    if name == "OtoSpeechDataset":
        from .otospeech_tar import OtoSpeechTarDataset
        return OtoSpeechTarDataset
    raise AttributeError(name)
