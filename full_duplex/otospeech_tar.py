"""Read otoSpeech directly from uncompressed TAR shards."""
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from .dataset import AlignedAudioDataset
from .filtering import AlignmentFilter


class OtoSpeechTarDataset(AlignedAudioDataset, dataset_name="otospeech-tar"):
    """Index local otoSpeech-full-duplex-280h .tar shards for online ASR.

    Pass a tar file or a directory containing shards. Use collate_raw_audio
    followed by OnlineExtractionBatches, which calls collate_dailytalk after
    transcription. Duration limits apply to clips, limit to source sessions.
    """

    source_rate = 48000
    session_namespace = "otospeech"
    supports_crop = True

    @staticmethod
    def matches(path):
        shard = path if path.is_file() and path.suffix == ".tar" else next(path.rglob("*.tar"), None)
        if shard is None:
            return False
        with tarfile.open(shard, "r:") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".json"):
                    with archive.extractfile(member) as stream:
                        meta = json.load(stream)
                    return isinstance(meta, dict) and {"session_id", "language", "redacted_segments"} <= meta.keys()
        return False

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--otospeech", action="store_true",
                            help="legacy TAR input via --manifest")

    @staticmethod
    def source_alias(args):
        if args.otospeech:
            if not args.manifest:
                raise SystemExit("--otospeech requires --manifest")
            path, args.manifest = args.manifest, None
            return path

    def session_group(self, index):
        return self.entries[index]["session_id"]

    def __init__(
        self, manifest: str | Path, tokenizer: PreTrainedTokenizerBase, *,
        text_padding_id: int, text_epad_id: int, assistant_channel: int = 0,
        min_duration: float = 5.0, max_duration: float = 45.0,
        limit: int | None = None, crop_seconds: float | None = None,
        min_words: int = 1, **filter_options,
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
        self.alignment_filter = AlignmentFilter(min_duration, max_duration, min_words, **filter_options)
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
