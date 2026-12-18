"""Read embedded EmiliaDuplex FLAC directly from Parquet for online extraction."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as AF
from .dataset import DailyTalkDataset


class EmiliaDuplexDataset(DailyTalkDataset):
    """Return the same raw-audio fields as OnlineAudioDataset.

    Row groups are opened on demand in each DataLoader worker. Metadata alone is
    scanned at construction, so the embedded audio is never loaded all at once.
    """

    def __init__(self, root, tokenizer, *, text_padding_id, text_epad_id,
                 min_duration=5.0, max_duration=200.0,
                 limit=None, crop_seconds=None, use_turn_text=False, language=None):
        if not 0 <= min_duration <= max_duration or not math.isfinite(max_duration):
            raise ValueError("invalid duration range")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        if crop_seconds is not None and crop_seconds <= 0:
            raise ValueError("crop_seconds must be positive")
        if crop_seconds and use_turn_text:
            raise ValueError("crop_seconds cannot be combined with full-length turn text")
        self.root = Path(root).resolve()
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.frame_rate = 12.5
        self.sample_rate = 24000
        self.files = sorted(self.root.rglob("*.parquet"))
        if not self.files:
            raise ValueError(f"no Parquet files under {self.root}")
        self.crop_seconds = crop_seconds
        self.use_turn_text = use_turn_text
        self.language = language
        self.entries = []
        self.original_size = 0
        self.rejected = {"duration": 0, "invalid_metadata": 0, "language": 0}
        self.filtered_hours = 0.0
        for file in self.files:
            parquet = pq.ParquetFile(file)
            if not {"audio", "sample_rate_hz", "duration_samples", "session_id"} <= set(parquet.schema_arrow.names):
                raise ValueError(f"{file}: missing required EmiliaDuplex columns")
            for group in range(parquet.num_row_groups):
                metadata = parquet.read_row_group(
                    group, columns=["duration_samples", "sample_rate_hz", "language"]
                )
                durations = metadata["duration_samples"].to_pylist()
                rates = metadata["sample_rate_hz"].to_pylist()
                languages = metadata["language"].to_pylist()
                for offset, (samples, rate, row_language) in enumerate(
                    zip(durations, rates, languages, strict=True)
                ):
                    self.original_size += 1
                    if language is not None and row_language != language:
                        self.rejected["language"] += 1
                        continue
                    if not samples or not rate or samples <= 0 or rate <= 0:
                        self.rejected["invalid_metadata"] += 1
                        continue
                    duration = samples / rate
                    if not min_duration <= duration <= max_duration:
                        self.rejected["duration"] += 1
                        continue
                    self.entries.append((file, group, offset))
                    self.filtered_hours += min(duration, crop_seconds or duration) / 3600
                    if limit and len(self.entries) >= limit:
                        return
        if not self.entries:
            raise ValueError(f"no eligible EmiliaDuplex rows under {self.root}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        file, group, offset = self.entries[index]
        columns = ["session_id", "audio", "language", "duration_samples", "sample_rate_hz"]
        if self.use_turn_text:
            columns.append("turns")
        row = pq.ParquetFile(file).read_row_group(group, columns=columns).slice(offset, 1).to_pylist()[0]
        audio_bytes = row["audio"]["bytes"]
        if not audio_bytes:
            raise ValueError(f"{file} row {group}:{offset}: missing embedded audio")
        audio, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        if audio.shape[1] != 2 or rate != row["sample_rate_hz"]:
            raise ValueError(f"{file} row {group}:{offset}: expected stereo audio at declared rate")
        if abs(audio.shape[0] - row["duration_samples"]) > 1:
            raise ValueError(f"{file} row {group}:{offset}: audio length differs from metadata")
        waveform = torch.from_numpy(audio.T.copy())
        if self.crop_seconds:
            waveform = waveform[:, :round(self.crop_seconds * rate)]
        if rate != 24000:
            waveform = AF.resample(waveform, rate, 24000)
        text = None
        if self.use_turn_text:
            text = " ".join(
                turn["assistant_text"].strip() for turn in row["turns"]
                if turn.get("assistant_text") and turn.get("supervised", True)
            ) or None
        return {
            "id": row["session_id"],
            "waveform": waveform[0].clamp(-1, 1),
            "assistant_waveform": waveform[1].clamp(-1, 1),
            "text": text,
            "language": row["language"],
        }
