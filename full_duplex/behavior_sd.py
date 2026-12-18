"""Load extracted two-channel Behavior-SD conversations."""

import json
from pathlib import Path

import sphn
import torch

from .dataset import AlignedAudioDataset
from .filtering import AlignmentFilter


class BehaviorSDDataset(AlignedAudioDataset, dataset_name="behavior-sd"):
    @staticmethod
    def matches(path):
        audio = next(path.rglob("*.flac"), None)
        if audio is None or not audio.with_suffix(".json").is_file():
            return False
        metadata = json.loads(audio.with_suffix(".json").read_text(encoding="utf-8"))
        return {"soda_split", "soda_index"} <= metadata.keys()

    def __init__(self, root, tokenizer, *, text_padding_id, text_epad_id,
                 limit=None, **filter_options):
        if limit is not None and limit < 1:
            raise ValueError("data-limit must be positive")
        self.root = Path(root).resolve()
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.alignment_filter = AlignmentFilter(**filter_options)
        paths = sorted(self.root.rglob("*.flac"))
        self.original_size = len(paths)
        self.entries = []
        self.rejected = {"duration": 0}
        for path, duration in zip(paths[:limit], sphn.durations(
                [str(path) for path in paths[:limit]]), strict=True):
            if duration is None or self.alignment_filter.duration_reason(duration):
                self.rejected["duration"] += 1
                continue
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            session = f"{metadata['soda_split']}:{metadata['soda_index']}"
            self.entries.append((path, session, duration))
        if not self.entries:
            raise ValueError(f"{self.root}: no eligible Behavior-SD conversations")
        self.filtered_hours = sum(row[2] for row in self.entries) / 3600

    def session_group(self, index):
        return self.entries[index][1]

    def __getitem__(self, index):
        path, _, _ = self.entries[index]
        wave, _ = sphn.read(str(path), sample_rate=self.sample_rate)
        if wave.ndim != 2 or wave.shape[0] != 2:
            raise ValueError(f"{path}: stereo FLAC is required")
        wave = torch.from_numpy(wave).float().clamp(-1, 1)
        return {
            "id": str(path),
            "waveform": wave[1],
            "assistant_waveform": wave[0],
            "text": None,
            "language": "en",
        }
