"""Build paired DailyTalk channels from the original mono utterances."""

import json
from pathlib import Path

import sphn
import torch

from .dataset import AlignedAudioDataset
from .filtering import AlignmentFilter


class DailyTalkRawDataset(AlignedAudioDataset, dataset_name="dailytalk-raw"):
    session_namespace = "dailytalk"

    @staticmethod
    def matches(path):
        return (path / "metadata.json").is_file() and (path / "data").is_dir()

    def __init__(self, root, tokenizer, *, text_padding_id, text_epad_id,
                 limit=None, **filter_options):
        self.root = Path(root).resolve()
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.alignment_filter = AlignmentFilter(**filter_options)
        metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        self.original_size = len(metadata)
        self.entries = []
        self.rejected = {"incomplete": 0, "duration": 0}
        if limit is not None and limit < 1:
            raise ValueError("data-limit must be positive")

        for session in sorted(metadata, key=int)[:limit]:
            turns = sorted(metadata[session].values(), key=lambda turn: int(turn["utterance_idx"]))
            clips = []
            for turn in turns:
                speaker = int(turn["speaker"])
                index = int(turn["utterance_idx"])
                path = self.root / "data" / session / f"{index}_{speaker}_d{session}.wav"
                clips.append((speaker, str(path)))
            if {speaker for speaker, _ in clips} != {0, 1} or any(
                not Path(path).is_file() for _, path in clips
            ):
                self.rejected["incomplete"] += 1
                continue
            durations = sphn.durations([path for _, path in clips])
            if any(duration is None or duration <= 0 for duration in durations):
                raise ValueError(f"Invalid DailyTalk audio in session {session}")
            duration = sum(durations)
            if self.alignment_filter.duration_reason(duration):
                self.rejected["duration"] += 1
                continue
            self.entries.append((session, clips, duration))

        if not self.entries:
            raise ValueError(f"{self.root}: no eligible DailyTalk conversations")
        self.filtered_hours = sum(entry[2] for entry in self.entries) / 3600

    def session_group(self, index):
        return self.entries[index][0]

    def __getitem__(self, index):
        session, clips, _ = self.entries[index]
        parts = []
        for speaker, path in clips:
            wave, _ = sphn.read(path, sample_rate=self.sample_rate)
            if wave.ndim != 2 or wave.shape[0] != 1:
                raise ValueError(f"{path}: expected a mono DailyTalk utterance")
            pair = torch.zeros(2, wave.shape[1])
            pair[speaker] = torch.from_numpy(wave[0]).clamp(-1, 1)
            parts.append(pair)
        assistant, user = torch.cat(parts, dim=1)
        return dict(id=session, waveform=user, assistant_waveform=assistant,
                    language="en", text=None)
