"""Read synchronized windows from an extracted otoSpeech directory."""
import json
import math
from pathlib import Path

import torch

from .dataset import AlignedAudioDataset
from .filtering import AlignmentFilter


class OtoSpeechDataset(AlignedAudioDataset, dataset_name="otospeech"):
    root_arg = "otospeech_root"

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--otospeech-root", help="extracted stereo FLAC directory")

    @staticmethod
    def matches(path):
        audio = next(path.rglob("*.flac"), None)
        if audio is None:
            return False
        sidecar = audio.with_suffix(".json")
        if not sidecar.exists():
            return True
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        return {"session_id", "language", "redacted_segments"} <= metadata.keys()

    def __init__(self, root, tokenizer, *, text_padding_id, text_epad_id,
                 limit=None, assistant_channel=0, **filter_options):
        import soundfile as sf

        self.root = Path(root).resolve()
        self.tokenizer = tokenizer
        self.text_padding_id = text_padding_id
        self.text_epad_id = text_epad_id
        self.sample_rate, self.frame_rate = 24000, 12.5
        self.alignment_filter = AlignmentFilter(**filter_options)
        if assistant_channel not in (0, 1) or (limit is not None and limit < 1):
            raise ValueError("invalid assistant channel or dataset limit")
        self.assistant_channel = assistant_channel
        paths = sorted(self.root.rglob("*.flac"))
        self.original_size = len(paths)
        self.entries = []
        self.rejected = {"duration": 0}
        for path in paths[:limit]:
            try:
                try:
                    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                except FileNotFoundError:
                    metadata = {
                    "session_id": str(path.resolve()),
                        "language": "en",
                        "redacted_segments": [],
                    }
                info = sf.info(path)
                if info.channels != 2:
                    raise ValueError("expected stereo FLAC")
                blocked = []
                for span in metadata["redacted_segments"]:
                    start, end = float(span["start_sec"]), float(span["end_sec"])
                    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                        raise ValueError("invalid redaction interval")
                    blocked.append((min(info.frames, max(0, math.floor((start - .1) * info.samplerate))),
                                    min(info.frames, math.ceil((end + .1) * info.samplerate))))
                session = metadata["session_id"]
                language = metadata["language"]
            except (OSError, ValueError, TypeError, KeyError, sf.LibsndfileError) as error:
                raise ValueError(f"{path}: {error}") from error
            cursor = 0
            maximum = math.floor(self.alignment_filter.max_duration * info.samplerate)
            if maximum < 1:
                raise ValueError("max-duration is shorter than one sample")
            for left, right in sorted(blocked) + [(info.frames, info.frames)]:
                for start in range(cursor, left, maximum):
                    stop = min(left, start + maximum)
                    duration = (stop - start) / info.samplerate
                    if self.alignment_filter.duration_reason(duration):
                        self.rejected["duration"] += 1
                    else:
                        self.entries.append(dict(path=path, start=start, stop=stop,
                                                 duration=duration, session=session, language=language))
                cursor = max(cursor, right)
        if not self.entries:
            raise ValueError(f"{self.root}: no eligible otoSpeech windows")
        self.filtered_hours = sum(row["duration"] for row in self.entries) / 3600

    def session_group(self, index):
        return self.entries[index]["session"]

    def __getitem__(self, index):
        import soundfile as sf
        from torchaudio.functional import resample

        row = self.entries[index]
        wave, rate = sf.read(row["path"], start=row["start"], stop=row["stop"],
                             dtype="float32", always_2d=True)
        if wave.shape != (row["stop"] - row["start"], 2):
            raise ValueError(f"{row['path']}: unexpected decoded window shape {wave.shape}")
        wave = resample(torch.from_numpy(wave.T), rate, self.sample_rate).clamp(-1, 1)
        return dict(id=f"{row['path']}:{row['start']}-{row['stop']}",
                    waveform=wave[1 - self.assistant_channel],
                    assistant_waveform=wave[self.assistant_channel],
                    text=None, language=row["language"])
