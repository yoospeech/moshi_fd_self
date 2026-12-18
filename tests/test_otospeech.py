import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import torch

from full_duplex.alignment import OnlineExtractionBatches
from full_duplex.dataset import OtoSpeechDataset, make_audio_loader


class OtoSpeechTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shard = self.root / "train" / "shard-000000.tar"
        self.shard.parent.mkdir()
        with tarfile.open(self.shard, "w") as archive:
            for key, channels in [("first", 2), ("mono", 1), ("last", 2)]:
                meta = {
                    "session_id": key, "language": "en", "duration": 4.0,
                    "redacted_segments": [
                        {"start_sec": 1.5, "end_sec": 2},
                        {"start_sec": 1, "end_sec": 1.75},
                    ],
                }
                pcm = np.full((4 * 48000, channels), 0.25, dtype=np.float32)
                pcm[:, -1] = -0.5
                pcm[48000:96000] = 0.9
                audio = io.BytesIO()
                sf.write(audio, pcm, 48000, format="FLAC")
                for suffix, data in [("json", json.dumps(meta).encode()), ("flac", audio.getvalue())]:
                    member = tarfile.TarInfo(f"nested/{key}.{suffix}")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
        self.tokenizer = None

    def dataset(self, **kwargs):
        return OtoSpeechDataset(self.root, self.tokenizer, text_padding_id=10,
                                text_epad_id=11, min_duration=0.75, **kwargs)

    def test_worker_read_and_online_collation(self):
        dataset = self.dataset()
        self.assertEqual(dataset.session_group(0), dataset.session_group(1))
        from full_duplex.datasets import detect_dataset
        self.assertEqual(detect_dataset(self.root), "otospeech-tar")
        self.assertEqual(dataset.original_size, 3)
        self.assertEqual(dataset.rejected["channels"], 1)
        self.assertAlmostEqual(dataset.filtered_hours, 6 / 3600)
        loader = make_audio_loader(dataset, batch_size=2, num_workers=2)
        loader.timeout = 60
        raw = list(loader)
        self.assertEqual(raw[1][0]["id"], "last:0")
        for item in raw[0]:
            self.assertTrue((item["waveform"] < 0).all())
            self.assertTrue((item["assistant_waveform"] > 0).all())
            self.assertIsNone(item["text"])

        class Inputs(dict):
            def to(self, *args, **kwargs):
                return self

        processor = Mock()
        dataset.tokenizer = Mock()
        dataset.tokenizer.encode.return_value = [3]
        processor.apply_transcription_request.return_value = Inputs(
            attention_mask=torch.ones(2, 1), audio_chunk_index=None)
        processor.decode.return_value = ["hello", "hello"]
        processor.align_word_timestamps.return_value = [
            {"chunks": [{"text": "hello", "timestamp": (0.2, 0.4)}]} for _ in range(2)]
        model = Mock(device="cpu", dtype=torch.float32)
        batch = next(iter(OnlineExtractionBatches(raw, dataset, processor, model, 2)))
        self.assertEqual(batch["ids"], ["first:0", "first:96000"])
        self.assertEqual(batch["waveforms"].shape, (2, 1, 48000))
        self.assertEqual(batch["assistant_waveforms"].shape, (2, 1, 48000))
        self.assertEqual(batch["audio_frame_lengths"].tolist(), [13, 25])
        self.assertTrue((batch["assistant_text_tokens"][:, 2] == 3).all())
        self.assertTrue((batch["assistant_text_tokens"][0, 13:] == -1).all())

    def test_clips_channels_and_limit(self):
        dataset = self.dataset(limit=1, max_duration=1.5, assistant_channel=1)
        self.assertEqual([row["duration"] for row in dataset.entries], [1, 1.5])
        self.assertEqual(dataset.rejected["duration"], 1)
        self.assertEqual(dataset[1]["waveform"].numel(), 36000)
        self.assertLess(dataset[1]["assistant_waveform"].mean().item(), 0)
