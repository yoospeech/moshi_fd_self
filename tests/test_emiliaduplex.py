import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from full_duplex.emiliaduplex import EmiliaDuplexDataset
from full_duplex.datasets import detect_dataset


class EmiliaDuplexTest(unittest.TestCase):
    def test_parent_groups_channels_and_supervised_text(self):
        with tempfile.TemporaryDirectory() as root:
            audio = io.BytesIO()
            sf.write(audio, np.tile([.25, -.5], (16000, 1)), 16000, format="FLAC")
            rows = [
                dict(session_id=str(i), parent_session_id=parent, language="en",
                     duration_samples=16000, sample_rate_hz=16000,
                     audio={"bytes": audio.getvalue()},
                     turns=[dict(assistant_text="yes", supervised=True),
                            dict(assistant_text="no", supervised=False)])
                for i, parent in enumerate(["a", None, "a"])
            ]
            rows[1]["language"] = "zh"
            pq.write_table(pa.Table.from_pylist(rows), Path(root) / "test.parquet",
                           row_group_size=2)
            self.assertEqual(detect_dataset(Path(root)), "emiliaduplex")
            options = dict(text_padding_id=0, text_epad_id=1, min_duration=.5)
            dataset = EmiliaDuplexDataset(root, None, **options)
            self.assertEqual([dataset.session_group(i) for i in range(3)], ["a", "1", "a"])
            english = EmiliaDuplexDataset(root, None, language="en", **options)
            self.assertEqual(len(english), 2)
            self.assertEqual(english.rejected["language"], 1)
            sample = dataset[2]
            self.assertIsNone(sample["text"])
            self.assertEqual(len(sample["waveform"]), 24000)
            self.assertAlmostEqual(sample["waveform"].mean().item(), .25, places=3)
            self.assertAlmostEqual(sample["assistant_waveform"].mean().item(), -.5, places=3)
            forced = EmiliaDuplexDataset(root, None, use_turn_text=True, **options)
            self.assertEqual(forced[0]["text"], "yes")
            with self.assertRaisesRegex(ValueError, "crop_seconds"):
                EmiliaDuplexDataset(root, None, crop_seconds=.5, use_turn_text=True, **options)
