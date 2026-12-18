import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from full_duplex.dataset import AlignedAudioDataset
from full_duplex.datasets import build_datasets, resolve_sources
from full_duplex.train import parse_args


class RegistryTests(unittest.TestCase):
    def parse(self, *flags):
        with patch("sys.argv", ["train", *flags]):
            args = parse_args()
        return args, resolve_sources(args)

    def test_registration_and_mixed_options(self):
        with patch.dict(AlignedAudioDataset.registry):
            class Example(AlignedAudioDataset, dataset_name="example"):
                def __init__(self, root, tokenizer, **options):
                    self.options = options

            args, sources = self.parse("--dataset", "example=one", "--dataset",
                                       "emiliaduplex=two", "--emiliaduplex-language", "en")
            self.assertTrue(args.online_extraction)
            cfg = SimpleNamespace(text_padding_id=0, text_epad_id=1)
            with patch.object(AlignedAudioDataset.registry["emiliaduplex"], "__init__",
                              return_value=None) as init:
                adapters = build_datasets(args, sources, None, cfg)
            self.assertIsInstance(adapters[0], Example)
            self.assertNotIn("language", adapters[0].options)
            self.assertEqual(init.call_args.kwargs["language"], "en")
            with self.assertRaises(ValueError):
                class Duplicate(AlignedAudioDataset, dataset_name="example"):
                    pass

    def test_cli_compatibility(self):
        for key in ("otospeech", "emiliaduplex"):
            _, sources = self.parse(f"--{key}-root", "data")
            self.assertEqual(sources, [(key, Path("data").resolve())])
        for flags in [
            ["--dataset", "behavior-sd=a", "--emiliaduplex-language", "en"],
            ["--dataset", "otospeech=a", "--crop-seconds", "1"],
            ["--dataset", "behavior-sd=a", "--dataset", "behavior-sd=./a"],
            ["--otospeech-root", "one", "--emiliaduplex-root", "two"],
            ["--manifest", "one", "--dataset", "dailytalk=two"],
        ]:
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.parse(*flags)

    def test_manifest_sessions(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.jsonl"
            path.write_text('{"audio_path":"a.wav","session_id":"s"}\n'
                            '{"audio_path":"b.wav","session_id":"s"}\n'
                            '{"audio_path":"c.wav"}\n')
            args, sources = self.parse("--dataset", f"dailytalk={path}")
            cfg = SimpleNamespace(text_padding_id=0, text_epad_id=1)
            with patch("full_duplex.dataset.sphn.durations", return_value=[12.] * 3):
                dataset, = build_datasets(args, sources, None, cfg)
            self.assertEqual(dataset.session_group(0), dataset.session_group(1))
            self.assertEqual(dataset.session_group(2), str(path.parent / "c.wav"))

    def test_path_only(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("oto", "behavior", "daily"):
                (root / name).mkdir()
            (root / "oto/a.flac").touch()
            (root / "behavior/b.flac").touch()
            (root / "behavior/b.json").write_text('{"soda_split":"train","soda_index":1}')
            sf.write(root / "daily/c.wav", np.zeros((24000, 2)), 24000)
            args, sources = self.parse("--dataset", str(root / "oto"),
                                       "--dataset", str(root / "behavior"),
                                       "--dataset", str(root / "daily"))
            self.assertTrue(args.online_extraction)
            self.assertEqual([kind for kind, _ in sources], ["otospeech", "behavior-sd", "dailytalk"])
            with self.assertRaises(SystemExit):
                self.parse("--dataset", str(root / "missing"))

    def test_raw_dailytalk_turn_order_and_missing_audio(self):
        import json
        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data" / "1"
            folder.mkdir(parents=True)
            turns = {"1": {"utterance_idx": 1, "speaker": 0},
                     "0": {"utterance_idx": 0, "speaker": 1}}
            (root / "metadata.json").write_text(json.dumps({"0": turns, "1": turns}))
            for name in ("0_1_d1.wav", "1_0_d1.wav"):
                sf.write(folder / name, np.full(72000, 0.5), 24000)
            args, sources = self.parse("--dataset", tmp)
            cfg = SimpleNamespace(text_padding_id=0, text_epad_id=1)
            dataset, = build_datasets(args, sources, None, cfg)
            self.assertEqual(dataset.rejected["incomplete"], 1)
            self.assertEqual(dataset.session_group(0), "1")
            row = dataset[0]
            self.assertGreater(row["waveform"][100].item(), 0)
            self.assertEqual(row["assistant_waveform"][100].item(), 0)
            self.assertEqual(row["waveform"][-100].item(), 0)
            self.assertGreater(row["assistant_waveform"][-100].item(), 0)

    def test_tar_and_extracted_share_session_split(self):
        from full_duplex.datasets import split_sessions
        from full_duplex.otospeech import OtoSpeechDataset
        from full_duplex.otospeech_tar import OtoSpeechTarDataset

        extracted = object.__new__(OtoSpeechDataset)
        extracted.entries = [{"session": "a"}, {"session": "b"}]
        tar = object.__new__(OtoSpeechTarDataset)
        tar.entries = [{"session_id": "a"}, {"session_id": "a"}]
        sources = [("otospeech", "one"), ("otospeech-tar", "two")]
        train, valid = split_sessions([extracted, tar], sources, .5, 42)
        self.assertCountEqual([train.indices, valid.indices], [[0, 2, 3], [1]])
        _, old = self.parse("--otospeech", "--manifest", "two")
        self.assertEqual(old, [("otospeech-tar", Path("two").resolve())])
