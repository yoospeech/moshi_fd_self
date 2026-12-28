from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from full_duplex import train
from full_duplex.checkpoint import (
    ResumeSampler, legacy_order, read_checkpoint, restore_split, check_settings,
)


class TinyModel(torch.nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.transformer = torch.nn.Linear(1, 1)
        self.head = torch.nn.Linear(1, 1)

    def checkpoint_metadata(self):
        return asdict(self.config)


class Objective(torch.nn.Module):
    def __init__(self, model, *args, adaptive_pad_weight=False):
        super().__init__()
        self.model = model

    def forward(self, x):
        loss = self.model.head(self.model.transformer(x) + torch.rand_like(x)).square().mean()
        metrics = {k: loss.detach() for k in ("loss/total", "loss/assistant",
                   "assistant/non_pad_accuracy", "assistant/accuracy")}
        return loss, metrics


class Samples(torch.utils.data.Dataset):
    root = "example"
    entries = list(range(11))
    original_size, filtered_hours, rejected = 11, 1, {}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        return dict(id=index, waveform=torch.ones(1), assistant_waveform=torch.ones(1),
                    assistant_text_tokens=torch.ones(1), audio_frame_length=1,
                    assistant_text_frame_length=1)


class ResumeTests(TestCase):
    def test_real_loop_matches_uninterrupted_training(self):
        def run(output, *flags):
            seen = []

            def streams(batch, *args):
                seen.extend(batch["ids"])
                return torch.tensor(batch["ids"], dtype=torch.float32)[:, None]

            argv = ["train", "--manifest", "example", "--steps", "8", "--batch-size", "2",
                    "--num-workers", "0", "--grad-accum", "2", "--save-every", "3",
                    "--output", str(output), *flags]
            with patch("sys.argv", argv), patch.multiple(
                train, setup=lambda: (0, 1, torch.device("cpu")),
                resolve_model_source=lambda *a: ("tiny", None),
                MoshiFullDuplexModel=TinyModel, TrainingObjective=Objective,
                build_datasets=lambda *a: [Samples()], online_streams=streams,
                print_model_summary=lambda *a, **kw: None,
            ), patch.object(train.AutoTokenizer, "from_pretrained") as tokenizer, \
                    patch.object(train.moshi_loaders, "hf_get", return_value="mock"), \
                    patch.object(train.moshi_loaders, "get_mimi", return_value=torch.nn.Identity()), \
                    patch("torch.utils.tensorboard.SummaryWriter"):
                tokenizer.return_value.__len__.return_value = 10
                train.run_training()
            return seen, torch.load(output / "checkpoint_00000008.pt", weights_only=True)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            full, expected = run(root / "full")
            # A save due at step 3 waits for the completed update at step 4.
            start = root / "full" / "checkpoint_00000004.pt"
            self.assertFalse((start.parent / "checkpoint_00000003.pt").exists())
            with self.assertRaises(ValueError):
                read_checkpoint(start, 4)
            resumed, actual = run(root / "resumed", "--resume", str(start))
            self.assertEqual(resumed, full[8:])
            self.assertEqual(actual["step"], 8)
            torch.testing.assert_close(actual["model"], expected["model"], rtol=0, atol=0)
            torch.testing.assert_close(actual["optimizer"], expected["optimizer"], rtol=0, atol=0)

    def test_legacy_first_epoch_and_rank_order(self):
        rng = torch.get_rng_state()
        loader = torch.utils.data.DataLoader(range(20), batch_size=4, shuffle=True)
        self.assertEqual(legacy_order(20, rng).tolist(), torch.cat(list(loader)).tolist())
        for rank in (0, 1):
            original = ResumeSampler(21, rank, 2, 33, dict(epoch=2, offset=0))
            restored = ResumeSampler(21, rank, 2, 33, dict(epoch=2, offset=4, order=original.order))
            self.assertEqual(list(restored), list(original)[4:])
            restored.set_epoch(3)
            original.set_epoch(3)
            self.assertEqual(list(restored), list(original))

    def test_incompatible_data(self):
        with self.assertRaises(ValueError):
            restore_split(range(3), dict(train_indices=[0, 1], valid_indices=[1]), [])
        with self.assertRaises(ValueError):
            restore_split(range(2), dict(train_indices=[0], valid_indices=[1], fingerprint="a"), [], "b")
        with self.assertRaises(ValueError):
            check_settings({"batch_size": 4}, {"batch_size": 2})

    def test_filtered_partial_extraction_resumes_next_accepted_sample(self):
        from full_duplex.alignment import OnlineExtractionBatches
        from unittest.mock import Mock

        raw = [Samples()[i] for i in range(5)]
        online = OnlineExtractionBatches([], None, None, None, 2)
        list(online._microbatches(raw, []))
        self.assertEqual(online.consumed, 5)
        accepted = [dict(index=i, id=i, assistant_text_tokens=torch.tensor([i]),
                         audio_frame_length=1, assistant_text_frame_length=1)
                    for i in (0, 2, 4)]
        first = next(online._microbatches(raw, accepted))
        self.assertEqual(first["ids"], [0, 2])
        self.assertEqual(online.consumed, 5)
        processor = Mock()
        resumed = OnlineExtractionBatches([raw], None, processor, None, 2)
        resumed.resume_pending = online.pending
        last, = list(resumed)
        self.assertEqual(last["ids"], [4])
        self.assertEqual(last["assistant_text_tokens"].item(), 4)
        self.assertEqual(resumed.consumed, 5)
        self.assertEqual(resumed.pending, [])
        processor.apply_transcription_request.assert_not_called()

    def test_legacy_checkpoint_and_original_split(self):
        import json
        from full_duplex.checkpoint import restore_optimizer
        from full_duplex.model import FullDuplexConfig

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = asdict(FullDuplexConfig())
            del config["text_mask_probability"], config["text_mask_excluded_ids"]
            (root / "config.json").write_text(json.dumps(config))
            (root / "split.json").write_text(json.dumps(dict(
                seed=42, valid_ratio=.25, train_indices=[2, 0, 3], valid_indices=[1])))
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            path = root / "checkpoint_00000001.pt"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            optimizer_type="torch.optim.adamw.AdamW", step=1), path)
            saved, cfg = read_checkpoint(path, 10)
            self.assertEqual(cfg.text_mask_probability, 0)
            train_set, valid = restore_split(range(4), saved["split"], [])
            self.assertEqual(list(train_set), [2, 0, 3])
            self.assertEqual(list(valid), [1])
            restored = torch.optim.AdamW(model.parameters())
            restore_optimizer(restored, saved)
            torch.testing.assert_close(restored.state_dict(), optimizer.state_dict())
            with self.assertRaises(ValueError):
                restore_optimizer(torch.optim.SGD(model.parameters(), lr=.01), saved)
