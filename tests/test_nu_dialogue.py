import unittest
from unittest.mock import Mock

import torch
import test_text_masking
from full_duplex.dataset import AlignedAudioDataset, collate_dailytalk
from full_duplex.distributed import TrainingObjective
from full_duplex.model import MoshiFullDuplexModel
from full_duplex.train import online_streams


class NuDialogueTests(unittest.TestCase):
    def test_offsets_collisions_and_overflow(self):
        dataset = object.__new__(AlignedAudioDataset)
        dataset.frame_rate, dataset.sample_rate = 12.5, 24000
        dataset.nu_dialogue = True
        dataset.text_padding_id, dataset.text_epad_id = 32, 33
        dataset.alignment_filter = Mock()
        dataset.alignment_filter.rejection_reason.return_value = None
        dataset.tokenizer = Mock(return_value={
            "input_ids": [1, 2, 3, 4],
            "offset_mapping": [(0, 2), (2, 4), (4, 6), (6, 7)],
        })
        words = [["xy", [.33, .36], "A"], ["abcd", [0, .64], "A"]]
        reason, row = dataset.prepare_aligned_sample({"waveform": torch.zeros(8*1920)}, words)
        self.assertIsNone(reason)
        dataset.tokenizer.assert_called_once_with("abcd xy", add_special_tokens=False,
                                                  return_offsets_mapping=True)
        self.assertEqual(row["assistant_text_tokens"].tolist(), [1, 32, 32, 33, 2, 3, 4, 32])
        self.assertEqual(dataset.prepare_aligned_sample({"waveform": torch.zeros(6*1920)}, words),
                         ("text_overflow", None))

    def test_variable_length_17_stream_backward(self):
        test_text_masking.TextMaskingTests.setUp(self)
        self.config.num_codebooks = 8
        self.config.continuation_tts = True
        self.config.text_mask_probability = 0
        model = MoshiFullDuplexModel(self.config, device="cpu", dtype=torch.float32)
        batch = collate_dailytalk([
            dict(id=str(n), waveform=torch.ones(n*1920), assistant_waveform=torch.zeros(n*1920),
                 assistant_text_tokens=torch.tensor([32, 33, 5] + [32]*(n-3)),
                 audio_frame_length=n, assistant_text_frame_length=n)
            for n in (4, 8)
        ])
        mimi = torch.nn.Linear(1, 1)
        mimi.encode = lambda wav: wav[:, :, ::1920].long().expand(-1, 8, -1)
        streams = online_streams(batch, mimi, torch.device("cpu"), self.config)
        self.assertEqual(tuple(streams.shape), (2, 17, 9))
        self.assertTrue((streams[0, 1:9, :4] == 0).all())
        self.assertTrue((streams[0, 9:, :4] == 1).all())
        self.assertTrue((streams[0, :, 5:] == -1).all())
        _, text, _, audio = model.forward_training(streams)
        self.assertEqual(text[0, 0].tolist(), [True]*5 + [False]*4)
        self.assertEqual(audio[0].sum().item(), 8*4)
        objective = TrainingObjective(model, 32, .5, 1, .1, 100, adaptive_pad_weight=True)
        loss, _ = objective(streams)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.linears[7].weight.grad).all())
