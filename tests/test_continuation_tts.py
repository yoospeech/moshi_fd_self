import unittest

import torch
import test_text_masking
from full_duplex.distributed import TrainingObjective


class ContinuationTTSTests(unittest.TestCase):
    def setUp(self):
        test_text_masking.TextMaskingTests.setUp(self)
        self.config.text_mask_probability = 0
        self.config.continuation_tts = True
        self.model.eval()
        self.streams[:, 0, 4] = 5

    def test_audio_isolation_with_fixed_text(self):
        text, _, audio, _ = self.model.forward_training(self.streams)
        for channels, changing_user in [(slice(1, 5), False), (slice(5, 9), True)]:
            inputs = self.streams.clone()
            inputs[:, channels] = (inputs[:, channels] + 1) % 16
            new_text, _, new_audio, _ = self.model.forward_training(inputs)
            if changing_user:
                torch.testing.assert_close(audio, new_audio, equal_nan=True)
                self.assertFalse(torch.allclose(text, new_text, equal_nan=True))
            else:
                torch.testing.assert_close(text, new_text, equal_nan=True)
                self.assertFalse(torch.allclose(audio, new_audio, equal_nan=True))

    def test_separate_cache_matches_full_sequence(self):
        cache = {}
        sequence = self.streams
        expected = self.model.forward_text(sequence)
        frames = [self.model.forward_text(x, cache_state=cache) for x in sequence.split(1, -1)]
        self.assertIsNot(cache["continuation"]["past_key_values"], cache["tts"]["past_key_values"])
        for index, reference in enumerate(expected):
            torch.testing.assert_close(torch.cat([x[index] for x in frames], dim=-2), reference)

    def test_shared_update(self):
        self.model.train()
        objective = TrainingObjective(self.model, 32, .5, 1, .1, 100, adaptive_pad_weight=True)
        loss, metrics = objective(self.streams)
        torch.testing.assert_close(loss.detach(), metrics["loss/assistant"] + .1 * metrics["loss/assistant_audio"])
        loss.backward()
        for layer in (self.model.emb[0], self.model.emb[4], self.model.text_linear, self.model.linears[0]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertTrue(self.model.checkpoint_metadata()["continuation_tts"])
