import unittest
from unittest.mock import patch

import torch
import test_text_masking
from full_duplex.aligned_assistant_text import AlignedAssistantObjective


class AlignedAssistantTest(unittest.TestCase):
    setUp = test_text_masking.TextMaskingTests.setUp

    def test_alignment_and_shared_update(self):
        self.config.text_mask_probability = 0
        objective = AlignedAssistantObjective(self.model, 32, .5, 1, .1, 100, adaptive_pad_weight=True)
        original = self.streams.clone()
        with patch.object(self.model, "forward_training", wraps=self.model.forward_training) as forward:
            text = objective(self.streams, assistant_only=True)
            aligned = forward.call_args.args[0]
            torch.testing.assert_close(aligned[:, 0], original[:, 0])
            self.assertTrue((aligned[:, 1:] == self.model.zero_token_id).all())
            self.assertFalse(forward.call_args.kwargs["predict_audio"])
            (.2 * text).backward()
            self.assertIsNone(self.model.depformer_text_emb.weight.grad)
            joint, _ = objective(self.streams)
            joint.backward()
            self.assertEqual(forward.call_count, 2)
            self.assertTrue(forward.call_args.kwargs["predict_audio"])
        torch.testing.assert_close(original, self.streams)
        self.assertTrue(torch.isfinite(text + joint))
        self.assertIsNotNone(self.model.depformer_text_emb.weight.grad)
