import unittest
from unittest.mock import patch

import torch
import test_text_masking
from full_duplex.paired_assistant_text import PairedAssistantTextObjective


class PairedAssistantTextTest(unittest.TestCase):
    setUp = test_text_masking.TextMaskingTests.setUp

    def test_three_paths_share_one_update(self):
        self.config.text_mask_probability = 0
        objective = PairedAssistantTextObjective(self.model, 32, .5, 1, .1, 100)
        objective.train()
        optimizer = torch.optim.SGD(objective.parameters(), lr=.01)
        before = self.streams.clone()
        with patch.object(self.model, "forward_text", wraps=self.model.forward_text) as temporal:
            text = objective(self.streams, assistant_only=True)
            compact = temporal.call_args.args[0]
            self.assertTrue((compact[:, 1:] == -1).all())
            self.assertEqual(compact[0, 0].tolist(), [self.model.text_initial_token_id, 1, 31, 2, 3])
            self.assertNotIn("text_input_mask", temporal.call_args.kwargs)
            (.2 * text).backward()
            paired, metrics = objective(self.streams)
            masked, joint = temporal.call_args_list[-2:]
            self.assertIn("text_input_mask", masked.kwargs)
            self.assertNotIn("text_input_mask", joint.kwargs)
            torch.testing.assert_close(masked.args[0][:, 5:], joint.args[0][:, 5:])
            paired.backward()
        torch.testing.assert_close(paired.detach(), metrics["loss/joint"] + .3 * metrics["loss/user_audio_text"])
        torch.testing.assert_close(self.streams, before)
        self.assertTrue(torch.isfinite(text))
        self.assertTrue(torch.isfinite(self.model.text_linear.weight.grad).all())
        optimizer.step()
