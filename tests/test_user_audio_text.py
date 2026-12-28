import unittest
from unittest.mock import patch

import torch
import test_text_masking

from full_duplex.user_audio_text import UserAudioTextObjective


class UserAudioTextTest(unittest.TestCase):
    setUp = test_text_masking.TextMaskingTests.setUp

    def test_paired_update(self):
        self.config.text_mask_probability = 0
        objective = UserAudioTextObjective(self.model, 32, .5, 1, .1, 100, adaptive_pad_weight=True)
        objective.train()
        before = self.streams.clone()
        optimizer = torch.optim.SGD(objective.parameters(), lr=.01)
        with patch.object(self.model, "forward_text", wraps=self.model.forward_text) as temporal:
            loss, metrics = objective(self.streams)
            aux, joint = temporal.call_args_list
            left, right = aux.args[0], joint.args[0]
            torch.testing.assert_close(left[:, 5:], right[:, 5:])
            torch.testing.assert_close(left[:, 0], right[:, 0])
            self.assertTrue((left[:, 1:5, 2:] == -1).all())
            self.assertNotIn("text_input_mask", joint.kwargs)
            self.assertFalse(aux.kwargs["text_input_mask"][:, 2:6].any())
            loss.backward()
            torch.testing.assert_close(temporal.call_args.kwargs["text_input_mask"],
                                       aux.kwargs["text_input_mask"])
        torch.testing.assert_close(loss.detach(), metrics["loss/joint"] + .3 * metrics["loss/user_audio_text"])
        torch.testing.assert_close(before, self.streams)
        self.assertEqual(self.model.full_duplex_config.text_mask_probability, 0)
        self.assertTrue(torch.isfinite(self.model.text_linear.weight.grad).all())
        optimizer.step()
