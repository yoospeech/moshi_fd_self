import unittest
import torch

from full_duplex.sampling import RepetitionHistory, make_repetition_histories
from types import SimpleNamespace


class RepetitionTests(unittest.TestCase):
    def test_sign_duplicates_and_no_mutation(self):
        history = RepetitionHistory(2, 4)
        for token in [0, 0, 1]:
            history.append(token)
        logits = torch.tensor([4., -3., 2.])
        torch.testing.assert_close(history.apply(logits), torch.tensor([2., -6., 2.]))
        torch.testing.assert_close(logits, torch.tensor([4., -3., 2.]))

    def test_window_excludes_special_tokens(self):
        history = RepetitionHistory(2, 2, excluded=(3, 4, 5))
        for token in [0, 1, 3, 4, 5, 2]:
            history.append(token)
        self.assertEqual(list(history.tokens), [1, 2])
        torch.testing.assert_close(history.apply(torch.ones(6)), torch.tensor([1., .5, .5, 1., 1., 1.]))

    def test_disabled_and_invalid(self):
        history = RepetitionHistory()
        history.append(0)
        logits = torch.ones(2)
        self.assertIs(history.apply(logits), logits)
        for penalty in [0, .9, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                RepetitionHistory(penalty)
        for window in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                RepetitionHistory(window=window)

    def test_codebook_isolation_and_session_reset(self):
        model = SimpleNamespace(text_initial_token_id=12, initial_token_id=8, zero_token_id=-1)
        config = SimpleNamespace(text_padding_id=10, text_epad_id=11, num_codebooks=4)
        text, audio = make_repetition_histories(model, config, 9, audio_repetition_penalty=2)
        for token in [10, 11, 12, 9, 1]:
            text.append(token)
        self.assertEqual(list(text.tokens), [1])
        for token in [8, -1, 2]:
            audio[0].append(token)
        self.assertEqual(list(audio[0].tokens), [2])
        self.assertEqual(list(audio[1].tokens), [])
        self.assertEqual(audio[0].apply(torch.ones(8))[2], .5)
        self.assertEqual(audio[1].apply(torch.ones(8))[2], 1)
        _, reset = make_repetition_histories(model, config, 9, audio_repetition_penalty=2)
        self.assertTrue(all(not history.tokens for history in reset))
