import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from full_duplex.model import FullDuplexConfig, MoshiFullDuplexModel
from full_duplex.distributed import TrainingObjective


class TextMaskingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        )).save_pretrained(directory.name)
        self.config = FullDuplexConfig(
            temporal_model=directory.name, text_card=34,
            text_padding_id=32, text_epad_id=33, audio_card=16,
            depformer_dim=16, depformer_heads=2, depformer_layers=1,
            depformer_ffn_dim=32, text_mask_probability=1,
            text_mask_excluded_ids=[31],
        )
        self.model = MoshiFullDuplexModel(self.config, device='cpu', dtype=torch.float32)
        self.streams = torch.randint(0, 16, (1, 9, 8))
        self.streams[:, 0] = torch.tensor([1, 32, 33, 31, -1, 2, 3, 4])

    def test_targets_depth_specials_and_backward(self):
        before = self.streams.clone()
        self.model.train()
        with patch.object(self.model, 'forward_text', wraps=self.model.forward_text) as temporal, \
             patch.object(self.model, 'forward_assistant_audio_training', wraps=self.model.forward_assistant_audio_training) as depth:
            objective = TrainingObjective(self.model, 32, .5, 1, .1, 100)
            loss, _ = objective(self.streams)
            loss.backward()
        self.assertEqual(temporal.call_args.kwargs['text_input_mask'].tolist(),
                         [[False, True, False, False, False, False, True, True]])
        torch.testing.assert_close(depth.call_args.args[0][:, 0], self.streams[:, 0])
        torch.testing.assert_close(self.streams, before)
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(self.model.depformer_text_emb.weight.grad)
        self.assertTrue(torch.isfinite(self.model.text_linear.weight.grad).all())

    def test_embeddings_and_attention(self):
        sequence = self.model._get_initial_token().expand(1, -1, 2).clone()
        sequence[:, 0] = 1
        with patch.object(self.model.transformer, 'forward', wraps=self.model.transformer.forward) as backbone:
            self.model.forward_text(sequence)
            original = backbone.call_args.kwargs
            self.model.forward_text(sequence, text_input_mask=torch.ones(1, 2, dtype=torch.bool))
            masked = backbone.call_args.kwargs
        torch.testing.assert_close(original['attention_mask'], masked['attention_mask'])
        torch.testing.assert_close(original['inputs_embeds'] - masked['inputs_embeds'], self.model.text_emb(sequence[:, 0]))

    def test_eval_and_zero_probability(self):
        self.model.eval()
        with patch.object(self.model, 'forward_text', wraps=self.model.forward_text) as temporal:
            reference = self.model.forward_training(self.streams)[0]
            self.assertNotIn('text_input_mask', temporal.call_args.kwargs)
        self.config.text_mask_probability = 0
        self.model.train()
        with patch.object(self.model, 'forward_text', wraps=self.model.forward_text) as temporal:
            unmasked = self.model.forward_training(self.streams)[0]
            self.assertNotIn('text_input_mask', temporal.call_args.kwargs)
        torch.testing.assert_close(reference, unmasked, equal_nan=True)

    def test_thirty_percent_and_metadata(self):
        torch.manual_seed(99)
        self.config.text_mask_probability = .3
        self.model.train()
        streams = torch.ones(2, 9, 400, dtype=torch.long)
        with torch.no_grad(), patch.object(self.model, 'forward_text', wraps=self.model.forward_text) as temporal:
            self.model.forward_training(streams, predict_audio=False)
        mask = temporal.call_args.kwargs['text_input_mask']
        self.assertFalse(mask[:, 0].any())
        self.assertTrue(.25 < mask[:, 1:].float().mean() < .35)
        self.assertEqual(self.model.checkpoint_metadata()['text_mask_probability'], .3)
