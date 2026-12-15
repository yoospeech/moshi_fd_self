"""Preserve pretrained lexical logits and keep DSM special rows independent."""

import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from full_duplex.model import FullDuplexConfig, MoshiFullDuplexModel


class PretrainedTextHeadTests(unittest.TestCase):
    def test_tied_and_untied_heads_preserve_lexical_logits(self):
        for tied in (True, False):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as root:
                torch.manual_seed(17)
                # Source vocab is deliberately larger than the tokenized vocab:
                # rows 32/33 must still remain newly initialized PAD/EPAD rows.
                source = LlamaForCausalLM(LlamaConfig(
                    vocab_size=36, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=2, tie_word_embeddings=tied,
                )).eval()
                source.save_pretrained(root)
                config = FullDuplexConfig(
                    temporal_model=root, text_card=34, text_padding_id=32,
                    text_epad_id=33, audio_card=16, depformer_dim=16,
                    depformer_heads=2, depformer_layers=1, depformer_ffn_dim=32,
                )
                original_seed = MoshiFullDuplexModel._seed_text_from_pretrained
                captured = {}

                def seed(model, pretrained):
                    captured['embedding_special'] = model.text_emb.weight[32:].detach().clone()
                    captured['head_special'] = model.text_linear.weight[32:].detach().clone()
                    original_seed(model, pretrained)

                with patch.object(MoshiFullDuplexModel, '_seed_text_from_pretrained', seed):
                    model = MoshiFullDuplexModel(config, device='cpu', dtype=torch.float32).eval()
                torch.testing.assert_close(model.text_emb.weight[:32], source.get_input_embeddings().weight[:32])
                torch.testing.assert_close(model.text_linear.weight[:32], source.get_output_embeddings().weight[:32])
                torch.testing.assert_close(model.text_emb.weight[32:], captured['embedding_special'])
                torch.testing.assert_close(model.text_linear.weight[32:], captured['head_special'])
                self.assertNotEqual(model.text_emb.weight.data_ptr(), model.text_linear.weight.data_ptr())
                tokens = torch.tensor([[1, 5, 9, 2]])
                streams = torch.full((1, 9, 4), -1, dtype=torch.long)
                streams[:, 0] = tokens
                with torch.no_grad():
                    expected = source(tokens).logits[..., :32]
                    actual = model.forward_text(streams)[1][:, 0, :, :32]
                torch.testing.assert_close(actual, expected)
                self.assertTrue(model.text_linear.weight.requires_grad)


if __name__ == '__main__':
    unittest.main()
