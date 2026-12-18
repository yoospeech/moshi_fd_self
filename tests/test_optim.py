import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from full_duplex.optim import build_optimizer


class OptimizerTests(unittest.TestCase):
    def test_adamw_updates_both_learning_rate_groups(self):
        first = torch.nn.Parameter(torch.ones(2))
        second = torch.nn.Parameter(torch.ones(2))
        optimizer = build_optimizer([
            {'params': [first], 'lr': 1e-3}, {'params': [second], 'lr': 1e-2},
        ])
        (first.sum() + second.sum()).backward()
        optimizer.step()
        self.assertLess(second[0].item(), first[0].item())
        self.assertEqual(optimizer.param_groups[0]['betas'], (0.9, 0.95))

    def test_8bit_rejects_cpu(self):
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            build_optimizer([], name='adamw8bit', device='cpu')

    def test_8bit_preserves_groups_and_quantization_threshold(self):
        module = ModuleType('bitsandbytes.optim')
        module.AdamW8bit = Mock()
        groups = [{'params': [], 'lr': 2e-5}, {'params': [], 'lr': 2e-4}]
        with patch.dict('sys.modules', {'bitsandbytes.optim': module}):
            build_optimizer(groups, name='adamw8bit', device='cuda:1')
        module.AdamW8bit.assert_called_once_with(
            groups, min_8bit_size=4096, betas=(0.9, 0.95), weight_decay=0.1,
        )


if __name__ == '__main__':
    unittest.main()
