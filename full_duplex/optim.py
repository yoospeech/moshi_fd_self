"""Optimizer selection with an optional bitsandbytes dependency."""

import torch


def build_optimizer(param_groups, *, name: str = 'adamw', device='cpu'):
    kwargs = {'betas': (0.9, 0.95), 'weight_decay': 0.1}
    if name == 'adamw':
        return torch.optim.AdamW(param_groups, foreach=False, **kwargs)
    if name != 'adamw8bit':
        raise ValueError(f'unknown optimizer: {name}')
    if torch.device(device).type != 'cuda':
        raise ValueError('adamw8bit requires a CUDA training device')
    try:
        from bitsandbytes.optim import AdamW8bit
    except ImportError as error:
        raise RuntimeError(
            'adamw8bit requires bitsandbytes; install requirements-8bit.txt '
            'in the training environment'
        ) from error
    # Small tensors retain FP32 states by the bitsandbytes default (4096).
    # Only optimizer states are quantized; model weights are unchanged.
    return AdamW8bit(param_groups, min_8bit_size=4096, **kwargs)
