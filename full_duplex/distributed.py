"""Process-local device selection and the DDP training entry point."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn

from .model import masked_multistream_loss


def setup():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        if local_rank >= torch.cuda.device_count():
            raise ValueError("LOCAL_RANK exceeds the visible GPU count")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(minutes=60),
        )
    return rank, world_size, device


def barrier():
    if dist.is_initialized():
        dist.barrier()


class TrainingObjective(nn.Module):
    """DDP must invoke forward, not a method on the unwrapped model."""

    def __init__(
        self, model, padding_id, padding_weight, text_loss_weight,
        audio_loss_weight, semantic_loss_weight, *, adaptive_pad_weight=False
    ):
        super().__init__()
        self.model = model
        self.padding_id = padding_id
        self.padding_weight = padding_weight
        self.adaptive_pad_weight = adaptive_pad_weight
        self.text_loss_weight = text_loss_weight
        self.audio_loss_weight = audio_loss_weight
        self.semantic_loss_weight = semantic_loss_weight

    def forward(self, streams, *, assistant_only=False):
        if assistant_only:
            # Compact the same aligned targets, without any audio or temporal masking.
            tokens = streams[:, 0]
            keep = (tokens >= 0) & (tokens != self.padding_id)
            keep &= tokens != self.model.full_duplex_config.text_epad_id
            rows = [row[mask] for row, mask in zip(tokens, keep)]
            targets = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-1)
            if targets.size(1) == 0:
                return self.model.text_emb.weight.sum() * 0
            inputs = streams.new_full((*streams.shape[:2], targets.size(1)), -1)
            inputs[:, 0, 0] = self.model.text_initial_token_id
            inputs[:, 0, 1:] = targets[:, :-1]
            _, logits = self.model.forward_text(inputs)
            return nn.functional.cross_entropy(
                logits[:, 0].flatten(0, 1), targets.flatten(), ignore_index=-1
            )

        text_logits, text_mask, audio_logits, audio_mask = self.model.forward_training(
            streams, predict_audio=self.audio_loss_weight > 0
        )
        return masked_multistream_loss(
            text_logits, text_mask, streams,
            text_padding_id=self.padding_id,
            text_padding_weight=self.padding_weight,
            adaptive_pad_weight=self.adaptive_pad_weight,
            text_loss_weight=self.text_loss_weight,
            audio_logits=audio_logits,
            audio_mask=audio_mask,
            audio_loss_weight=self.audio_loss_weight,
            semantic_loss_weight=self.semantic_loss_weight,
        )
