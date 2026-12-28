"""Separate training entry point for paired user-audio and joint speech losses."""
from dataclasses import replace

import torch
from torch.utils.checkpoint import checkpoint

from . import train
from .distributed import TrainingObjective
from .model import masked_multistream_loss


class UserAudioTextObjective(TrainingObjective):
    mask_probability = 0.30
    weight = 0.30

    def user_audio_loss(self, streams):
        model = self.model
        inputs = streams.clone()
        inputs[:, model.audio_offset:model.user_audio_offset] = model.zero_token_id
        original = model.full_duplex_config
        try:
            model.full_duplex_config = replace(original, text_mask_probability=self.mask_probability)
            logits, mask, _, _ = model.forward_training(inputs, predict_audio=False)
        finally:
            model.full_duplex_config = original
        loss, _ = masked_multistream_loss(
            logits, mask, streams, text_padding_id=self.padding_id,
            text_padding_weight=self.padding_weight, adaptive_pad_weight=self.adaptive_pad_weight,
        )
        return loss

    def forward(self, streams):
        config = self.model.full_duplex_config
        if config.text_mask_probability or config.exclude_assistant_audio:
            raise ValueError("Joint training requires unmasked text and assistant audio")
        # Recompute the auxiliary activations in backward with the same random mask.
        auxiliary = checkpoint(self.user_audio_loss, streams, use_reentrant=False)
        joint, metrics = super().forward(streams)
        total = joint + self.weight * auxiliary
        metrics["loss/user_audio_text"] = auxiliary.detach()
        metrics["loss/joint"] = joint.detach()
        metrics["loss/total"] = total.detach()
        return total, metrics


def main():
    # Only this isolated CLI process uses the paired objective.
    original = train.TrainingObjective
    train.TrainingObjective = UserAudioTextObjective
    try:
        print("Joint mask=0, user audio text mask=0.30, auxiliary weight=0.30", flush=True)
        train.main()
    finally:
        train.TrainingObjective = original


if __name__ == "__main__":
    main()
