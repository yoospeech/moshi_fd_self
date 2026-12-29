"""Joint speech training with a second, frame-aligned assistant text pass."""
from . import train
from .distributed import TrainingObjective
from .model import masked_multistream_loss


class AlignedAssistantObjective(TrainingObjective):
    def forward(self, streams, *, assistant_only=False):
        if not assistant_only:
            return super().forward(streams)

        # Keep the complete text timeline, including PAD, EPAD and invalid frames.
        aligned = streams.clone()
        aligned[:, self.model.audio_offset:] = self.model.zero_token_id
        logits, mask, _, _ = self.model.forward_training(aligned, predict_audio=False)
        loss, _ = masked_multistream_loss(
            logits, mask, aligned,
            text_padding_id=self.padding_id,
            text_padding_weight=self.padding_weight,
            adaptive_pad_weight=self.adaptive_pad_weight,
        )
        return loss


def main():
    original = train.TrainingObjective
    train.TrainingObjective = AlignedAssistantObjective
    try:
        print("Assistant-only pass keeps frame-aligned PAD and EPAD", flush=True)
        train.main()
    finally:
        train.TrainingObjective = original


if __name__ == "__main__":
    main()
