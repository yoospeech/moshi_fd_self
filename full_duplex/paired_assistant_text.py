"""Train the paired speech objectives and a compact assistant-only text pass."""
from . import train
from .distributed import TrainingObjective
from .user_audio_text import UserAudioTextObjective


class PairedAssistantTextObjective(UserAudioTextObjective):
    def forward(self, streams, *, assistant_only=False):
        if assistant_only:
            return TrainingObjective.forward(self, streams, assistant_only=True)
        return super().forward(streams)


def main():
    original = train.TrainingObjective
    train.TrainingObjective = PairedAssistantTextObjective
    try:
        print("Joint mask=0, user audio text mask=0.30, user audio text weight=0.30", flush=True)
        train.main()
    finally:
        train.TrainingObjective = original


if __name__ == "__main__":
    main()
