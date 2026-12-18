"""Bounded repetition histories, independent of model/cache state."""
from collections import deque
import math

import torch


class RepetitionHistory:
    def __init__(self, penalty=1.0, window=64, *, excluded=()):
        if not math.isfinite(penalty) or penalty < 1:
            raise ValueError('repetition penalty must be finite and >= 1')
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError('repetition window must be a positive integer')
        self.penalty = penalty
        self.tokens = deque(maxlen=window)
        self.excluded = set(excluded)

    def append(self, token):
        if token not in self.excluded:
            self.tokens.append(token)

    def apply(self, logits):
        if self.penalty == 1 or not self.tokens:
            return logits
        scores = logits.float().clone()
        indices = torch.tensor(sorted(set(self.tokens)), device=scores.device)
        values = scores[..., indices]
        scores[..., indices] = torch.where(values >= 0, values / self.penalty, values * self.penalty)
        return scores


def add_repetition_args(parser):
    parser.add_argument('--text-repetition-penalty', type=float, default=1.0)
    parser.add_argument('--text-repetition-window', type=int, default=64,
                        help='recent ordinary text tokens; PAD/EPAD/EOS/INIT excluded')
    parser.add_argument('--audio-repetition-penalty', type=float, default=1.0,
                        help='experimental per-codebook penalty; 1 disables it')
    parser.add_argument('--audio-repetition-window', type=int, default=16,
                        help='recent generated frames in each codebook')


def repetition_kwargs(args):
    values = {key: getattr(args, key) for key in (
        'text_repetition_penalty', 'text_repetition_window',
        'audio_repetition_penalty', 'audio_repetition_window',
    )}
    # Fail before loading expensive model/codec weights.
    RepetitionHistory(values['text_repetition_penalty'], values['text_repetition_window'])
    RepetitionHistory(values['audio_repetition_penalty'], values['audio_repetition_window'])
    return values


def make_repetition_histories(model, config, text_eos_id, *,
                              text_repetition_penalty=1.0, text_repetition_window=64,
                              audio_repetition_penalty=1.0, audio_repetition_window=16):
    text = RepetitionHistory(text_repetition_penalty, text_repetition_window, excluded=(
        config.text_padding_id, config.text_epad_id, model.text_initial_token_id, text_eos_id,
    ))
    audio = [RepetitionHistory(audio_repetition_penalty, audio_repetition_window, excluded=(
        model.initial_token_id, model.zero_token_id,
    )) for _ in range(config.num_codebooks)]
    return text, audio
