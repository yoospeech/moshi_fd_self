"""Stateful, batch-one generation on the checkpoint's delayed timeline."""
import torch

from .inference import sample_text
from .sampling import make_repetition_histories


class StreamingGenerator:
    def __init__(self, model, *, greedy=True, text_eos_id=None,
                 text_repetition_penalty=1.0, text_repetition_window=64,
                 audio_repetition_penalty=1.0, audio_repetition_window=16):
        self.model = model
        self.config = model.full_duplex_config
        self.greedy = greedy
        self.text_eos_id = text_eos_id
        self.cache = {}
        self.frame = model._get_initial_token()
        self.step_index = 0
        self.user_history = []
        self.pending = {}
        self.finished = False
        self.text_history, self.audio_histories = make_repetition_histories(
            model, self.config, text_eos_id,
            text_repetition_penalty=text_repetition_penalty,
            text_repetition_window=text_repetition_window,
            audio_repetition_penalty=audio_repetition_penalty,
            audio_repetition_window=audio_repetition_window,
        )

    @torch.inference_mode()
    def step(self, user_codes):
        model, config, s = self.model, self.config, self.step_index
        if user_codes.shape != (1, config.num_codebooks, 1):
            raise ValueError('expected one Mimi frame [1, codebooks, 1]')
        if s >= config.context - 1:
            raise RuntimeError('session context exhausted; reconnect to reset')
        user_codes = user_codes.to(model.device)
        self.user_history.append(user_codes)
        temporal, logits = model.forward_text(self.frame, cache_state=self.cache)
        token = config.text_padding_id if self.finished else sample_text(
            self.text_history.apply(logits[0, 0, -1]), temperature=.7, top_k=25, greedy=self.greedy,
        )
        self.text_history.append(token)
        self.finished |= token == self.text_eos_id
        self.pending.setdefault(s, {})['text'] = token
        assistant = []
        for q, delay in enumerate(config.audio_delays):
            source = s - delay
            if source < 0:
                assistant.append(model.initial_token_id)
                continue
            inputs = []
            for d in range(q + 1):
                ids = torch.tensor([[token if d == 0 else assistant[d - 1]]], device=model.device)
                embedding = model.depformer_text_emb if d == 0 else model.depformer_emb[d - 1]
                inputs.append(embedding(ids) + model.depformer_in[d](temporal))
            depth = model.depformer(torch.cat(inputs, dim=1))
            audio_logits = model.linears[q](model.depformer_norms[q](depth[:, q]))
            value = sample_text(self.audio_histories[q].apply(audio_logits[0]), temperature=.8, top_k=250, greedy=self.greedy)
            self.audio_histories[q].append(value)
            assistant.append(value)
            self.pending.setdefault(source, {})[q] = value
        frame = torch.full_like(self.frame, model.zero_token_id)
        frame[:, 0, 0] = token
        frame[:, model.audio_offset:model.user_audio_offset, 0] = torch.tensor(assistant, device=model.device)
        for q, delay in enumerate(config.audio_delays):
            source = s - delay
            frame[:, model.user_audio_offset + q, 0] = (
                self.user_history[source][:, q, 0] if source >= 0 else model.initial_token_id
            )
        self.frame = frame
        self.step_index += 1
        source = s - max(config.audio_delays)
        if source < 0:
            return None
        result = self.pending.pop(source)
        codes = torch.tensor([result[q] for q in range(config.num_codebooks)], device=model.device).view(1, -1, 1)
        return result['text'], codes
