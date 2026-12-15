"""Load the frozen Cohere model used for online timestamp extraction."""

from pathlib import Path
from typing import Any


COHERE_REPOSITORY = "CohereLabs/cohere-transcribe-2.0-nano"


def load_cohere(
    model_id: str | Path = COHERE_REPOSITORY,
    *,
    device: str = "cpu",
    dtype: Any = None,
) -> tuple[Any, Any]:
    """Load a model ID or local directory through Transformers.

    Call once in the training process, not inside DataLoader workers. Model
    weights are cached on disk; extracted transcripts are not cached here.
    Transformers automatically downloads missing files to the Hugging Face
    cache when a repository ID is supplied. No submodule is needed.
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(str(model_id))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_id), **({'dtype': dtype} if dtype is not None else {}),
    )

    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return processor, model


class OnlineExtractionBatches:
    """Extract once per raw batch, then yield bounded training microbatches."""

    def __init__(self, loader, dataset, processor, model, batch_size, language=None,
                 offload_device=None):
        self.loader, self.dataset = loader, dataset
        self.processor, self.model = processor, model
        self.batch_size, self.language = batch_size, language
        self.offload_device = offload_device

    def __iter__(self):
        import math
        import time
        import torch
        from torchaudio.functional import resample
        from .dataset import collate_dailytalk

        for raw in self.loader:
            started = time.perf_counter()
            if self.offload_device is not None:
                self.model.to(self.offload_device)
            prepared = [None] * len(raw)
            # Separate forced alignment from ASR so existing text is never decoded.
            for forced in (True, False):
                indices = [i for i, item in enumerate(raw)
                           if bool((item.get('text') or '').strip()) == forced]
                if not indices:
                    continue
                audios = [resample(raw[i]['assistant_waveform'], 24000, 16000).numpy()
                          for i in indices]
                languages = [raw[i]['language'] or self.language for i in indices]
                inputs = self.processor.apply_transcription_request(
                    audios, language=languages,
                ).to(self.model.device, dtype=self.model.dtype)
                with torch.inference_mode():
                    if forced:
                        encoder = self.model.model.encoder(
                            inputs['input_features'], attention_mask=inputs['attention_mask'],
                            output_hidden_states=True,
                        )
                        logits = self.model.get_alignment_logits(
                            encoder, inputs['input_features'], inputs['attention_mask'],
                        )
                        texts = [raw[i]['text'] for i in indices]
                    else:
                        output = self.model.generate(**inputs, return_alignment_logits=True)
                        logits = output.alignment_logits
                        texts = self.processor.decode(output.sequences, skip_special_tokens=True)
                    alignment_languages = languages
                    if not forced and inputs['audio_chunk_index'] is not None:
                        alignment_languages = [languages[sample] for sample, _ in inputs['audio_chunk_index']]
                    results = self.processor.align_word_timestamps(
                        texts, logits, inputs['attention_mask'], language=alignment_languages,
                        audio_chunk_index=inputs['audio_chunk_index'],
                    )
                for i, result in zip(indices, results, strict=True):
                    frames = max(1, math.ceil(raw[i]['waveform'].numel() / 1920))
                    alignments = [[w['text'], w['timestamp'], 'ASSISTANT']
                                  for w in result['chunks'] if None not in w['timestamp']]
                    tokens = self.dataset._aligned_text_stream(
                        alignments, frames, shift_collisions=True,
                    )
                    prepared[i] = {**raw[i], 'assistant_text_tokens': tokens,
                                   'audio_frame_length': frames,
                                   'assistant_text_frame_length': tokens.numel()}
                del inputs, logits
                if not forced:
                    del output
                else:
                    del encoder
            print(f'online extraction device={self.model.device} samples={len(raw)} '
                  f'seconds={time.perf_counter()-started:.3f}', flush=True)
            if self.offload_device is not None:
                self.model.to('cpu')
                torch.cuda.empty_cache()
            for start in range(0, len(prepared), self.batch_size):
                yield collate_dailytalk(prepared[start:start+self.batch_size])
