"""Load the frozen Cohere model used for online timestamp extraction."""

from pathlib import Path
from typing import Any
from collections import Counter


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
                 offload_device=None, synchronize_ranks=False):
        self.loader, self.dataset = loader, dataset
        self.processor, self.model = processor, model
        self.batch_size, self.language = batch_size, language
        self.offload_device = offload_device
        self.synchronize_ranks = synchronize_ranks
        self.filter_stats = Counter()
        self.resume_pending = []
        self.consumed = 0
        self.pending = []
        self.legacy_alignment = False

    def _synchronize_count(self, count):
        """All training ranks emit equal batches even when rejection rates differ.

        Called once per raw extraction batch. Validation is rank-zero-only and
        must leave synchronize_ranks=False. Excess valid examples are explicitly
        dropped, not replaced with invalid examples or duplicated.
        """
        if not self.synchronize_ranks:
            return count
        import torch
        import torch.distributed as dist
        if not dist.is_initialized():
            return count
        device = self.model.device if dist.get_backend() == 'nccl' else 'cpu'
        value = torch.tensor(count, device=device, dtype=torch.long)
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
        return int(value.item())

    def __iter__(self):
        import torch
        from torchaudio.functional import resample

        self.consumed = 0
        replay, self.resume_pending = self.resume_pending, []
        for raw in self.loader:
            if replay:
                # The cursor points to the start of this raw batch. Only the
                # remaining accepted examples are delivered to the optimizer.
                for item in replay:
                    if raw[item["index"]]["id"] != item["id"]:
                        raise ValueError("resumed sample ID differs from the checkpoint")
                yield from self._microbatches(raw, replay)
                replay = []
                continue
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
                    alignments = [[w['text'], w['timestamp'], 'ASSISTANT']
                                  for w in result['chunks']]
                    prepare = (self.dataset.prepare_legacy_sample if self.legacy_alignment
                               else self.dataset.prepare_aligned_sample)
                    reason, prepared[i] = prepare(raw[i], alignments)
                    self.filter_stats[reason or 'accepted'] += 1
                del inputs, logits
                if not forced:
                    del output
                else:
                    del encoder
            if self.offload_device is not None:
                self.model.to('cpu')
                torch.cuda.empty_cache()
            accepted = [
                dict(index=i, id=item["id"], assistant_text_tokens=item["assistant_text_tokens"],
                     audio_frame_length=item["audio_frame_length"],
                     assistant_text_frame_length=item["assistant_text_frame_length"])
                for i, item in enumerate(prepared) if item is not None
            ]
            shared_count = self._synchronize_count(len(accepted))
            self.filter_stats["ddp_excess"] += len(accepted) - shared_count
            yield from self._microbatches(raw, accepted[:shared_count])
        if replay:
            raise ValueError("checkpoint has pending samples but no matching raw batch")

    def _microbatches(self, raw, accepted):
        from .dataset import collate_dailytalk

        self.pending = accepted
        if not accepted:
            self.consumed += len(raw)
        while self.pending:
            current = self.pending[:self.batch_size]
            self.pending = self.pending[self.batch_size:]
            if not self.pending:
                self.consumed += len(raw)
            yield collate_dailytalk([{**raw[item["index"]], **item} for item in current])
