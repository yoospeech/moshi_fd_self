# Troubleshooting and resource planning

[README](../README.md) · [Training](training.md) · [Inference](inference.md)

## Identify the failing stage first

| Failure location | Likely memory pressure | Relevant controls |
| --- | --- | --- |
| Cohere `generate` / encoder | Extraction batch, duration, long-audio chunks | Extraction batch size; recording segmentation |
| `mimi.encode` | Full-waveform convolution/attention intermediates | `--mimi-chunk-seconds 1` |
| Training forward/backward | Sequence length, training microbatch, activations | Training batch, gradient checkpointing |
| First `optimizer.step` | Lazy AdamW state allocation | `--optimizer adamw8bit` |

Reducing gradient accumulation does not shrink model or optimizer states.
Reducing extraction batch does not directly shrink the training model's
microbatch. Judge a memory test successful only after an optimizer update,
not merely after loss/backward logs.

## Memory checks for EmiliaDuplex

The reference run places LFM3-1.7B, Cohere Transcribe 2 and Mimi on each
training GPU. If it runs out of memory, start with the [short training
run](training.md#short-training-run) and check the first optimizer update.
Lower `--max-duration` to exclude longer clips or use smaller extraction and
training batches. Keep the extraction batch a multiple of the training batch.

## 8-bit AdamW

```bash
python -m pip install -r requirements-8bit.txt
```

Append `--optimizer adamw8bit` to the launch command. It uses bitsandbytes on CUDA and quantizes optimizer states for
large tensors; it does not quantize model weights or activations. Small
tensors retain FP32 states. The default CLI and launcher optimizer is still
ordinary `adamw`; selection is explicit.

Do not assume a fixed percentage reduction against this project's measured
AdamW run: moment dtype and small-tensor fallback affect the result. The
existing ordinary AdamW checkpoint had BF16 moments. For API details, see
[bitsandbytes optimizer documentation](https://huggingface.co/docs/bitsandbytes/optimizers).

## Streaming Mimi encoding

`--mimi-chunk-seconds 1` wraps encoding in Mimi's native streaming context and
feeds bounded waveform chunks while carrying convolution/attention state
between them. Sizes are rounded to whole 80ms frames: a requested one second
currently becomes 12 frames, or 0.96s. The last input chunk is padded and extra
output frames are removed. `0` uses whole-recording encoding.

The resulting audio codes still cover the original recording and are trained
as one sequence. This reduces Mimi intermediate memory, not the Temporal
model's sequence length. Streaming is independent of batch size: the user and
assistant waveforms can be encoded as a batch inside the streaming context.

Do not reset codec state between chunks of one recording. Also do not claim
bit-identical tokens or equal reconstructed speech quality solely from a
successful training step; numerical effects, streaming context behavior, and
boundary padding need a controlled offline/streaming comparison. That quality
comparison has not yet been measured here.

## CPU offload and other memory options

`--alignment-cpu-offload` moves Cohere to CPU after extraction and back to the
rank's GPU before the next batch. It preserves online extraction but adds
transfers and host-memory pressure. This is opt-in and differs from the
resident setup requested for the current workflow.

`--gradient-checkpointing` recomputes Temporal activations during backward.
`PYTORCH_ALLOC_CONF=expandable_segments:True` can reduce fragmentation but does
not create extra GPU capacity. Do not stop unrelated GPU processes without
checking ownership.

## Environment and device checks

```bash
python -c 'import torch, torchaudio, transformers; print(torch.__version__, torchaudio.__version__, transformers.__version__); print(torch.cuda.is_available())'
nvidia-smi
```

Install the project requirements with mutually compatible PyTorch and
TorchAudio builds. Cohere word timestamp extraction uses TorchAudio.

The EmiliaDuplex launcher uses these compatibility settings.

```bash
export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH=1
export USE_HUB_KERNELS=NO
```

These settings are already in the launchers. For an LFM3 convolution kernel failure, add `--disable-lfm3-triton` to direct
training or inference commands. The training launcher selects it automatically
for an LFM3 model path.

Mimi CUDA Graph capture is separate from `torch.compile`. A Nano run reached
eight microsteps before failing with `cudaErrorStreamCaptureInvalidated` in
Mimi's graphed transformer. Training's streaming Mimi encoder now uses the
native `no_cuda_graph()` context, preserving streaming state while executing
eagerly. Launchers also default `NO_CUDA_GRAPH=1`. This addresses the observed
capture path, not every possible CUDA error or an actual memory shortage.

One torchrun worker must be created per visible GPU. Do not use
`--nproc_per_node=2` with only one visible GPU, and do not set a shared
`--mimi-device` under DDP.

## Long recordings and apparent stalls

Online duration filters run before splitting; see [data preparation](data.md).
Use `--max-duration` to reject oversized input
segments; this does not split or crop them.
Cohere may create several internal chunks per recording, increasing the
physical model batch beyond the recording count. Memory can therefore vary
between extraction calls with the same configured batch size.

Long-audio alignment must map language codes to the same chunk/audio granularity
as the transcripts. The current online extractor expands languages for ASR
chunks; an old error such as “4 transcriptions and 2 languages” indicates the
older mapping code or a separate caller.

Read the first worker traceback before diagnosing a DDP communication stall.
An OOM on one rank can leave another rank waiting. The trainer lets torchrun
terminate peers on failure rather than masking the original error in collective
cleanup. Dataset hours are computed from retained file lengths; they may round
to `0.00` for a very small subset.

## Verification

```bash
NO_TORCH_COMPILE=1 USE_HUB_KERNELS=NO \
python -m unittest discover -s tests -v
```

These regression tests do not load large pretrained models. For actual
resident extraction/optimizer verification, use the short command in
[training](training.md#short-training-run). Keep that
execution check separate from text accuracy, timing quality, audio quality,
and held-out dialogue evaluation.
