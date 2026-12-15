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

## Measured footprint on the tested configuration

Historical measurements with the larger Cohere Transcribe 2, not the current
Nano default. Per rank, with Cohere BF16, Mimi FP32, and SmolLM2-135M plus the small
128-dimensional Depth model:

| Item | Measured footprint |
| --- | --- |
| Cohere Transcribe 2 parameters | 4.04 GiB |
| Mimi parameters and buffers | 0.36 GiB |
| Trainable model parameters | 0.39 GiB |
| Ordinary AdamW moments from a saved run | 0.68 GiB |

These sum to about 5.47GiB before gradients, DDP buckets, temporary tensors,
CUDA context, and allocator reservations. They are not a total peak-memory
estimate. Other processes were also using roughly 1GiB on GPU 1 during testing.
Do not infer that every eight-gigabyte GPU can run every sample length.

Ordinary AdamW failed while allocating its first optimizer state with both
frozen models resident. A four-microstep resident run passed with 8-bit AdamW,
but later full-data attempts also exhausted memory in Mimi encoding or
backward. Nano is now the default to reduce the resident model footprint;
the 4.04GiB value above must not be used as its memory estimate.

## 8-bit AdamW

```bash
python -m pip install -r requirements-8bit.txt
```

Select `--optimizer adamw8bit`, or `OPTIMIZER=adamw8bit` with the resident
launcher. It uses bitsandbytes on CUDA and quantizes optimizer states for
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

The tested `moshi_tiny` environment used Python 3.14, PyTorch/TorchAudio 2.9.1,
Transformers 5.27.1, and bitsandbytes 0.49.2. Transformers below 5.27 do not
provide the Cohere interface used here; missing TorchAudio prevents word
timestamp alignment. Install mutually compatible PyTorch/TorchAudio builds.

On that Python 3.14 environment, disable compilation and optional Hub kernels:

```bash
export NO_TORCH_COMPILE=1
export NO_CUDA_GRAPH=1
export USE_HUB_KERNELS=NO
```

These settings are already in the launchers. The observed Triton RMSNorm
backward failure mentioned `ast.Num`. For an LFM3 convolution kernel failure,
add `--disable-lfm3-triton` to training/inference; the resident launcher selects
it automatically for an LFM3 model name. This is a different switch from
`USE_HUB_KERNELS` and is not valid for a SmolLM2 model.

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
Use `--max-duration` (or launcher `MAX_DURATION`) to reject oversized input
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
[training](training.md#explicit-cli-and-short-validation-run). Keep that
execution check separate from text accuracy, timing quality, audio quality,
and held-out dialogue evaluation.
