# Model and supervision

[README](../README.md) · [Data](data.md) · [Training](training.md)

## Components and ownership

| Component | Role | Updated by optimizer? |
| --- | --- | --- |
| Cohere Transcribe 2 Nano (default) | Assistant transcription or forced word alignment | No |
| Mimi | User/assistant waveform to discrete audio codebooks | No |
| Temporal Transformer | Shared causal dialogue state from text/audio history | Yes |
| Text/audio embeddings and assistant text head | Stream representation and text prediction | Yes |
| Moshi Depth Transformer and codebook heads | Assistant audio prediction within each frame | Yes |

The Temporal backbone is initialized from a text model such as SmolLM2-135M or
LFM3-1.7B. Both text input embeddings and lexical output-head rows are copied
from the pretrained causal LM, including untied output heads. PAD/EPAD and
the input INIT row retain their new initialization. Input/output parameters
remain independent during fine-tuning even when the source LM ties them.
The additional
speech modules are not loaded from a complete pretrained Moshi dialogue model;
they must learn the speech task. Small smoke runs verify execution, not usable
speech or dialogue quality.

## Shared audio clock

The default configuration uses four Mimi codebooks per speaker at 12.5Hz
(80ms per frame), one assistant text stream, and nine streams in total:

```text
stream: assistant_text | assistant q0 q1 q2 q3 | user q0 q1 q2 q3
delay:        0        |            0  1  1  1 |       0  1  1  1
```

The semantic codebook q0 has zero interleaving delay. Acoustic codebooks lag
one frame. These are codebook delays, not the assistant's conversational
response latency. Word timestamps determine where assistant lexical targets
are placed on the waveform timeline.

## PAD/EPAD text targets

Assistant word starts are mapped to frames with `round(start_seconds * 12.5)`.
Each word is tokenized with a leading space and its BPE pieces occupy
consecutive frames. Unoccupied frames contain PAD. EPAD is placed immediately
before a word unless it would overwrite another lexical piece. A word mapped
to frame zero is shifted to frame one to leave space for EPAD.

PAD teaches when not to emit lexical text; EPAD marks an approaching word.
Neither is a speaker BEGIN/END label. The recurring causal rhythm can be read
as `PAD → acoustic history → EPAD → lexical text`; it is not a separate sequence
of four training phases. Online and legacy collision handling differ as
described in [data preparation](data.md).

## Causal training and generation

Training shifts the interleaved streams before the Temporal forward pass, so
current assistant targets are predicted from causal history. The Depth
Transformer predicts assistant codebooks using the Temporal state, current
assistant text, and preceding codebooks in depth order. Past assistant audio
is teacher-forced during training.

At inference, user codebooks are force-fed from the input recording. Assistant
text and audio are sampled autoregressively, and generated assistant audio is
fed back as subsequent context. Codebooks are undelayed before Mimi decoding.
User audio is never an audio loss target; no user-text head is trained.

## Objective

Training CLI defaults:

```text
total = 1.0 × assistant_text_loss + 1.0 × assistant_audio_loss
```

Text cross-entropy weights PAD frames by 0.5 and other targets, including EPAD,
by 1.0, then normalizes by the sum of weights. Audio cross-entropy is normalized
across codebooks with weight 100 on q0 and weight 1 on the others:

```text
audio_loss = (100 × CE(q0) + CE(q1) + CE(q2) + CE(q3)) / 103
```

Changing `--semantic-loss-weight` changes that normalized mixture. It is not
an additional unnormalized 100× multiplier on the final audio loss.
`--audio-loss-weight 0` skips the Depth prediction path; it does not create a
trained assistant audio generator.

## Text-only replay

`--text-only-fraction` removes both audio streams from selected samples while
retaining their assistant text timeline. These examples have no assistant
audio loss targets. They come from the same paired dataset, not an independent
text corpus. Selection occurs inside each rank's training microbatch, with at
least one acoustic-conditioned sample retained.

For example, batch 4 and fraction 0.5 select two acoustic and two text-only
examples. A fraction above zero requires configured batch size at least two.
The low-memory resident launcher uses batch 1 and fraction 0; validation uses
all available acoustic context.

## Implementation map

| Source | Responsibility |
| --- | --- |
| `full_duplex/alignment.py` | Frozen Cohere loading and online extraction batches |
| `full_duplex/dataset.py` | Waveform loading, PAD/EPAD rendering, collation |
| `full_duplex/model.py` | Temporal/Depth network, interleaving, losses |
| `full_duplex/optim.py` | AdamW or optional 8-bit AdamW |
| `full_duplex/distributed.py` | Rank/device setup and DDP objective wrapper |
| `full_duplex/train.py` | Mimi encoding, accumulation, validation, saving |
| `full_duplex/inference.py` | Autoregressive text/audio reference generation |
