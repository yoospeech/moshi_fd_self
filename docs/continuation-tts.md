# Continuation + TTS

The shared Temporal Transformer runs twice per frame. Continuation reads user audio and prior assistant text to predict the next assistant text token. TTS reads prior assistant audio and text. The Depth Transformer combines the TTS state with the current assistant text token and preceding codebooks to predict Mimi codes. Training supplies the current target text token. Generation supplies the sampled token. This is the only path from user audio into TTS during generation.

Both passes preserve frame alignment, PAD, EPAD and acoustic delays. The 10k baseline uses adaptive PAD weighting, a text loss weight of 1.0 and a codec loss weight of 0.1. The new launcher disables random text masking and auxiliary losses. Validation uses the same split architecture. The checkpoint config records `continuation_tts`. Older checkpoints default to joint inference. Keep each experiment's config next to its checkpoint.

## One real update and a generation check

Run from the repository root with the original SpokenQA data and 10k checkpoint available. The launchers accept TRAIN_PYTHON and CUDA_VISIBLE_DEVICES.

```bash
TRAIN_OUTPUT=runs/continuation_tts_smoke_10k TRAIN_STEPS=10001 \
  bash scripts/train_continuation_tts.sh --valid-every 10001 --valid-batches 1
TRAIN_OUTPUT=runs/continuation_tts_smoke_10k \
  bash scripts/eval_continuation_tts.sh smoke 10001
```

Open `runs/continuation_tts_smoke_10k/spokenqa_v1/report.html`. The smoke set contains three questions and silence. Use a fresh output directory for a new branch because the evaluator caches completed items by step.

## Matched 2,000-step experiment

```bash
bash scripts/train_continuation_tts.sh
bash scripts/eval_continuation_tts.sh smoke 12000
```

The default output is `runs/lfm3_continuation_tts_from10k`. Set TRAIN_RESUME to the 11k checkpoint to resume an interrupted run. TRAIN_STEPS is the absolute target.

## Smoke result on 2026-12-29

The GPU run restored the joint checkpoint and optimizer at step 10,000. One four-session update produced text CE 1.0646, weighted-codebook CE 1.3899 and total loss 1.2036. One validation batch yielded loss 1.2753. Reloading the saved checkpoint produced stereo WAVs and token events for all four inputs.

Greedy decoding emitted only PAD on all three spoken questions (203, 197 and 196 frames) and on silence. The assistant channel measured about −73.5 dBFS RMS. The initial 10,000-step weights also selected PAD throughout when evaluated with split inputs and PAD history without caching. On q07832 the cached and full-sequence token choices agreed across all 203 frames. Training and serialization worked, but response generation failed on this sample. Track non-PAD generation during adaptation before interpreting validation loss as QA progress.
