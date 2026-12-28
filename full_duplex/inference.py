"""Reference inference with forced user audio and assistant text and audio response."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import time
from collections import deque
from dataclasses import fields
from itertools import chain, repeat
from pathlib import Path

import sphn
import torch
from transformers import AutoTokenizer

from .model import FullDuplexConfig, MoshiFullDuplexModel
from .sampling import add_repetition_args, repetition_kwargs, make_repetition_histories
from moshi.models import loaders as moshi_loaders


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_repetition_args(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="defaults to config.json beside checkpoint")
    parser.add_argument("--audio", required=True, help="stereo or mono user-audio input")
    parser.add_argument("--user-channel", type=int, default=1)
    parser.add_argument(
        "--duration-seconds", type=float,
        help="total audio duration, trimming or padding with silence (default: input length)",
    )
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--tail-seconds", type=float, default=0.0)
    parser.add_argument("--model", help="override temporal_model in config")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the checkpoint setting for custom Hugging Face model code",
    )
    parser.add_argument("--mimi-checkpoint")
    parser.add_argument("--mimi-repo", default=moshi_loaders.DEFAULT_REPO)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto",
        help="language-model device; auto uses CUDA when available (default: auto)",
    )
    parser.add_argument("--mimi-device")
    parser.add_argument("--text-temperature", type=float, default=0.7)
    parser.add_argument(
        "--repeat-penalty", type=float, default=0.0,
        help="logit deduction for repeated word starts after the same word (default: 0)",
    )
    parser.add_argument("--text-top-k", type=int, default=25)
    parser.add_argument("--audio-temperature", type=float, default=0.8)
    parser.add_argument("--audio-top-k", type=int, default=250)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--disable-lfm3-triton",
        action="store_true",
        help="use LFM3's PyTorch convolution fallback (needed when bundled ptxas does not support the GPU)",
    )
    parser.add_argument("--output", default="full_duplex_output.json")
    parser.add_argument(
        "--audio-output",
        help="stereo WAV path (assistant ch0, user ch1); defaults to JSON path with .wav",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def load_config(args: argparse.Namespace) -> FullDuplexConfig:
    checkpoint = Path(args.checkpoint)
    config_path = Path(args.config) if args.config else checkpoint.parent / "config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("text_context_mode") != "moshi":
        raise ValueError(
            "Checkpoint is not a Moshi-style assistant-text checkpoint."
        )
    names = {field.name for field in fields(FullDuplexConfig)}
    values = {key: value for key, value in raw.items() if key in names}
    if args.model:
        values["temporal_model"] = args.model
    trust_remote_code = getattr(args, "trust_remote_code", None)
    if trust_remote_code is not None:
        values["trust_remote_code"] = trust_remote_code
    elif args.model and "lfm3" in args.model.lower():
        values["trust_remote_code"] = True
    config = FullDuplexConfig(**values)
    expected_delays = [0] + ([0] + [1] * (config.num_codebooks - 1)) * 2
    if config.delays != expected_delays:
        raise ValueError(
            "Checkpoint delay pattern is incompatible with Moshi-style inference: "
            f"expected {expected_delays}, got {config.delays}"
        )
    return config


def sample_text(logits: torch.Tensor, *, temperature: float, top_k: int, greedy: bool) -> int:
    if greedy or temperature <= 0:
        return int(logits.argmax(dim=-1).item())
    scores = logits.float() / temperature
    if 0 < top_k < scores.shape[-1]:
        values, indices = torch.topk(scores, top_k, dim=-1)
        sampled = torch.multinomial(torch.softmax(values, dim=-1), 1)
        return int(indices.gather(-1, sampled).item())
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1).item())


def fit_duration(waveform: torch.Tensor, sample_rate: int, seconds: float | None) -> torch.Tensor:
    if seconds is None:
        return waveform
    if not math.isfinite(seconds) or round(seconds * sample_rate) < 1:
        raise ValueError("--duration-seconds must be finite and cover at least one sample")
    samples = round(seconds * sample_rate)
    if samples <= waveform.numel():
        return waveform[:samples]
    return torch.nn.functional.pad(waveform, (0, samples - waveform.numel()))


def load_user_waveform(path: Path, channel: int, sample_rate: int) -> torch.Tensor:
    wav, source_rate = sphn.read(path)
    if wav.ndim == 1:
        if channel != 0:
            print(f"warning: mono input; using channel 0 instead of requested {channel}")
        selected = wav
    else:
        if channel >= wav.shape[0]:
            raise ValueError(f"{path}: missing channel {channel}; shape={wav.shape}")
        selected = wav[channel]
    waveform = torch.from_numpy(selected).float()
    if source_rate != sample_rate:
        from torchaudio.functional import resample

        waveform = resample(waveform, source_rate, sample_rate)
    return waveform.clamp(-1.0, 1.0)


@torch.inference_mode()
def generate_assistant_text(
    model: MoshiFullDuplexModel,
    audio_codes: torch.Tensor,
    config: FullDuplexConfig,
    *,
    temperature: float,
    top_k: int,
    greedy: bool,
) -> list[int]:
    """Force user audio and sample the assistant response text."""
    if audio_codes.shape[0] != 1:
        raise ValueError("reference inference currently supports batch size 1")
    if audio_codes.shape[1] != config.num_codebooks:
        raise ValueError(
            f"Mimi returned {audio_codes.shape[1]} codebooks; expected {config.num_codebooks}"
        )

    device = model.device
    audio_codes = audio_codes.to(device)
    initial = model._get_initial_token()
    pattern = initial
    generated = [[]]
    total_pattern_steps = audio_codes.shape[-1] + max(config.delays)

    for step in range(total_pattern_steps):
        _, text_logits = model.forward_text(pattern)
        frame = torch.empty(
            (1, model.num_codebooks, 1), dtype=torch.long, device=device
        )

        for channel, delay in enumerate(config.delays[: model.num_text_streams]):
            if step < delay:
                frame[:, channel, 0] = model.text_initial_token_id
            elif step - delay >= audio_codes.shape[-1]:
                frame[:, channel, 0] = config.text_padding_id
            else:
                token = sample_text(
                    text_logits[0, channel, -1],
                    temperature=temperature,
                    top_k=top_k,
                    greedy=greedy,
                )
                frame[:, channel, 0] = token
                generated[channel].append(token)

        # This text-only reference path does not synthesize assistant audio;
        # its feedback stream remains absent. User audio is force-fed solely
        # into the user-conditioning stream.
        for codebook in range(config.num_codebooks):
            delay = config.delays[codebook + model.audio_offset]
            source = step - delay
            assistant_index = codebook + model.audio_offset
            frame[:, assistant_index, 0] = (
                model.initial_token_id if source < 0 else model.zero_token_id
            )
            user_index = codebook + model.user_audio_offset
            if 0 <= source < audio_codes.shape[-1]:
                frame[:, user_index, 0] = audio_codes[:, codebook, source]
            elif source < 0:
                frame[:, user_index, 0] = model.initial_token_id
            else:
                # Match the absent-audio tail used by online_streams in training.
                frame[:, user_index, 0] = model.zero_token_id

        pattern = torch.cat([pattern, frame], dim=-1)
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == total_pattern_steps:
            print(f"inference frame {step + 1}/{total_pattern_steps}", flush=True)
    return generated[0]


@torch.inference_mode()
def generate_assistant(
    model: MoshiFullDuplexModel,
    user_audio_codes: torch.Tensor,
    config: FullDuplexConfig,
    *,
    text_temperature: float,
    text_top_k: int,
    audio_temperature: float,
    audio_top_k: int,
    greedy: bool,
    text_eos_id: int | None = None,
    use_cache: bool = False,
    text_repetition_penalty: float = 1.0,
    text_repetition_window: int = 64,
    audio_repetition_penalty: float = 1.0,
    audio_repetition_window: int = 16,
) -> tuple[list[int], torch.Tensor]:
    """Generate directly on Moshi's delayed V_s interleaving timeline."""
    if user_audio_codes.ndim != 3 or user_audio_codes.shape[:2] != (1, config.num_codebooks):
        raise ValueError(
            "user_audio_codes must have shape "
            f"[1, {config.num_codebooks}, frames]"
        )
    if not user_audio_codes.shape[-1]:
        raise ValueError("input audio is empty")
    items = list(_generate_frames(
        model, user_audio_codes.split(1, dim=-1), config,
        text_temperature=text_temperature, text_top_k=text_top_k,
        audio_temperature=audio_temperature, audio_top_k=audio_top_k,
        greedy=greedy, use_cache=use_cache, text_eos_id=text_eos_id,
        text_repetition_penalty=text_repetition_penalty,
        text_repetition_window=text_repetition_window,
        audio_repetition_penalty=audio_repetition_penalty,
        audio_repetition_window=audio_repetition_window,
    ))
    return [token for token, _ in items], torch.cat([codes for _, codes in items], dim=-1)


class WordHistory:
    """Track EPAD-delimited words without penalizing silence or subword continuations."""

    def __init__(self, config):
        self.config = config
        self.followers = {}
        self.previous = ()
        self.current = []

    def observe(self, token):
        if token == self.config.text_epad_id:
            if self.current:
                self.previous = tuple(self.current)
                self.current.clear()
        elif token != self.config.text_padding_id:
            if self.previous and not self.current:
                self.followers.setdefault(self.previous, set()).add(token)
            self.current.append(token)

    def adjust(self, logits, penalty):
        starts = self.followers.get(self.previous)
        if self.current or not starts:
            return logits
        scores = logits.clone()
        scores[sorted(starts)] -= penalty
        return scores


def _generate_frames(
    model, user_frames, config, *, text_temperature, text_top_k,
    audio_temperature, audio_top_k, greedy, repeat_penalty=0.0,
    use_cache=True, text_eos_id=None, text_repetition_penalty=1.0,
    text_repetition_window=64, audio_repetition_penalty=1.0, audio_repetition_window=16,
):
    """Consume one user frame per step and yield aligned text and audio."""
    device = model.device
    delay = max(config.audio_delays)
    if not math.isfinite(repeat_penalty) or repeat_penalty < 0:
        raise ValueError("--repeat-penalty must be finite and non-negative")
    history = WordHistory(config) if repeat_penalty else None
    users = deque(maxlen=delay + 1)
    pending = deque(maxlen=delay + 1)
    pattern = model._get_initial_token()
    cache = {} if use_cache else None
    text_history, audio_histories = make_repetition_histories(
        model, config, text_eos_id,
        text_repetition_penalty=text_repetition_penalty,
        text_repetition_window=text_repetition_window,
        audio_repetition_penalty=audio_repetition_penalty,
        audio_repetition_window=audio_repetition_window,
    )
    frames = 0

    for step, codes in enumerate(chain(user_frames, repeat(None, delay))):
        if codes is not None:
            frames += 1
            codes = codes.to(device)
        elif not frames:
            return
        users.append(codes)
        temporal, text_logits = model.forward_text(pattern, cache_state=cache)
        if codes is None:  # Flush delayed audio without starting another text frame.
            text_token = config.text_padding_id
        else:
            logits = text_history.apply(text_logits[0, 0, -1])
            if history is not None:
                logits = history.adjust(logits, repeat_penalty)
            text_token = sample_text(
                logits,
                temperature=text_temperature,
                top_k=text_top_k,
                greedy=greedy,
            )

            if history is not None:
                history.observe(text_token)
            text_history.append(text_token)

        # Generate assistant codebooks in Depth order within the delayed V_s
        # frame. Acoustic q>0 here represents raw frame (s - delay[q]).
        assistant_tokens: list[int] = []
        for codebook in range(config.num_codebooks):
            source = step - config.audio_delays[codebook]
            if source < 0:
                assistant_tokens.append(model.initial_token_id)
                continue
            if source >= frames:
                assistant_tokens.append(model.zero_token_id)
                continue
            depth_inputs = []
            for depth_index in range(codebook + 1):
                depth_temporal = model.depformer_in[depth_index](temporal[:, -1:])
                if depth_index == 0:
                    depth_token = model.depformer_text_emb(
                        torch.tensor([[text_token]], device=device)
                    )
                else:
                    depth_token = model.depformer_emb[depth_index - 1](
                        torch.tensor(
                            [[assistant_tokens[depth_index - 1]]], device=device
                        )
                    )
                depth_inputs.append(depth_token + depth_temporal)
            depth_input = torch.cat(depth_inputs, dim=1)
            depth_output = model.depformer(depth_input)
            audio_logits = model.linears[codebook](
                model.depformer_norms[codebook](depth_output[:, codebook])
            )
            audio_token = sample_text(
                audio_histories[codebook].apply(audio_logits[0]),
                temperature=audio_temperature,
                top_k=audio_top_k,
                greedy=greedy,
            )
            assistant_tokens.append(audio_token)
            audio_histories[codebook].append(audio_token)
        assistant_frame = torch.tensor(
            assistant_tokens, dtype=torch.long, device=device
        ).view(1, config.num_codebooks, 1)
        pending.append((text_token, assistant_frame))

        frame = torch.full(
            (1, model.num_codebooks, 1),
            model.zero_token_id,
            dtype=torch.long,
            device=device,
        )
        frame[:, 0, 0] = text_token
        frame[:, model.audio_offset : model.user_audio_offset] = assistant_frame
        for codebook, offset in enumerate(config.audio_delays):
            source = step - offset
            user_index = model.user_audio_offset + codebook
            if 0 <= source < frames:
                frame[:, user_index, 0] = users[-1 - offset][:, codebook, 0]
            elif source < 0:
                frame[:, user_index, 0] = model.initial_token_id
        pattern = frame if use_cache else torch.cat([pattern, frame], dim=-1)
        if step >= delay:
            # Raw frame t takes codebook q from delayed step t + delay[q].
            yield pending[0][0], torch.cat([
                pending[offset][1][:, q:q + 1]
                for q, offset in enumerate(config.audio_delays)
            ], dim=1)


class Transcript:
    """Decode complete subword groups at EPAD boundaries for both CLI and JSON."""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        self.pending = []
        self.started = False

    def push(self, token):
        if token == self.config.text_epad_id:
            return self.flush()
        if token != self.config.text_padding_id and 0 <= token < len(self.tokenizer):
            self.pending.append(token)
        return ""

    def flush(self):
        if not self.pending:
            return ""
        word = self.tokenizer.decode(self.pending, skip_special_tokens=False).strip()
        self.pending.clear()
        if not word:
            return ""
        space = self.started and word[0] not in ".,!?;:%)]}’'"
        self.started = True
        return (" " if space else "") + word


@torch.inference_mode()
def run_stream(model, mimi, waveform, mimi_device, config, tokenizer, **sampling):
    if not waveform.numel():
        raise ValueError("input audio is empty")

    def encode_frames():
        for chunk in waveform.split(mimi.frame_size):
            if chunk.numel() < mimi.frame_size:
                chunk = torch.nn.functional.pad(chunk, (0, mimi.frame_size - chunk.numel()))
            yield mimi.encode(chunk[None, None].to(mimi_device))

    transcript = Transcript(tokenizer, config)
    tokens, chunks = [], []
    start = time.perf_counter()
    with mimi.streaming(batch_size=1):
        for token, codes in _generate_frames(model, encode_frames(), config, **sampling):
            chunks.append(mimi.decode(codes.to(mimi_device)).cpu())
            tokens.append(token)
            piece = transcript.push(token)
            if piece:
                print(piece, end="", flush=True)
    print(transcript.flush(), end="", flush=True)
    elapsed = time.perf_counter() - start
    print(f"\n{len(tokens)} frames in {elapsed:.2f}s ({1000 * elapsed / len(tokens):.2f} ms/frame)")
    return tokens, torch.cat(chunks, dim=-1)


def render_tokens(
    token_ids: list[int], tokenizer: AutoTokenizer, config: FullDuplexConfig
) -> tuple[str, list[dict[str, object]]]:
    special = {
        config.text_padding_id: "PAD",
        config.text_epad_id: "EPAD",
    }
    events: list[dict[str, object]] = []
    transcript = Transcript(tokenizer, config)
    pieces = []

    for frame, token_id in enumerate(token_ids):
        if token_id in special:
            label = special[token_id]
        elif 0 <= token_id < len(tokenizer):
            label = tokenizer.decode([token_id], skip_special_tokens=False)
        else:
            label = f"UNKNOWN_{token_id}"
        pieces.append(transcript.push(token_id))
        events.append({"frame": frame, "time": frame / config.frame_rate, "id": token_id, "token": label})
    pieces.append(transcript.flush())
    return "".join(pieces), events


def load_runtime(args):
    """Load a custom checkpoint and codec without loading Cohere."""
    torch.manual_seed(args.seed)
    config = load_config(args)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is not available")
    device = torch.device(device_name)
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    print(f"loading model on {device} with dtype={dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        config.temporal_model,
        trust_remote_code=config.trust_remote_code,
    )
    model = MoshiFullDuplexModel(config, dtype=dtype, device=device)
    if args.disable_lfm3_triton:
        temporal_module = importlib.import_module(model.transformer.__class__.__module__)
        if not hasattr(temporal_module, "can_use_lfm3_conv"):
            raise RuntimeError("the temporal model does not expose the LFM3 Triton selector")
        temporal_module.can_use_lfm3_conv = lambda _hidden, _weight: False
        print("LFM3 Triton convolution disabled; using PyTorch fallback", flush=True)
    print(f"memory-mapping checkpoint {args.checkpoint}", flush=True)
    package = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    print("loading model weights from checkpoint", flush=True)
    model.load_state_dict(package["model"], strict=True)
    checkpoint_step = package.get("step")
    del package
    gc.collect()
    model.eval()
    print("model checkpoint loaded", flush=True)

    mimi_checkpoint = args.mimi_checkpoint
    if mimi_checkpoint is None:
        mimi_checkpoint = str(moshi_loaders.hf_get(moshi_loaders.MIMI_NAME, args.mimi_repo))
    mimi_device = torch.device(args.mimi_device) if args.mimi_device else device
    mimi = moshi_loaders.get_mimi(
        mimi_checkpoint, device=mimi_device, num_codebooks=config.num_codebooks
    )
    mimi.eval()
    return config, tokenizer, model, mimi, checkpoint_step


def main() -> None:
    args = parse_args()
    predict(args, load_runtime(args))


def predict(args, runtime):
    penalties = repetition_kwargs(args)
    config, tokenizer, model, mimi, checkpoint_step = runtime
    mimi_device = next(mimi.parameters()).device

    waveform = load_user_waveform(Path(args.audio), args.user_channel, mimi.sample_rate)
    if args.duration_seconds is not None and (args.max_seconds is not None or args.tail_seconds):
        raise ValueError("use --duration-seconds separately from --max-seconds and --tail-seconds")
    if args.max_seconds is not None:
        if args.max_seconds <= 0:
            raise ValueError("--max-seconds must be positive")
        waveform = waveform[:round(args.max_seconds * mimi.sample_rate)]
    if args.tail_seconds:
        waveform = torch.nn.functional.pad(waveform, (0, max(0, round(args.tail_seconds * mimi.sample_rate))))
    waveform = fit_duration(waveform, mimi.sample_rate, args.duration_seconds)
    assistant_text_token_ids, assistant_waveform = run_stream(
        model, mimi, waveform, mimi_device, config, tokenizer,
        repeat_penalty=args.repeat_penalty,
        text_temperature=args.text_temperature,
        text_top_k=args.text_top_k,
        audio_temperature=args.audio_temperature,
        audio_top_k=args.audio_top_k,
        greedy=args.greedy,
        text_eos_id=tokenizer.eos_token_id,
        use_cache=args.kv_cache,
        **penalties,
    )
    assistant_text, assistant_text_events = render_tokens(
        assistant_text_token_ids, tokenizer, config
    )
    payload = {
        "audio": str(Path(args.audio)),
        "user_channel": args.user_channel,
        "checkpoint_step": checkpoint_step,
        "stream_order": [
            "assistant_text",
            "assistant_semantic",
            *[f"assistant_acoustic_{index}" for index in range(1, config.num_codebooks)],
            "user_semantic",
            *[f"user_acoustic_{index}" for index in range(1, config.num_codebooks)],
        ],
        "delay_pattern": config.delays,
        "decoding": {
            "greedy": args.greedy,
            "repeat_penalty": args.repeat_penalty,
            "temperature": args.text_temperature,
            "top_k": args.text_top_k,
            "audio_temperature": args.audio_temperature,
            "audio_top_k": args.audio_top_k,
            "seed": args.seed,
            **penalties,
        },
        "assistant_text": assistant_text,
        "transcript": {
            "assistant_text": assistant_text,
        },
        "turns": [{
                "speaker": "assistant",
                "channel": "assistant_text",
                "text": assistant_text,
                "start_time": next(
                    (event["time"] for event in assistant_text_events if event["token"] not in {"PAD", "EPAD"}),
                    None,
                ),
                "end_time": next(
                    (event["time"] for event in reversed(assistant_text_events) if event["token"] not in {"PAD", "EPAD"}),
                    None,
                ),
            }
        ],
        "channels": {
            "assistant_text": {"text": assistant_text, "events": assistant_text_events},
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    audio_output = Path(args.audio_output) if args.audio_output else output.with_suffix(".wav")
    audio_output.parent.mkdir(parents=True, exist_ok=True)
    assistant_mono = assistant_waveform[0, 0].float().clamp(-1, 1).cpu()
    target_samples = waveform.numel()
    if assistant_mono.numel() < target_samples:
        assistant_mono = torch.nn.functional.pad(
            assistant_mono, (0, target_samples - assistant_mono.numel())
        )
    assistant_mono = assistant_mono[:target_samples]
    stereo = torch.stack([assistant_mono, waveform[:target_samples]], dim=0)
    sphn.write_wav(audio_output, stereo.detach().cpu().numpy(), mimi.sample_rate)
    print("\nASSISTANT RESPONSE")
    print(assistant_text or "(empty)")
    print(f"saved {output}")
    print(f"saved {audio_output}")


if __name__ == "__main__":
    main()
