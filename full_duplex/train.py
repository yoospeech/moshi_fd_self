"""Train user-audio conditioned assistant response with Moshi interleaving."""

from __future__ import annotations

import argparse
import contextlib
import importlib
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, random_split
from torch.utils.data import ConcatDataset
from transformers import AutoTokenizer

from .model import (
    FullDuplexConfig,
    MoshiFullDuplexModel,
    masked_multistream_loss,
)
from .dataset import make_audio_loader
from .datasets import add_dataset_arguments, build_datasets, resolve_sources, split_sessions
from .alignment import COHERE_REPOSITORY, load_cohere, OnlineExtractionBatches
from .checkpoint import (
    ResumeSampler, check_settings, dataset_fingerprint, legacy_order, read_checkpoint, restore_optimizer,
    restore_rng, restore_split, save_checkpoint, training_settings, write_json,
)
from .optim import build_optimizer
from .distributed import TrainingObjective, setup, barrier

from moshi.models import loaders as moshi_loaders
from moshi.utils.compile import no_cuda_graph


MODEL_REPOSITORIES = {
    "SmolLM2-135M": "HuggingFaceTB/SmolLM2-135M",
    "LFM3-1.7B": "LiquidAI/LFM3-1.7B",
}


def acoustic_prompt_mask(
    batch_size: int, text_only_fraction: float, *, device: torch.device | str
) -> torch.Tensor:
    """Select acoustic-conditioned and text-only samples within one batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0.0 <= text_only_fraction <= 1.0:
        raise ValueError("text_only_fraction must be between 0 and 1")
    text_only_count = min(round(batch_size * text_only_fraction), batch_size - 1)
    mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    if text_only_count:
        text_only_indices = torch.randperm(batch_size, device=device)[:text_only_count]
        mask[text_only_indices] = False
    return mask


def resolve_model_source(model: str, download_root: str) -> tuple[Path, str | None]:
    """Return the local model path and an optional repository to download."""
    requested = Path(model)
    basename = model.rstrip("/").rsplit("/", 1)[-1]
    repository = MODEL_REPOSITORIES.get(basename)
    if repository is not None and (requested.parent.name == "models" or "/" not in model):
        local_path = requested if requested.parent.name == "models" else Path(download_root) / basename
        complete = (
            (local_path / "config.json").is_file()
            and (local_path / "tokenizer.json").is_file()
            and (
                any(local_path.glob("*.safetensors"))
                or any(local_path.glob("pytorch_model*.bin"))
            )
        )
        return local_path, None if complete else repository
    if requested.exists():
        return requested, None
    local_path = Path(download_root) / basename
    if local_path.exists():
        return local_path, None
    if requested.parent.name == "models" or "/" not in model:
        raise FileNotFoundError(
            f"unknown local model alias {model!r}; pass an existing path or a Hugging Face repo ID"
        )
    else:
        repository = model
    return local_path, repository


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_dataset_arguments(parser)
    parser.add_argument('--online-extraction', action='store_true')
    parser.add_argument('--extraction-batch-size', type=int, default=8)
    parser.add_argument('--alignment-model', default=COHERE_REPOSITORY)
    parser.add_argument('--alignment-language', default=None)
    parser.add_argument('--alignment-cpu-offload', action='store_true',
                        help='move Cohere to CPU between extraction batches to save GPU memory')
    parser.add_argument('--data-limit', type=int)
    parser.add_argument('--crop-seconds', type=float, help='truncate audio for smoke runs only; omit for full training')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--gradient-checkpointing', action='store_true',
                        help='recompute temporal activations during backward to reduce memory')
    parser.add_argument('--mimi-chunk-seconds', type=float, default=0,
                        help='stream Mimi encoding in bounded chunks; 0 encodes whole recordings')
    parser.add_argument('--disable-lfm3-triton', action='store_true',
                        help='use the LFM3 PyTorch convolution fallback')
    parser.add_argument("--model", default="models/SmolLM2-135M")
    parser.add_argument(
        "--model-download-root",
        default="models",
        help="download Hugging Face temporal models under this directory",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="allow custom Hugging Face model code; enabled automatically for LFM3",
    )
    parser.add_argument("--mimi-checkpoint")
    parser.add_argument("--mimi-repo", default=moshi_loaders.DEFAULT_REPO)
    parser.add_argument("--mimi-device", help="e.g. cuda:1; defaults to the training device")
    parser.add_argument("--resume", type=Path, help="resume from a training checkpoint; --steps is the total target")
    parser.add_argument("--output", default="runs/full_duplex")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--text-only-fraction", type=float, default=0.5,
        help="fraction of each training batch with audio removed (default: 0.5)",
    )
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument('--optimizer', choices=('adamw', 'adamw8bit'), default='adamw')
    parser.add_argument("--temporal-learning-rate", type=float, default=2e-5)
    parser.add_argument("--num-codebooks", type=int, default=4)
    parser.add_argument("--audio-card", type=int, default=2048)
    parser.add_argument("--context", type=int, default=3000)
    parser.add_argument(
        "--assistant-text-delay-steps", type=int, default=0,
        help="must remain 0 for assistant inner-monologue timing",
    )
    parser.add_argument("--acoustic-delay", type=int, default=1)
    parser.add_argument("--depformer-dim", type=int, default=1024)
    parser.add_argument("--depformer-heads", type=int, default=16)
    parser.add_argument("--depformer-layers", type=int, default=6)
    parser.add_argument("--depformer-ffn-dim", type=int, default=4096)
    parser.add_argument(
        "--audio-loss-weight", type=float, default=0.1,
        help="assistant feedback-audio loss weight; 0 disables assistant audio prediction",
    )
    parser.add_argument("--text-loss-weight", type=float, default=1.0)
    parser.add_argument("--semantic-loss-weight", type=float, default=100.0)
    parser.add_argument(
        "--text-padding-weight",
        type=float,
        default=0.5,
        help="PAD loss weight relative to non-PAD text tokens (default: 0.5)",
    )
    parser.add_argument("--adaptive-pad-weight", action=argparse.BooleanOptionalAction, default=False,
                        help="Balance PAD and non-PAD targets by their per-microbatch counts")
    parser.add_argument("--exclude-assistant-audio", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--random-text-head", action="store_true")
    parser.add_argument("--text-mask-probability", type=float, default=0.3)
    parser.add_argument("--nu-dialogue", action="store_true",
                        help="Align whole-transcript token offsets to online word timestamps")
    parser.add_argument("--continuation-tts", action="store_true",
                        help="Separate user-conditioned text and assistant-conditioned codec predictions")
    parser.add_argument("--assistant-only-weight", type=float,
                        help="Extra language loss on each example's compact assistant text")
    parser.add_argument("--resume-text-mask-probability", type=float,
                        help="Override the saved masking probability when resuming")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--tensorboard-dir")
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    parser.add_argument("--valid-every", type=int, default=500)
    parser.add_argument("--valid-batches", type=int, default=20)
    parser.add_argument("--min-duration", type=float, default=5.0)
    parser.add_argument("--max-duration", type=float, default=200.0)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--min-words-per-second", type=float, default=0.5)
    parser.add_argument("--max-words-per-second", type=float, default=2.5)
    parser.add_argument('--min-speech-coverage', type=float, default=.05)
    parser.add_argument('--max-speech-coverage', type=float, default=.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--print-model", action="store_true", help="print the full PyTorch module tree")
    return parser.parse_args()


def print_model_summary(
    model: MoshiFullDuplexModel,
    config: FullDuplexConfig,
    mimi: torch.nn.Module | None,
    *,
    full: bool = False,
) -> None:
    groups = {"temporal": 0, "streams_and_text_head": 0}
    for name, parameter in model.named_parameters():
        if name.startswith("transformer."):
            groups["temporal"] += parameter.numel()
        else:
            groups["streams_and_text_head"] += parameter.numel()

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    print("model structure:")
    print(
        f"  temporal: {config.temporal_model} hidden={model.dim} "
        f"context={config.context}"
    )
    print(
        f"  inputs: text=1 assistant_audio={config.num_codebooks} user_audio={config.num_codebooks} card={config.audio_card} "
        f"delays={config.delays}"
    )
    objective = "assistant text"
    if config.audio_loss_weight > 0:
        objective += " + assistant feedback audio Depth Transformer"
    print(f"  objective: {objective}")
    for name, count in groups.items():
        print(f"  parameters/{name}: {count / 1e6:.2f}M")
    print(f"  parameters/total: {total / 1e6:.2f}M (trainable {trainable / 1e6:.2f}M)")
    print(f"  parameter storage: {parameter_bytes / 2**20:.1f} MiB ({model.dtype})")
    if mimi is not None:
        mimi_total = sum(parameter.numel() for parameter in mimi.parameters())
        mimi_bytes = sum(parameter.numel() * parameter.element_size() for parameter in mimi.parameters())
        mimi_device = next(mimi.parameters()).device
        print(
            f"  mimi/frozen: {mimi_total / 1e6:.2f}M, "
            f"{mimi_bytes / 2**20:.1f} MiB, device={mimi_device}"
        )
    if full:
        print("full model:")
        print(model)


@torch.no_grad()
def online_streams(
    batch: dict[str, object],
    mimi: torch.nn.Module,
    device: torch.device,
    config: FullDuplexConfig,
    acoustic_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build Moshi streams: assistant text/audio followed by user audio."""
    assistant_text_tokens = batch["assistant_text_tokens"].to(  # type: ignore[union-attr]
        device, non_blocking=True
    )
    audio_frame_lengths = batch["audio_frame_lengths"].tolist()  # type: ignore[union-attr]
    assistant_text_frame_lengths = batch["assistant_text_frame_lengths"].tolist()  # type: ignore[union-attr]
    mimi_device = next(mimi.parameters()).device
    waveforms = batch["waveforms"].to(mimi_device, non_blocking=True)  # type: ignore[union-attr]
    assistant_waveforms = batch["assistant_waveforms"].to(  # type: ignore[union-attr]
        mimi_device, non_blocking=True
    )
    combined_waveforms = torch.cat([waveforms, assistant_waveforms], dim=0)
    chunk_seconds = getattr(mimi, 'online_chunk_seconds', 0)
    if chunk_seconds > 0:
        frame_size = mimi.frame_size
        chunk_samples = max(1, round(chunk_seconds * mimi.sample_rate / frame_size)) * frame_size
        chunks = []
        # Online training interleaves codec, ASR and DDP work on the device.
        # Preserve codec streaming state without graph capture/private pools.
        with no_cuda_graph(), mimi.streaming(batch_size=combined_waveforms.shape[0]):
            for offset in range(0, combined_waveforms.shape[-1], chunk_samples):
                chunk = combined_waveforms[..., offset:offset+chunk_samples]
                if chunk.shape[-1] < chunk_samples:
                    chunk = torch.nn.functional.pad(chunk, (0, chunk_samples-chunk.shape[-1]))
                chunks.append(mimi.encode(chunk))
        combined_codes = torch.cat(chunks, dim=-1)[..., :max(audio_frame_lengths)].to(device)
    else:
        combined_codes = mimi.encode(combined_waveforms).to(device)
    audio_codes, assistant_codes = combined_codes.chunk(2, dim=0)
    if audio_codes.shape[1] != config.num_codebooks:
        raise RuntimeError(
            f"Mimi returned {audio_codes.shape[1]} codebooks, expected {config.num_codebooks}"
        )

    tail = max(config.delays)
    total_frames = max(
        audio_codes.shape[-1], max(assistant_text_frame_lengths)
    ) + tail
    streams = torch.full(
        (audio_codes.shape[0], 1 + 2 * config.num_codebooks, total_frames),
        -1,
        dtype=torch.long,
        device=device,
    )
    if acoustic_mask is None:
        acoustic_mask = torch.ones(audio_codes.shape[0], dtype=torch.bool, device=device)
    else:
        acoustic_mask = acoustic_mask.to(device=device, dtype=torch.bool)
        if acoustic_mask.shape != (audio_codes.shape[0],):
            raise ValueError("acoustic_mask must have one boolean value per sample")
    # Right-pad each row with ignored IDs. The delay tail is supervised text
    # PAD, while audio is delayed exactly once by forward_training.
    frames = torch.arange(total_frames, device=device)[None, :]
    text_end = batch["assistant_text_frame_lengths"].to(device)[:, None]
    audio_end = batch["audio_frame_lengths"].to(device)[:, None]
    streams[:, 0, :assistant_text_tokens.size(1)] = assistant_text_tokens
    streams[:, 0].masked_fill_((frames >= text_end) & (frames < text_end + tail),
                               config.text_padding_id)
    streams[:, 0].masked_fill_(frames >= text_end + tail, -1)
    width = audio_codes.size(-1)
    valid = (frames[:, :width] < audio_end) & acoustic_mask[:, None]
    streams[:, 1:1 + config.num_codebooks, :width] = assistant_codes
    streams[:, 1 + config.num_codebooks:, :width] = audio_codes
    streams[:, 1:, :width].masked_fill_(~valid[:, None, :], -1)
    return streams


@torch.no_grad()
def evaluate(
    model: MoshiFullDuplexModel,
    loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
    text_padding_id: int,
    max_batches: int,
    mimi: torch.nn.Module,
    config: FullDuplexConfig,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch_index, batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        streams = online_streams(batch, mimi, device, config)
        autocast = (
            torch.autocast(device_type="cuda", dtype=dtype)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with autocast:
            text_logits, text_mask, audio_logits, audio_mask = model.forward_training(
                streams, predict_audio=config.audio_loss_weight > 0
            )
            _, metrics = masked_multistream_loss(
                text_logits, text_mask,
                streams,
                text_padding_id=text_padding_id,
                text_padding_weight=config.text_padding_weight,
                adaptive_pad_weight=config.adaptive_pad_weight,
                audio_logits=audio_logits,
                audio_mask=audio_mask,
                audio_loss_weight=config.audio_loss_weight,
                text_loss_weight=config.text_loss_weight,
                semantic_loss_weight=config.semantic_loss_weight,
            )
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value.item()
        count += 1
    model.train()
    if count == 0:
        raise RuntimeError("validation loader produced no batches")
    return {name: value / count for name, value in totals.items()}


def main() -> None:
    # Let torchrun terminate peer ranks on failure. Destroying NCCL while a
    # peer is waiting in a collective can hide the original exception.
    run_training()
    if dist.is_initialized():
        dist.destroy_process_group()


def run_training() -> None:
    args = parse_args()
    sources = resolve_sources(args)
    if args.nu_dialogue and (not args.online_extraction or args.reconstruct_order):
        raise ValueError("--nu-dialogue requires online extraction without legacy reconstruction")
    if not 0.0 <= args.text_only_fraction <= 1.0:
        raise ValueError("text-only-fraction must be between 0 and 1")
    if args.text_only_fraction > 0 and args.batch_size < 2:
        raise ValueError("batch-size must be at least 2 when mixing text-only samples")
    for name in ("batch_size", "grad_accum", "steps", "smoke_steps", "log_every", "save_every", "valid_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    rank, world_size, device = setup()
    if args.online_extraction and (args.extraction_batch_size < args.batch_size or
                                  args.extraction_batch_size % args.batch_size):
        raise ValueError('extraction-batch-size must be a positive multiple of batch-size')
    primary = rank == 0
    if world_size > 1 and args.mimi_device is not None:
        raise ValueError("DDP assigns Mimi to each rank's local device; omit --mimi-device")
    settings = training_settings(args, world_size)
    progress = dict(epoch=0, offset=0)
    pending = []
    start_step = 0
    saved_split = saved_rng = saved_config = None
    resume_mask = getattr(args, "resume_text_mask_probability", None)
    if resume_mask is not None and (not args.resume or not 0 <= resume_mask <= 1):
        raise ValueError("--resume-text-mask-probability requires --resume and a value in [0, 1]")
    legacy = getattr(args, "reconstruct_order", False)
    if legacy and not args.resume:
        raise ValueError("--legacy-emilia-order requires --resume")
    if args.resume:
        if args.smoke_test:
            raise ValueError("--resume cannot be used with --smoke-test")
        package, saved_config = read_checkpoint(args.resume, args.steps)
        start_step, saved_split = package["step"], package["split"]
        if "progress" in package:
            check_settings(package["settings"], settings)
            progress = package["progress"]
            state = package["rank_states"][rank]
            saved_rng, pending = state["rng"], state["pending"]
            legacy = progress.get("legacy_alignment", False)
        elif legacy:
            if "sources" in saved_split:
                raise ValueError("expected a legacy EmiliaDuplex split")
            if (world_size != 1 or not args.online_extraction or len(sources) != 1
                    or args.extraction_batch_size != args.batch_size
                    or saved_split["seed"] != args.seed or start_step % args.grad_accum):
                raise ValueError("legacy reconstruction needs the original seed, one GPU/source, "
                                 "equal extraction and training batches and a complete update")
            progress["offset"] = start_step * args.batch_size
            if progress["offset"] >= len(saved_split["train_indices"]):
                raise ValueError("legacy order reconstruction only supports the first epoch")
        else:
            raise ValueError("checkpoint lacks a sample cursor; use --legacy-emilia-order only for "
                             "the original single-GPU EmiliaDuplex run")
        args.model = saved_config.temporal_model
        if args.trust_remote_code is None:
            args.trust_remote_code = saved_config.trust_remote_code
        existing = Path(args.output).glob("checkpoint_[0-9]*.pt")
        if any(int(f.stem[11:]) > start_step for f in existing if f.stem[11:].isdigit()):
            raise ValueError("output has newer checkpoints; choose a separate --output")
    aux_weight = getattr(args, "assistant_only_weight", None)
    if aux_weight is None:
        aux_weight = package.get("assistant_only_weight", 0.0) if args.resume else 0.0
    if not 0 <= aux_weight < float("inf") or (aux_weight and args.text_only_fraction):
        raise ValueError("Use a finite nonnegative assistant-only weight and set text-only-fraction to 0 for paired training")
    if primary:
        print(f"assistant_only_weight={aux_weight}", flush=True)
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    model_path, model_repository = resolve_model_source(
        args.model, args.model_download_root
    )
    if model_repository is not None:
        if primary:
            print(f"downloading {model_repository} to {model_path}", flush=True)
            snapshot_download(repo_id=model_repository, local_dir=model_path)
        barrier()
        if not model_path.exists():
            raise FileNotFoundError(f"downloaded model directory not found: {model_path}")
    model_name = str(model_path)

    trust_remote_code = (
        args.trust_remote_code
        if args.trust_remote_code is not None
        else "lfm3" in model_name.lower()
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    base_text_card = len(tokenizer)
    # PAD and EPAD are shared vocabulary rows; timelines and heads are separate.
    config = FullDuplexConfig(
        temporal_model=model_name,
        trust_remote_code=trust_remote_code,
        text_card=base_text_card + 2,
        text_padding_id=base_text_card,
        text_epad_id=base_text_card + 1,
        audio_card=args.audio_card,
        num_codebooks=args.num_codebooks,
        context=args.context,
        assistant_text_delay_steps=args.assistant_text_delay_steps,
        acoustic_delay_steps=args.acoustic_delay,
        depformer_dim=args.depformer_dim,
        depformer_heads=args.depformer_heads,
        depformer_layers=args.depformer_layers,
        depformer_ffn_dim=args.depformer_ffn_dim,
        audio_loss_weight=args.audio_loss_weight,
        text_loss_weight=args.text_loss_weight,
        semantic_loss_weight=args.semantic_loss_weight,
        text_padding_weight=args.text_padding_weight,
        text_mask_probability=args.text_mask_probability,
        adaptive_pad_weight=args.adaptive_pad_weight,
        exclude_assistant_audio=args.exclude_assistant_audio,
        random_text_head=args.random_text_head,
        text_mask_excluded_ids=list(tokenizer.all_special_ids),
    )
    if saved_config is not None:
        if saved_config.text_card != config.text_card:
            raise ValueError("resume tokenizer vocabulary differs from the checkpoint")
        config = saved_config
        if resume_mask is not None:
            config.text_mask_probability = resume_mask
        config.temporal_model = model_name
        config.trust_remote_code = trust_remote_code
    if getattr(args, "continuation_tts", False):
        if (saved_config and not config.continuation_tts
                and Path(args.output).resolve() == args.resume.resolve().parent):
            raise ValueError("Use a separate output directory when branching from joint training")
        config.continuation_tts = True
    if config.continuation_tts:
        if aux_weight or args.text_only_fraction or config.exclude_assistant_audio or config.text_mask_probability:
            raise ValueError("Continuation/TTS requires both audio streams, zero masking and no auxiliary loss")
        if config.text_loss_weight <= 0 or config.audio_loss_weight <= 0:
            raise ValueError("Continuation/TTS requires positive text and codec loss weights")
        print(f"Continuation/TTS: text={config.text_loss_weight}, codec={config.audio_loss_weight}", flush=True)
    model = MoshiFullDuplexModel(config, dtype=dtype, device=device)
    if args.resume:
        model.load_state_dict(package.pop("model"), strict=True)
    if args.gradient_checkpointing:
        model.transformer.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False},
        )
    if args.disable_lfm3_triton:
        temporal_module = importlib.import_module(model.transformer.__class__.__module__)
        if not hasattr(temporal_module, 'can_use_lfm3_conv'):
            raise ValueError('--disable-lfm3-triton requires an LFM3 temporal model')
        temporal_module.can_use_lfm3_conv = lambda _hidden, _weight: False
        print('LFM3 Triton convolution disabled; using PyTorch fallback', flush=True)
    model.train()
    if primary:
        print(f'text_mask_probability={config.text_mask_probability} (Temporal input embeddings only; validation unmasked)', flush=True)

    mimi = None
    if not args.smoke_test:
        mimi_checkpoint = args.mimi_checkpoint
        if mimi_checkpoint is None:
            mimi_checkpoint = str(moshi_loaders.hf_get(moshi_loaders.MIMI_NAME, args.mimi_repo))
        mimi_device = torch.device(args.mimi_device) if args.mimi_device else device
        mimi = moshi_loaders.get_mimi(
            mimi_checkpoint,
            device=mimi_device,
            num_codebooks=config.num_codebooks,
        )
        mimi.eval()
        mimi.online_chunk_seconds = args.mimi_chunk_seconds
        for parameter in mimi.parameters():
            parameter.requires_grad_(False)

    if primary:
        print_model_summary(model, config, mimi, full=args.print_model)
        print(f"world_size={world_size} effective_batch={world_size * args.batch_size * args.grad_accum}")
    print(f"rank={rank} training_device={device} mimi_device={device if world_size > 1 else args.mimi_device or device}", flush=True)

    tensorboard_dir = Path(args.tensorboard_dir or Path(args.output) / "tensorboard")
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise SystemExit(
            "TensorBoard logging requires the 'tensorboard' package: pip install tensorboard"
        ) from error
    writer = SummaryWriter(log_dir=str(tensorboard_dir)) if primary else None

    objective = TrainingObjective(
        model,
        config.text_padding_id,
        config.text_padding_weight,
        config.text_loss_weight,
        config.audio_loss_weight,
        config.semantic_loss_weight,
        adaptive_pad_weight=config.adaptive_pad_weight,
    )
    if world_size > 1:
        # The backbone's own token embedding is bypassed by inputs_embeds.
        objective = DistributedDataParallel(
            objective, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )
    torch.manual_seed(args.seed + rank)
    train_sampler = None

    temporal_parameters = list(model.transformer.parameters())
    temporal_ids = {id(parameter) for parameter in temporal_parameters}
    new_parameters = [parameter for parameter in model.parameters() if id(parameter) not in temporal_ids]
    optimizer = build_optimizer(
        [
            {"params": temporal_parameters, "lr": args.temporal_learning_rate},
            {"params": new_parameters, "lr": args.learning_rate},
        ],
        name=args.optimizer,
        device=device,
    )
    if args.resume:
        restore_optimizer(optimizer, package)
        del package
        print(f"Resumed {args.resume} at microstep {start_step}, next step {start_step + 1}", flush=True)
    print(f'rank={rank} optimizer={args.optimizer}', flush=True)

    if args.smoke_test:
        # Valid DSM controls plus random Mimi codes. This checks the complete
        # audio-conditioned text loss and backward path without a dataset.
        smoke_frames = max(64, max(config.delays) + 8)
        text = torch.randint(
            0, config.text_card, (args.batch_size, 1, smoke_frames), device=device
        )
        audio = torch.randint(
            0, args.audio_card, (args.batch_size, args.num_codebooks, smoke_frames), device=device
        )
        assistant_audio_targets = torch.randint(
            0, args.audio_card, (args.batch_size, args.num_codebooks, smoke_frames), device=device
        )
        streams = torch.cat([text, assistant_audio_targets, audio], dim=1)
        batches = [{"streams": streams}]
        valid_loader = None
        target_steps = args.smoke_steps
    else:
        if args.manifest is None and not sources:
            raise SystemExit("--manifest or --dataset is required unless --smoke-test is used")
        adapters = build_datasets(args, sources, tokenizer, config)
        dataset = adapters[0]
        if args.nu_dialogue:
            if not tokenizer.is_fast:
                raise ValueError("--nu-dialogue requires a fast tokenizer with character offsets")
            dataset.nu_dialogue = True
            print(f"nu-dialogue alignment, {1 + 2 * config.num_codebooks} streams")
        for source_dataset in adapters:
            print(
                f"dataset filter: original={source_dataset.original_size} kept={len(source_dataset)} "
                f"hours={source_dataset.filtered_hours:.2f} rejected={source_dataset.rejected}"
            )
        if not 0.0 < args.valid_ratio < 1.0:
            raise SystemExit("--valid-ratio must be between 0 and 1")
        valid_size = max(1, round(len(dataset) * args.valid_ratio))
        train_size = len(dataset) - valid_size
        fingerprint = dataset_fingerprint(adapters)
        source_info = [{"type": kind, "path": str(path), "size": len(adapter),
                        "options": adapter.dataset_options(args)}
                       for (kind, path), adapter in zip(sources, adapters)] if sources else []
        if saved_split is not None:
            combined = ConcatDataset(adapters) if sources else dataset
            train_dataset, valid_dataset = restore_split(combined, saved_split, source_info, fingerprint)
            train_size, valid_size = len(train_dataset), len(valid_dataset)
        elif sources:
            train_dataset, valid_dataset = split_sessions(
                adapters, sources, args.valid_ratio, args.seed,
            )
            train_size, valid_size = len(train_dataset), len(valid_dataset)
        else:
            if train_size < 1:
                raise SystemExit("validation split leaves no training samples")
            train_dataset, valid_dataset = random_split(
                dataset, [train_size, valid_size],
                generator=torch.Generator().manual_seed(args.seed),
            )
        output_dir = Path(args.output)
        split = dict(seed=args.seed, valid_ratio=saved_split["valid_ratio"] if saved_split else args.valid_ratio,
                     sources=source_info, fingerprint=fingerprint, train_indices=train_dataset.indices, valid_indices=valid_dataset.indices)
        if primary and (not args.resume or output_dir.resolve() != args.resume.resolve().parent):
            write_json(output_dir / "split.json", split)
        if train_size < world_size:
            raise ValueError("training split must contain at least one sample per rank")
        train_sampler = ResumeSampler(train_size, rank, world_size, args.seed, progress)
        loader = make_audio_loader(
            train_dataset,
            batch_size=args.extraction_batch_size if args.online_extraction else args.batch_size,
            shuffle=False,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            online=args.online_extraction,
        )
        valid_loader = make_audio_loader(
            valid_dataset,
            batch_size=args.extraction_batch_size if args.online_extraction else args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            online=args.online_extraction,
        )
        if args.online_extraction:
            processor, cohere = load_cohere(args.alignment_model,
                                           device='cpu' if args.alignment_cpu_offload else str(device),
                                           dtype=dtype)
            loader = OnlineExtractionBatches(loader, dataset, processor, cohere,
                                             args.batch_size, args.alignment_language,
                                             offload_device=device if args.alignment_cpu_offload else None,
                                             synchronize_ranks=world_size > 1)
            valid_loader = OnlineExtractionBatches(valid_loader, dataset, processor, cohere,
                                                   args.batch_size, args.alignment_language,
                                                   offload_device=device if args.alignment_cpu_offload else None)
            loader.resume_pending = pending
            loader.legacy_alignment = valid_loader.legacy_alignment = legacy
            if legacy and "order" not in progress:
                train_sampler.order = legacy_order(train_size, torch.get_rng_state())
                print("WARNING: reconstructed legacy sample order from the original RNG setup; "
                      "it was not recorded and cannot be verified.", flush=True)
        print(f"dataset split: train={train_size} valid={valid_size} seed={args.seed}")
        batches = loader
        target_steps = args.steps

    optimizer.zero_grad(set_to_none=True)
    step = start_step
    epoch = progress["epoch"]
    if saved_rng:
        restore_rng(saved_rng, device)
    save_due = False
    while step < target_steps:
        epoch_start_step = step
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        consumed = 0
        for batch in batches:
            if not args.smoke_test:
                consumed += len(batch["ids"])
            if args.smoke_test:
                streams = batch["streams"].to(device, non_blocking=True).clone()
                acoustic_mask = acoustic_prompt_mask(
                    streams.shape[0], args.text_only_fraction, device=device
                )
                streams[~acoustic_mask, 1:] = -1
            else:
                assert mimi is not None
                # Keep a fixed ratio with random positions inside each batch:
                # by default, batch size 4 means 2 audio-conditioned and 2
                # text-only examples. Text-only examples retain their text
                # targets but have no user-audio prompt or audio loss targets.
                batch_count = batch["waveforms"].shape[0]  # type: ignore[union-attr]
                acoustic_mask = acoustic_prompt_mask(
                    batch_count, args.text_only_fraction, device=device
                )
                streams = online_streams(
                    batch, mimi, device, config, acoustic_mask
                )
            autocast = (
                torch.autocast(device_type="cuda", dtype=dtype)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            local_step = step - start_step
            sync = (local_step + 1) % args.grad_accum == 0 or step + 1 == target_steps
            accumulation_size = min(args.grad_accum, target_steps - step + local_step % args.grad_accum)
            if aux_weight:
                with objective.no_sync() if world_size > 1 else contextlib.nullcontext():
                    with autocast:
                        aux_loss = objective(streams, assistant_only=True)
                    (aux_loss * (aux_weight / accumulation_size)).backward()
            sync_context = objective.no_sync() if world_size > 1 and not sync else contextlib.nullcontext()
            with sync_context:
                with autocast:
                    loss, metrics = objective(streams)
                    scaled_loss = loss / accumulation_size
                scaled_loss.backward()
            if aux_weight:
                metrics["loss/assistant_only"] = aux_loss.detach()
                metrics["loss/total"] = metrics["loss/total"] + aux_weight * aux_loss.detach()

            if sync:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                if world_size > 1:
                    for value in metrics.values():
                        dist.all_reduce(value)
                        value.div_(world_size)
            if primary and (step % args.log_every == 0 or step == 1):
                for name, value in metrics.items():
                    writer.add_scalar(name, value.item(), step)
                writer.add_scalar("optimizer/temporal_lr", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("optimizer/new_modules_lr", optimizer.param_groups[1]["lr"], step)
                audio_log = (
                    f"assistant_audio={metrics['loss/assistant_audio'].item():.4f} "
                    if "loss/assistant_audio" in metrics else ""
                )
                if aux_weight:
                    audio_log += f"assistant_only={metrics['loss/assistant_only'].item():.4f} "
                rq_log = " ".join(
                    f"assistant_rq_accuracy_{rq}={metrics[f'assistant_rq_accuracy_{rq}'].item():.3f}"
                    for rq in range(1, config.num_codebooks + 1)
                    if f"assistant_rq_accuracy_{rq}" in metrics
                )
                print(
                    f"step={step} loss={metrics['loss/total'].item():.4f} "
                    f"assistant_text={metrics['loss/assistant'].item():.4f} "
                    f"{audio_log}"
                    f"assistant_np_accuracy={metrics['assistant/non_pad_accuracy'].item():.3f} "
                    f"assistant_all_accuracy={metrics['assistant/accuracy'].item():.3f} "
                    f"{rq_log}",
                    flush=True,
                )
            save_due |= step % args.save_every == 0 or step == target_steps
            validate = valid_loader is not None and step % args.valid_every == 0
            if validate:
                barrier()
            if primary and validate:
                valid_metrics = evaluate(
                    model,
                    valid_loader,
                    device,
                    dtype,
                    config.text_padding_id,
                    args.valid_batches,
                    mimi,
                    config,
                )
                for name, value in valid_metrics.items():
                    writer.add_scalar(f"valid/{name}", value, step)
                audio_log = (
                    f"audio_acc={valid_metrics['assistant_audio/accuracy']:.3f}"
                    if "assistant_audio/accuracy" in valid_metrics else ""
                )
                rq_log = " ".join(
                    f"assistant_rq_accuracy_{rq}={valid_metrics[f'assistant_rq_accuracy_{rq}']:.3f}"
                    for rq in range(1, config.num_codebooks + 1)
                    if f"assistant_rq_accuracy_{rq}" in valid_metrics
                )
                print(
                    f"valid step={step} loss={valid_metrics['loss/total']:.4f} "
                    f"assistant_np_accuracy={valid_metrics['assistant/non_pad_accuracy']:.3f} "
                    f"assistant_all_accuracy={valid_metrics['assistant/accuracy']:.3f} "
                    f"{audio_log} {rq_log}",
                    flush=True,
                )
            if validate:
                barrier()
            if not args.smoke_test and save_due and sync:
                online = isinstance(batches, OnlineExtractionBatches)
                cursor = dict(epoch=epoch, order=train_sampler.order,
                              offset=train_sampler.offset + (batches.consumed if online else consumed),
                              legacy_alignment=legacy)
                save_checkpoint(model, optimizer, step, output_dir, progress=cursor,
                                split=split, settings=settings, device=device, assistant_only_weight=aux_weight,
                                pending=batches.pending if online else None)
                save_due = False
            if step >= target_steps:
                break
        if isinstance(batches, OnlineExtractionBatches) and primary:
            print(f'online filter cumulative: {dict(batches.filter_stats)}', flush=True)
        if step == epoch_start_step and not (train_sampler is not None and train_sampler.offset):
            raise RuntimeError('no accepted training batches this epoch; inspect online filter statistics/thresholds')
        epoch += 1

    barrier()
    if args.smoke_test and world_size > 1:
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(reference, parameter):
                raise RuntimeError("DDP smoke test: model parameters differ across ranks")
        if primary:
            print("DDP smoke test: all model parameters synchronized", flush=True)
    if writer is not None:
        writer.flush()
        writer.close()


if __name__ == "__main__":
    main()
