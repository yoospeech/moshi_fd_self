"""Dataset selection and construction for the training CLI."""
from pathlib import Path

from .dataset import AlignedAudioDataset, OnlineConversationDataset

# Importing an adapter registers its dataset name and CLI hooks.
from .behavior_sd import BehaviorSDDataset  # noqa: F401
from .dailytalk import DailyTalkRawDataset  # noqa: F401
from .emiliaduplex import EmiliaDuplexDataset  # noqa: F401
from .otospeech_tar import OtoSpeechTarDataset  # noqa: F401
from .otospeech import OtoSpeechDataset  # noqa: F401


def add_dataset_arguments(parser):
    parser.add_argument("--manifest")
    parser.add_argument("--dataset", action="append", default=[], metavar="[TYPE=]PATH",
                        help="repeat to combine sources: " + ", ".join(AlignedAudioDataset.registry))
    for adapter in AlignedAudioDataset.registry.values():
        adapter.add_arguments(parser)


def detect_dataset(path):
    if not path.exists():
        raise SystemExit(f"dataset path does not exist: {path}")
    matches = [name for name, cls in AlignedAudioDataset.registry.items()
               if cls.matches(path)]
    if len(matches) != 1:
        reason = "multiple formats: " + ", ".join(matches) if matches else "unknown format"
        raise SystemExit(f"{path}: {reason}. Select a dataset folder or specify TYPE=PATH")
    return matches[0]


def resolve_sources(args):
    registry = AlignedAudioDataset.registry
    specs = args.dataset
    roots = [(name, path) for name, cls in registry.items() if (path := cls.source_alias(args))]
    if roots:
        if specs or len(roots) > 1:
            raise SystemExit("use --dataset to combine multiple sources")
        specs = [f"{name}={path}" for name, path in roots]

    sources = []
    for spec in specs:
        kind, separator, path = spec.partition("=")
        if spec and (not separator or Path(spec).is_absolute()):
            path = spec
            kind = detect_dataset(Path(path).expanduser().resolve())
        if kind not in registry or not path:
            raise SystemExit(f"invalid --dataset {spec!r}; expected TYPE=PATH with TYPE in {', '.join(registry)}")
        source = (kind, Path(path).expanduser().resolve())
        if source in sources:
            raise SystemExit(f"duplicate --dataset {spec!r}")
        sources.append(source)

    kinds = {kind for kind, _ in sources}
    for name, adapter in registry.items():
        adapter.validate_arguments(args, name in kinds)
    if sources:
        if args.manifest or args.smoke_test:
            raise SystemExit("--dataset is incompatible with --manifest or --smoke-test")
        if args.crop_seconds is not None and any(not registry[k].supports_crop for k in kinds):
            raise SystemExit("--crop-seconds is unsupported by a selected dataset")
        args.online_extraction = True
    return sources


def build_datasets(args, sources, tokenizer, config):
    options = dict(
        text_padding_id=config.text_padding_id, text_epad_id=config.text_epad_id,
        min_duration=args.min_duration, max_duration=args.max_duration,
        min_words=args.min_words, min_words_per_second=args.min_words_per_second,
        max_words_per_second=args.max_words_per_second,
        min_speech_coverage=args.min_speech_coverage,
        max_speech_coverage=args.max_speech_coverage,
    )
    if not args.online_extraction:
        return [AlignedAudioDataset(args.manifest, tokenizer, sample_rate=24000,
                                    frame_rate=config.frame_rate, **options)]
    options["limit"] = args.data_limit
    if not sources:
        return [OnlineConversationDataset(args.manifest, tokenizer,
                                          crop_seconds=args.crop_seconds, **options)]
    adapters = []
    for kind, path in sources:
        cls = AlignedAudioDataset.registry[kind]
        extra = cls.dataset_options(args)
        if cls.supports_crop:
            extra["crop_seconds"] = args.crop_seconds
        adapters.append(cls(path, tokenizer, **options, **extra))
    return adapters


def split_sessions(adapters, sources, valid_ratio, seed):
    """Keep all windows for a session together across roots and storage formats."""
    import torch
    from torch.utils.data import ConcatDataset, Subset

    combined = ConcatDataset(adapters)
    groups = [(adapter.session_namespace or kind, str(adapter.session_group(i)))
              for (kind, _), adapter in zip(sources, adapters, strict=True)
              for i in range(len(adapter))]
    sessions = sorted(set(groups))
    if len(sessions) < 2:
        raise ValueError("online dataset sources require at least two eligible sessions")
    order = torch.randperm(len(sessions), generator=torch.Generator().manual_seed(seed))
    count = min(len(sessions) - 1, max(1, round(len(sessions) * valid_ratio)))
    held_out = {sessions[i] for i in order[:count].tolist()}
    train = Subset(combined, [i for i, group in enumerate(groups) if group not in held_out])
    valid = Subset(combined, [i for i, group in enumerate(groups) if group in held_out])
    return train, valid
