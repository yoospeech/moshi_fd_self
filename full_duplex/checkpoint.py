"""Training checkpoints. Legacy runs keep config and split beside the .pt file."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from torch.utils.data import Sampler, Subset

from .model import FullDuplexConfig


class ResumeSampler(Sampler):
    """A shared global permutation, sharded before applying the consumed offset."""

    def __init__(self, size, rank, world_size, seed, progress):
        self.size, self.rank, self.world_size, self.seed = size, rank, world_size, seed
        self.epoch = progress["epoch"]
        self.order = progress.get("order")
        self.offset = progress["offset"]
        if self.order is None:
            self.shuffle()
        elif (self.order.shape != (size,) or
              not torch.equal(self.order.sort().values, torch.arange(size))):
            raise ValueError("invalid saved sample order")
        if not 0 <= self.offset <= self.size // self.world_size:
            raise ValueError("invalid saved sample offset")

    def shuffle(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.order = torch.randperm(self.size, generator=generator)

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.epoch, self.offset = epoch, 0
            self.shuffle()

    def __iter__(self):
        end = self.size - self.size % self.world_size
        return iter(self.order[self.rank:end:self.world_size][self.offset:].tolist())

    def __len__(self):
        return self.size // self.world_size - self.offset


def legacy_order(size, rng):
    """Replay DataLoader's worker seed draw and RandomSampler's permutation seed."""
    generator = torch.Generator().set_state(rng)
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    seed = int(torch.empty((), dtype=torch.int64).random_(generator=generator))
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))


def training_settings(args, world_size):
    keys = ("batch_size", "grad_accum", "extraction_batch_size", "online_extraction",
            "alignment_model", "alignment_language", "crop_seconds", "data_limit",
            "min_duration", "max_duration", "min_words", "min_words_per_second",
            "max_words_per_second", "min_speech_coverage", "max_speech_coverage",
            "text_only_fraction", "seed", "mimi_chunk_seconds")
    return dict(world_size=world_size, nu_dialogue=getattr(args, "nu_dialogue", False),
                **{key: getattr(args, key) for key in keys})


def check_settings(saved, current):
    saved = {"nu_dialogue": False, **saved}
    different = [key for key in current if saved.get(key) != current[key]]
    if different:
        raise ValueError("resume settings changed: " + ", ".join(different))


def optimizer_name(optimizer):
    return f"{type(optimizer).__module__}.{type(optimizer).__name__}"


def read_checkpoint(path, target_steps):
    path = Path(path)
    package = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not {"model", "optimizer", "step"} <= package.keys():
        raise ValueError("resume requires a training checkpoint with model, optimizer and step")
    if not 0 <= package["step"] < target_steps:
        raise ValueError(f"--steps must exceed the saved microstep {package['step']}")
    for key in ("config", "split"):
        if key not in package:
            package[key] = json.loads((path.parent / f"{key}.json").read_text(encoding="utf-8"))
    config = FullDuplexConfig(**package["config"])
    return package, config


def restore_optimizer(optimizer, package):
    if package.get("optimizer_type", optimizer_name(optimizer)) != optimizer_name(optimizer):
        raise ValueError(f"optimizer mismatch: checkpoint uses {package['optimizer_type']}")
    state = package["optimizer"]
    for saved, current in zip(state["param_groups"], optimizer.param_groups, strict=True):
        for key, param in zip(saved["params"], current["params"], strict=True):
            for name in ("exp_avg", "exp_avg_sq"):
                value = state["state"].get(key, {}).get(name)
                if value is not None and value.shape != param.shape:
                    raise ValueError(f"optimizer {name} shape mismatch for parameter {key}")
    optimizer.load_state_dict(state)


def dataset_fingerprint(adapters):
    """Detect index changes without reading audio payloads."""
    import tarfile

    def encode(value):
        if isinstance(value, tarfile.TarInfo):
            return [value.name, value.offset_data, value.size]
        return str(value)

    digest = hashlib.sha256()
    for adapter in adapters:
        digest.update(str(adapter.root if hasattr(adapter, "root") else adapter.manifest).encode())
        for entry in adapter.entries:
            digest.update(json.dumps(entry, sort_keys=True, default=encode).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def restore_split(dataset, split, sources, fingerprint=None):
    if split.get("fingerprint", fingerprint) != fingerprint:
        raise ValueError("resume dataset index changed; use the original files and ordering")
    if "sources" in split and split["sources"] != sources:
        raise ValueError("resume dataset sources differ from split.json")
    train, valid = split["train_indices"], split["valid_indices"]
    if not train or not valid or sorted(train + valid) != list(range(len(dataset))):
        raise ValueError("resume split does not match the dataset; check language, duration and data limits")
    return Subset(dataset, train), Subset(dataset, valid)


def rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2), encoding="utf-8"))


def save_checkpoint(model, optimizer, step, output, *, progress, split, settings, device, pending=None, assistant_only_weight=0.0):
    """Called by every rank, only after an optimizer update."""
    states = [dict(rng=rng_state(device), pending=pending or [])]
    if dist.is_initialized():
        local = states[0]
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local)
        if dist.get_rank() != 0:
            return
    config = model.checkpoint_metadata()
    package = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                   optimizer_type=optimizer_name(optimizer), config=config, split=split,
                   progress=progress, settings=settings, rank_states=states,
                   assistant_only_weight=assistant_only_weight)
    write_json(output / "config.json", config)
    atomic_write(output / f"checkpoint_{step:08d}.pt", lambda tmp: torch.save(package, tmp))
