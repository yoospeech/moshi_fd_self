"""Read one local or cached otoSpeech shard without loading any model."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader

from full_duplex.dataset import OtoSpeechDataset, collate_raw_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", nargs="?", type=Path, help="defaults to downloading shard-000150.tar")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    path = args.shard or hf_hub_download(
        "otoearth/otoSpeech-full-duplex-280h", "data/train/shard-000150.tar", repo_type="dataset",
    )
    dataset = OtoSpeechDataset(path, None, text_padding_id=0, text_epad_id=1, max_duration=45)
    print(f"{dataset.original_size} sessions, {len(dataset)} clips, "
          f"{dataset.filtered_hours:.3f} h, rejected={dataset.rejected}")
    loader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers,
                        collate_fn=collate_raw_audio, multiprocessing_context="spawn" if args.num_workers else None,
                        timeout=120 if args.num_workers else 0)
    for row, (item,) in zip(dataset.entries, loader, strict=True):
        pair = torch.stack([item["waveform"], item["assistant_waveform"]])
        if pair.shape != (2, (row["length"] + 1) // 2) or not torch.isfinite(pair).all():
            raise ValueError(f"invalid audio for {item['id']}")
        print(item["id"], tuple(pair.shape), "24 kHz", "RMS", pair.square().mean(1).sqrt().tolist())


if __name__ == "__main__":
    main()
