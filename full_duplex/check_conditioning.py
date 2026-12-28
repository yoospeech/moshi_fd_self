"""Compare fixed answer prefixes under matched, swapped and silent speech."""
import argparse
import json
from collections import Counter
from itertools import permutations
from statistics import mean
from pathlib import Path

import torch
from torch.nn import functional as F

from . import inference


def summarize(results):
    # Permute question identities within each triplet, preserving input preferences.
    distribution = Counter({0: 1})
    for start in range(0, len(results), 3):
        group = results[start:start + 3]
        wins = Counter()
        for order in permutations(range(3)):
            matches = 0
            for row, index in zip(group, order):
                scores = row["nll"][:3]
                if scores[index] < min(score for j, score in enumerate(scores) if j != index):
                    matches += 1
            wins[matches] += 1
        combined = Counter()
        for previous, paths in distribution.items():
            for matches, ways in wins.items():
                combined[previous + matches] += paths * ways
        distribution = combined
    best = sum(row["best"] for row in results)
    return dict(count=len(results), best=best,
                permutation_p=sum(n for k, n in distribution.items() if k >= best) / distribution.total(),
                beats_silence=sum(row["silence_gap"] > 0 for row in results),
                mean_swap_gap=mean(row["swap_gap"] for row in results),
                mean_silence_gap=mean(row["silence_gap"] for row in results))


@torch.inference_mode()
def check(run, step, count):
    root = run / "spokenqa_v1"
    items = json.loads((root / "items.json").read_text())
    candidates = [x for x in items if x["session"] and 2 <= x["seconds"] <= 6]
    candidates.sort(key=lambda x: x["name"] not in {"q07832", "q11670", "q16629"})
    selected = candidates[:count]
    if len(selected) != count or count < 3 or count % 3:
        raise ValueError(f"Choose a multiple of 3 from 3 to {len(candidates)}")
    args = inference.parse_args(["--checkpoint", str(run / f"checkpoint_{step:08d}.pt"),
                                 "--audio", str(root / "silence.wav"), "--device", "cpu",
                                 "--disable-lfm3-triton"])
    config, tokenizer, model, mimi, loaded = inference.load_runtime(args)
    assert loaded == step
    output = root / f"conditioning_{step}.json"
    results = []
    for start in range(0, count, 3):
        group = selected[start:start + 3]
        waves = [inference.load_user_waveform(root / (x["name"] + ".wav"), 0, mimi.sample_rate)
                 for x in group]
        size = mimi.frame_size
        end = (max(map(len, waves)) + size - 1) // size
        frames = end + 48
        # Align question ends. Keep assistant feedback identical across conditions.
        batch = [F.pad(w, (end * size - len(w), 48 * size)) for w in waves]
        batch.append(torch.zeros(frames * size))
        audio = mimi.encode(torch.stack(batch)[:, None])
        for i, item in enumerate(group):
            targets = torch.full((frames,), config.text_padding_id)
            cursor = end + 8
            for word in item["reference"].split()[:8]:
                ids = tokenizer.encode(word, add_special_tokens=False)
                if cursor + len(ids) > frames:
                    break
                targets[cursor - 1] = config.text_epad_id
                targets[cursor:cursor + len(ids)] = torch.tensor(ids)
                cursor += max(5, len(ids) + 1)
            lexical = (targets != config.text_padding_id) & (targets != config.text_epad_id)
            streams = torch.cat([targets.expand(4, 1, -1), audio[-1:].expand_as(audio), audio], dim=1)
            logits, _, _, _ = model.forward_training(streams, predict_audio=False)
            losses = -logits[:, 0, lexical].log_softmax(-1).gather(
                2, targets[lexical][None, :, None].expand(4, -1, -1)
            ).squeeze(-1)
            scores = losses.mean(1).tolist()
            others = [scores[j] for j in range(3) if j != i]
            row = dict(name=item["name"], inputs=[x["name"] for x in group], nll=scores,
                       swap_gap=sum(others)/2 - scores[i], silence_gap=scores[3]-scores[i],
                       best=scores[i] < min(others))
            results.append(row)
            print(row, flush=True)
            del logits
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2))
    temp.replace(output)
    print(step, summarize(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/lfm3_emilia_spokenqa_full_joint_audio"))
    parser.add_argument("--step", type=int, nargs="+", default=[5000])
    parser.add_argument("--count", type=int, default=39)
    options = parser.parse_args()
    for step in options.step:
        check(options.run, step, options.count)
