"""Real assistant-channel timestamp extraction smoke test (no training)."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import sphn
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_duplex.alignment import load_cohere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='train_data/dailytalk.audio_paths.jsonl')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', default='outputs/cohere_batch2.json')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    manifest = Path(args.manifest).resolve()
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()][:args.batch_size]
    audios = []
    durations = []
    for row in rows:
        path = Path(row['audio_path'])
        if not path.is_absolute():
            path = manifest.parent / path
        wav, sr = sphn.read(path, sample_rate=16000)
        durations.append(wav.shape[-1] / sr)
        channel = int(row.get('assistant_channel', 0))
        audios.append(np.ascontiguousarray(wav[channel], dtype=np.float32))
    begin = time.perf_counter()
    processor, model = load_cohere(device=args.device)
    torch.cuda.synchronize(model.device)
    load_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    inputs = processor.apply_transcription_request(audios, language='en').to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs, return_alignment_logits=True)
        transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
        timestamps = processor.align_word_timestamps(
            transcripts, outputs.alignment_logits, inputs['attention_mask'],
            language='en', audio_chunk_index=inputs['audio_chunk_index'],
        )
    torch.cuda.synchronize(model.device)
    extract_seconds = time.perf_counter() - begin
    assert len(timestamps) == len(rows), 'output count mismatch'
    for result, duration in zip(timestamps, durations):
        assert result['chunks'], 'no word timestamps returned'
        for word in result['chunks']:
            start, end = word['timestamp']
            assert 0 <= start <= end <= duration + 0.25, word
    payload = {
        'batch_size': len(rows), 'load_seconds': load_seconds,
        'extraction_seconds': extract_seconds,
        'peak_gpu_memory_gib': torch.cuda.max_memory_allocated(model.device) / 1024**3,
        'results': [{'audio_path': row['audio_path'], 'duration': duration, **result}
                    for row, duration, result in zip(rows, durations, timestamps)],
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
