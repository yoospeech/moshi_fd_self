#!/usr/bin/env python3
"""Batch timestamp user audio with Cohere Transcribe 2 Nano.

Rows containing transcript text use forced alignment; other rows use ASR
inference with word timestamps.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
from typing import Any
import numpy as np
import sphn, torch

# Allow execution both as a script and as a Python module.
if __package__ in (None, ''):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_duplex.alignment import COHERE_REPOSITORY, load_cohere

def args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output', type=Path)
    p.add_argument('--model', default=COHERE_REPOSITORY, help='Hugging Face model ID or local directory')
    p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    p.add_argument('--batch-size', type=int, default=8); p.add_argument('--user-channel', type=int, default=1)
    p.add_argument('--language', default=None); p.add_argument('--text-field', default='text')
    p.add_argument('--cache-dir', type=Path); p.add_argument('--user-json-dir', type=Path)
    p.add_argument('--start-row', type=int, default=1); p.add_argument('--limit', type=int)
    p.add_argument('--missing', choices=('keep','error','drop'), default='keep'); p.add_argument('--overwrite-cache', action='store_true')
    return p.parse_args()

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8'); os.replace(tmp, path)

def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8'); os.replace(tmp, path)

def row_text(row: dict[str, Any], field: str) -> str | None:
    value = row.get(field)
    if value is None: value = row.get('user_text', row.get('transcript'))
    return value.strip() if isinstance(value, str) and value.strip() else None

def to_hyp(value: dict[str, Any], text: str | None, method: str) -> dict[str, Any]:
    words = []
    for chunk in value.get('chunks', []):
        start, end = chunk.get('timestamp', (None, None))
        if start is not None and end is not None and chunk.get('text', '').strip():
            words.append({'word': chunk['text'].strip(), 'start': round(float(start), 3),
                          'end': round(float(end), 3), 'probability': None})
    return {'text': text if text is not None else ' '.join(x['word'] for x in words),
            'words': words, 'segments': [], 'unaligned_words': value.get('unaligned_words', []),
            'alignment_method': method}

def sidecar(hyp: dict[str, Any]) -> dict[str, Any]:
    return {'alignments': [[x['word'], [x['start'], x['end']], 'SPEAKER_USER'] for x in hyp['words']]}

def run_batch(model: Any, processor: Any, batch: list[dict[str, Any]], language: str | None) -> list[dict[str, Any]]:
    audios = [x['audio'] for x in batch]; texts = [x['text'] for x in batch]
    langs = [x['language'] for x in batch]
    inputs = processor.apply_transcription_request(audios, language=langs if any(langs) else language).to(model.device, dtype=model.dtype)
    forced = [x is not None for x in texts]; result: list[dict[str, Any] | None] = [None] * len(batch)
    with torch.inference_mode():
        if any(forced):
            enc = model.model.encoder(inputs['input_features'], attention_mask=inputs['attention_mask'], output_hidden_states=True)
            logits = model.get_alignment_logits(enc, inputs['input_features'], inputs['attention_mask'])
            aligned = processor.align_word_timestamps(texts, logits, inputs['attention_mask'], language=language, audio_chunk_index=inputs['audio_chunk_index'])
            for i in range(len(batch)):
                if forced[i]: result[i] = to_hyp(aligned[i] if isinstance(aligned, list) else aligned, texts[i], 'forced_alignment')
        if not all(forced):
            out = model.generate(**inputs, return_alignment_logits=True)
            transcripts = processor.decode(out.sequences, skip_special_tokens=True)
            stamped = processor.align_word_timestamps(transcripts, out.alignment_logits, inputs['attention_mask'], language=language, audio_chunk_index=inputs['audio_chunk_index'])
            for i in range(len(batch)):
                if not forced[i]: result[i] = to_hyp(stamped[i], transcripts[i], 'inference_timestamp')
    return [x for x in result if x is not None]

def main() -> None:
    a = args()
    if a.batch_size < 1: raise SystemExit('--batch-size must be positive')
    manifest = a.manifest.resolve(); output = a.output.resolve() if a.output else manifest.with_suffix('.user_hyp.jsonl')
    if output == manifest: raise SystemExit('refusing to overwrite input manifest')
    rows = read_jsonl(manifest); end = len(rows) if a.limit is None else min(len(rows), a.start_row + a.limit - 1)
    cache = a.cache_dir.resolve() if a.cache_dir else output.parent / f'.{output.stem}_cache'; candidates=[]; missing=[]
    for n in range(a.start_row, end + 1):
        path=Path(rows[n-1]['path']); path=path if path.is_absolute() else manifest.parent/path
        (candidates if path.is_file() else missing).append((n,path) if path.is_file() else n)
    if a.missing == 'error' and missing: raise SystemExit(f'missing audio rows: {missing[:10]}')
    dev = 'cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device)
    print(f'loading {a.model} device={dev} batch_size={a.batch_size}', flush=True)
    processor,model=load_cohere(a.model, device=dev)
    pending=[]
    def flush(items: list[dict[str, Any]]) -> None:
        for kind in (True, False):
            group = [x for x in items if (x['text'] is not None) == kind]
            if not group:
                continue
            print(f"batch rows={group[0]['row_number']}..{group[-1]['row_number']} size={len(group)}", flush=True)
            for item,hyp in zip(group,run_batch(model,processor,group,a.language)):
                atomic_json(cache/f"row_{item['row_number']:06d}.json",{'user_hyp':hyp,'user_channel':a.user_channel})
    for pos,(n,path) in enumerate(candidates,1):
        cp=cache/f'row_{n:06d}.json'
        if cp.exists() and not a.overwrite_cache: continue
        wav,_=sphn.read(path,sample_rate=16000)
        if wav.ndim != 2 or not 0 <= a.user_channel < wav.shape[0]: raise RuntimeError(f'{path}: invalid user channel {a.user_channel}')
        row=rows[n-1]; pending.append({'row_number':n,'audio':np.asarray(wav[a.user_channel],dtype=np.float32),'text':row_text(row,a.text_field),'language':row.get('language') or a.language})
        if len(pending)==a.batch_size or pos==len(candidates):
            flush(pending)
            pending.clear()
    out=[]
    for n,row in enumerate(rows,1):
        cp=cache/f'row_{n:06d}.json'
        if cp.is_file():
            data=json.loads(cp.read_text(encoding='utf-8')); row=dict(row); row['user_channel']=data['user_channel']; row['user_hyp']=data['user_hyp']; path=Path(row['path']); path=path if path.is_absolute() else manifest.parent/path; target=a.user_json_dir.resolve() if a.user_json_dir else path.parent; atomic_json(target/f'user_{path.stem}.json',sidecar(data['user_hyp'])); out.append(row)
        elif a.missing != 'drop': out.append(row)
    atomic_jsonl(output,out); print(f'wrote {output}: rows={len(out)}',flush=True)

if __name__ == '__main__': main()
