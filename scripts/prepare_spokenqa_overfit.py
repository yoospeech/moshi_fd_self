"""Extract 33 single-turn QA clips for a 32-train/1-validation overfit run."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf


def prepare(source: Path, dest: Path) -> None:
    rows, examples, questions, answers = [], [], set(), set()
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*.parquet")):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            metadata = parquet.read_row_group(group, columns=["session_id", "language", "turns"]).to_pylist()
            audio = None
            for index, row in enumerate(metadata):
                if row["language"] != "en" or not row["turns"]:
                    continue
                turn = row["turns"][0]
                question = (turn["user_text"] or "").strip()
                answer = (turn["assistant_text"] or "").strip()
                if (not turn["supervised"] or not question.endswith("?")
                        or not 3 <= len(question.split()) <= 16
                        or not 4 <= len(answer.split()) <= 18
                        or question.casefold() in questions or answer.casefold() in answers
                        or answer.casefold().startswith(("i'm sorry", "i cannot", "i can't"))):
                    continue
                start, end = turn["user_start_sample"], turn["user_end_sample"]
                reply_start, reply_end = turn["assistant_start_sample"], turn["assistant_end_sample"]
                if None in (start, end, reply_start, reply_end) or not 0 <= start < end <= reply_start < reply_end:
                    continue
                if audio is None:
                    audio = parquet.read_row_group(group, columns=["audio"])["audio"]
                wave, rate = sf.read(io.BytesIO(audio[index].as_py()["bytes"]), dtype="float32", always_2d=True)
                if wave.shape[1] != 2 or reply_end > len(wave) or reply_end - start > 12 * rate:
                    continue
                left = max(0, start - rate // 4)
                clip = np.zeros((max(5 * rate, reply_end - left + rate // 2), 2), dtype=np.float32)
                clip[start-left:end-left, 0] = wave[start:end, 0]
                clip[reply_start-left:reply_end-left, 1] = wave[reply_start:reply_end, 1]
                encoded = io.BytesIO()
                sf.write(encoded, clip, rate, format="FLAC")
                session = row["session_id"]
                wav_name = f"q{len(rows):02d}.wav"
                sf.write(dest / wav_name, clip[:, 0], rate)
                rows.append(dict(session_id=session, language="en", sample_rate_hz=rate,
                                 duration_samples=len(clip), audio={"bytes": encoded.getvalue(), "path": ""},
                                 turns=[dict(assistant_text=answer, supervised=True)]))
                examples.append(dict(session_id=session, wav=wav_name, question=question, reference=answer))
                questions.add(question.casefold())
                answers.add(answer.casefold())
                if len(rows) == 33:
                    pq.write_table(pa.Table.from_pylist(rows), dest / "qa.parquet.tmp")
                    (dest / "items.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2))
                    (dest / "qa.parquet.tmp").replace(dest / "qa.parquet")
                    print(f"Prepared {len(rows)} clips in {dest}")
                    return
    raise RuntimeError(f"Only found {len(rows)} eligible clips under {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
