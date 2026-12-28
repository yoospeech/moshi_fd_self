"""Fixed first-turn EmiliaDuplex evaluation and silence control."""
import argparse
import json
from pathlib import Path


def prepare(run, root):
    import pyarrow.parquet as pq
    import soundfile as sf
    from .checkpoint import dataset_fingerprint
    from .emiliaduplex import EmiliaDuplexDataset

    split = json.loads((run / "split.json").read_text())
    source, = split["sources"]
    dataset = EmiliaDuplexDataset(source["path"], None, text_padding_id=0, text_epad_id=1,
                                 min_duration=5, max_duration=150, **source["options"])
    if dataset_fingerprint([dataset]) != split["fingerprint"]:
        raise ValueError("Training index changed")
    items = []
    for index in split["valid_indices"]:
        path, group, offset, _ = dataset.entries[index]
        table = pq.ParquetFile(path).read_row_group(group, columns=["turns", "sample_rate_hz"])
        row = table.slice(offset, 1).to_pylist()[0]
        turns = row["turns"] or []
        if not turns or not turns[0].get("supervised"):
            print("Skipped missing first turn", index)
            continue
        turn = turns[0]
        end = turn["user_end_sample"]
        if not end or not turn["user_text"] or not turn["assistant_text"]:
            print("Skipped incomplete turn", index)
            continue
        sample = dataset[index]
        stop = round(end * 24000 / row["sample_rate_hz"])
        if not 0 < stop <= len(sample["waveform"]):
            raise ValueError(f"Invalid end for {index}")
        name = f"q{index:05d}"
        sf.write(root / f"{name}.wav", sample["waveform"][:stop].numpy(), 24000, subtype="FLOAT")
        items.append(dict(name=name, session=sample["id"], question=turn["user_text"],
                          reference=turn["assistant_text"], seconds=stop / 24000))
    if not items:
        raise ValueError("No eligible questions")
    import numpy as np
    sf.write(root / "silence.wav", np.zeros(round(items[0]["seconds"] * 24000)), 24000)
    items.append(dict(name="silence", session="", question="Silence", reference="", seconds=items[0]["seconds"]))
    temp = root / "items.tmp"
    temp.write_text(json.dumps(items, indent=2))
    temp.replace(root / "items.json")
    print(len(items)-1, "questions prepared")


def evaluate(root, step, items, selected, device):
    from . import inference

    checkpoint = root.parent / f"checkpoint_{step:08d}.pt"
    folder = root / str(step)
    folder.mkdir(exist_ok=True)
    runtime = None
    for item in selected:
        name = item["name"]
        output = folder / f"{name}.json"
        if output.exists() and output.with_suffix(".wav").exists():
            continue
        temp = folder / f"{name}.pending.json"
        options = inference.parse_args([
            "--checkpoint", str(checkpoint), "--device", device, "--disable-lfm3-triton",
            "--greedy", "--audio", str(root / f"{name}.wav"), "--user-channel", "0",
            "--tail-seconds", "12", "--output", str(temp),
        ])
        if runtime is None:
            runtime = inference.load_runtime(options)
            if runtime[-1] != step:
                raise ValueError("Checkpoint step mismatch")
        inference.predict(options, runtime)
        temp.with_suffix(".wav").replace(output.with_suffix(".wav"))
        temp.replace(output)
        report(root, items)


def report(root, items):
    from html import escape

    parts = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
<title>SpokenQA</title><style>body{max-width:900px;margin:auto;font:17px/1.6 sans-serif}
article{border-top:1px solid #ccc;padding:18px 0}audio{display:block;width:100%}
header{position:sticky;top:0;background:#eff6ff;padding:12px;z-index:1}
select{margin:8px}summary{cursor:pointer}</style><h1>SpokenQA</h1>
<p>먼저 녹음을 듣고 답의 핵심이 들리는지 평가하세요. 그다음 생성 문장을 열어 질문 관련성과 정답 여부를 채점하세요.
창작 요청은 지시 충족 여부로 판단합니다. 무음은 별도로 확인합니다.</p>
<header></header>''']
    folders = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                     key=lambda p: int(p.name))
    def pending(item):
        return not any((folder / (item["name"] + ".json")).exists() for folder in folders)

    for item in sorted(items, key=pending):
        name = item["name"]
        parts.append(f'<article><b>{name} · {escape(item["question"])}</b>'
                     f'<audio controls preload="none" src="{name}.wav"></audio>'
                     f'<p>참고 답변 · {escape(item["reference"])}</p>')
        for folder in folders:
            path = folder / f"{name}.json"
            if not path.exists():
                continue
            text = escape(json.loads(path.read_text())["assistant_text"])
            step = folder.name
            parts.append(f'<strong>{step} step</strong><audio controls preload="none" '
                         f'src="{step}/{name}.wav"></audio>'
                         f'<details><summary>생성 문장</summary>{text or "(빈 응답)"}</details>')
            if name != "silence":
                for metric in ["음성 정답", "관련성", "텍스트 정답"]:
                    parts.append(f'<label>{metric}<select id="{step}-{name}-{metric}" '
                                 f'data-group="{step} {metric}"><option value="">미채점</option>'
                                 '<option value="1">성공</option><option value="0">실패</option></select></label>')
        parts.append('</article>')
    parts.append('''<script>
const scores = document.querySelectorAll("select");
function update() {
  const groups = {};
  for (const score of scores) {
    const group = groups[score.dataset.group] ??= {correct:0, rated:0, total:0};
    group.total++;
    if (score.value !== "") {
      group.rated++;
      group.correct += Number(score.value);
    }
  }
  document.querySelector("header").innerText = Object.entries(groups).map(([label,g]) =>
    label + " " + g.correct + "/" + g.rated + " (미채점 " + (g.total-g.rated) + ")").join(" · ") || "추론 결과 대기 중";
}
for (const score of scores) {
  const key = location.pathname + score.id;
  score.onchange = () => { update(); localStorage.setItem(key, score.value); };
  try { score.value = localStorage.getItem(key) || ""; } catch {}
}
update();
</script></html>''')
    page = root / "report.html"
    page.write_text("\n".join(parts))
    print(page.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("action", choices=["prepare", "smoke", "full", "report"])
    parser.add_argument("steps", nargs="*", type=int)
    parser.add_argument("--run", type=Path, default=Path("runs/lfm3_emilia_spokenqa_full_joint_audio"))
    args = parser.parse_args()
    root = args.run / "spokenqa_v1"
    if args.device == "cpu":
        root = args.run / "spokenqa_v1_cpu"
    root.mkdir(exist_ok=True)
    if not (root / "items.json").exists():
        prepare(args.run, root)
    items = json.loads((root / "items.json").read_text())
    if args.action in ("smoke", "full"):
        selected = items
        if args.action == "smoke":
            selected = [item for item in items if item["name"] in
                        {"q07832", "q11670", "q16629", "silence"}]
            if len(selected) != 4:
                selected = items[:3] + items[-1:]
        for step in args.steps or [2000]:
            evaluate(root, step, items, selected, args.device)
    report(root, items)
