"""Build a small offline HTML diary from recorded results, without selecting wins."""

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="*", type=Path, default=[])
    parser.add_argument("--training", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "docs/experiments/robostriker")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for folder in args.evaluations:
        reports = json.loads((folder / "results.json").read_text())
        for report in reports:
            path = Path(report["checkpoint"])
            report["checkpoint"] = str(path.relative_to(ROOT))
            report["evaluation"] = str(folder.resolve().relative_to(ROOT))
            report["label"] = path.parent.name + "/" + path.stem
        results.extend(reports)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    curves = []
    for folder in args.training:
        records = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        (out / (folder.name + ".json")).write_text(json.dumps(records, indent=2) + "\n")
        curves.append((folder.name, records))
    if curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
        for name, records in curves:
            x = [r["samples"]/1e6 for r in records]
            axes[0].plot(x, [r["mean_reward"] for r in records], label=name, alpha=.8)
            axes[1].plot(x, [r["bouts"] for r in records], label=name)
        for ax in axes:
            ax.set_xlabel("Environment steps (millions)")
            ax.grid(alpha=.2)
            ax.legend()
        axes[0].set_ylabel("Mean per-step training reward")
        axes[1].set_ylabel("Completed training bouts")
        fig.savefig(out / "training.svg")
        plt.close(fig)
    grouped = defaultdict(list)
    for r in results:
        if not r["censored"]:
            grouped[(r["evaluation"], r["label"], r["opponent"])].append(r)
    rows = []
    for (evaluation, label, opponent), reports in grouped.items():
        n = sum(r["result"]["bouts"] for r in reports)
        counts = [sum(r["result"][k] for r in reports) for k in ("win", "draw", "loss")]
        score = (counts[0]+counts[1]/2)/n
        falls = sum(r["result"]["fall_rate"]*r["result"]["bouts"] for r in reports)/n
        rows.append(f"<tr><td>{html.escape(label)}</td><td>{html.escape(Path(evaluation).name)}</td><td>release {opponent}</td><td>{n}</td><td>{counts[0]} / {counts[1]} / {counts[2]}</td><td>{score:.1%}</td><td>{falls:.1%}</td></tr>")
    notes_path = out / "notes.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else []
    entries = []
    for entry in notes:
        parts = [f'<section><p class="meta">{html.escape(entry["stage"])}</p><h2>{html.escape(entry["title"])}</h2><p>{html.escape(entry["text"])}</p>']
        if entry.get("video"):
            video = html.escape(entry["video"], quote=True)
            parts.append(f'<video controls preload="metadata"><source src="{video}" type="video/mp4"></video>')
        entries.append("".join(parts) + "</section>")
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoboStriker experiment diary</title><style>
body{margin:0;background:#f4f6f7;color:#172c3c;font:17px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:36px 22px}h1{font-size:32px}h2{font-size:23px;margin-top:0}section{background:white;border:1px solid #d5dfe5;border-radius:8px;margin:22px 0;padding:24px}video,img{width:100%;height:auto;display:block}.meta,small{font-size:14px;color:#526777}a{color:#166180}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;text-align:left;border-bottom:1px solid #d5dfe5}.scroll{overflow:auto}p{max-width:90ch}</style></head><body><main>
<p class="meta">Robot fights RL lab · RoboStriker reproduction</p><h1>Boxing policy experiments</h1>
<p>The released G1 controller provides a moving, contact-capable baseline. Local training changes the strategy while retaining the original motor hierarchy and opponents. These experiments run in Isaac Lab; the earlier GigaBrain/mjlab work remains a separate experiment.</p>
<section><h2>Architecture</h2><img src="architecture.svg" alt="Trainable strategy, frozen motion prior and decoder, contact physics, opponent pool and independent evaluation"></section>
''' + "".join(entries)
    if curves:
        page += '<section><h2>Training progress</h2><img src="training.svg" alt="Training reward and completed bouts versus environment steps"><p>Reward functions differ between runs. Training reward is diagnostic; it does not establish improved fighting performance.</p></section>'
    if rows:
        page += '<section><h2>Evaluation results</h2><div class="scroll"><table><thead><tr><th>Candidate</th><th>Protocol set</th><th>Opponent</th><th>Bouts</th><th>Win / draw / loss</th><th>Score</th><th>Falls</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div><p>Score gives one point for a win and half for a draw. Every environment contributes only its first complete bout. Each protocol set identifies its seeds, sides and batch layout in <a href="results.json">the raw results</a>. Development comparisons select candidates; held-out comparisons test them independently.</p></section>'
    page += '<section><h2>Comparison with the paper</h2><p>The authors report 76.24% wins, 68.5% offensive landing and 82.4% engagement against their Naive Self-Play opponent. That opponent checkpoint and the official benchmark driver are absent from the preview. Our pelvis-height termination and explicit strike segmentation also differ from the paper. These local results do not establish paper parity.</p><p><a href="https://arxiv.org/html/2608.16195v1">Paper</a> · <a href="https://github.com/yinkangning0124/RoboStriker-Preview">Released code and checkpoint</a> · <a href="../../robostriker.md">Setup, model audit and commands</a> · <a href="../fighter/index.html">Earlier fighter experiments</a></p></section></main></body></html>'
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
