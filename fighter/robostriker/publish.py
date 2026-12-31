"""Build a small offline HTML diary from recorded results, without selecting wins."""

import argparse
from collections import defaultdict
import html
import json
import os
from pathlib import Path
import tempfile
import zipfile
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]


def archive_evaluations(folders, target):
    """Publish the actual bout records needed to recompute confidence intervals."""
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        def write(name, value):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, value)
        write("README.txt", "Extract outside the repository. From the repository root, run:\n"
              "fighter/robostriker/.venv/bin/python fighter/robostriker/compare.py "
              "<extracted-evaluation-directory> --baseline fighter/output/robostriker/league-a/candidate_00000.pt\n"
              "No simulator or checkpoint files are needed to recompute these intervals.\n"
              "Bout sums are per physical side, ordered: engagement, orientation stability, "
              "torque change, strike attempts, landed attempts, contact ticks.\n")
        for folder in folders:
            for case in sorted(folder.glob("*/report.json")):
                report = json.loads(case.read_text())
                report["checkpoint"] = str(Path(report["checkpoint"]).relative_to(ROOT))
                prefix = folder.name + "/" + case.parent.name + "/"
                write(prefix + "report.json", json.dumps(report, indent=2) + "\n")
                write(prefix + "first_bouts.json", case.with_name("first_bouts.json").read_bytes())


def save_svg(figure, path):
    figure.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


@lru_cache(None)
def lineage_steps(checkpoint):
    """Count only training inherited by this checkpoint, excluding later work."""
    path = Path(checkpoint)
    manifest_path = path.parent / "manifest.json"
    if not path.stem.startswith("candidate_") or not manifest_path.exists():
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            metadata = json.loads(sidecar.read_text())
            return metadata.get("training_lineage_steps", metadata.get("training_steps", 0))
        return 0
    manifest = json.loads(manifest_path.read_text())
    local = int(path.stem.removeprefix("candidate_")) * manifest["num_envs"] * manifest["rollout_steps"]
    return local + lineage_steps(manifest["checkpoint"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="*", type=Path, default=[])
    parser.add_argument("--training", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "docs/experiments/robostriker")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    comparisons = []
    for folder in args.evaluations:
        reports = json.loads((folder / "results.json").read_text())
        for report in reports:
            path = Path(report["checkpoint"])
            report["checkpoint"] = str(path.relative_to(ROOT))
            report["evaluation"] = str(folder.resolve().relative_to(ROOT))
            report["label"] = path.parent.name + "/" + path.stem
        results.extend(reports)
        comparison_path = folder / "comparison.json"
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text())
            comparison["evaluation"] = str(folder.resolve().relative_to(ROOT))
            comparison["baseline"] = str(Path(comparison["baseline"]).relative_to(ROOT))
            for candidate in comparison["candidates"]:
                candidate["checkpoint"] = str(Path(candidate["checkpoint"]).relative_to(ROOT))
            comparisons.append(comparison)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    if args.evaluations:
        archive_evaluations(args.evaluations, out / "evaluation-records.zip")
    development = defaultdict(list)
    for comparison in comparisons:
        if "development" not in Path(comparison["evaluation"]).name:
            continue
        for candidate in comparison["candidates"]:
            if candidate["checkpoint"] != comparison["baseline"]:
                path = ROOT / candidate["checkpoint"]
                development[path.parent.name].append((lineage_steps(str(path))/1e6,
                                                      candidate["score_difference"],
                                                      candidate["score_difference_95"]))
    if development:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "robostriker-matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["svg.hashsalt"] = "robostriker"
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
        for name, points in sorted(development.items()):
            x, y, intervals = zip(*points)
            ax.errorbar(x, [100*v for v in y],
                        yerr=([100*(v-ci[0]) for v, ci in zip(y, intervals)],
                              [100*(ci[1]-v) for v, ci in zip(y, intervals)]),
                        fmt="o", capsize=3, alpha=.75, label=name)
        ax.axhline(0, color="#526777", linewidth=1)
        ax.set_xlabel("Local training steps inherited by candidate (millions)")
        ax.set_ylabel("Score difference (percentage points)")
        ax.grid(alpha=.2)
        ax.legend()
        save_svg(fig, out / "development.svg")
        plt.close(fig)
    curves = []
    training_status = []
    for folder in args.training:
        records = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        (out / (folder.name + ".json")).write_text(json.dumps(records, indent=2) + "\n")
        curves.append((folder.name, records))
        manifest = json.loads((folder / "manifest.json").read_text())
        completion = folder / "complete.json"
        status = json.loads(completion.read_text()) if completion.exists() else {}
        source = Path(manifest["checkpoint"])
        training_status.append({"run": folder.name, "completed": completion.exists(),
                                "samples": records[-1]["samples"] if records else 0,
                                "source_checkpoint": str(source.relative_to(ROOT)),
                                "source_checkpoint_sha256": manifest["checkpoint_sha256"],
                                "frozen_controller_unchanged": status.get("frozen_controller_unchanged"),
                                "configuration": {key: manifest.get(key) for key in ("num_envs", "iterations", "rollout_steps", "learning_rate", "anchor_weight", "amp_weight", "original_weight", "filtered_reward", "terminal_bonus", "balance_weight", "initial_noise_scale", "entropy_coef")}})
    (out / "training-status.json").write_text(json.dumps(training_status, indent=2) + "\n")
    if curves:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "robostriker-matplotlib"))
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["svg.hashsalt"] = "robostriker"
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
        save_svg(fig, out / "training.svg")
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
    if results:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["svg.hashsalt"] = "robostriker"
        import matplotlib.pyplot as plt
        latest = results[-1]["evaluation"]
        candidates = defaultdict(list)
        for result in results:
            if result["evaluation"] == latest and not result["censored"]:
                candidates[result["label"]].append(result["result"])
        labels, scores, falls = [], [], []
        for label, records in candidates.items():
            n = sum(r["bouts"] for r in records)
            labels.append(label.replace("/candidate_", " / "))
            scores.append(sum(r["score"]*r["bouts"] for r in records)/n)
            falls.append(sum(r["fall_rate"]*r["bouts"] for r in records)/n)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
        for ax, values, title in zip(axes, (scores, falls), ("Bout score (win + half draw)", "Bout fall rate")):
            ax.bar(labels, values, color="#287d8e")
            ax.set_ylim(0, 1)
            ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=25)
            for i, value in enumerate(values):
                ax.text(i, value+.025, f"{value:.1%}", ha="center", fontsize=9)
        save_svg(fig, out / "evaluation.svg")
        plt.close(fig)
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
<p><a href="skills/index.html">Continue to the skill-selection experiments</a>: contact specialists and a separate learned fighting strategy.</p>
<p>The released G1 controller provides a moving, contact-capable baseline. Local training changes the strategy while retaining the original motor hierarchy and opponents. These experiments run in Isaac Lab; the earlier GigaBrain/mjlab work remains a separate experiment.</p>
<p><a href="https://github.com/katari16/robot_fights_rl_lab/tree/34b0767b305e4d9d00e890954e3078695d39d53f/fighter/checkpoints/robostriker">Run the experimental checkpoints</a> · <a href="evaluation-plan.json">Initial evaluation protocol</a> · <a href="evaluation-plan-balance.json">Balance experiment protocol</a></p>
'''
    decision_path = out / "decision.json"
    if decision_path.exists():
        decision = json.loads(decision_path.read_text())
        page += '<section><h2>Current result</h2><p>' + html.escape(decision["text"]) + '</p><p><a href="decision.json">Decision record</a></p></section>'
    page += '<section><h2>Architecture</h2><img src="architecture.svg" alt="Trainable strategy, frozen motion prior and decoder, contact physics, opponent pool and independent evaluation"></section>' + "".join(entries)
    if curves:
        page += '<section><h2>Training progress</h2><img src="training.svg" alt="Training reward and completed bouts versus environment steps"><p>Reward functions differ between runs. Training reward is diagnostic; it does not establish improved fighting performance. <a href="training-status.json">Run configuration, completion and frozen-controller checks</a>.</p></section>'
    if development:
        page += '<section><h2>Performance during development</h2><img src="development.svg" alt="Candidate score differences from their matched baselines with 95 percent intervals"><p>Each point is a completed development comparison against its unchanged baseline. Bars are 95% bootstrap intervals. Repeated points at the same training step show repeated comparisons; these are not final test results. A continuation inherits the local steps of its starting checkpoint. The authors\' original pretraining is excluded.</p></section>'
    if rows:
        page += '<section><h2>Evaluation results</h2><img src="evaluation.svg" alt="Bout score and fall rate in the latest completed comparison"><p>The chart combines the opponents and sides in the latest protocol set. Counts for every comparison follow.</p><div class="scroll"><table><thead><tr><th>Candidate</th><th>Protocol set</th><th>Opponent</th><th>Bouts</th><th>Win / draw / loss</th><th>Score</th><th>Falls</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div><p>Score gives one point for a win and half for a draw. Every environment contributes only its first complete bout. Each protocol set identifies its seeds, sides and batch layout in <a href="results.json">the raw results</a>. Development comparisons select candidates; held-out comparisons test them independently.</p></section>'
    if args.evaluations:
        page += '<p><a href="evaluation-records.zip">Download the individual evaluation bouts</a> to recompute the comparisons without running the simulator.</p>'
    if comparisons:
        latest = comparisons[-1]
        intervals = []
        for candidate in latest["candidates"]:
            if candidate["checkpoint"] == latest["baseline"]:
                continue
            path = Path(candidate["checkpoint"])
            score = candidate["score_difference_95"]
            fall = candidate["fall_difference_95"]
            intervals.append(f'<tr><td>{html.escape(path.parent.name + "/" + path.stem)}</td><td>{100*score[0]:+.1f} to {100*score[1]:+.1f}</td><td>{100*fall[0]:+.1f} to {100*fall[1]:+.1f}</td><td>{"Pass" if candidate["passes_statistical_gate"] else "Fail"}</td></tr>')
        page += '<section><h2>Uncertainty in the latest comparison</h2><p>95% bootstrap intervals for differences from the unchanged baseline, in percentage points. Starting-condition clusters retain all opponents and sides. A statistical pass on development seeds still needs confirmation on unused seeds.</p><div class="scroll"><table><thead><tr><th>Candidate</th><th>Score difference</th><th>Fall-rate difference</th><th>Statistical gate</th></tr></thead><tbody>' + ''.join(intervals) + '</tbody></table></div><p><a href="comparisons.json">All comparison intervals and selection rules</a></p></section>'
    page += '<section><h2>Comparison with the paper</h2><p>The authors report 76.24% wins, 68.5% offensive landing and 82.4% engagement against their Naive Self-Play opponent. That opponent checkpoint and the official benchmark driver are absent from the preview. Our pelvis-height termination and explicit strike segmentation also differ from the paper. These local results do not establish paper parity.</p><p><a href="https://arxiv.org/html/2608.16195v1">Paper</a> · <a href="https://github.com/yinkangning0124/RoboStriker-Preview">Released code and checkpoint</a> · <a href="../../robostriker.md">Setup, model audit and commands</a> · <a href="../fighter/index.html">Earlier fighter experiments</a></p></section></main></body></html>'
    (out / "index.html").write_text(page)


if __name__ == "__main__":
    main()
