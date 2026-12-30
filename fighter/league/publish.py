"""Publish only measured results and compact inference weights on a separate ref."""

import json
import os
import re
import subprocess
import time

from fighter.league.manage import ROOT, STORE, TRAINERS

ORIGIN = "git@github.com:katari16/robot_fights_rl_lab.git"
BRANCH = "state-league-results"
REPORTS = STORE / "reports"


def git(*args, cwd=REPORTS):
    return subprocess.check_output(
        ["git", *args], cwd=cwd, text=True, timeout=90
    ).strip()


def verify_remote():
    if (
        git("remote", "get-url", "--push", "origin", cwd=ROOT) != ORIGIN
        or git("config", "user.name", cwd=ROOT) != "katari16"
    ):
        raise RuntimeError(
            "Publication is restricted to the configured personal experiment repository"
        )


def history():
    """Match evaluation scores to completed training batches, including resumes."""
    series = {}
    for method in TRAINERS:
        log = STORE / (method + ".log")
        if not log.is_file():
            continue
        batches = {}
        with log.open() as stream:
            for line in stream:
                if not line.startswith("{") or not line.endswith("\n"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("method") == method:
                    batches[row["step"]] = row["bouts"]
        rows = []
        for path in sorted((STORE / "dev").glob(method + "_step_*.json")):
            step = int(path.stem.split("_")[-1])
            if step not in batches:
                continue
            item = json.loads(path.read_text())["summary"]
            counts = item["actions"]
            rows.append(
                {
                    "step": step,
                    "bouts": batches[step],
                    "score": item["score"],
                    "left_share": counts["left_punch"] / sum(counts.values()),
                }
            )
        if rows:
            series[method] = rows
    return series


def chart(data, path):
    """Plot all measured development checkpoints, including regressions."""
    os.environ.setdefault("MPLCONFIGDIR", str(STORE / "matplotlib"))
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig = Figure(figsize=(10.5, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    colors = {"ppo": "#006B75", "doubleq": "#6941C6", "paired": "#BB5213"}
    labels = {"ppo": "PPO", "doubleq": "Double DQN", "paired": "Paired"}
    for ax, metric, title in zip(
        axes,
        ("score", "left_share"),
        ("Development score", "Share of left punches"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_xlabel("Training bouts")
        ax.set_ylim(-0.035, 1.035)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#E0E6EE")
        ax.tick_params(length=0, pad=6, labelsize=9)
        for method, points in data["history"].items():
            ax.plot(
                [p["bouts"] for p in points],
                [p[metric] for p in points],
                marker="o",
                markersize=4,
                linewidth=1.8,
                label=labels[method],
                color=colors[method],
            )
    fixed = data["board"]["constant"]
    axes[0].axhline(
        fixed["score"],
        color="#515C6A",
        linestyle="--",
        linewidth=1.25,
        label=f"Best fixed move ({fixed['score']:.1%})",
    )
    axes[0].legend(loc="lower right", fontsize=9, frameon=False)
    fig.savefig(path, dpi=145)


def render(data):
    lines = [
        "# G1 simulation results",
        "",
        (
            "Frozen GigaBrain controllers in contact physics. Each learner targets 52 active hours. "
            "Scores count one point per win and half a point per draw."
        ),
        "",
        "[Training and evaluation protocol](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/state_league.md)",
        "",
        "| Method | Active hours | Training bouts | Skill choices |",
        "|:---|---:|---:|---:|",
    ]
    for method, s in data["training"].items():
        lines.append(
            f"| {method} | {s['active_seconds'] / 3600:.2f} | {s['bouts']:,} | {s['decisions']:,} |"
        )
    if data.get("history"):
        lines.extend(
            [
                "",
                "![Development scores and left punch use by training bout](progress.png)",
                "",
                "Each dot shows a tested checkpoint on the same 144 development bouts. Lines connect observations. The tables below retain each method’s best eligible checkpoint.",
            ]
        )
    if "new_starts" in data:
        comparison = data["new_starts"]
        rows = comparison["results"]
        lines.extend(
            [
                "",
                "## Additional starts",
                "",
                "We froze the development leader at Double DQN update 63 and compared it with two simple policies on 64 new starts. Each played both sides against all six opponents. These matches stay outside checkpoint selection and the final test.",
                "",
                "| Selector | Wins | Draws | Losses | Score | Change from fixed left punch | Paired 95% interval |",
                "|:---|---:|---:|---:|---:|---:|:---|",
            ]
        )
        for name, row in rows.items():
            difference = interval = ""
            if name in comparison["vs_left"]:
                effect = comparison["vs_left"][name]
                low, high = effect["interval95"]
                difference = f"{effect['delta'] * 100:+.2f} pp"
                interval = f"{low * 100:+.2f} to {high * 100:+.2f} pp"
            lines.append(
                f"| {name} | {row['wins']} | {row['draws']} | {row['losses']} | {row['score']:.2%} | {difference} | {interval} |"
            )
    if "counters" in data:
        search = data["counters"]
        lines.extend(
            [
                "",
                "## Opening search",
                "",
                f"The search has completed {search['rounds']} rounds. The training pool now includes {len(search['archive'])} of the tested openings.",
                f"The last round tested the following finalists against {search['last_parent']} on 32 fresh bouts each.",
                "",
                "| Opening | Wins | Draws | Losses | Score |",
                "|:---|---:|---:|---:|---:|",
            ]
        )
        for item in search["last_verified"]:
            lines.append(
                f"| {' then '.join(item['skills'])} | {item['wins']} | {item['draws']} | {item['losses']} | {item['score']:.1%} |"
            )
    if all(s.get("tuning") for s in data["training"].values()):
        lines.extend(
            [
                "",
                "## Training adjustments",
                "",
                "| Method | Last evaluated selector | Most common action share | Current setting |",
                "|:---|:---|---:|:---|",
            ]
        )
        for method, s in data["training"].items():
            tuning = s["tuning"]
            lines.append(
                f"| {method} | {tuning['player']} | {tuning['dominant_share']:.1%} | {tuning['mode']} |"
            )
    for key, title in (
        ("response", "Response to kicks"),
        ("replication", "Repeat comparison"),
    ):
        if key not in data:
            continue
        if key == "replication" and "new_starts" in data:
            continue
        probe = data[key]
        effect = probe["paired"]
        low, high = effect["interval95"]
        lines.extend(
            [
                "",
                "## " + title,
                "",
                f"A separate rule switches from a left to a right punch when the opponent shows a kick beyond about {probe['threshold']:.2f} m.",
                f"We checked the fixed rule on {effect['seeds']} new starts from both sides against all six opponents.",
                (
                    f"The score difference from repeating the left punch was {effect['delta'] * 100:+.2f} percentage points. "
                    f"The paired 95% interval was {low * 100:+.2f} to {high * 100:+.2f} points."
                ),
                "This experiment stays separate from the three learners and their final test.",
                "",
                "| Selector | Opponents | Wins | Draws | Losses | Score |",
                "|:---|:---|---:|---:|---:|---:|",
            ]
        )
        for name, row in probe["check"].items():
            for label, item in (
                ("All", row),
                ("Right kick", row["by_opponent"]["right_kick"]),
            ):
                lines.append(
                    f"| {name} | {label} | {item['wins']} | {item['draws']} | {item['losses']} | {item['score']:.1%} |"
                )
    for title, rows in data["evaluations"].items():
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| Selector | Bouts | Wins | Draws | Losses | Score | Falls | Points for | Points against |",
                "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, s in rows.items():
            lines.append(
                f"| {name} | {s['bouts']} | {s['wins']} | {s['draws']} | {s['losses']} | {s['score']:.1%} | {s['fall_rate']:.1%} | {s['points_per_bout']:.2f} | {s['conceded_per_bout']:.2f} |"
            )
        if title in ("MuJoCo development", "MuJoCo final"):
            lines.extend(
                [
                    "",
                    "| Selector | Hold | Guard | Left punch | Right punch | Right kick |",
                    "|:---|---:|---:|---:|---:|---:|",
                ]
            )
            for name, s in rows.items():
                counts = s["actions"]
                lines.append(
                    f"| {name} | {counts['hold']} | {counts['guard']} | {counts['left_punch']} | {counts['right_punch']} | {counts['right_kick']} |"
                )
    for key, title in (
        ("crossplay", "Development matches between learners"),
        ("crossplay_final", "Final matches between learners"),
    ):
        if key in data:
            lines.extend(
                [
                    "",
                    "## " + title,
                    "",
                    "Results are from the first selector’s perspective.",
                    "",
                    "| First selector | Opponent | Wins | Draws | Losses | Score |",
                    "|:---|:---|---:|---:|---:|---:|",
                ]
            )
            for row in data[key]:
                lines.append(
                    f"| {row['first']} | {row['second']} | {row['wins']} | {row['draws']} | {row['losses']} | {row['score']:.1%} |"
                )
    if "final" not in data:
        lines.extend(
            [
                "",
                "Development scores are used for checkpoint selection. The final test is pending.",
            ]
        )
    else:
        status = "passed" if data["final"]["passes_cpu_gate"] else "did not pass"
        lines.extend(
            [
                "",
                f"The preselected policy {status} the held out CPU comparison. GPU scores are a separate check.",
            ]
        )
    if "audit" in data:
        lines.extend(
            [
                "",
                "## Contact check",
                "",
                "Across 180 short bouts, points by side were "
                + ", ".join(
                    f"{m} {row['points_by_side']}" for m, row in data["audit"].items()
                )
                + ".",
            ]
        )
    lines.extend(
        [
            "",
            (
                "The NPZ files appear after the first development panel. They are experimental simulation selectors. "
                "See [results.json](results.json) for the complete comparisons."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def collect():
    def read(path):
        return json.loads((STORE / path).read_text())

    data = {"training": {}, "evaluations": {}}
    for key in ("crossplay", "crossplay_final", "counters"):
        if (STORE / (key + ".json")).exists():
            data[key] = read(key + ".json")
    if (STORE / "audit.json").exists():
        data["audit"] = read("audit.json")["summary"]
    files = {}
    if (STORE / "response.json").exists():
        data["response"] = read("response.json")
        files["response.npz"] = STORE / "response.npz"
        if (STORE / "replication.json").exists():
            replication = read("replication.json")
            if replication["threshold"] == data["response"]["threshold"]:
                data["replication"] = replication
    if (STORE / "new_starts.json").exists():
        data["new_starts"] = read("new_starts.json")
        files["doubleq63.npz"] = STORE / "doubleq/step_000063.npz"
    for m in TRAINERS:
        status = read(m + "/status.json")
        data["training"][m] = {
            k: status[k]
            for k in (
                "active_seconds",
                "bouts",
                "decisions",
                "step",
                "ticks",
                "updated",
                "tuning",
                "counter_bouts",
            )
            if k in status
        }
    smoke = {}
    for name in ("reference", *TRAINERS):
        path = "reference.json" if name == "reference" else name + "_smoke.json"
        if (STORE / path).is_file():
            smoke[name] = read(path)["summary"]
    if smoke:
        data["evaluations"]["First checkpoint check in MuJoCo"] = smoke
    panel = {}
    for path in sorted((STORE / "dev").glob("*.json")):
        summary = read(path)["summary"]
        if "/" not in summary["player"]:
            panel[summary["player"]] = summary
    if panel:
        data["evaluations"]["MuJoCo baselines"] = panel
        if "left_punch" in panel:
            from fighter.league.arena import constant
            from fighter.league.train import export

            baseline = STORE / "left_punch.npz"
            if not baseline.exists():
                export(baseline, constant("left_punch"))
            files[baseline.name] = baseline
    if (STORE / "board.json").exists():
        board = read("board.json")
        data["board"] = board
        data["history"] = history()
        data["evaluations"]["MuJoCo development"] = {
            s["player"]: s
            for s in [board["reference"], board["constant"], *board["best"].values()]
        }
        for m, s in board["best"].items():
            if m not in TRAINERS or not re.fullmatch(m + r"/step_[0-9]+", s["player"]):
                raise ValueError("Unexpected checkpoint name")
            files[m + ".npz"] = STORE / (s["player"] + ".npz")
    for key, title in (
        ("mjlab", "mjlab cross check"),
        ("final", "MuJoCo final"),
        ("mjlab_final", "mjlab final"),
    ):
        if (STORE / (key + ".json")).exists():
            data[key] = read(key + ".json")
            data["evaluations"][title] = data[key]["results"]
    return data, files


def publish_results():
    verify_remote()
    data, files = collect()
    if not (REPORTS / ".git").is_dir():
        REPORTS.mkdir(exist_ok=True)
        git("init", "-b", BRANCH)
        git("remote", "add", "origin", ORIGIN)
    if (
        git("remote", "get-url", "--push", "origin") != ORIGIN
        or git("branch", "--show-current") != BRANCH
    ):
        raise RuntimeError("Unexpected results destination")
    (REPORTS / "README.md").write_text(render(data))
    (REPORTS / "results.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    for file, path in files.items():
        (REPORTS / file).write_bytes(path.read_bytes())
    # No checkout, staging, reset or branch switching in the source repository.
    names = ["README.md", "results.json", *files]
    if data.get("history"):
        chart(data, REPORTS / "progress.png")
        names.append("progress.png")
    git("add", "--", *names)
    if git("diff", "--cached", "--name-only"):
        stamp = time.strftime("%Y%m%d %H%M UTC", time.gmtime())
        git(
            "-c",
            "user.name=katari16",
            "-c",
            "user.email=129002230+katari16@users.noreply.github.com",
            "commit",
            "-m",
            "Record G1 simulation results for " + stamp,
            "--",
            *names,
        )
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)
    print("Published", git("rev-parse", "HEAD"), flush=True)
