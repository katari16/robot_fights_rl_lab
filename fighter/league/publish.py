"""Publish only measured results and compact inference weights on a separate ref."""

import json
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
    for key in ("crossplay", "crossplay_final"):
        if (STORE / (key + ".json")).exists():
            data[key] = read(key + ".json")
    if (STORE / "audit.json").exists():
        data["audit"] = read("audit.json")["summary"]
    files = {}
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
            )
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
