"""Publish only measured specialist metrics in an isolated personal results branch."""

import json
import time
from functools import partial

from fighter.league.publish import ORIGIN, git, verify_remote
from fighter.specialists import STORE
from fighter.specialists.manage import experiments, paused, read

BRANCH = "specialist-results"
OUT = STORE / "reports"


def collect():
    data = {"training": {}, "timing": {}, "selectors": {}}
    for path in sorted((STORE / "tempo").glob("*.json")):
        data["timing"][path.stem] = read(path)["summary"]
    for name, *_ in experiments():
        run = STORE / name
        rows = [read(path) for path in sorted((run / "dev").glob("*.json"))]
        data["training"][name] = {
            "checkpoint": read(run / "progress.json"),
            "history": [
                {k: r[k] for k in ("iteration", "sha256", "summary")} for r in rows
            ],
            "selected": read(run / "best.json").get("iteration"),
            "final": read(run / "final.json").get("summary"),
        }
    for key in ("tempo_selector", "selector"):
        folder = STORE / key
        data["selectors"][key] = {
            "status": read(folder / "status.json"),
            "development": {
                p.stem: read(p)["summary"] for p in sorted(folder.glob("dev_*.json"))
            },
        }
    return data


def render(data):
    lines = [
        "# G1 simulation results",
        "",
        "[Protocol and videos](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/g1_specialists.md) · [Measured history](results.json)",
        "",
        "## SuperMimic development trials",
        "",
        "Each evaluation includes four spring pad trials and two unloaded trials. A selected checkpoint must pass all six. A blank entry means the measurement is pending.",
        "",
        "| Experiment | Training steps saved | Tested step | Passes | Upright | Selected step |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in data["training"].items():
        last = row["history"][-1] if row["history"] else {}
        result = last.get("summary", {}).get("actor", {})
        lines.append(
            f"| {name} | {row['checkpoint'].get('iteration', '')} | {last.get('iteration', '')} | {result.get('passed', '')} | {result.get('upright', '')} | {row['selected'] or ''} |"
        )
    lines += [
        "",
        "## GigaBrain timing tests",
        "",
        "Medians include successful pad trials only. Time starts at the skill request.",
        "",
        "| Reference and speed | Passed | Contact time in s | Normal impulse in N s |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, row in data["timing"].items():
        x = row["actor"]
        if x["pad_passes"]:
            lines.append(
                f"| {name} | {x['passed']} / {x['trials']} | {x['median_touch_s']:.2f} | {x['median_limb_ns']:.2f} |"
            )
        else:
            lines.append(f"| {name} | {x['passed']} / {x['trials']} | | |")
    lines += [
        "",
        "## Skill selection",
        "",
        "Development uses 14 fixed bouts at each checkpoint. The score counts each draw as half a win. Training bouts include self play and use separate seeds.",
        "",
    ]
    for key, row in data["selectors"].items():
        series = row["development"]
        measured = "Waiting for a completed evaluation."
        if series:
            step = max(series)
            measured = f"{row['status'].get('bouts', 0):,} training bouts. Development score {series[step]['score']:.1%} at step {int(step[4:])}."
        lines.append(f"**{key}**  {measured}\n")
    return "\n".join(lines)


def publish():
    if paused() or not (STORE / "publish.enabled").is_file():
        return
    verify_remote()
    OUT.mkdir(exist_ok=True)
    run = partial(git, cwd=OUT)
    if not (OUT / ".git").exists():
        run("init", "-b", BRANCH)
        run("remote", "add", "origin", ORIGIN)
    if (
        run("remote", "get-url", "--push", "origin") != ORIGIN
        or run("branch", "--show-current") != BRANCH
    ):
        raise RuntimeError("Unexpected specialist publication destination")
    data = collect()
    (OUT / "README.md").write_text(render(data))
    (OUT / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    files = ("README.md", "results.json")
    run("add", "--", *files)
    if run("diff", "--cached", "--name-only", "--", *files):
        stamp = time.strftime("%Y%m%d %H%M UTC", time.gmtime())
        run(
            "-c",
            "user.name=katari16",
            "-c",
            "user.email=129002230+katari16@users.noreply.github.com",
            "commit",
            "-m",
            "Record G1 specialist evaluations for " + stamp,
            "--",
            *files,
        )
    run("push", "origin", "HEAD:refs/heads/" + BRANCH)
    (STORE / "published").touch()
    print("Published", run("rev-parse", "HEAD"), flush=True)


if __name__ == "__main__":
    publish()
