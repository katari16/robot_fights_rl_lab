"""Publish only measured specialist metrics in an isolated personal results branch."""

import json
import statistics
import time
from collections import Counter
from functools import partial

from fighter.league.publish import ORIGIN, git, verify_remote
from fighter.specialists import STORE
from fighter.specialists.manage import (
    SELECTORS,
    experiments,
    paused,
    read,
    training_run,
)

BRANCH = "specialist-results"
OUT = STORE / "reports"


def development(path):
    report = read(path)
    actions = Counter(
        action for match in report["matches"] for action in match["actions"]
    )
    names = read(path.parent / "manifest.json")["league"]["actions"]
    return {
        **report["summary"],
        "moves": {names[k]: count for k, count in sorted(actions.items())},
    }


def collect():
    data = {"training": {}, "timing": {}, "selectors": {}}
    for path in sorted((STORE / "tempo").glob("*.json")):
        data["timing"][path.stem] = read(path)["summary"]
    measured = read(STORE / "opponent.json")
    data["opponent"] = {
        skill: {key: r["summary"] for key, r in series.items()}
        for skill, series in measured.get("skills", {}).items()
    }
    data["chosen"] = read(STORE / "impact_selector/manifest.json").get("tempos", {})
    mirror = read(STORE / "mirror_selector/manifest.json")
    if mirror:
        tempo = mirror["tempos"]["right_punch"]
        record = read(STORE / "mirror.json")["candidates"][f"{tempo:.2f}"]
        if record["sha256"] != mirror["mirror_sha256"]:
            raise ValueError("Mirrored reference changed")
        data["chosen"]["mirrored_right_punch"] = tempo
        data["opponent"]["mirrored_right_punch"] = {
            f"{tempo:.2f}": record["opponent"]["summary"]
        }
    replication = read(STORE / "replication-1000.json")
    data["replication"] = {
        skill: {k: v for k, v in replication[skill].items() if k != "matches"}
        for skill in ("right_punch", "right_kick")
        if skill in replication
    }
    for skill, row in data["replication"].items():
        landed = [
            pair
            for pair in replication[skill]["matches"]
            if all(strike["first_s"] is not None for strike in pair.values())
        ]
        if landed:
            row["matched_hits"] = {
                key: {
                    "trials": len(landed),
                    "mean_peak_n": statistics.mean(
                        pair[key]["peak_n"] for pair in landed
                    ),
                    "mean_forward_ns": statistics.mean(
                        pair[key]["forward_ns"] for pair in landed
                    ),
                }
                for key in ("control", "challenger")
            }
    for name, skill, *_ in experiments():
        run = STORE / name
        source = training_run(name, skill)
        rows = [read(path) for path in sorted((run / "dev").glob("*.json"))]
        best = read(run / "best.json")
        final = read(run / "final.json")
        data["training"][name] = {
            "checkpoint": read(source / "progress.json"),
            "retired": (source / "retired").exists(),
            "history": [
                {
                    **{k: r[k] for k in ("iteration", "sha256", "summary")},
                    "opponent": r.get("opponent", {}).get("summary"),
                }
                for r in rows
            ],
            "selected": best.get("iteration"),
            "selected_opponent": best.get("opponent", {}).get("summary"),
            "final": final.get("summary"),
            "final_opponent": final.get("opponent", {}).get("summary"),
        }
    for key in SELECTORS:
        folder = STORE / key
        data["selectors"][key] = {
            "status": read(folder / "status.json"),
            "development": {
                p.stem: development(p) for p in sorted(folder.glob("dev_*.json"))
            },
        }
    return data


def render(data):
    lines = [
        "# G1 simulation results",
        "",
        "[Protocol and videos](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/g1_specialists.md) · [Measured history](results.json)",
        "",
        "## Contact with a second G1",
        "",
        "Means across 12 attempts at three distances, including misses. Forward impulse integrates the first 100 ms of legal contact. The peak is the largest net force in that window. These values come from MuJoCo.",
        "",
        "| GigaBrain reference | Hits | Forward impulse in N·s | Mean peak in N |",
        "| --- | ---: | ---: | ---: |",
    ]
    for skill, tempo in data["chosen"].items():
        s = data["opponent"][skill][f"{tempo:.2f}"]
        lines.append(
            f"| {skill} | {s['hits']} / {s['trials']} | {s['mean_forward_ns']:.2f} | {s['mean_peak_n']:.1f} |"
        )
    if data["replication"]:
        lines += [
            "",
            "## Paired check with fresh motor delays",
            "",
            "Each comparison uses 24 starts. The last two columns include only starts where both versions landed a legal strike. The kick comparison uses the assisted specialist at step 1,000.",
            "",
            "| Motion | Hits | N·s per attempt | Both landed | Mean peak in N on those hits | Mean N·s on those hits |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for skill, result in data["replication"].items():
            labels = (
                ("Original punch", "Mirrored punch")
                if skill == "right_punch"
                else ("Original kick", "Assisted kick")
            )
            for key, label in zip(("control", "challenger"), labels, strict=True):
                summary = result["summary"][key]
                matched = result.get("matched_hits", {}).get(key)
                detail = (
                    f"{matched['trials']} | {matched['mean_peak_n']:.1f} | {matched['mean_forward_ns']:.2f}"
                    if matched
                    else "0 | | "
                )
                lines.append(
                    f"| {label} | {summary['hits']} / {summary['trials']} | {summary['mean_forward_ns']:.2f} | {detail} |"
                )
    lines += [
        "",
        "## SuperMimic development trials",
        "",
        "Selection requires six pad and unloaded passes plus stable returns against a second G1. Impulse is measured on the selected checkpoint. Assisted evaluations reuse the corresponding impact weights. Retired experiments keep their history.",
        "",
        "| Experiment | Training steps saved | Tested step | Passes | Upright | Selected step | N·s per attempt |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in data["training"].items():
        last = row["history"][-1] if row["history"] else {}
        result = last.get("summary", {}).get("actor", {})
        impulse = row["selected_opponent"]
        value = f"{impulse['mean_forward_ns']:.2f}" if impulse else ""
        if row["retired"]:
            name += " (retired)"
        lines.append(
            f"| {name} | {row['checkpoint'].get('iteration', '')} | {last.get('iteration', '')} | {result.get('passed', '')} | {result.get('upright', '')} | {row['selected'] or ''} | {value} |"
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
            if "delivered" in series[step]:
                a, b = series[step]["delivered"], series[step]["received"]
                measured += f" Per bout the policy delivered {a['forward_ns_per_bout']:.2f} N·s and received {b['forward_ns_per_bout']:.2f} N·s. Its {a['hits']} hits in {a['attempts']} attempts averaged {a['forward_ns_per_attempt']:.2f} N·s per attempt."
            moves = series[step]["moves"]
            used = ", ".join(
                f"{n} × {name.replace('_', ' ')}" for name, n in moves.items()
            )
            measured += f" The policy chose {used}."
            if len(moves) == 1:
                measured += " A fixed move can reproduce this behavior on these starts."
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
