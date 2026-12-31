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


def balance_report(data):
    status = data["balance"]
    lines = [
        "",
        "## Whole body control under contact",
        "",
        f"A separate controller has trained on {status['trials']:,} MuJoCo trials. It adjusts GigaBrain joint targets 50 times per second. The league above still uses the original controller.",
    ]
    for phase, label in (
        ("dev", "Development"),
        ("replication", "Fresh starts"),
        ("final", "Held out"),
    ):
        if not (report := data.get("balance_" + phase)):
            continue
        if "summary" not in report:
            lines.extend(
                [
                    "",
                    "Training finished without a qualifying controller. The held out cases remain unused.",
                ]
            )
            continue
        summary = report["summary"]
        lines.extend(
            [
                "",
                f"### {label} comparison at update {report['step']}",
                "",
                "Each controller runs separately in both lanes on the same starts. A pass requires the expected contact, movement completion, balance, recovery and joint checks.",
                "",
                "| Test | GigaBrain passes | With correction | Contacts per controller, base / corrected |",
                "|:---|---:|---:|---:|",
            ]
        )
        for mode, name in (
            ("moving", "Incoming pad"),
            ("resistance", "Spring pad"),
            ("clean", "Unloaded"),
        ):
            base, actor = summary[mode]["base"], summary[mode]["actor"]
            n = base["trials"]
            lines.append(
                f"| {name} | {base['passed']} / {n} | {actor['passed']} / {n} | {base['contact']} / {actor['contact']} |"
            )
        delta = summary["loaded"]["passed_delta"]
        lo, hi = delta["interval95"]
        base, actor = summary["loaded"]["base"], summary["loaded"]["actor"]
        lines.extend(
            [
                "",
                f"Across both pad tests, the pass rate changed by {100 * delta['mean']:+.1f} percentage points. The paired 95% interval was {100 * lo:+.1f} to {100 * hi:+.1f} points. [Cases and weights](balance_{phase}.json).",
                "",
                f"Mean peak tilt changed from {base['tilt_deg']:.2f}° to {actor['tilt_deg']:.2f}°. The G1 settled in {base['settled']} of {base['trials']} loaded trials with GigaBrain and {actor['settled']} with the correction.",
            ]
        )
        if phase == "dev":
            best = report.get("best")
            lines.extend(
                [
                    "",
                    f"[Update {best['step']}](balance_best.json) passed the development checks."
                    if best
                    else "No update has passed the development checks yet.",
                ]
            )
    if "balance_ablation" in data:
        report = data["balance_ablation"]
        summary = report["contact_minus_unloaded"]["loaded"]
        lo, hi = summary["passed_delta"]["interval95"]
        lines.extend(
            [
                "",
                "### Effect of contact during training",
                "",
                f"We repeated {report['step']} updates with the pads parked. On the same fresh starts, the controller trained with contact passed {summary['actor']['passed']} of {summary['actor']['trials']} loaded trials. The one trained without contact passed {summary['base']['passed']}. The paired 95% interval for the difference was {100 * lo:+.1f} to {100 * hi:+.1f} percentage points.",
                "",
                "[Unloaded training results](balance_ablation.json) · [Original development checkpoint](balance_replication_source.json)",
            ]
        )
    if "balance_transfer" in data:
        transfer = data["balance_transfer"]
        row = transfer["summary"]
        left, right, count = row["base"], row["actor"], row["trials"]
        lo, hi = row["success_delta"]["interval95"]
        lines.extend(
            [
                "",
                "### Contact with another G1",
                "",
                f"On {count} short exchanges per controller, GigaBrain made contact, completed the movement, stayed upright and settled {left['success']} times. Update {transfer['step']} did so {right['success']} times. The paired 95% interval for the difference was {100 * lo:+.1f} to {100 * hi:+.1f} percentage points.",
                "",
                "Both sides followed fixed skill requests. This test has no match scoring. [Individual exchanges](balance_transfer.json).",
            ]
        )
    return lines


def render(data):
    lines = [
        "# G1 simulation results",
        "",
        (
            "The three main learners use frozen GigaBrain controllers in contact physics. Each targets 52 active hours. "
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
    if "balance" in data:
        lines.extend(balance_report(data))
    if "footwork" in data:
        step = data["footwork"]
        lines.extend(
            [
                "",
                "## Step timing in MuJoCo",
                "",
                "The original selector is [paired update 413](paired413.npz). The challenger can take one forward step after the opening exchange. The comparison uses a fixed timing rule. Only the challenger has the extra move.",
                "",
                "| Opponents | Selector | Wins | Draws | Losses | Score | Steps |",
                "|:---|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for key, label in (
            ("confirm", "Paired 413"),
            ("replication", "Paired 413 on new starts"),
            ("panel", "Six opponents"),
        ):
            for name, title in (("base", "Original"), ("timed8", "Delayed step")):
                row = step[key][name]
                lines.append(
                    f"| {label} | {title} | {row['wins']} | {row['draws']} | {row['losses']} | {row['score']:.2%} | {row['steps']} |"
                )
        lines.extend(
            [
                "",
                "Each start was played from both sides. The [first comparison](step_confirm.json), [repeat on 64 new starts](step_replication.json) and [six opponent panel](step_panel.json) are separate from the main league.",
            ]
        )
    if "timing" in data:
        status = data["timing"]
        lines.extend(
            [
                "",
                "### Learned timing",
                "",
                f"The separate timing policy has trained on {status['bouts']:,} bouts and {status['comparisons']:,} matched choices. Both robots can step during self play.",
            ]
        )
        if "timing_eval" in data:
            check = data["timing_eval"]
            rows = check["results"]
            effect = check["vs_base"]
            low, high = effect["interval95"]
            lines.extend(
                [
                    "",
                    f"At update {check['step']}, the candidate scored {rows['candidate']['score']:.2%} across {rows['candidate']['bouts']} development bouts. The original selector scored {rows['base']['score']:.2%}. The paired 95% interval for the difference was {low * 100:+.2f} to {high * 100:+.2f} percentage points.",
                    "",
                    f"The retained timing policy is [update {check['best_step']}](timing.npz). It requires the timing runner and paired413.npz."
                    if check["best_step"]
                    else "No timing checkpoint has passed the promotion checks yet.",
                ]
            )
    if "approach" in data:
        lines.extend(
            [
                "",
                "### Timing update 2300",
                "",
                "The [self play viewer](https://github.com/katari16/robot_fights_rl_lab/blob/feat/g1-skill-fighter/docs/state_league.md#watch-self-play) uses [timing 2300](timing2300.npz) with [paired 413](paired413.npz). The [mirror matches](timing2300_vs_timing2300.json) use the same policy for both sides.",
                "",
                "| Opponents | Policy | Wins | Draws | Losses | Ring exits | Score |",
                "|:---|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for panel, label in (
            ("standard", "Six standard"),
            ("duels", "Three with footwork"),
        ):
            comparison = data["approach"][panel]
            for name, row in comparison["results"].items():
                lines.append(
                    f"| {label} | {name} | {row['wins']} | {row['draws']} | {row['losses']} | {row['ring_outs']} | {row['score']:.2%} |"
                )
        for panel, baseline in (
            ("standard", "Double DQN 63"),
            ("duels", "the fixed rule"),
        ):
            effect = data["approach"][panel]["paired"]
            low, high = effect["interval95"]
            lines.extend(
                [
                    "",
                    f"Relative to {baseline}, timing 2300 scored {effect['delta'] * 100:+.2f} percentage points. The paired 95% interval was {low * 100:+.2f} to {high * 100:+.2f} points.",
                ]
            )
        lines.extend(
            [
                "",
                "Each comparison uses 64 starts and both sides. Only timing 2300 has a step in the standard comparison. Both sides can step in the second comparison, which includes the two contestants as opponents and [timing 1300](timing1300.npz).",
            ]
        )
    if "followup" in data:
        status = data["followup"]
        lines.extend(
            [
                "",
                "### Second approach",
                "",
                f"The follow up policy has trained on {status['bouts']:,} bouts and {status['comparisons']:,} matched choices. Its opening policy stays frozen at update 2300.",
            ]
        )
        if "followup_eval" in data:
            check = data["followup_eval"]
            scores = check["results"]
            lines.extend(
                [
                    "",
                    f"At update {check['step']}, the challenger scored {scores['candidate']['score']:.2%} and the frozen opening scored {scores['base']['score']:.2%} in development.",
                ]
            )
            lines.append(
                f"Retained [update {check['best_step']}](followup.npz)."
                if check["best_step"]
                else "The frozen opening remains the reference."
            )
    if "new_starts" in data:
        comparison = data["new_starts"]
        rows = comparison["results"]
        lines.extend(
            [
                "",
                "## Additional starts",
                "",
                "Each selector played both sides against all six opponents on 64 additional starts. These matches stay outside checkpoint selection and the final test.",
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
        if "vs_doubleq" in comparison:
            effect = comparison["vs_doubleq"]
            low, high = effect["interval95"]
            lines.extend(
                [
                    "",
                    f"[Paired update 696](paired696.npz) scored {effect['delta'] * 100:+.2f} percentage points relative to [Double DQN update 63](doubleq63.npz). The paired 95% interval was {low * 100:+.2f} to {high * 100:+.2f} points.",
                ]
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
    if (STORE / "balance/status.json").is_file():
        status = read("balance/status.json")
        data["balance"] = {
            k: status[k]
            for k in ("step", "active_seconds", "trials", "control_ticks", "updated")
        }
        if (STORE / "balance/evaluation.json").is_file():
            evaluation = read("balance/evaluation.json")
            data["balance_dev"] = evaluation
            files["balance_dev.json"] = (
                STORE / f"balance/dev_{evaluation['step']:06}.json"
            )
            if best := evaluation.get("best"):
                files["balance_best.json"] = (
                    STORE / f"balance/dev_{best['step']:06}.json"
                )
        for phase in ("replication", "final"):
            path = STORE / "balance" / (phase + ".json")
            if not path.is_file():
                continue
            report = read("balance/" + phase + ".json")
            data["balance_" + phase] = {
                k: report[k] for k in ("step", "summary") if k in report
            }
            files["balance_" + phase + ".json"] = path
            if phase == "replication":
                source = STORE / f"balance/dev_{report['step']:06}.json"
                if source.is_file():
                    files["balance_replication_source.json"] = source
                transfer = STORE / f"balance/transfer_{report['step']:06}.json"
                if transfer.is_file():
                    check = json.loads(transfer.read_text())
                    if (
                        check["weights"] != report["weights"]
                        or check["step"] != report["step"]
                    ):
                        raise ValueError("Mismatched transfer weights")
                    data["balance_transfer"] = {
                        k: check[k] for k in ("step", "summary")
                    }
                    files["balance_transfer.json"] = transfer
        if (
            STORE / "balance/ablation.json"
        ).is_file() and "balance_replication" in data:
            report = read("balance/ablation.json")
            if report["step"] != data["balance_replication"]["step"]:
                raise ValueError("Mismatched contact training duration")
            data["balance_ablation"] = {
                k: report[k] for k in ("step", "trials", "contact_minus_unloaded")
            }
            files["balance_ablation.json"] = STORE / "balance/ablation.json"
    if (STORE / "footwork.json").exists():
        data["footwork"] = read("footwork.json")
        files["paired413.npz"] = STORE / "paired/step_000413.npz"
        for panel in ("compare", "confirm", "panel", "replication"):
            filename = "step_" + panel + ".json"
            files[filename] = STORE / filename
        if (STORE / "timing/status.json").exists():
            status = read("timing/status.json")
            data["timing"] = {
                k: status[k]
                for k in ("step", "active_seconds", "bouts", "comparisons", "updated")
            }
        if (STORE / "timing/evaluation.json").exists():
            evaluation = read("timing/evaluation.json")
            data["timing_eval"] = evaluation
            best = evaluation["best_step"]
            if best:
                files["timing.npz"] = STORE / f"timing/step_{best:06}.npz"
        checks = STORE / "approach_check"
        if all((checks / name).is_file() for name in ("standard.json", "duels.json")):
            data["approach"] = {
                p: read(f"approach_check/{p}.json") for p in ("standard", "duels")
            }
            for step in (1300, 2300):
                files[f"timing{step}.npz"] = STORE / f"timing/step_{step:06}.npz"
            for panel in data["approach"].values():
                for name, row in panel["results"].items():
                    for rival in row.get("by_opponent", {}):
                        filename = f"{name}_vs_{rival}.json"
                        if not re.fullmatch(
                            r"(rule|timing2300)_vs_[a-z0-9_]+\.json", filename
                        ):
                            raise ValueError("Unexpected approach fixture name")
                        files[filename] = checks / filename
            files["check_doubleq63.json"] = STORE / "check_doubleq63.json"
        if (STORE / "followup/status.json").is_file():
            status = read("followup/status.json")
            data["followup"] = {
                k: status[k]
                for k in ("step", "active_seconds", "bouts", "comparisons", "updated")
            }
        if (STORE / "followup/evaluation.json").is_file():
            evaluation = read("followup/evaluation.json")
            data["followup_eval"] = evaluation
            if best_followup := evaluation["best_step"]:
                files["followup.npz"] = STORE / f"followup/step_{best_followup:06}.npz"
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
        if (STORE / "paired_starts.json").exists():
            data["new_starts"] = read("paired_starts.json")
            files["paired696.npz"] = STORE / "paired/step_000696.npz"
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
