"""Produce a local HTML diary from immutable evaluation records and training logs."""

import argparse
import hashlib
import html
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import ACTIONS, STORE


def rollouts(run):
    p = run / "progress.jsonl"
    if not p.exists():
        return []
    # Training appends a newline only after constructing a complete record.
    return [
        json.loads(row)
        for row in p.read_text().splitlines(keepends=True)
        if row.endswith("\n") and row.strip()
    ]


def chart(series, label, unit=""):
    x = np.asarray(series, float)
    if not len(x):
        return ""
    lo = min(0, float(x.min()))
    hi = max(1e-8, float(x.max()))
    coords = " ".join(
        f"{12 + 456 * i / max(1, len(x) - 1):.2f},{112 - 96 * (z - lo) / (hi - lo):.2f}"
        for i, z in enumerate(x)
    )
    return f"""<article><h3>{label}</h3><b>{x[-1]:,.4g} {unit}</b>
    <svg viewBox="0 0 480 130" role="img" aria-label="{label} by update">
    <path d="M12 16H468 M12 64H468 M12 112H468" fill="none" stroke="#30434d"/>
    <polyline stroke="#38dec2" stroke-width="3" points="{coords}" fill="none"/>
    </svg><small>Update 1 to {len(x)} · axis {lo:,.4g} to {hi:,.4g}</small></article>"""


def frozen(result):
    policy = result["controls"]["greedy"]
    label, strongest = max(
        ((k, v) for k, v in result["controls"].items() if k != "greedy"),
        key=lambda item: (item[1]["wins"] + 0.5 * item[1]["draws"]) / item[1]["n"],
    )
    gap = result["paired"][label]
    bounds = gap["interval95"]
    interval = (
        ""
        if bounds is None
        else f" with a 95% seed bootstrap interval from {bounds[0]:+.1%} to {bounds[1]:+.1%}"
    )
    fractions = np.asarray(result["actions"][1:])
    n = fractions.sum()
    starts = (
        ", ".join(
            f"{ACTIONS[i + 1].replace('_', ' ')} {fractions[i] / n:.1%}"
            for i in np.argsort(-fractions)
            if fractions[i]
        )
        or "none"
    )
    return (
        f"<p>The greedy policy won {policy['wins'] / policy['n']:.1%} of windows. "
        f"The strongest fixed strategy was {label} with {strongest['wins']} wins. "
        f"The paired match score difference was {gap['match_score_delta']:+.1%}{interval}. "
        "A draw counts as half a win. The comparison uses the same opponents on both starting sides.</p>"
        f"<p>Started commands included {starts}. Entropy was {result['entropy']:.2f} nats. "
        f"Mean distance was {policy['mean_distance']:.2f} m. "
        f"The policy spent {policy['movement_fraction']:.1%} of live ticks in a movement skill.</p>"
    )


def videos(store=STORE):
    """Render the preselected first matchup only when its saved results match."""
    import imageio.v2 as io

    from fighter.render import render as movie

    for run in ("baseline", "short", "rate", "punches", "footwork"):
        for path in sorted((store / ("dev_" + run)).glob("step_*.json")):
            output = store / f"{run}_{path.stem}.mp4"
            if output.exists():
                continue
            result = json.loads(path.read_text())
            source = store / run / (path.stem + ".npz")
            if hashlib.sha256(source.read_bytes()).hexdigest() != result["sha256"]:
                raise ValueError(f"Unmatched checkpoint for {path.name}")
            replay = path.with_name(path.stem + "_replay.npz")
            with (
                np.load(path.with_suffix(".npz"), allow_pickle=False) as panel,
                np.load(replay, allow_pickle=False) as raw,
            ):
                if (
                    panel["side"][0] != 0
                    or panel["rival"][0] != 0
                    or raw["qpos"].shape != (result["ticks"], 72)
                    or not np.isfinite(raw["qpos"]).all()
                    or not np.array_equal(raw["score"][-1], panel["rows"][0, 1:3])
                ):
                    raise ValueError("First matchup and replay disagree")
                frames = round(30 * result["ticks"] / raw["fps"][0])
            with tempfile.TemporaryDirectory(dir=store) as tmp:
                target = Path(tmp) / output.name
                movie([replay], target)
                with io.get_reader(str(target)) as reader:
                    if reader.count_frames() != frames:
                        raise ValueError(
                            "Video length differs from the measured replay"
                        )
                target.replace(output)


def skill_results(store, output):
    path = store / "skill_loop/review.json"
    if not path.exists():
        return ""
    recent = json.loads(path.read_text())["recent"]
    if not recent:
        return ""
    lines = [
        "<h2>Skill experiments</h2><p>Each row compares the current reference with a candidate on 192 fresh exchanges. Half use each starting side. The opponent holds, guards, jabs or hooks. Impulse includes misses. A joint flag counts the exchange once if either robot crosses the tolerance.</p>",
        "<div><table><tr><th>Cycle</th><th>Skill</th><th>Hits</th><th>Hits received</th><th>Impulse given, N·s</th><th>Flags</th><th>Decision</th></tr>",
    ]
    for row in reversed(recent):
        name = html.escape(row["skill"].replace("_", " "))
        lines.append(f"<tr><td>{row['number']}</td><td>{name}</td>")
        if "rows" not in row:
            lines.append('<td colspan="5">Worker error</td></tr>')
            continue
        old, new = row["rows"][-2:]
        for k in ("hits", "received", "forward_ns", "flags"):
            fmt = ".2f" if k == "forward_ns" else "d"
            lines.append(f"<td>{old[k]:{fmt}} → {new[k]:{fmt}}</td>")
        decision = (
            "Trained separately"
            if row["accepted"]
            else "Rejected at " + row["decision"]
        )
        lines.append(f"<td>{html.escape(decision)}</td></tr>")
    lines.append(
        "</table></div><p>After confirmation all 33 commands must qualify. The changed strike must also preserve the number of hits in each combination. A separate self play run tests qualifying candidates against fixed opponents.</p>"
    )
    for row in reversed(recent):
        if "match_score" in row:
            score = row["match_score"]
            lines.append(
                f"<p>Cycle {row['number']} scored {score['greedy']:.1%} with the most likely commands and {score['sample']:.1%} with sampling.</p>"
            )
            src = f"{row['number']:06d}/sample.mp4"
            if (output.parent / src).is_file():
                lines.append(
                    f'<video controls muted playsinline preload="metadata" src="{src}"></video>'
                )
    return "".join(lines)


def combat_results(store, output):
    screen = store / "combat_check.json"
    if not screen.is_file():
        return ""
    data = json.loads(screen.read_text())
    enabled = [v for v in data["groups"].values() if v["accepted"]]
    parts = [
        f"<h2>G1 hooks and kicks</h2><p>{len(enabled)} of 33 commands qualified in two robot trials. Each move must finish and both robots must recover. A point requires at least 1 N·s of signed forward impulse in 100 ms.</p>"
    ]
    for stem, description in (
        (
            "combat33_revised_mixed_16",
            "Revised motions at update 16. Red scores with a front kick, a side kick, an uppercut and two hooks. This selected fight ended 5 to 3. Neither robot crossed the joint tolerance in this round.",
        ),
        (
            "combat33_impact_mixed_32",
            "At update 32 the policy trained with impulse credit attempts a leg strike from each seat. Blue won this selected round 5 to 2. The greedy policy used no kicks in 16 mirror rounds.",
        ),
        (
            "skill_loop/000004/mixed_32",
            "Cycle 4 at update 32. The selected fight ended 3 to 3. Red tried two leg strikes. The greedy policy repeated the right hook and scored 56.3% against fixed opponents.",
        ),
        (
            "skill_loop/000004/sample",
            "Cycle 4 at update 32. This is the median sampled fight by total points. Red won 2 to 1.",
        ),
        (
            "skill_loop/000004/mixed_16",
            "Cycle 4 at update 16. Both G1s use the new left hook policy in a selected 3 to 3 round. Its most likely commands still favored the right hook.",
        ),
        (
            "left_hook_4",
            "Cycle 4. A longer reach improved the left hook on fresh starts. The full command screen admitted all 33 moves. These are selected trials from guard.",
        ),
        (
            "right_hook_2",
            "Cycle 2. Selected trials start from guard. The right hook improved in exchanges but lost hits in combinations, so it was rejected.",
        ),
        (
            "combat33_revised_4",
            "Revised motions at update 4. Both G1s use the same policy. Red opens with a side kick. Blue tries a front kick at eight seconds. This is the median sampled round by total points.",
        ),
        (
            "combat33_mixed_32",
            "Original run at update 32. Red opens with alternating hooks. Blue throws a right side kick at 7.8 seconds. This selected round ended 3 to 3. Blue’s ankle crossed the joint tolerance.",
        ),
        (
            "combat33_greedy_32",
            "Update 32. Each robot picks its most likely legal action. This is the median round by total points. Red won 3 to 2.",
        ),
        (
            "combat_revised",
            "Revised motions. A wider right hook, shorter uppercuts and a left kick with an adjusted support leg. Each cut resets the G1s to guard.",
        ),
    ):
        if (output.parent / (stem + ".mp4")).is_file() and (
            output.parent / (stem + ".jpg")
        ).is_file():
            parts.append(
                f'<video controls muted playsinline preload="metadata" poster="{stem}.jpg" src="{stem}.mp4"></video><p>{description}</p>'
            )
    pairs = store / "paired_hooks.json"
    if pairs.is_file():
        report = json.loads(pairs.read_text())
        groups = report["groups"]
        parts.append(
            f"<h3>Impact from guard</h3><p>Each motion ran on {report['trials_per_motion']} matched starts. Misses count as zero. Waist travel is measured on the simulated robot.</p><div><table><tr><th>Move</th><th>Clean hits</th><th>Impulse</th><th>Mean peak</th><th>Waist travel</th></tr>"
        )
        for name, g in groups.items():
            parts.append(
                f"<tr><td>{html.escape(name.replace('_', ' ').title())}</td><td>{g['hits']}</td><td>{g['impulse_ns']:.2f} N·s</td><td>{g['mean_peak_n']:.0f} N</td><td>{np.degrees(g['waist_rad']):.1f}°</td></tr>"
            )
        parts.append(
            "</table></div><p>The left hook has a clear impulse advantage. The right hook reaches a higher peak, with a smaller and less certain change in impulse.</p>"
        )
    for run, title in (
        ("combat33", "Standard starts"),
        ("combat33_close", "Close starts in one quarter of arenas"),
        ("combat33_revised", "Revised motions with standard starts"),
        ("combat33_impact", "Revised motions with impulse credit during training"),
    ):
        rows = rollouts(store / run)
        if not rows:
            continue
        counts = np.array([r["choices"] for r in rows]).sum(0)
        elapsed = sum(row["wall_s"] for row in rows)
        parts.append(
            f"<h3>{title}</h3><p>Update {rows[-1]['epoch']} · {rows[-1]['steps']:,} player transitions in {elapsed / 60:.1f} minutes · {rows[-1]['steps'] / elapsed:,.0f} per second · {counts[16:19].sum():,} kicks · {counts[19]:,} knees · {counts[20:32].sum():,} boxing commands. One combination is one command.</p>"
        )
        measurements = sorted((store / ("dev_" + run)).glob("step_*.json"))
        if not measurements:
            continue
        parts.append(
            "<p>Each row covers 16 same policy bouts and a separate set of bouts against fixed strategies. The original run used three punching opponents at update 4. The main panel also includes the right side kick. A draw counts half. Joint flags count robots that reached 0.02 rad beyond a limit in mirror bouts, once per robot per round.</p><div><table><tr><th>Update</th><th>Selection</th><th>Hooks</th><th>Leg strikes</th><th>Both repeat</th><th>Joint flags</th><th>Wins / losses / draws</th><th>Match score</th><th>Best fixed</th></tr>"
        )
        for path in measurements:
            panel = json.loads(path.read_text())
            if panel["panel"] not in ("combat_dev_v1", "combat_dev_v2"):
                raise ValueError("Mixed evaluation panels")
            best = max(
                v["match_score"]
                for k, v in panel["controls"].items()
                if k not in ("sample", "greedy")
            )
            for key in ("sample", "greedy"):
                m = panel["mirrors"][key]
                c = panel["controls"][key]
                parts.append(
                    f"<tr><td>{int(path.stem[5:])}</td><td>{key}</td><td>{m['hook_starts']}</td><td>{m['leg_starts']}</td><td>{m['both_repeat']} / {m['bouts']}</td><td>{sum(m['joint_excursion_over_tolerance'])}</td><td>{c['wins']} / {c['losses']} / {c['draws']}</td><td>{c['match_score']:.1%}</td><td>{best:.1%}</td></tr>"
                )
        parts.append("</table></div>")
        if run == "combat33" and (store / "dev_combat33/step_000032.json").is_file():
            parts.append(
                "<p>By update 32 the most likely choice shifted from a right hook to a left hook followed by a right jab. This won more bouts against fixed strategies, but left kicks unused. The sampled policy used its legs and crossed the joint tolerance in eight of 16 rounds. Five first crossings came during uppercuts and three during kicks.</p>"
            )
        if (
            run == "combat33_close"
            and (store / "dev_combat33_close/step_000032.json").is_file()
        ):
            parts.append(
                "<p>Closer openings encouraged knee attempts. At update 32 the most likely commands still favored a repeated right hook. Standard starts gave a higher match score, so we kept them for the next run.</p>"
            )
        if run == "combat33_revised" and (store / "uppercut_confirm_9.json").is_file():
            pair = json.loads((store / "uppercut_confirm_9.json").read_text())["groups"]
            parts.append(
                f"<p>We shortened uppercuts after measuring wrist excursions against incoming hooks. In {pair['9']['n']} new tests per motion, joint flags fell from {pair['base']['joint_flags']} to {pair['9']['joint_flags']}. Clean hits fell from {pair['base']['clean']} to {pair['9']['clean']}. This run also changes the right hook and left side kick.</p>"
            )
        if (
            run == "combat33_impact"
            and (store / "dev_combat33_impact/step_000032.json").is_file()
        ):
            parts.append(
                "<p>Impulse credit raised the revised greedy match score from 57.8% to 68.0%. The original still led at 78.1%. Mean impulse given fell from 8.08 to 7.15 N·s per bout while impulse received fell from 7.80 to 6.17 N·s. We retained the original benchmark.</p>"
            )
        for suffix, description in (
            (
                "mixed_4" if run == "combat33_revised" else "mixed",
                "Selected exchange at update 4",
            ),
            (
                "mixed_32" if run == "combat33_close" else "32",
                "Selected exchange at update 32"
                if run == "combat33_close"
                else "Median sampled round at update 32",
            ),
            ("mixed_16", "Selected exchange at update 16"),
        ):
            if run == "combat33_revised" and suffix == "mixed_16":
                continue
            stem = f"{run}_{suffix}"
            if (output.parent / (stem + ".mp4")).is_file() and (
                output.parent / (stem + ".jpg")
            ).is_file():
                parts.append(
                    f'<p>{description}</p><video controls muted playsinline preload="metadata" poster="{stem}.jpg" src="{stem}.mp4"></video>'
                )
    return "".join(parts)


def boxing_results(store, output):
    """Report each referee separately. A mirrored outcome is an activity check."""
    panels = []
    videos = []
    for key, title in (
        ("selfplay", "Legal touch"),
        ("selfplay_clean", "Forward impulse"),
        ("selfplay_fitted", "Refitted right jab"),
        ("selfplay_entry", "First approach"),
    ):
        rows = rollouts(store / key)
        if not rows:
            continue
        training = [
            sum(int(r["outcome"][label]) for r in rows)
            for label in ("wins", "losses", "draws", "own_losses", "other_losses")
        ]
        rounds = sum(training[:3])
        panels.append(
            f"<h3>{title}</h3><p>Update {rows[-1]['epoch']} · {rows[-1]['steps']:,} player transitions · {rounds:,} training rounds · {training[2]:,} draws · {sum(training[3:]):,} falls or exits</p>"
        )
        measurements = sorted((store / ("dev_" + key)).glob("step_*.json"))
        if not measurements:
            continue
        panels.append(
            "<div><table><tr><th>Update</th><th>Choices</th><th>Both repeat</th><th>Punches per bout</th><th>Wins / losses / draws</th><th>Match score</th><th>Best fixed</th></tr>"
        )
        for path in measurements:
            panel = json.loads(path.read_text())
            if panel["panel"] != "boxing_dev_v1":
                raise ValueError("Mixed evaluation panels")
            step = int(path.stem[5:])
            fixed = max(
                panel["controls"][hand]["match_score"]
                for hand in ("left", "right", "double")
            )
            stem = f"{key}_{step}"
            video = output.parent / (stem + ".mp4")
            if video.is_file() and video.with_suffix(".jpg").is_file():
                videos.append((title, step, stem, panel["examples"]["sample"]))
            for mode, label in (("sample", "Sampled"), ("greedy", "Greedy")):
                mirror = panel["mirrors"][mode]
                rival = panel["controls"][mode]
                panels.append(
                    f"<tr><td>{step}</td><td>{label}</td><td>{mirror['both_repeat']} / {mirror['bouts']}</td>"
                    f"<td>{sum(mirror['attempts']):.2f}</td><td>{rival['wins']} / {rival['losses']} / {rival['draws']}</td>"
                    f"<td>{rival['match_score']:.1%}</td><td>{fixed:.1%}</td></tr>"
                )
        panels.append("</table></div>")
    if not panels:
        return ""
    intro = [
        "<h2>Shared policy boxing</h2><p>One recurrent policy learns from both G1s. Each robot has its own view, memory and action sample. A left or right jab returns to guard. A combination commits to both hands. The match result and point difference drive learning.</p>"
    ]
    if videos:
        title, step, stem, ex = next(
            (v for v in videos if v[2] == "selfplay_clean_16"), videos[-1]
        )
        punches = [a + b for a, b in zip(ex["left"], ex["right"], strict=True)]
        intro.append(
            f'<video controls muted playsinline preload="metadata" poster="{stem}.jpg" src="{stem}.mp4"></video>'
            f"<p>{title} · Update {step} · {ex['ticks'] / 50:g} seconds at real speed. Red threw {punches[0]} punches and blue threw {punches[1]}. Final score {ex['score'][0]} to {ex['score'][1]}. This sampled bout is closest to the median total score for its checkpoint.</p>"
        )
        links = [
            f'<a href="{name}.mp4">{label}, update {i}</a>'
            for label, i, name, _ in videos
            if name != stem
        ]
        if links:
            intro.append(
                "<p>Other rounds &nbsp; " + " &nbsp; · &nbsp; ".join(links) + "</p>"
            )
    intro.append(
        "<p>The first rule credited a touch even when the net forward impulse was negative. The second requires at least 1 N·s over 100 ms. Scores across the two rules measure different things.</p>"
        "<p>In self play, both repeat when each robot starts at least two punches. Punches per bout counts both robots. Wins, losses and draws come from 48 separate bouts against three fixed opponents. Draws count half. Eight seeds are too few to establish a small advantage.</p>"
    )
    fit = output.parent / "guard_fit.json"
    if not fit.is_file():
        fit = store / "guard_fit/paired.json"
    if fit.is_file():
        result = json.loads(fit.read_text())
        base, tuned = result["groups"]
        low, high = result["interval95"]["impulse_ns"]
        panels.append(
            f"<h3>Right jab from guard</h3><p>Across {base['n']} paired starts, the new correction landed {tuned['hits']} clean punches. The original landed {base['hits']}. "
            f"Mean signed impulse changed from {base['impulse_ns']:.2f} to {tuned['impulse_ns']:.2f} N·s. "
            f"The 95% interval for the change spans {low:+.2f} to {high:+.2f} N·s. The evidence supports improved accuracy. An increase in impulse remains uncertain.</p>"
        )
    return "".join(intro + panels)


def render(store=STORE, output=None):
    output = output or store / "index.html"
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>G1 physical training</title><style>
    body{background:#101820;color:#e3edf4;font:16px/1.5 system-ui;margin:auto;max-width:1060px;padding:4vw}
    h1,h2,h3{line-height:1.2;font-weight:580}h1{font-size:clamp(30px,5vw,54px);letter-spacing:-.04em}h2{margin-top:42px}
    small,p{color:#b4c6cf}a,b{color:#58e1cb}p{max-width:78ch}video{width:100%;border-radius:8px}
    section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:15px}
    article{padding:18px;border:1px solid #344851;border-radius:8px;background:#15222b}article h3{margin:0 0 6px;font-size:15px}
    svg{width:100%}b{font-size:23px;font-variant-numeric:tabular-nums}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
    td,th{text-align:right;border-bottom:1px solid #344851;padding:9px}td:first-child,th:first-child{text-align:left}
    div{overflow-x:auto}meter{width:55%;accent-color:#58e1cb}td{white-space:nowrap}strong{color:#fbcc83}
    </style><main><small>RSL &nbsp; / &nbsp; Unitree G1 &nbsp; / &nbsp; 1 January 2027</small><h1>G1 physical training</h1>
    <p>Can a recurrent policy beat repeated strikes? Both G1s use frozen GigaBrain control in the same MuJoCo Warp arena. Native PufferLib 5 selects commands at 50 Hz. Each decision advances ten physics steps.</p>"""
    ]
    parts.append(skill_results(store, output))
    parts.append(combat_results(store, output))
    parts.append(boxing_results(store, output))
    if (output.parent / "random.mp4").exists():
        parts.append(
            '<h2>Initial scripted benchmark</h2><video controls muted playsinline preload="metadata" src="random.mp4"></video><p>Arena zero during the first rollout. The untrained policy samples actions. Neither G1 scores in these 10.24 seconds.</p>'
        )
    if (store / "mirrored/right_punch/paired.json").exists():
        parts.append(
            "<h2>SuperMimic contact trials</h2><p>Each punch was tested on 96 fresh starts per version. The G1s started 0.55, 0.60 or 0.65 m apart, with the defender standing or guarding. Both used the same motor limits. Misses count as zero. Each clip shows the first neutral start at 0.60 m.</p>"
        )
        for name, run in (("left_punch", "fit"), ("right_punch", "mirrored")):
            result = json.loads((store / run / name / "paired.json").read_text())
            a, b = result["groups"]
            parts.append(
                f"<h3>{name.replace('_', ' ').capitalize()}</h3><p>Mean peak force changed from {a['mean_peak_n']:.1f} to {b['mean_peak_n']:.1f} N. Mean forward impulse changed from {a['mean_forward_ns']:.2f} to {b['mean_forward_ns']:.2f} N·s. Hits changed from {a['hits']} to {b['hits']} and {b['passed']} of {b['n']} trials passed the physical screen.</p>"
            )
            if (output.parent / (name + ".mp4")).exists():
                parts.append(
                    f'<video controls muted playsinline preload="metadata" src="{name}.mp4"></video>'
                )
        parts.append(
            "<p>The original right specialist increased peak force, but its impulse gain was inconclusive. Reflecting the left actor and fitting a separate right adapter improved both measures. The kick failed the joint limit screen on several starts and remains experimental.</p>"
        )
    if (store / "approach_repeat.json").exists():
        data = json.loads((store / "approach_repeat.json").read_text())
        parts.append(
            "<h2>Distance before a punch</h2><p>Both G1s start 0.65 m apart. Red waits or takes a short step, then punches as Blue guards. Fresh motor delays and both starting sides. A full step at this distance exceeded joint tolerances.</p>"
        )
        parts.append(
            "<div><table><tr><th>Entry</th><th>Punch</th><th>Hits</th><th>Passed</th><th>Peak</th><th>Impulse</th></tr>"
        )
        for g in data["groups"]:
            if g["gap_m"] != 0.65:
                continue
            entry = "Wait" if g["entry"] == "hold" else "Short step"
            hand = g["hand"].split("_")[0].capitalize()
            parts.append(
                f"<tr><td>{entry}</td><td>{hand}</td><td>{g['hit']} / {g['n']}</td><td>{g['passed']} / {g['n']}</td><td>{g['peak_n']:.1f} N</td><td>{g['forward_ns']:.2f} N·s</td></tr>"
            )
        parts.append("</table></div>")
        if (output.parent / "approach_repeat.mp4").exists():
            parts.append(
                '<video controls muted playsinline preload="metadata" src="approach_repeat.mp4"></video>'
            )
    if (store / "dev_baseline/step_000016.json").exists():
        parts.append(
            "<h2>First result</h2>"
            + frozen(json.loads((store / "dev_baseline/step_000016.json").read_text()))
        )
        parts.append(
            "<p>Fixed controls varied slightly between repeated GPU simulations with identical commands. Use the controls measured in the same run for each comparison. Small differences between runs are inconclusive.</p>"
        )
    for key, title, hypothesis in (
        (
            "baseline",
            "Physical baseline",
            "Test 120 second rounds against the approach script. The first five updates showed fewer contacts as the robots drifted apart. The next run changes the round length alone.",
        ),
        (
            "short",
            "Short rounds",
            "Test whether more frequent returns to the starting distance give the agent more chances to learn. Keep training steps, opponent, physics and rewards fixed.",
        ),
        (
            "rate",
            "Learning rate",
            "The original greedy policy started no attacks. Test whether a starting rate of 0.003 changes its choices in the same 120 second rounds. Keep the cosine schedule and reward fixed.",
        ),
        (
            "punches",
            "SuperMimic punches",
            "Keep the 0.003 rate and 120 second clock. Give both G1s the two verified SuperMimic adapters. Compare against the learning rate run and fixed controls.",
        ),
        (
            "footwork",
            "Step length by range",
            "Keep both punch adapters. Shorten the forward reference at 0.64 to 0.80 m and disable forward below 0.64 m. Compare against the punch run.",
        ),
    ):
        rows = rollouts(store / key)
        if not rows:
            continue
        elapsed = sum(r["wall_s"] for r in rows)
        steps = rows[-1]["steps"]
        parts.append(
            f"<h2>{title}</h2><p>{hypothesis}</p><p>{len(rows)} updates · {steps:,} transitions · {elapsed:.1f} measured seconds · {steps / elapsed:,.0f} transitions/s. GPU usage includes other jobs.</p><section>"
        )
        outcome = [
            sum(r["outcome"][k] for r in rows) for k in ("wins", "losses", "draws")
        ]
        parts.append(
            f"<article><h3>Completed training rounds</h3><b>{int(outcome[0])} / {int(outcome[1])} / {int(outcome[2])}</b><p>Wins, losses and draws with changing weights. Use the paired tests below to assess a frozen policy.</p></article>"
        )
        for name, label, unit in (
            ("learner_sps", "Learner throughput", "steps/s"),
            ("gpu_busy_pct", "GPU utilization", "%"),
            ("choice_entropy", "Started command entropy", "nats"),
            ("value", "Value loss", ""),
            ("update_s", "PPO time", "s"),
            ("rollout_s", "Rollout time", "s"),
            ("gpu_used_mib", "GPU memory", "MiB"),
            ("host_core_pct", "Host CPU", "% of one core"),
        ):
            parts.append(chart([r[name] for r in rows], label, unit))
        parts.append(chart([r["points"][0] for r in rows], "Learner contacts"))
        parts.append(chart([r["points"][1] for r in rows], "Opponent contacts"))
        parts.append(
            "</section><h3>Commands started during training</h3><div><table><tr><th>Command</th><th>Starts</th><th>Share</th></tr>"
        )
        counts = np.sum([r["choices"] for r in rows], 0)
        for i in np.argsort(-counts):
            if i == 0 or not counts[i]:
                continue
            f = counts[i] / counts[1:].sum()
            parts.append(
                f'<tr><td>{ACTIONS[i].replace("_", " ")}</td><td>{counts[i]:,}</td><td><meter value="{f}"></meter> {f:.1%}</td></tr>'
            )
        parts.append(
            f"</table></div><p>Continue accounted for {counts[0] / counts.sum():.2%} of ticks. This includes locked execution and recovery.</p>"
        )
        for p in sorted((store / ("dev_" + key)).glob("step_*.json")):
            result = json.loads(p.read_text())
            parts.append(
                f"<h3>Frozen policy at update {int(p.stem.split('_')[1])}</h3><p>Paired development windows of {result['ticks'] / 50:.2f} seconds. Each strategy faces the same four opponents from both sides. The final panel stays sealed.</p>"
            )
            for label, group in (
                ("Strategy", "controls"),
                ("Greedy policy against", "by_rival"),
            ):
                parts.append(
                    f"<div><table><tr><th>{label}</th><th>W / L / D</th><th>Points Δ</th><th>Attempts</th><th>Impulse out / in (N·s)</th></tr>"
                )
                for name, row in result[group].items():
                    parts.append(
                        f"<tr><td>{html.escape(name)}</td><td>{row['wins']} / {row['losses']} / {row['draws']}</td><td>{row['mean_score_diff']:+.2f}</td><td>{row['attempts']}</td><td>{row['delivered_ns']:.2f} / {row['received_ns']:.2f}</td></tr>"
                    )
                parts.append("</table></div>")
            parts.append(frozen(result))
            if result["controls"]["greedy"]["attempts"] == 0:
                parts.append(
                    "<p><strong>No strike attempts. Do not promote this checkpoint.</strong></p>"
                )
            clip = f"{key}_{p.stem}.mp4"
            if (output.parent / clip).exists():
                parts.append(
                    f'<video controls muted playsinline preload="metadata" src="{clip}"></video><p>First development start. Red is the greedy policy. Blue runs the approach script. Both use the same camera and start across checkpoints.</p>'
                )
    check = store / "contact_check.json"
    if check.exists():
        records = json.loads(check.read_text())["first_contact"]
        error = max(item["max_error_n"] for item in records)
        parts.append(
            f"<h2>Contact verification</h2><p>MuJoCo decoded the same {len(records)} first contacts on the CPU. The largest difference from the CUDA scorer on a single force component was {error:.6f} N. This checks force extraction from the same solver state. It does not compare the trajectories of two solvers.</p>"
        )
    timing = store / "timing_128.json"
    if timing.exists():
        t = json.loads(timing.read_text())["mean_ms_per_call"]
        parts.append(
            f"<h2>GPU timing</h2><p>Separate 128 arena probe on a shared device. Ten captured physics steps took {10 * t['physics_graph']:.1f} ms, batched GigaBrain {t['tracker']:.2f} ms and the tactical policy {t['policy']:.2f} ms. The main cost was physics.</p>"
        )
    parts.append(
        "<h2>Physical motion screen</h2><p>12 starts per motion at 500 Hz. Both sides and varied motor delays. Each strike faced an actively controlled stationary G1. The 200 Hz comparison used the same conditions.</p>"
    )
    parts.append(
        "<div><table><tr><th>Motion</th><th>Passed</th><th>Hits</th><th>Mean N·s</th><th>Peak N</th><th>Limit excursion (rad)</th></tr>"
    )
    for key, v in json.loads((store / "validation_500.json").read_text())[
        "skills"
    ].items():
        parts.append(
            f"<tr><td>{html.escape(key.replace('_', ' '))}</td><td>{v['passed']} / {v['n']}</td><td>{v['hits']}</td><td>{v['mean_forward_ns']:.2f}</td><td>{v['peak_n']:.1f}</td><td>{v['max_violation_rad']:.4f}</td></tr>"
        )
    parts.append(
        "</table></div><p>The 500 Hz motion screen allowed up to 0.02 rad of soft constraint excursion. The forward and rightward steps exceeded the nominal angle limit. At 200 Hz one kick also exceeded the screening tolerance. These results apply to simulation only.</p>"
    )
    scale = []
    for n in (16, 32, 64, 128, 256, 512, 1024):
        rows = rollouts(store / f"scale_{n}")
        if len(rows) >= 3:
            scale.append((n, 2 * n * 512 / sum(r["wall_s"] for r in rows[1:3])))
    if scale:
        parts.append(
            "<h2>Throughput after warmup</h2><div><table><tr><th>Arenas</th><th>Learner transitions per second</th></tr>"
        )
        for n, sps in scale:
            parts.append(f"<tr><td>{n}</td><td>{sps:,.0f}</td></tr>")
        parts.append("</table></div>")
    parts.append("</main></html>")
    tmp = output.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_text("\n".join(parts))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--videos",
        action="store_true",
        help="Render verified development replays locally",
    )
    parser.add_argument("--watch-until", type=int, default=0)
    args = parser.parse_args()
    while True:
        if args.videos:
            try:
                videos()
            except Exception:
                if not args.watch_until:
                    raise
                import traceback

                traceback.print_exc()
        render(output=args.output)
        if time.time() >= args.watch_until or (STORE / "STOP").exists():
            break
        time.sleep(60)
