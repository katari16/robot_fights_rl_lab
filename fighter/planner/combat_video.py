"""Render selected single-command trials from the verified 500 Hz screen."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as io
import numpy as np

from fighter.league.replay import render
from fighter.model import build_spec

from . import STORE
from .repertoire import COMMANDS, LIMB, NAMES, PLANS, admitted
from .spar_video import check_points


def samples(panel, commands):
    report = json.loads(panel.read_text())
    enabled = admitted(report)
    raw = panel.with_suffix(".npz")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != report["trace_sha256"]:
        raise ValueError("Unmatched admission trace")
    with np.load(raw, allow_pickle=False) as data:
        trace, action, side, seeds = [
            data[k] for k in ("trace", "action", "side", "seeds")
        ]
    frames = []
    for command in commands:
        name = COMMANDS[command]
        if command not in enabled or not any(k in LIMB for k in PLANS[command]):
            raise ValueError(f"No qualified strike for {name}")
        # Show one successful trial nearest the median impulse of successful starts.
        eligible = np.flatnonzero(
            (action == command) & (side == 0) & (trace[-1, :, 72] > 0)
        )
        if not len(eligible):
            eligible = np.flatnonzero(
                (action == command) & (side == 1) & (trace[-1, :, 75] > 0)
            )
        values = trace[-1, eligible, 73 + 3 * side[eligible]]
        world = eligible[np.argmin(abs(values - np.median(values)))]
        group = report["groups"][name]
        rows = trace[: group["frames"] + 18, world]
        score = rows[:, [72, 75]].astype(int)
        impulse = rows[:, [73, 76]]
        active = np.array(NAMES)[rows[:, 80:82].astype(int)]
        starts = rows[:, 78:80].astype(int)
        physical = np.array([LIMB.get(k, 0) for k in NAMES])[starts]
        check_points(score, impulse, physical, (2, 3, 4, 5, 6))
        seq = tuple(NAMES[i] for i in starts[:, side[world]] if i)
        if seq != PLANS[command] or not np.isfinite(rows).all():
            raise ValueError("Wrong movement or invalid poses")
        print(command, name, int(seeds[world]), world, score[-1], impulse[-1])
        for tick, row in enumerate(rows):
            text = (
                f"{command:02}    {name.replace('_', ' ').title()}      /      Trial {seeds[world]}      /      "
                f"Forward impulse   {impulse[tick, side[world]]:.2f} N·s"
            )
            frames.append((row[:72], score[tick], active[tick], text))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=STORE / "combat_check.json")
    parser.add_argument("--out", type=Path, default=STORE / "combat_skills.mp4")
    parser.add_argument(
        "--ids", nargs="+", type=int, default=[29, 18, 20, 17, 22, 16, 23, 19, 26]
    )
    args = parser.parse_args()
    frames = samples(args.panel, args.ids)
    output = args.out
    render(
        build_spec("boxing_agile").compile(),
        [frames],
        ["Unitree G1    /    Hooks, combinations and kicks"],
        "guard",
        None,
        output,
        poster_frame=10,
        panel="Isolated trials",
        footer="500 Hz physics    /    Replayed at real speed    /    Each command begins from guard",
    )
    with io.get_reader(str(output)) as reader:
        if reader.count_frames() != round(len(frames) * 0.6):
            raise ValueError("Truncated render")
    print(output, len(frames) / 50)


if __name__ == "__main__":
    main()
