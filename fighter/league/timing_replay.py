"""Reproduce the two recorded bouts before rendering the timing comparison."""

import argparse
import json
from pathlib import Path

from fighter.league import approach_check as check
from fighter.league.replay import render


def main(self_play=False):
    fixture = json.loads(Path(__file__).with_name("timing_fixture.json").read_text())
    check.setup()
    if self_play:
        from fighter.league.spectate import FIRST

        check._env.recording = []
        record = check.simulate(("timing2300", "timing2300", None, FIRST, 0))
        if record != fixture["mirror"] or len(check._env.recording) != record["ticks"]:
            raise ValueError("Self play did not reproduce the measured bout")
        return render(
            check._env.world.model,
            [check._env.recording],
            ["G1 self play   /   Timing 2300"],
            "timing2300",
            FIRST,
            check.STORE / "league-selfplay.mp4",
            poster_frame=175,
            panel="Self play",
        )
    traces = []
    seed = fixture["rule"]["seed"]
    for name in ("rule", "timing2300"):
        check._env.recording = []
        record = check.simulate((name, "rule", None, seed, 0))
        if record != fixture[name] or len(check._env.recording) != record["ticks"]:
            raise ValueError(f"{name} did not reproduce the measured bout")
        traces.append(check._env.recording)
        print(name, record["points"], record["against"], flush=True)
    render(
        check._env.world.model,
        traces,
        ["Fixed delay", "Learned timing 2300"],
        "fixed delay",
        seed,
        check.STORE / "league-timing.mp4",
        poster_frame=245,
        panel="Footwork",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-play", action="store_true")
    main(parser.parse_args().self_play)
