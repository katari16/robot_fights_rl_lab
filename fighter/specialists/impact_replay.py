"""Reproduce matched strikes and show measured contact in real time."""

import argparse
from pathlib import Path

from fighter.league.replay import render
from fighter.specialists import STORE
from fighter.specialists.impact import OBJECTIVE, ImpactWorld, cases, trial
from fighter.specialists.manage import read


def replay(output, punch=False, both_land=False):
    if both_land and not punch:
        raise ValueError("Use --both-land with --punch")
    report = read(STORE / "opponent.json")
    if report["objective"] != OBJECTIVE:
        raise ValueError("Incompatible panel")
    world = ImpactWorld()
    traces = []
    example = 6 if punch and not both_land else 4
    case = cases()[example]
    skill = "right_punch" if punch else "right_kick"
    if punch:
        from fighter.specialists.mirror import mirrored

        alternate = read(STORE / "mirror.json")["candidates"]["1.30"]["opponent"]
        second = {"clip": mirrored(1.3)}
        titles = ["Right punch   /   Original", "Right punch   /   Mirrored"]
    else:
        alternate = report["skills"][skill]["1.00"]
        second = {"tempo": 1.0}
        titles = [
            "Right kick   /   Previous reference",
            "Right kick   /   Selected reference",
        ]
    for data, options in (
        (report["skills"][skill]["1.30"], {"tempo": 1.3}),
        (alternate, second),
    ):
        trace = []
        expected = data["matches"][example]
        actual = trial(world, skill, case, trace=trace, **options)
        if expected != actual:
            raise ValueError("Strike did not reproduce the measured contact")
        print("Verified", actual, flush=True)
        traces.append(trace)
    render(
        world.model,
        traces,
        titles,
        case[2],
        case[0],
        output,
        poster_frame=36 if both_land else 31 if punch else 70,
        panel="G1 contact",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--punch", action="store_true")
    p.add_argument(
        "--both-land",
        action="store_true",
        help="Compare punches against a holding opponent",
    )
    replay(**vars(p.parse_args()))
