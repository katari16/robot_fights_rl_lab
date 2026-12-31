"""Reproduce the exact scored bout for a frozen selector and skill library."""

import argparse
import json
from pathlib import Path

import numpy as np

from fighter.league.arena import bout
from fighter.league.replay import render
from fighter.league.rollouts import anchors
from fighter.specialists import STORE
from fighter.specialists.manage import read
from fighter.specialists.selector import (
    arena_with,
    configuration,
    load_actors,
    retimed_arena,
)


class ContactTrace(list):
    """Capture force readouts at the same simulation tick as each pose."""

    def __init__(self, world):
        super().__init__()
        self.world = world

    def append(self, pose):
        labels = []
        for color, strikes in zip(("Red", "Blue"), self.world.strikes, strict=True):
            impulse = sum(strike.forward for strike in strikes)
            peak = max((strike.peak for strike in strikes), default=0.0)
            labels.append(f"{color}   {impulse:.2f} N·s   /   {peak:.0f} N")
        super().append(
            (
                *pose,
                "Total forward impulse and highest peak       "
                + "       ".join(labels),
            )
        )


def replay(step, match, output, tempo=False, impact=False, mirror=False):
    label, build = configuration(tempo, impact, mirror)
    folder = STORE / label
    expected = read(folder / f"dev_{step:06}.json")["matches"][match]
    with np.load(folder / f"step_{step:06}.npz", allow_pickle=False) as archive:
        manifest = json.loads(str(archive["specialist_manifest"]))
        weights = tuple(archive[f"p{i}"] for i in range(6))
    if manifest != read(folder / "manifest.json"):
        raise ValueError("Incompatible checkpoint and selector manifest")
    if tempo or impact or mirror:
        if manifest != build():
            raise ValueError("Retimed reference set changed")
        env = retimed_arena(None if tempo else manifest["tempos"], mirror)
    else:
        env = arena_with(load_actors(manifest))
    env.recording = [] if tempo else ContactTrace(env.world)
    rival, side, seed = expected["rival"], expected["side"], expected["seed"]
    _, actual = bout(env, weights, rival, anchors()[rival], seed, side, 0.0, 15)
    if actual != expected or len(env.recording) != expected["ticks"]:
        raise ValueError("Bout diverged from the saved evaluation")
    print("Verified", actual, flush=True)
    red, blue = ("PPO", rival) if side == 0 else (rival, "PPO")
    title = f"Red   /   {red}       Blue   /   {blue}       Update {step}"
    render(
        env.world.model,
        [env.recording],
        [title],
        rival,
        seed,
        output,
        poster_frame=45
        if tempo
        else next(
            (
                round(30 * strike["first_s"])
                for strike in actual["delivered"]
                if strike["first_s"] is not None
            ),
            45,
        ),
        panel="GigaBrain mirror"
        if mirror
        else "GigaBrain impact"
        if impact
        else "GigaBrain timing"
        if tempo
        else "SuperMimic",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--match", type=int, default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tempo", action="store_true")
    group.add_argument("--impact", action="store_true")
    group.add_argument("--mirror", action="store_true")
    replay(**vars(p.parse_args()))
