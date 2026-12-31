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
    load_actors,
    retimed_arena,
    tempo_manifest,
)


def replay(step, match, output, tempo=False):
    folder = STORE / ("tempo_selector" if tempo else "selector")
    expected = read(folder / f"dev_{step:06}.json")["matches"][match]
    with np.load(folder / f"step_{step:06}.npz", allow_pickle=False) as archive:
        manifest = json.loads(str(archive["specialist_manifest"]))
        weights = tuple(archive[f"p{i}"] for i in range(6))
    if manifest != read(folder / "manifest.json"):
        raise ValueError("Incompatible checkpoint and selector manifest")
    if tempo:
        if manifest != tempo_manifest():
            raise ValueError("Retimed reference set changed")
        env = retimed_arena()
    else:
        env = arena_with(load_actors(manifest))
    env.recording = []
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
        panel="GigaBrain timing" if tempo else "SuperMimic",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--match", type=int, default=4)
    p.add_argument("--tempo", action="store_true")
    replay(**vars(p.parse_args()))
