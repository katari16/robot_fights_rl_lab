"""Reproduce the two matched bouts before rendering the footwork comparison."""

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from fighter.league import footwork as f
from fighter.league.replay import render

SEED = 362137
FIXTURE = Path(__file__).with_name("step_fixture.json")


def main():
    parent = f.exported(f.STORE / (f.PARENT + ".npz"))
    env = f.arena()
    expected = json.loads(FIXTURE.read_text())
    traces = []
    for plan in ("base", "wait8"):
        env.recording = []
        _, match = f.bout(
            env,
            parent,
            f.PARENT,
            parent,
            SEED,
            0,
            decide=f.DelayedStep(8) if plan == "wait8" else None,
        )
        if match != expected[plan] or len(env.recording) != match["ticks"]:
            raise ValueError(f"{plan} failed to reproduce the recorded result")
        print(plan, match, flush=True)
        traces.append(env.recording)
    render(
        env.world.model,
        traces,
        ["Paired selector", "Paired selector with a delayed step"],
        "paired update 413",
        SEED,
        f.STORE / "league-footwork.mp4",
        poster_frame=198,
        panel="Footwork",
    )


if __name__ == "__main__":
    main()
