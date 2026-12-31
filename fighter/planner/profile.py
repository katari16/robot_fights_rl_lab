"""Instrument real steps with device events. Run separately from throughput tests."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch

import torch
import warp as wp
from mujoco_warp._src import collision_driver, constraint, solver

from fighter.specialists.train import atomic_json

from . import STORE
from .arena import Arena, gpu
from .puffer5 import Trainer
from .task import Match
from .train import initial, permitted


class Events:
    def __init__(self):
        self.samples = defaultdict(list)

    def call(self, name, fn, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn(*args, **kwargs)
        end.record()
        self.samples[name].append((start, end))
        return value

    def summary(self):
        torch.cuda.synchronize()
        return {
            key: sum(start.elapsed_time(end) for start, end in values) / len(values)
            for key, values in self.samples.items()
        }


def profile(n):
    t = Trainer(n, 128)
    a = Arena(n)
    m = Match(a, permitted())
    m.start(*initial(n, 419))
    events = Events()
    for i in range(128):
        obs, mask, script = events.call("observe_dummy", m.observe)
        act, _ = events.call(
            "policy",
            t.forward,
            i,
            obs[::2].contiguous(),
            m.reward[::2].contiguous(),
            m.terminal[::2].contiguous(),
            mask[::2].byte().contiguous(),
        )
        script[::2] = act
        events.call("scheduled_frame", m.advance, script, mask)
    a.check()
    events.call("ppo_update", t.update)
    for _ in range(32):
        events.call("tracker", a.controller.replay)
        for _ in range(a.substeps):
            events.call("physics_graph", wp.capture_launch, a.physics)
    production = events.summary()
    # In a separate pass keep the original solver and collision functions.
    # Host dispatch gaps affect these eager measurements, so report separately.
    events = Events()

    def timed(fn, name):
        def invoke(*args, **kwargs):
            return events.call(name, fn, *args, **kwargs)

        return invoke

    original = a.k.launch

    def launch(name, *args):
        return events.call(name, original, name, *args)

    with ExitStack() as stack:
        stack.enter_context(patch.object(a.k, "launch", launch))
        for module, attr in [
            (collision_driver, "collision"),
            (constraint, "make_constraint"),
            (solver, "solve"),
        ]:
            stack.enter_context(
                patch.object(module, attr, timed(getattr(module, attr), attr))
            )
        for _ in range(8):
            a.controller.replay()
            for _ in range(a.substeps):
                events.call("physics_eager", a._physics)
    eager = events.summary()
    a.check()
    return {
        "worlds": n,
        "mean_ms_per_call": production,
        "eager_mean_ms_per_substep": eager,
        "note": "Inclusive GPU stream times on a shared device. Do not sum overlapping measurements.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=128)
    args = parser.parse_args()
    with gpu():
        result = profile(args.worlds)
        print(result)
        atomic_json(STORE / f"timing_{args.worlds}.json", result)
