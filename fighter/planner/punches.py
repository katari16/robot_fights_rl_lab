"""Opt-in SuperMimic punch corrections for the GPU arena and tactical planner."""

import hashlib
import json

import numpy as np
import torch
import warp as wp

from . import CLIPS, STORE
from .fit import Adapter
from .specialist import Specialist


def contract(paths):
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]


class Punch:
    def __init__(self, arena, path, actors=STORE / "actors"):
        report = json.loads(path.read_text())
        name = report["skill"]
        mirror = report.get("mirror", False)
        if name not in ("left_punch", "right_punch") or (
            mirror and name != "right_punch"
        ):
            raise ValueError("Invalid punch")
        ref, trial = report["groups"]
        if (
            trial["n"] < 96
            or trial["passed"] != trial["n"]
            or trial["hits"] < ref["hits"]
            or any(
                report["differences"][k]["interval95"][0] <= 0
                for k in ("peak_n", "forward_ns")
            )
        ):
            raise ValueError(
                "Punch lacks stable paired improvement in peak and impulse"
            )
        self.candidates = None
        self.skill = CLIPS.index(name)
        self.n = 2 * arena.n
        self.length = int(arena.tracker.length[self.skill])
        source = "left_punch" if mirror else name
        actor = Specialist(actors / (source + ".npz"), self.n, "cuda", mirror=mirror)
        if (
            actor.name != name
            or actor.digest != report["sha256"]
            or report["frames"] != self.length
            or actor.iteration != report["iteration"]
        ):
            raise ValueError("Specialist checkpoint or reference changed")
        self.actor = actor
        self.torso = wp.to_torch(arena.d.xmat)
        self.ids = torch.tensor(
            [arena.model.body(f"g1_{i}/torso_link").id for i in range(2)], device="cuda"
        )
        adapter = Adapter(np.array([trial["parameters"]]), actor, 1, self.length)
        # Precompute phase lookup tables for asynchronous starts in a CUDA graph.
        frame = torch.linspace(0, actor.frames - 1, self.length, device="cuda").round()
        self.frame = (
            (frame + adapter.pulses.amax(1) * adapter.shift)
            .round()
            .long()
            .clamp(0, actor.frames - 1)
        )
        self.bias = adapter.pulses @ adapter.bias[0]
        self.limit = adapter.limit
        ticks = torch.arange(self.length, device="cuda")
        w = (torch.minimum(ticks + 1, self.length - ticks - 1) / 10).clamp(0.0, 1.0)
        self.blend = w.square() * (3 - 2 * w) * trial["parameters"][0]

    def apply(self, arena):
        tr, actor = arena.tracker, self.actor
        # GigaBrain has just consumed the current frame and advanced its cursor.
        active = (tr.skill == self.skill) & (tr.frame > 0) & (tr.frame <= self.length)
        t = (tr.frame - 1).clamp(0, self.length - 1)
        torso = self.torso[:, self.ids].reshape(self.n, 3, 3)
        if self.candidates is None:
            frame, bias, blend = self.frame[t], self.bias[t], self.blend[t, None]
        else:
            group, frames, biases, blends = self.candidates
            frame, bias, blend = (
                frames[group, t],
                biases[group, t],
                blends[group, t, None],
            )
        delta = actor.step(arena.q, arena.v, torso, frame, active & (t == 0))
        correction = delta[:, actor.limb] / self.limit
        correction[:, :4] += bias
        delta[:, actor.limb] = correction.clamp(-1, 1) * self.limit
        proposed = actor.assist(arena.targets, delta, blend)
        arena.targets.copy_(torch.where(active[:, None], proposed, arena.targets))
