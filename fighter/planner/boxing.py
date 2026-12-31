"""Close range boxing variant. Only the simulator can use this scheduler."""

from pathlib import Path

import numpy as np
import torch

from . import CLIPS
from .task import Match

DATA = Path(__file__).resolve().parents[2] / "docs/experiments/fighter/native5"
PUNCHES = tuple(DATA / (hand + "_punch.json") for hand in ("left", "right"))
# Half-open slices of the measured reference. Preserve 50 Hz timing through
# extension and retraction, trimming the idle lead-in and arms-down tail.
CUT = {"left_punch": (32, 77), "right_punch": (38, 88)}
COMBO = 28
JABS = (21, 24)
ACTIONS_BOX = (0, 2, 3, 6, 7, *JABS, COMBO, 32)
VERSION = "guard_v3"
CLEAN = "complete_impulse_1ns"
TOUCH = "legal_touch"


def prepare(tr, punches):
    """Build the guard references before graph capture. Keep original table indices."""
    if sorted(p.skill for p in punches) != [2, 3]:
        raise ValueError("Both verified punch adapters required")
    guard = int(tr.offset[1])
    pose = tr.joints[guard + 55].clone()
    # A loose stance leaves room for a return jab. Command 32 keeps a high guard.
    rest = pose[torch.argsort(tr.to_policy)].clone()
    rest[15], rest[22] = 0.02, 0.02
    rest[16], rest[23] = 0.25, -0.25
    rest[18], rest[25] = -0.15, -0.15
    pose = rest[tr.to_policy]
    arms = tr.to_policy >= 15
    # Hold the hands up after a movement. Root and leg references are unchanged.
    original = tr.joints.clone()
    tr.initial_guard = pose[torch.argsort(tr.to_policy)][15:].clone()
    tr.joints[:, arms] = pose[arms]
    for name in ("left_punch", "right_punch", "guard"):
        idx = CLIPS.index(name)
        start = int(tr.offset[idx])
        size = int(tr.length[idx])
        entry, exit_ = CUT.get(name, (55, 80))
        tr.offset[idx] += entry
        tr.length[idx] = exit_ - entry
        f = torch.arange(size, device=tr.device)
        blend = (torch.minimum(f - entry, exit_ - 1 - f) / 5).clamp(0, 1)
        blend = blend.square() * (3 - 2 * blend)
        part = slice(start, start + size)
        tr.joints[part] = torch.lerp(pose, original[part], blend[:, None])
        for punch in punches:
            if punch.skill != idx:
                continue
            punch.length = exit_ - entry
            punch.frame = punch.frame[entry:exit_]
            punch.bias = punch.bias[entry:exit_]
            punch.blend = punch.blend[entry:exit_] * blend[entry:exit_]


def opening(n, seed):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.52, 0.84, n),
        rng.integers(1, 2**31, n),
        rng.uniform(-0.15, 0.15, n),
    )


def choices(mask, gap, bearing, pending):
    """Eligibility comes from current proprioception and measured relative pose."""
    valid = torch.zeros_like(mask)
    valid[:, 0] = True
    ready = mask[:, 1] & ~pending
    near = (gap <= 0.72) & (bearing.abs() < 0.65)
    valid[:, 2] = mask[:, 2] & ready & (bearing.abs() < 0.5)
    valid[:, 3] = ready & (gap < 0.48)
    valid[:, 6] = ready & (bearing > 0.17)
    valid[:, 7] = ready & (bearing < -0.17)
    valid[:, 21] = valid[:, 24] = valid[:, COMBO] = ready & near
    valid[:, 32] = ready
    return valid


class Boxing(Match):
    """Two independent decision streams. Pending follows only a legal double jab."""

    def __init__(self, a, round_ticks=600, *, clean=False):
        self.clean = clean
        super().__init__(a, round_ticks=round_ticks)
        if not a.boxing:
            raise ValueError("Boxing reference required")
        self.pending = torch.zeros_like(self.fallen)
        self.started = torch.zeros_like(self.ids)

    def start(self, *args):
        super().start(*args)
        self.pending.zero_()
        self.started.zero_()

    def observe(self):
        obs, mask, _ = super().observe()
        # Recompute the same local range and bearing as Match using its state.
        rel = obs[:, 206:208]
        mask = choices(
            mask, obs[:, 208] * 2, torch.atan2(rel[:, 1], rel[:, 0]), self.pending
        )
        # Expose an already committed second jab to both players, never a future decision.
        obs[:, 83] = torch.where(self.pending, -1.0, obs[:, 83])
        obs[:, 169] = torch.where(self.pending[self.a.sides], -1.0, obs[:, 169])
        return obs, mask, None

    def advance(self, actions, mask):
        self.errors.logical_or_(~mask.gather(1, actions[:, None]).squeeze(1))
        follow = self.pending & self.a.ready()
        combo = actions == COMBO
        self.pending.copy_((self.pending & ~follow) | combo)
        # First and second jabs each have a separate lock, reset and contact window.
        self.started.copy_(torch.where(follow, 24, torch.where(combo, 21, actions)))
        allowed = mask.clone()
        allowed[:, 24] |= follow
        result = super().advance(self.started, allowed)
        self.reward = match_reward(
            self.delta, self.a.lost, self.a.score[:, 0], self.a.done
        )
        self.pending &= ~self.terminal.bool()
        return result


def match_reward(delta, lost, score, finished):
    """Signed score difference plus the actual terminal result, from each seat."""

    def difference(x):
        return x - x.flip(-1)

    margin = difference(delta.view(-1, 2))
    losses = lost.view(-1, 2)
    result = torch.where(
        losses.any(1, keepdim=True),
        -difference(losses.float()),
        difference(score.view(-1, 2)).sign(),
    )
    return (0.15 * margin + 0.6 * result * finished[:, None]).flatten()


def checked_arena(n):
    import json

    from . import STORE
    from .arena import Arena
    from .punches import contract

    report = json.loads((STORE / "boxing_check.json").read_text())
    if report["version"] != VERSION or report["adapters"] != contract(PUNCHES):
        raise ValueError("Validate this exact boxing configuration before use")
    for key in ("left", "right", "double"):
        group = report["groups"][key]
        if (
            group["n"] < 48
            or group["passed"] != group["n"]
            or group["defender_passed"] != group["n"]
            or any(
                t and not h
                for t, h in zip(group["attempts"], group["hits"], strict=True)
            )
        ):
            raise ValueError(f"{key} failed admission")
    return Arena(n, punches=PUNCHES, range_step=True, boxing=True)
