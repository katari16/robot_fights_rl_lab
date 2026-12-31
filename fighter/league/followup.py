"""Train one later decision when a G1 is level or behind and out of reach."""

import hashlib
import sys

import numpy as np

from fighter.league import footwork as f
from fighter.league import timing
from fighter.league.arena import STORE, bout, exported

OUT = STORE / "followup"
START = 840_000_000
EVALUATION = 960_000_000
OPENING = timing.OUT / "step_002300.npz"
EARLIER = timing.OUT / "step_001300.npz"
GATE = {"start_s": 9, "end_s": 23, "forward_m": 0.70, "lateral_m": 0.35}
_env = _parent = _opening = _earlier = None


def eligible(x):
    # Score, simulation clock and pelvis displacement are visible to both players.
    return (
        x[98] <= x[99]
        and GATE["start_s"] <= round(float(x[102]) * 30, 3) <= GATE["end_s"]
        and x[183] >= GATE["forward_m"]
        and abs(x[184]) <= GATE["lateral_m"]
    )


class FollowUp:
    def __init__(self, opening, policy, shift=0):
        self.opening = timing.Approach(opening)
        self.later = timing.Approach(policy, shift)
        self.index = None

    def __call__(self, x, scores, index):
        if self.index is None:
            action = self.opening(x, scores, index)
            if index < 2 or action == f.STEP or self.opening.pending or not eligible(x):
                return action
            self.index = index
        return self.later(x, scores, index - self.index + 1)


def setup():
    global _env, _parent, _opening, _earlier
    f.qualified()
    _env = f.arena()
    _parent = exported(timing.PARENT)
    spec = timing.signature()
    _opening = timing.load_policy(OPENING, spec)
    _earlier = timing.load_policy(EARLIER, spec)
    return {
        **spec,
        "opening": hashlib.sha256(OPENING.read_bytes()).hexdigest(),
        "earlier": hashlib.sha256(EARLIER.read_bytes()).hexdigest(),
        "gate": GATE,
    }


def play(task):
    policy, shift, rival, opponent, seed, side = task
    actor = (
        FollowUp(_opening, policy, shift)
        if policy is not None
        else timing.Approach(_opening)
    )
    other = None
    if rival == "self":
        other = FollowUp(_opening, opponent)
    elif rival == "rule":
        other = f.DelayedStep(8)
    elif rival in ("timing2300", "timing1300"):
        other = timing.Approach(_opening if rival == "timing2300" else _earlier)
    _env.two_sided = other is not None
    rows, record = bout(
        _env,
        _parent,
        rival,
        _parent if other else opponent,
        seed,
        side,
        decide=actor,
        opponent_decide=other,
    )
    record["stepped"] = f.STEP in record["actions"]
    index = actor.index if policy is not None else None
    record["followup_index"] = index
    if index is None:
        return [], record
    choice = actor.later.choice
    record["choice"] = timing.OPTIONS[choice]
    tail = rows[index:]
    return [
        (tail[0][0], choice, sum(r[2] for r in tail), sum(r[3] for r in tail))
    ], record


def evaluation_opponents(fixed):
    return {
        "timing2300": None,
        "timing1300": None,
        "rule": None,
        "previous": fixed["previous"],
        "left_punch": fixed["left_punch"],
    }


def tasks(actor, fixed, batch, step):
    rng = np.random.default_rng(128993 + step)
    opponents = {
        "self": actor,
        **evaluation_opponents(fixed),
        "right_kick": fixed["right_kick"],
        "random": fixed["random"],
    }
    for i in range(batch // 4):
        name = str(
            rng.choice(
                list(opponents), p=[0.25, 0.25, 0.12, 0.15, 0.07, 0.07, 0.05, 0.04]
            )
        )
        for side in range(2):
            shift = int(rng.integers(1, len(timing.OPTIONS)))
            for alt in (0, shift):
                yield actor, alt, name, opponents[name], START + 100 * step + i, side


if __name__ == "__main__":
    timing.main(sys.modules[__name__])
