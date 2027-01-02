"""Scripted footwork with frozen Pursuit strike selection and reactive guard."""

import torch

from .referee import ReferenceMatch
from .tactics import Counter

MODES = (
    "pursuit",
    "open",
    "face",
    "reset",
    "selective",
    "window",
    "align",
    "pivot",
    "angle",
    "counterstep",
    "tight",
)


def enable_retreat(obs, mask, rows, allowed):
    """Expand only the experiment rows. Keep existing legal moves and wall checks."""
    free = rows & (obs[:, 83] > 0) & (4 * obs[:, 204] > 0.6)
    mask[:, 3] |= free & allowed[3]
    mask[:, 10:12] |= free[:, None] & allowed[None, 10:12]


class SpacingMatch(ReferenceMatch):
    def __init__(self, n, steps, rows):
        super().__init__(n, steps)
        self.retreat = torch.zeros_like(self.ids, dtype=torch.bool)
        self.retreat[rows] = True

    def observe(self):
        obs, mask, dummy = super().observe()
        enable_retreat(obs, mask, self.retreat, self.allowed)
        return obs, mask, dummy


class Footwork:
    """One independent state per seat. Recreate at each match reset."""

    def __init__(self, modes, device, steps=600):
        self.steps = steps
        self.mode = torch.tensor([MODES.index(m) for m in modes], device=device)
        self.focused = torch.tensor(
            [m in ("counterstep", "tight") for m in modes], device=device
        )
        self.scripted = torch.tensor(
            [m not in ("pursuit", "open") for m in modes], device=device
        )
        self.pause = torch.tensor(
            [m in ("face", "reset", "selective") for m in modes], device=device
        )
        self.returning = torch.zeros_like(self.mode, dtype=torch.bool)
        self.count = torch.zeros_like(self.mode)
        self.settle = torch.zeros_like(self.mode)
        self.recover = torch.zeros_like(self.mode)
        self.commands = torch.arange(33, device=device)

    def choose(self, obs, mask):
        ready = obs[:, 83] > 0
        gap = 2 * obs[:, 208]
        yaw = torch.atan2(obs[:, 207], obs[:, 206])
        angle = yaw.abs()
        turn = torch.where(yaw > 0, 6, 7)
        back_turn = torch.where(yaw > 0, 10, 11)
        # Re-evaluate the opponent after every completed clip or combination.
        # The clock runs only when a new command could actually start.
        resting = self.recover > 0
        self.recover.sub_(ready.long()).clamp_min_(0)
        striking = mask[:, 16:32].any(1)
        quick = ~self.pause
        aligned = angle < torch.where(quick, 0.57, 0.47)
        can_hit = ready & ~resting & aligned & striking
        self.settle.copy_(torch.where(can_hit, self.settle + 1, 0))

        # Create room once per exchange. A second exit requires a fresh attack.
        threat = (obs[:, 181:184].sum(1) > 0) & (obs[:, 170] < 0.5)
        crowded = (gap < 0.56) & (self.count >= 2)
        danger = (gap < 0.49) & (threat | (angle > 0.32))
        exit_now = (
            (self.count > 0)
            & aligned
            & (
                ((self.mode == MODES.index("reset")) & (crowded | danger))
                | ((self.mode == MODES.index("selective")) & danger)
            )
        )
        # A long backstep costs roughly two seconds. Use it when the rival
        # is finishing a strike, or instead of an otherwise idle close turn.
        finishing = (
            (obs[:, 181:184].sum(1) > 0) & (obs[:, 170] >= 0.55) & (obs[:, 170] < 1)
        )
        oblique = (angle > 0.37) & (angle < 0.77) & (gap < 0.61)
        window = finishing & (gap < 0.59) & (angle < 0.57)
        exit_now |= (self.count > 0) & (
            ((self.mode == MODES.index("window")) & window)
            | ((self.mode == MODES.index("pivot")) & oblique & ~threat)
            | ((self.mode == MODES.index("angle")) & oblique)
        )
        # Spend a step when a turn is already needed, or when crowded
        # after an exchange. Leave enough time for a complete rush.
        late = obs[:, 221] * self.steps < 186
        turn_needed = (angle >= 0.55) & (angle < 0.88) & (gap < 0.66)
        jammed = (self.mode == MODES.index("tight")) & (self.count >= 2) & (gap < 0.50)
        exit_now |= (
            self.focused
            & (self.count > 0)
            & ~late
            & ~threat
            & (turn_needed | (jammed & aligned))
        )
        back = torch.where(angle > 0.16, back_turn, 3)
        retreat = exit_now & mask.gather(1, back[:, None]).squeeze(1)
        # Point the next step toward the rival. Recheck range after a step.
        steer = ~aligned | (~striking & (angle > 0.24))
        move = torch.where(steer, turn, 2)
        move = torch.where(mask.gather(1, move[:, None]).squeeze(1), move, 0)
        move = torch.where(retreat, back, move)
        wait = resting | ~ready | (can_hit & ~retreat)
        move = torch.where(wait, 0, move)
        attack = can_hit & ~retreat & ((self.settle >= 3) | quick)
        strikes = (self.commands >= 16) & (self.commands < 32)
        permitted = torch.where(
            attack[:, None], strikes, self.commands == move[:, None]
        )
        # The focused variants retain Pursuit outside the exchange. Hide
        # the expanded exits unless the script explicitly requests one.
        normal = self.focused & ~self.returning & ~retreat
        avoid_exit = (
            (self.commands == 3) | (self.commands == 10) | (self.commands == 11)
        )
        permitted = torch.where(normal[:, None], ~avoid_exit, permitted)
        return mask & (~self.scripted[:, None] | permitted)

    def record(self, action):
        strike = (action >= 16) & (action < 32)
        retreat = (action == 3) | (action == 10) | (action == 11)
        self.returning.logical_or_(retreat).masked_fill_(strike, False)
        self.count.add_(strike).masked_fill_(retreat, 0)
        self.settle.masked_fill_(action != 0, 0)
        # Each motion already includes recovery. Add two free ticks for balance.
        self.recover.masked_fill_(strike & self.pause, 2)


class Spacing:
    def __init__(self, match, rows, checkpoint, params, modes):
        self.footwork = Footwork(modes, match.device, match.round_ticks)
        self.policy = Counter(match, rows, checkpoint, params)

    def __call__(self, obs, mask):
        act = self.policy(obs, self.footwork.choose(obs, mask))
        self.footwork.record(act)
        return act
