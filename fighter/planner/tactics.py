"""State-based tactical policies. Both seats observe the pre-action state."""

import numpy as np
import torch

from . import STORE
from .puffer5 import REVISION
from .repertoire import COMMANDS

IMPACT = STORE / "impact32_export.npz"
REVISED = STORE / "revised32_export.npz"


class Frozen:
    """Same two MinGRU layers as export_planner, batched on the arena stream."""

    def __init__(self, path, n):
        with np.load(path, allow_pickle=False) as data:
            if str(data["revision"]) != REVISION or tuple(data["actions"]) != COMMANDS:
                raise ValueError("Incompatible planner")
            flat = data["weights"].view("<f4")
            if flat.shape != (459008,) or not np.isfinite(flat).all():
                raise ValueError("Invalid weights")
            enc, dec, *layers = np.split(
                flat, [223 * 256, (223 + 34) * 256, (223 + 34 + 768) * 256]
            )
            self.enc = torch.as_tensor(enc.reshape(256, 223), device="cuda")
            self.dec = torch.as_tensor(dec.reshape(34, 256)[:33], device="cuda")
            self.layers = [
                torch.as_tensor(w.reshape(768, 256), device="cuda") for w in layers
            ]
        self.h = self.enc.new_zeros(2, n, 256)

    def __call__(self, obs):
        x = obs @ self.enc.T
        for state, w in zip(self.h, self.layers, strict=True):
            h, z, p = (x @ w.T).chunk(3, dim=1)
            choice = torch.where(h >= 0, h + 0.5, h.sigmoid())
            state.add_(z.sigmoid() * (choice - state))
            x = x + p.sigmoid() * (state - x)
        return x @ self.dec.T


def starts(n, seed):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.37, 0.91, n),
        rng.integers(10**6, 10**7, n),
        rng.uniform(-0.15, 0.15, n),
    )


def duel(m, own, player, opponent, steps, *, record=False):
    a = m.a
    snapshots = []
    head = torch.tensor(
        [a.model.geom(f"g1_{i}/head_link_collision_cad").id for i in range(2)],
        device=m.device,
    )

    def capture(act):
        snapshots.append(
            torch.cat(
                (
                    a.q.view(m.n, 72) if record else a.q[:, :3].reshape(m.n, 6),
                    a.totals.view(m.n, 16),
                    act.view(m.n, 2),
                    m.started.view(m.n, 2),
                    a.tracker.skill.view(m.n, 2),
                    a.tracker.frame.view(m.n, 2),
                    a.done[:, None],
                    a.safety[:, 1:3].reshape(m.n, 4),
                    a.slip.view(m.n, 4),
                    a.geom[:, head].reshape(m.n, 6),
                ),
                1,
            )
        )

    capture(torch.zeros_like(m.ids))
    for _ in range(steps):
        obs, mask, _ = m.observe()
        if opponent is None:
            actions = player(obs, mask)
        else:
            actions = torch.empty_like(m.ids)
            actions[own ^ 1] = (
                opponent(obs[own ^ 1]).masked_fill(~mask[own ^ 1], -torch.inf).argmax(1)
            )
            actions[own] = player(obs[own], mask[own])
        m.advance(actions, mask)
        capture(actions)
    a.check()
    if m.errors.any():
        raise ValueError("Invalid action or observation")
    return torch.stack(snapshots, 1).cpu().numpy()


# Offsets to the recurrent action scores. Choice and windup timing depend only
# on the observable 223-vector, never on a future pose or opponent command.
class Counter:
    def __init__(self, m, rows, checkpoint, params, *, defense=None):
        self.a = m.a
        self.rows = rows
        self.base = Frozen(checkpoint, len(rows))
        self.params = self.a.q.new_tensor(params)
        self.last = self.a.q.new_zeros(len(rows), 2)
        self.cooldown = self.a.q.new_zeros(len(rows))
        self.a.reserve[rows, 0] = self.params[:, 8]
        # Named optional controls preserve the positional Pursuit parameter contract.
        self.defense = None
        if defense is not None:
            if set(defense) - {"left_scale", "left_start"}:
                raise ValueError("Unknown defense setting")
            self.defense = {}
            for key, default in (("left_scale", 1.0), ("left_start", 0.0)):
                value = self.a.q.new_tensor(defense.get(key, default))
                value = torch.broadcast_to(value, (len(rows),)).clone()
                if not torch.isfinite(value).all() or ((value < 0) | (value > 1)).any():
                    raise ValueError(f"{key} must be finite and in [0, 1]")
                self.defense[key] = value
        self.prev_phase = self.a.q.new_ones(len(rows))
        self.far = torch.zeros_like(self.prev_phase, dtype=torch.bool)

    def __call__(self, obs, mask):
        logits = self.base(obs)
        kick, near, hook, jab, combo, roll, lean, decay, _, close, turn, stop = (
            self.params[:, :12].unbind(1)
        )
        gap = 2 * obs[:, 208]
        phase = obs[:, 170]
        left, right, _ = obs[:, 181:184].unbind(1)
        # A long running punch starts outside the guard radius. A late
        # arm raise against it exposed the torso in matched tests.
        if self.params.shape[1] > 15:
            opened = (phase < self.prev_phase) | (phase < 0.02)
            self.far = torch.where(opened, gap > 0.735, self.far)
            self.prev_phase = phase
        # Counter while tracking the opponent's visible strike preparation.
        early = (phase < stop) & (left + right > 0) & (gap < 0.74)
        enabled = early & (obs[:, 177] < 0.5)
        if self.params.shape[1] > 15:
            enabled &= ~self.far | (self.params[:, 15] == 0)
        gain = None
        if self.defense is not None:
            # Use only the observed hand indicators and current clip phase.
            # Simultaneous two-hand preparation retains the original response.
            incoming_left = left > right
            enabled &= ~incoming_left | (phase >= self.defense["left_start"])
            gain = torch.where(incoming_left, self.defense["left_scale"], 1.0)
        signal = torch.stack(((right - left) * roll, -lean), 1) * enabled[:, None]
        if gain is not None:
            signal *= gain[:, None]
        self.last.lerp_(signal, 0.38)
        self.last.masked_fill_(self.last.abs() < 0.002, 0.0)
        self.a.slip[self.rows] = self.last
        if self.params.shape[1] > 12:
            weight, cover, dip = self.params[:, 12:15].unbind(1)
            evade = enabled & ((obs[:, 175:177].sum(1) == 0) | (obs[:, 84] > 0.67))
            posture = torch.stack(
                ((right - left) * roll * weight, -lean * weight, cover, dip), 1
            )
            if gain is not None:
                posture *= gain[:, None]
            self.a.guard[self.rows] = torch.lerp(
                self.a.guard[self.rows], posture * evade[:, None], 0.52
            )
        self.cooldown.sub_(1).clamp_min_(0)
        logits[:, 18] += kick * (gap > near) - decay * (self.cooldown > 0)
        logits[:, 23] += hook
        logits[:, 24] += jab
        logits[:, 29] += combo
        logits[:, 2] += close * (gap > 0.72)
        logits[:, 6:8] += turn[:, None] * (gap > 0.72)[:, None]
        if self.params.shape[1] > 15:
            _, rush, alternate, limit, cut, enter = self.params[:, 15:21].unbind(1)
            logits[:, 27] += rush
            logits[:, 20] += alternate * (obs[:, 176] > 0.5) * (gap < 0.53)
            logits[:, 24] += (
                alternate * (obs[:, 176] > 0.5) * (gap >= 0.53) * (gap < near)
            )
            logits[:, 18] -= limit * (self.cooldown > 0)
            logits[:, 32] -= cut
            logits[:, 2] += enter * ((gap > 0.65) & (gap < 0.74))
        if self.params.shape[1] >= 24:
            # At close range keep pressure with a legal strike instead of
            # committing to a two-second turn. Never interrupt a running clip.
            bias, quick, delay = self.params[:, 21:24].unbind(1)
            logits[:, 16:32] += bias[:, None]
            logits[:, 23] += quick * (gap < near)
            logits[:, 18] -= delay * (obs[:, 169] > 0.5) * (obs[:, 84] == 1.0)
        if self.params.shape[1] == 27:
            # Close distance when aligned. Turn only if no clean strike is
            # available. Follow a close hook with a short combination.
            pace, follow, repeat = self.params[:, 24:27].unbind(1)
            logits[:, 32] -= pace
            logits[:, 2] += pace * (gap > 0.96)
            logits[:, 27] += pace * (gap <= 0.96)
            logits[:, 16:27] += pace[:, None]
            logits[:, 28:32] += pace[:, None]
            logits[:, 30] += follow * (gap < 0.54)
            logits[:, 18] -= repeat * (self.cooldown > 0)
        act = logits.masked_fill(~mask, -torch.inf).argmax(1)
        self.cooldown.masked_fill_(act == 18, 135)
        return act
