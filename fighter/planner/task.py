"""RSL v1 tactical state, command scheduler, scripted opponent and referee."""

import torch

from . import ACTIONS, CLIPS
from .tracker import heading, rotation

# Disabled actions have no motion mapping. ID 18 is our right front kick.
ROUTES = {1: 0, 2: 5, 3: 6, 4: 9, 5: 10, 6: 7, 7: 8, 18: 4, 21: 2, 24: 3, 32: 1}
ATTACKS = (18, 21, 24)
TICKS = 6000


def normalized_points_falls_v1(own, other, became_fallen):
    return ((own - other - became_fallen.float()) / 100).clamp(-1, 1)


def resolve_mask(ready, enabled):
    mask = ready[:, None] & enabled[None, :]
    mask[:, 0] = True
    return mask


def select_dummy(distance, bearing, cycle, mask):
    """Choose from the tested attacks, using the physical branch's thresholds."""
    target = torch.where(distance < 0.72, 3, torch.where(distance > 1.25, 2, cycle))
    target = torch.where(bearing.abs() > 0.16, torch.where(bearing > 0, 6, 7), target)
    valid = mask.gather(1, target[:, None]).squeeze(1)
    return torch.where(valid, target, mask[:, 1].long())


def confirmed_contact(previous_age, age, impulse, window):
    """Award once, only after the full signed forward impulse is known."""
    return (previous_age < window) & (age >= window) & (impulse >= 1.0)


class Match:
    clean = False

    def __init__(self, a, enabled=None, round_ticks=TICKS):
        if not 250 <= round_ticks <= TICKS:
            raise ValueError("Round outside 5 to 120 seconds")
        self.round_ticks = round_ticks
        self.a = a
        self.n = a.n
        self.device = a.q.device
        enabled = set(ROUTES if enabled is None else enabled)
        if not enabled.issubset(ROUTES) or not {1, *ATTACKS}.issubset(enabled):
            raise ValueError("Require validated neutral and all three baseline strikes")
        self.enabled = torch.tensor(
            [k in enabled for k in range(len(ACTIONS))], device=self.device
        )
        self.route = torch.tensor(
            [ROUTES.get(k, -1) for k in range(len(ACTIONS))], device=self.device
        )
        self.features = torch.tensor(
            [
                [
                    int(i == 5) - int(i == 6),
                    int(i == 9) - int(i == 10),
                    int(i == 7) - int(i == 8),
                    int(i == 2),
                    int(i == 3),
                    int(i == 4),
                ]
                for i in range(len(CLIPS))
            ],
            device=self.device,
            dtype=torch.float32,
        )
        self.attack_ids = torch.tensor(ATTACKS, device=self.device)
        self.size = a.q.new_tensor([2.2, 1.5])[None, :, None]
        self.ids = torch.arange(2 * a.n, device=self.device)
        self.hold = torch.zeros_like(self.ids)
        self.cycle = torch.zeros_like(self.ids)
        self.delta = torch.zeros_like(a.lane[:, 0])
        self.previous_points = self.delta.clone()
        self.fallen = torch.zeros_like(self.ids, dtype=torch.bool)
        self.recent = torch.zeros_like(self.delta)
        self.errors = torch.zeros_like(self.fallen)

    def start(self, gaps, seeds, yaw=0.0):
        a = self.a
        a.reset(gaps, seeds, yaw)
        a.step(50)
        self.hold.zero_()
        self.cycle.zero_()
        self.delta.zero_()
        self.previous_points.zero_()
        self.fallen.zero_()
        self.recent.zero_()
        self.errors.zero_()
        a.previous.copy_(a.geom[:, a.landmarks])
        self.elapsed = torch.zeros_like(self.delta)
        self.reward = torch.zeros_like(self.delta)
        self.terminal = torch.ones_like(self.delta)

    def observe(self):
        a = self.a
        q, v, tr = a.q, a.v, a.tracker
        axes = heading(q[:, 3:7])
        rot = rotation(q[:, 3:7])
        tips = a.geom[:, a.landmarks]
        speed = (tips - a.previous).view(-1, 3, 3) * 50.0
        offsets = tips.view(-1, 3, 3) - q[:, None, :3]
        phase = (tr.frame / tr.length[tr.skill]).clamp_max(1)
        ready = a.ready() & (self.hold == 0)
        mask = resolve_mask(ready, self.enabled)

        def local(x):
            return (x[:, None, :] @ axes).squeeze(1)

        def block(i):
            p = local(q[i, :3])
            return torch.cat(
                (
                    p[:, :2] * 0.5,
                    p[:, 2:3],
                    (axes.mT @ rot[i])[:, :, :2].flatten(1),
                    local(v[i, :3]) / 3,
                    v[i, 3:6] / 5,
                    q[i, 7:] / 3,
                    v[i, 6:] / 20,
                    (offsets[i] @ axes).flatten(1),
                    rot[i, 2, 2, None],
                    ready[i, None],
                    phase[i, None],
                    (a.lane[i, 10, None] / 75).clamp_max(1),
                ),
                1,
            )

        def pair(x):
            return torch.stack((x, x[a.sides]), 1)

        rel = local(q[a.sides, :3] - q[:, :3])[:, :2]
        gap = rel.norm(dim=1)
        if a.range_step:
            # At closer distances the measured guard trials do not support advancing.
            mask[:, 2] &= gap >= 0.64
        bearing = torch.atan2(rel[:, 1], rel[:, 0])
        # Distances to both pairs of rectangular boundaries along local axes.
        # Each ray intersects the first wall in its direction of travel.
        directions = torch.cat((axes[:, :2, :2], -axes[:, :2, :2]), 2)
        reach = torch.where(directions >= 0, 1.0, -1.0) * self.size
        walls = (
            (reach - q[:, :2, None])
            / torch.where(
                directions.abs() > 1e-6, directions, torch.ones_like(directions)
            )
        ).masked_fill(directions.abs() <= 1e-6, torch.inf).amin(1) / 4
        points = a.score[:, 0]
        common = torch.cat(
            (
                (speed @ axes).flatten(1) / 5,
                (speed[a.sides] @ axes).flatten(1) / 5,
                walls,
                rel * 0.5,
                gap[:, None] * 0.5,
                pair(points) / 10,
                pair(self.delta),
                pair(self.recent),
                pair(a.lane[:, 3].clamp_min(0) / (5 * a.substeps)),
                pair(self.fallen),
                pair((tr.skill == 1) & tr.busy()),
                1 - self.elapsed[:, None] / self.round_ticks,
                (points - points[a.sides])[:, None] / 10,
            ),
            1,
        )
        obs = torch.cat(
            (
                block(self.ids),
                block(a.sides),
                self.features[tr.skill],
                self.features[tr.skill[a.sides]],
                common,
            ),
            1,
        )
        self.errors.logical_or_(~torch.isfinite(obs).all(1))
        dummy = select_dummy(gap, bearing, self.attack_ids[self.cycle], mask)
        return obs.clamp(-10, 10), mask, dummy

    def advance(self, actions, mask):
        ok = mask.gather(1, actions[:, None]).squeeze(1)
        self.errors.logical_or_(~ok)
        accept = (actions != 0) & ok
        choices = self.route[actions].clamp_min(0)
        self.hold.sub_(1).clamp_min_(0)
        self.hold.masked_fill_(accept & (actions == 1), 10)
        self.cycle.add_(accept & (choices >= 2) & (choices <= 4)).remainder_(
            len(ATTACKS)
        )
        return self.execute(choices, accept)

    def execute(self, choices, accept):
        a = self.a
        a.lane[:, 3].masked_fill_(accept, -1.0)
        a.lane[:, 6].masked_fill_(accept, 0.0)
        a.tracker.start(a.q, choices, accept)
        before = a.lane[:, 1].clone()
        a.previous.copy_(a.geom[:, a.landmarks])
        if self.clean:
            previous_age = a.lane[:, 3].clone()
        a.step(1)
        self.elapsed += 1
        live = ~a.done.repeat_interleave(2)
        out = (a.q[:, 0].abs() > 2.2) | (a.q[:, 1].abs() > 1.5)
        low = a.lane[:, 10] >= 75
        became = low & ~self.fallen & live
        self.fallen.copy_(low)
        self.recent.mul_(0.94).add_((a.lane[:, 1] - before) / 5)
        a.lost.logical_or_(live & (out | low))
        scored = a.lane[:, [0, 1, 7]]
        if self.clean:
            scored[:, 0] = a.score[:, 0] + confirmed_contact(
                previous_age, a.lane[:, 3], a.lane[:, 6], 5 * a.substeps
            )
        a.score.copy_(torch.where(live[:, None], scored, a.score))
        self.delta.copy_(a.score[:, 0] - self.previous_points)
        self.previous_points.copy_(a.score[:, 0])
        self.reward = normalized_points_falls_v1(
            self.delta, self.delta[a.sides], became
        )
        end = a.lost.view(-1, 2).any(1) | (self.elapsed[::2] >= self.round_ticks)
        a.done.logical_or_(end)
        self.terminal = a.done.repeat_interleave(2).float()
        return accept
