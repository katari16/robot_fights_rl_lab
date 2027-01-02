"""Public G1 rules on our 500 Hz G1s. The legacy leaderboard is separate."""

import hashlib
import json

import numpy as np
import torch
import warp as wp
from cuda.bindings import driver as cu

from fighter.model import nominal

from .arena import Arena
from .boxing import PUNCHES
from .build_referee import MODULE
from .native import Kernels, checked
from .repertoire import Combat, Repertoire

# Impact frame and lead/release widths in our 50 Hz library. Limb codes are
# left glove, right glove, left leg, right leg. One apex per component strike.
IMPACTS = {
    "left_punch": (13, 14, 14, 1),
    "right_punch": (13, 14, 14, 2),
    "left_hook": (17, 15, 15, 1),
    "right_hook": (16, 15, 15, 2),
    "left_body_hook": (18, 15, 15, 1),
    "left_uppercut": (14, 14, 14, 1),
    "right_uppercut": (14, 14, 14, 2),
    "rush": (55, 17, 17, 1),
    "left_side_kick": (44, 21, 21, 3),
    "left_front_kick": (46, 21, 21, 3),
    "right_side_kick": (45, 21, 21, 4),
    "right_knee": (39, 20, 20, 4),
}


def tags(model):
    # The floor contact bitset needs one bit per non-world body per fighter.
    if model.nbody != 61:
        raise ValueError("Check body ordering for this G1")
    rows = []
    zones = {
        "head_": 1,
        "torso_": 2,
        "logo_": 2,
        "waist_": 2,
        "pelvis_": 3,
        "left_hip_": 12,
        "right_hip_": 13,
    }
    slots = (
        "left_hand_",
        "right_hand_",
        "left_foot_",
        "right_foot_",
        "left_shin_",
        "right_shin_",
    )
    for g in range(model.ngeom):
        name = model.geom(g).name
        body = int(model.geom_bodyid[g])
        seat = (body - 1) // 30
        if body and not name.startswith(f"g1_{seat}/") and name:
            raise ValueError(f"Unexpected G1 geometry {name}")
        part = name.partition("/")[2]
        slot = next((i for i, stem in enumerate(slots) if part.startswith(stem)), -1)
        zone = next((z for stem, z in zones.items() if part.startswith(stem)), 0)
        rows.append((seat, body, slot, zone, int(name == "platform")))
    result = np.array(rows, np.int32)
    for seat in range(2):
        fighters = result[result[:, 0] == seat]
        if set(fighters[:, 2]) != set(range(-1, 6)) or set(fighters[:, 3]) != {
            0,
            1,
            2,
            3,
            12,
            13,
        }:
            raise ValueError("Missing G1 hit or target geometry")
    if result[:, 4].sum() != 1:
        raise ValueError("Missing platform")
    return result


class Rules(Kernels):
    def __init__(self):
        torch.empty(1, device="cuda")
        self.module = checked(cu.cuModuleLoadData(MODULE.read_bytes()))
        self.functions = {}


def refined():
    from .challenge import EXPERIMENT
    from .velocity_final import Screen, motion

    screen = Screen()
    items = json.loads((EXPERIMENT.parent / "followup/candidates.json").read_text())
    clips = {}
    for skill, (item,) in items.items():
        q = motion(screen, skill, item)
        if (
            hashlib.sha256(q.astype("<f4").tobytes()).hexdigest()
            != item["motion_sha256"]
        ):
            raise ValueError(f"Unverified reference for {skill}")
        name = "right_side_kick" if skill == "right_kick" else skill
        clips[name + "@search"] = q
    return clips


REFINED = {
    "left_punch@search": (14, 13, 14, 1),
    "right_punch@search": (14, 13, 14, 2),
    "right_side_kick@search": (30, 18, 18, 4),
}


class RefereeArena(Arena):
    def __init__(self, n, fast=False, diagnostics=False):
        self.rules = Rules()
        super().__init__(
            n,
            punches=PUNCHES,
            range_step=True,
            boxing=True,
            fitted=True,
            repertoire=Repertoire(refined() if fast else None, revised=True),
            diagnostics=diagnostics,
        )

    def reset(self, *args):
        super().reset(*args)
        if not hasattr(self, "totals"):
            self.cvel = wp.to_torch(self.d.cvel)
            self.facts = self.tick.new_empty(self.n, 21)
            self.states = self.tick.new_empty(self.n, 128)
            self.seen = self.tick.new_empty(self.n, self.model.ngeom, self.model.ngeom)
            self.totals = self.q.new_empty(2 * self.n, 8)
            self.slip = self.q.new_zeros(2 * self.n, 2)
            self.reserve = self.q.new_zeros(2 * self.n, 1)
            self.guard = self.q.new_zeros(2 * self.n, 4)
            self.tracker.defense = self.q.new_zeros(2 * self.n, 29)
            self.protected = self.tracker.skill.new_tensor([4, 5, 10, 11, 13, 14, 27])
            self.status = self.tick.new_empty(self.n)
            self.tags = torch.as_tensor(tags(self.model), device="cuda")
            self.events = self.q.new_tensor(
                [
                    (IMPACTS | REFINED).get(k, (0, 0, 0, 0))
                    for k in self.repertoire.names
                ]
            )
            self.height = float(nominal()[2])
        self.seen.fill_(-2)
        self.totals.zero_()
        self.status.zero_()
        self.slip.zero_()
        self.reserve.zero_()
        self.guard.zero_()
        self.tracker.defense.zero_()

    def _control(self):
        # Feed the intended posture into the tracker preview so the balance
        # policy can coordinate the hips, shoulders and feet with the lean.
        roll, pitch, cover, dip = self.guard.unbind(1)
        pose = torch.zeros_like(self.tracker.defense)
        pose[:, 13] = roll
        pose[:, 14] = pitch
        for hip, shoulder in ((0, 15), (6, 22)):
            pose[:, hip] = -0.5 * dip
            pose[:, hip + 3] = dip
            pose[:, hip + 4] = -0.5 * dip
            pose[:, shoulder] = -0.80 * cover
            pose[:, shoulder + 3] = -0.60 * cover
        self.tracker.defense.copy_(pose[:, self.tracker.to_policy])
        super()._control()
        # Bounded additive waist reference, before delayed AGILE motor torques.
        waist = self.targets[:, 13:15]
        waist.copy_(
            torch.where(self.slip != 0, (waist + self.slip).clamp(-0.46, 0.46), waist)
        )

        # Back off approaching soft stops in the reference only. The joint
        # limits, speed and effort envelopes and physics state are unchanged.
        j = self.protected
        lo, hi = self.bounds[j].unbind(1)
        look = self.q[:, 7:][:, j] + 0.032 * self.v[:, 6:][:, j]
        req = self.targets[:, j]
        pad = self.reserve
        upper = (look - hi + pad).clamp_min(0)
        lower = (lo + pad - look).clamp_min(0)
        adjusted = req.clamp(
            min=(lo + pad + 1.6 * lower).clamp_max(0),
            max=(hi - pad - 1.6 * upper).clamp_min(0),
        )
        w = ((upper + lower) / (pad + 0.00001)).clamp(0, 1)
        self.targets[:, j] = torch.where(pad > 0, torch.lerp(req, adjusted, w), req)

    def _physics(self):
        super()._physics()
        self.facts.zero_()
        self.rules.launch(
            "gather",
            self.d.naconmax,
            *self.contact_args[:3],
            self.tags,
            self.seen,
            self.facts,
            self.tick,
            self.model.ngeom,
            self.d.naconmax,
        )
        self.rules.launch(
            "judge",
            self.n,
            self.states,
            self.facts,
            self.tags,
            self.events,
            self.q,
            self.body_pos,
            self.cvel,
            self.tracker.skill,
            self.tracker.frame,
            self.active,
            self.tick,
            self.totals,
            self.done,
            self.status,
            self.n,
            self.model.ngeom,
            self.model.nbody,
            50 * self.substeps,
            self.height,
        )

    def check(self):
        result = super().check()
        if self.status.any():
            raise ValueError(f"Referee error {self.status.unique().tolist()}")
        return result


class ReferenceMatch(Combat):
    def __init__(self, n, round_ticks=600, *, fast=False, diagnostics=False):
        super().__init__(RefereeArena(n, fast, diagnostics), round_ticks)
        if fast:
            for name in REFINED:
                i = self.names.index(name)
                old = self.names.index(name.split("@")[0])
                self.features[i].copy_(self.features[old])
                self.plans.masked_fill_(self.plans == old, i)

    def execute(self, choices, accept):
        a = self.a
        a.lane[:, 3].masked_fill_(accept, -1.0)
        a.lane[:, 6].masked_fill_(accept, 0.0)
        a.tracker.start(a.q, choices, accept)
        before = a.lane[:, 1].clone()
        a.previous.copy_(a.geom[:, a.landmarks])
        falls = a.totals[:, 1].clone()
        a.step(1)
        self.elapsed += 1
        self.fallen.copy_(a.totals[:, 2].bool())
        self.recent.mul_(0.94).add_((a.lane[:, 1] - before) / 5)
        a.score[:, 0].copy_(a.totals[:, 0])
        a.score[:, 1].copy_(a.lane[:, 1])
        self.delta.copy_(a.score[:, 0] - self.previous_points)
        self.previous_points.copy_(a.score[:, 0])
        self.new_falls = a.totals[:, 1] - falls
        a.done.logical_or_(self.elapsed[::2] >= self.round_ticks)
        self.terminal = a.done.repeat_interleave(2).float()
        return accept

    def assign_reward(self):
        self.a.rules.launch(
            "normalized",
            2 * self.n,
            self.delta,
            self.new_falls,
            self.reward,
            2 * self.n,
        )
