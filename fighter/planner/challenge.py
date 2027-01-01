"""Matched G1 rounds against a frozen PufferLib 5 planner in MuJoCo Warp."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from fighter.worker import PlannerWorker

from . import STORE
from .evaluate import weights
from .puffer5 import WIDTH, Trainer
from .repertoire import COMMANDS, Combat, checked_combat
from .spar import TICKS, outcomes

PROTOCOL = "rsl.impact32.v1"
OPPONENT = "Impact 32"
CHECKPOINT = STORE / "combat33_impact/step_000032.npz"
WEIGHTS = "4fafdb05e2fc36cd844398edba3d9feb64aaae6b0c2c6cee0068b08bb4d3122c"
MOTIONS = "3e1378d77edea47557c3fdb1bafd88940d1b5b4d4f5e12682c6f7c5bf1d7a24b"
EXPERIMENT = (
    Path(__file__).resolve().parents[2]
    / "docs/experiments/fighter/native5/velocity/motions.json"
)
# Each tuple defines separation in metres, motor delay seed and yaw in radians.
STARTS = (
    (0.41, 7316813, -0.07),
    (0.56, 2409283, 0.11),
    (0.67, 8316301, -0.13),
    (0.83, 4808111, 0.04),
)
N = 2 * len(STARTS)


def contract():
    from evaluation.run import EXPECTED_DOF_NAMES

    return {
        "protocol": PROTOCOL,
        "opponent": OPPONENT,
        "weights_sha256": WEIGHTS,
        "type": "float32",
        "inputs": {"obs": [1, WIDTH], "mask": [1, 33]},
        "outputs": {"logits": [1, 33]},
        "selection": "Highest finite logit among mask=1, lowest index on ties. Absolute limit 1e6. Index 0 is always legal.",
        "memory": "Optional state_NAME inputs and next_NAME outputs with identical fixed float32 shapes. Zeroed per bout, updated at 50 Hz including busy ticks.",
        "physics_hz": 500,
        "policy_hz": 50,
        "ticks": TICKS,
        "commands": COMMANDS,
        "starts_m_seed_rad": STARTS,
        "joint_order": list(EXPECTED_DOF_NAMES),
        "coordinates": "Observer heading frame unless specified. Positions relative to arena centre. Values clipped to [-10,10]. Slices exclude the end index. Pairs are self then opponent.",
        "body_blocks": {"self": "0:86", "opponent": "86:172"},
        "body_offsets": {
            "0:2": "xy / 2",
            "2": "height",
            "3:9": "first two rotation columns, row major",
            "9:12": "linear velocity / 3",
            "12:15": "body angular velocity / 5",
            "15:44": "joint angles / 3",
            "44:73": "joint velocities / 20",
            "73:82": "left hand, right hand and right foot offsets from pelvis, xyz",
            "82": "upright cosine",
            "83": "ready",
            "84": "clip phase",
            "85": "down ticks / 75, capped at 1",
        },
        "shared": {
            "172:184": "two blocks of forward, left, turn, left hand, right hand, leg",
            "184:202": "two blocks of left hand, right hand, right foot velocity xyz / 5",
            "202:206": "front, left, rear, right wall distance / 4",
            "206:208": "opponent relative xy / 2",
            "208": "distance / 2",
            "209:211": "points / 10",
            "211:213": "point increments",
            "213:215": "recent impulse / 5, decay 0.94 per tick",
            "215:217": "nonnegative contact age / 100 ms",
            "217:219": "down flags",
            "219:221": "active guard",
            "221": "time remaining fraction",
            "222": "point lead / 10",
        },
    }


def verify(path):
    with np.load(path, allow_pickle=False) as data:
        if hashlib.sha256(data["weights"].tobytes()).hexdigest() != WEIGHTS:
            raise ValueError("This benchmark requires the frozen Impact 32 weights")


def report(frames, lost, names):
    # Frame 0 is the opening pose. Decisions in frame t produce that pose.
    bouts = []
    for i, world in enumerate(frames):
        gap, seed, yaw = STARTS[i // 2]
        seat = i % 2
        world = world[world[:, -1] > 0]
        if not len(world) or not np.isfinite(world).all():
            raise ValueError("Invalid replay")
        points = world[-1, 72:74].astype(int)
        winner = int(outcomes(points[None], lost[i : i + 1])[0]) * (
            1 if seat == 0 else -1
        )
        flagged = bool(world[-1, 82:84].max() >= 0.02 or world[-1, 84:86].max() > 1)
        bouts.append(
            {
                "seed": seed,
                "gap_m": gap,
                "yaw_rad": yaw,
                "seat": seat,
                "flagged": flagged,
                "result": {1: "win", 0: "draw", -1: "loss"}[winner],
                "reason": "fall or exit" if lost[i].any() else "points",
                "lost": lost[i].tolist(),
                "points": points.tolist(),
                "impulse_ns": world[-1, 74:76].round(3).tolist(),
                "limit_rad": world[-1, 82:84].round(5).tolist(),
                "speed_ratio": world[-1, 84:86].round(4).tolist(),
                "ticks": len(world) - 1,
                "qpos": world[:, :72].round(6).tolist(),
                "scores": world[:, 72:74].astype(int).tolist(),
                "actions": world[:, 76:78].astype(int).tolist(),
                "started": world[:, 78:80].astype(int).tolist(),
                "clips": world[:, 80:82].astype(int).tolist(),
            }
        )
    counts = {
        label: sum(b["result"] == key for b in bouts)
        for key, label in (("win", "wins"), ("draw", "draws"), ("loss", "losses"))
    }
    counts["score"] = (counts["wins"] + 0.5 * counts["draws"]) / len(bouts)
    counts["flags"] = sum(b["flagged"] for b in bouts)
    return {
        "bouts": bouts,
        "clips": list(names),
        "commands": COMMANDS,
        "hz": 50,
        "opponent": OPPONENT,
        "weights_sha256": WEIGHTS,
        "order": "All pairs are in physical seat order. seat is the challenger's zero-based index.",
    }, counts


class League:
    """One simulator thread owns the GPU stream and the native trainer."""

    backend = "MuJoCo Warp · PufferLib 5"

    def __init__(self, path=CHECKPOINT):
        verify(path)
        self.path = path
        self.trainer = None
        self.matches = {}

    def prepare(self, mode):
        if mode not in self.matches:
            if mode == "ranked":
                a, enabled = checked_combat(N, revised=True)
                if a.repertoire.digest != MOTIONS or enabled != list(range(33)):
                    raise ValueError("Incompatible ranked motion library")
                match = Combat(a, TICKS, enabled)
            elif mode in ("practice", "refined"):
                from .velocity_final import experimental_combat

                path = (
                    EXPERIMENT
                    if mode == "practice"
                    else EXPERIMENT.parent / "followup/candidates.json"
                )
                match = experimental_combat(N, path)
            else:
                raise ValueError("Unknown match mode")
            self.matches[mode] = match
        if self.trainer is None:
            t = Trainer(2 * N, horizon=256)
            t.actions_registry = COMMANDS
            weights(t, self.path)
            self.initial = t.state()
            self.trainer = t
        self.trainer.restore(self.initial, 0)
        return self.matches[mode]

    def play(self, raw, mode, progress):
        progress(0, "Loading arena", 0.01)
        m = self.prepare(mode)
        a, t = m.a, self.trainer
        gaps, seeds, yaws = zip(*STARTS, strict=True)
        m.start(np.repeat(gaps, 2), np.repeat(seeds, 2), np.repeat(yaws, 2))
        ids = torch.arange(N, device=m.device)
        own = 2 * ids + ids % 2
        trace = []

        def capture(actions, live):
            trace.append(
                torch.cat(
                    (
                        a.q.view(N, 72),
                        a.score[:, 0].view(N, 2),
                        a.score[:, 1].view(N, 2),
                        actions.view(N, 2),
                        m.started.view(N, 2),
                        a.tracker.skill.view(N, 2),
                        a.safety[:, 2].view(N, 2),
                        a.safety[:, 1].view(N, 2),
                        live[:, None],
                    ),
                    1,
                )
            )

        capture(torch.zeros_like(m.ids), ~a.done)
        with PlannerWorker(raw) as worker:
            for tick in range(TICKS):
                if tick % 25 == 0:
                    progress(tick, "Fighting", 0.04 + 0.93 * tick / TICKS)
                obs, mask, _ = m.observe()
                if t.row == t.horizon:
                    t.row = 0
                _, logits = t.forward(t.row, obs, m.reward, m.terminal, mask.byte())
                act = logits.argmax(1)
                # Same pre-step observations for both policies. No opponent action leakage.
                batch = torch.cat((obs[own], mask[own]), 1).cpu().numpy()
                choices = worker.predict(batch[:, :WIDTH], batch[:, WIDTH:])
                act[own] = torch.as_tensor(choices, device=m.device)
                live = ~a.done
                m.advance(act, mask)
                capture(act, live)
                if a.done.all():
                    break
        physics = a.check()
        if m.errors.any() or not a.done.all():
            raise ValueError("Illegal command or incomplete bout")
        progress(tick, "Saving replays", 0.98)
        result, summary = report(
            torch.stack(trace, 1).double().cpu().numpy(),
            a.lost.view(N, 2).cpu().numpy(),
            m.names,
        )
        result.update(
            physics=physics,
            motion_sha256=a.repertoire.digest,
            punch_adapters=a.punch_hashes,
        )
        return result, summary
