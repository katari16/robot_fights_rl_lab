"""Shared arena, simulation-only observation and lightweight worker inference."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.env import SkillDecisionEnv
from fighter.world import World

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "fighter/output/state_league"
ACTIONS = ("hold", "guard", "left_punch", "right_punch", "right_kick")
# 108 original values + opponent state (9 + 58 + 1 + 7) + 3 relative base
# + two sets of five link velocities + two scoring flags.
WIDTH = 218
SCHEMA = "g1-duel-state-v1"
REFERENCE = ROOT / "fighter/checkpoints/agile_1024/initial.zip"
PREVIOUS = ROOT / "fighter/checkpoints/agile_1024/round_03.zip"
RIVALS = ("reference", "previous", "scripted", "random", *ACTIONS[2:])


def contract():
    skills = ROOT / "fighter/skills"
    return {
        "schema": SCHEMA,
        "width": WIDTH,
        "actions": list(ACTIONS),
        "robot_model": "boxing_agile",
        "skills_sha256": {
            s: hashlib.sha256((skills / (s + ".npz")).read_bytes()).hexdigest()
            for s in ACTIONS[1:]
        },
    }


def state(env, side):
    """Pose relative to the controlled pelvis. No lookahead or next action."""
    w, d = env.world, env.world.data
    other = 1 - side
    q, v = d.qpos.reshape(2, 36), d.qvel.reshape(2, 35)
    inv = Rotation.from_quat(q[side, [4, 5, 6, 3]]).inv()
    rot = inv * Rotation.from_quat(q[other, [4, 5, 6, 3]])
    c = w.controllers[other]
    phase = min(c.frame / len(w.clips[c.skill]["joint_pos"]), 1.0)
    # MuJoCo cvel contains angular and linear velocity about the subtree COM.
    # Shift its reference to each body origin before changing the frame.
    ids = np.asarray([env.key_bodies[side], env.key_bodies[other]]).ravel()
    offsets = d.xpos[ids] - d.subtree_com[w.model.body_rootid[ids]]
    velocities = d.cvel[ids, 3:] + np.cross(d.cvel[ids, :3], offsets)
    x = np.concatenate(
        (
            env.observe(side),
            rot.as_matrix()[:, :2].reshape(-1),
            inv.apply(v[other, :3] - v[side, :3]) / 3,
            q[other, 7:] / 3,
            v[other, 6:] / 20,
            [q[other, 2]],
            # The isolated footwork trial adds one unknown action. A legacy
            # opponent still sees the motion and phase, with no skill bit set.
            np.asarray([c.skill == name for name in ACTIONS]),
            [phase, w.ready(other)],
            inv.apply(q[other, :3] - q[side, :3]),
            inv.apply(velocities - v[side, :3]).reshape(-1) / 4,
            [w.scored[side], w.scored[other]],
        )
    ).astype(np.float32)
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError(f"Bad league observation {x.shape}")
    return x.clip(-10, 10)


def forward(weights, obs):
    for i in range(0, len(weights), 2):
        obs = weights[i] @ obs + weights[i + 1]
        if i + 2 < len(weights):
            obs = np.tanh(obs)
    if not np.isfinite(obs).all():
        raise FloatingPointError("Invalid skill scores")
    return obs


def exported(path):
    with np.load(path, allow_pickle=False) as f:
        if json.loads(str(f["contract"])) != contract():
            raise ValueError("Skill library or observation contract changed")
        weights = tuple(f[f"p{i}"].copy() for i in range(6))
    expected = (
        (128, WIDTH),
        (128,),
        (128, 128),
        (128,),
        (len(ACTIONS), 128),
        (len(ACTIONS),),
    )
    if any(
        w.shape != shape or w.dtype != np.float32 or not np.isfinite(w).all()
        for w, shape in zip(weights, expected, strict=True)
    ):
        raise ValueError("Invalid selector weights")
    if forward(weights, np.zeros(WIDTH, np.float32)).shape != (len(ACTIONS),):
        raise ValueError("Invalid selector")
    return weights


def constant(skill):
    """A fixed request using the same viewer format and decision clock as the learners."""
    bias = np.zeros(len(ACTIONS), dtype=np.float32)
    bias[ACTIONS.index(skill)] = 1
    return (
        *[
            np.zeros(shape, dtype=np.float32)
            for shape in ((128, WIDTH), 128, (128, 128), 128, (len(ACTIONS), 128))
        ],
        bias,
    )


@dataclass(frozen=True)
class Opening:
    """Request a sequence at legal decision boundaries, then use a frozen selector."""

    moves: tuple[int, ...]
    weights: tuple


class Frozen:
    def __init__(self, env, side, weights, decide=None):
        self.decide = decide
        self.decisions = 0
        self.opening = iter(())
        if isinstance(weights, Opening):
            self.opening = iter(weights.moves)
            weights = weights.weights
        self.env, self.side, self.weights = env, side, weights

    def predict(self, observation, *, action_masks, deterministic=True):
        if not action_masks[1]:
            return 0, None
        move = next(self.opening, None)
        if move is not None:
            return move, None
        if isinstance(self.weights, int):
            return self.weights, None
        obs = (
            observation
            if self.weights[0].shape[1] == 108
            else state(self.env, self.side)
        )
        scores = forward(self.weights, obs)
        if self.decide is not None:
            action = self.decide(obs, scores, self.decisions)
            self.decisions += 1
            if not action_masks[action]:
                raise ValueError("Opponent requested a masked action")
            return action, None
        return int(scores.argmax()), None


def make_arena(backend="mujoco"):
    world = World(robot_model="boxing_agile", backend=backend, robot_contacts=True)
    env = SkillDecisionEnv(world=world, episode_seconds=30, skills=ACTIONS)
    env.snapshot_deterministic = True
    return env


def bout(
    env,
    policy,
    rival,
    opponent,
    seed,
    side,
    explore=0.0,
    seconds=30,
    *,
    decide=None,
    opponent_decide=None,
):
    """Collect complete, variable-duration skill decisions. Terminal targets never bootstrap."""
    if rival in ("scripted", "random"):
        env.opponent_mode = rival
        env.pool = []
    else:
        env.opponent_mode = "snapshot"
        env.pool = [Frozen(env, 1 - side, opponent, opponent_decide)]
    env.episode_steps = round(seconds / 0.2)
    obs, _ = env.reset(seed=seed, options={"side": side})
    rng = np.random.default_rng(seed + 10000000)
    start = float(env.world.data.qpos[36] - env.world.data.qpos[0])
    rows = []
    prefix = ()
    if isinstance(policy, Opening):
        prefix, policy = policy.moves, policy.weights
    while True:
        x = state(env, side)
        scores = forward(policy, obs if policy[0].shape[1] == 108 else x)
        if decide is not None:
            action = decide(x, scores, len(rows))
        elif len(rows) < len(prefix):
            action = prefix[len(rows)]
        elif isinstance(explore, tuple):
            pivot, shift = explore
            action = (
                int(scores.argmax()) + (shift if len(rows) == pivot else 0)
            ) % len(ACTIONS)
        elif explore < 0:
            prob = np.exp(scores.astype(float) - scores.max())
            action = int(rng.choice(len(prob), p=prob / prob.sum()))
        else:
            action = (
                int(rng.integers(len(ACTIONS)))
                if rng.random() < explore
                else int(scores.argmax())
            )
        if not env.action_masks()[action]:
            raise RuntimeError("Decision made while robot was busy")
        obs, r, done, truncated, info = env.step(action)
        if truncated:
            raise RuntimeError("Unexpected time-limit truncation")
        rows.append((x, action, r, info["elapsed_control_ticks"]))
        if done:
            break
    record = {
        "seed": seed,
        "side": side,
        "rival": rival,
        "outcome": info["outcome"],
        "points": info["score"][side],
        "against": info["score"][1 - side],
        "fell": bool(info["falls"][side]),
        "ring_out": bool(info["ring_out"][side]),
        "separation": round(start, 5),
        "ticks": env.world.steps,
        "actions": [a for _, a, _, _ in rows],
    }
    if hasattr(env, "transfer_record"):
        record.update(env.transfer_record())
    return rows, record
