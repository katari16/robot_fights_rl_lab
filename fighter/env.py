"""Gymnasium skill selection above two frozen GigaBrain controllers."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.spatial.transform import Rotation

from fighter.world import World

ORDER = (
    "hold",
    "guard",
    "left_punch",
    "right_punch",
    "left_kick",
    "right_kick",
    "step_forward",
    "step_back",
    "guard_livestream",
)


class SkillFightEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        world=None,
        episode_seconds=30.0,
        opponent="mixed",
        separation=(0.55, 0.75),
        opponent_weights=(0.2, 0.3, 0.5),
        skills=None,
    ):
        super().__init__()
        self.world = world or World()
        self.names = (
            tuple(skills)
            if skills is not None
            else tuple(n for n in ORDER if n in self.world.clips)
        )
        if (
            not self.names
            or self.names[0] != "hold"
            or len(set(self.names)) != len(self.names)
            or any(n not in self.world.clips for n in self.names)
        ):
            raise ValueError("Invalid ordered skill set")
        self.action_space = spaces.Discrete(len(self.names))
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(103 + len(self.names),), dtype=np.float32
        )
        self.episode_steps = round(episode_seconds / 0.2)
        if self.episode_steps < 1 or opponent not in (
            "mixed",
            "hold",
            "random",
            "snapshot",
            "scripted",
        ):
            raise ValueError("Invalid episode length or opponent")
        self.separation = separation
        self.opponent_mode = opponent
        self.opponent_weights = np.asarray(opponent_weights, dtype=float)
        if (
            self.opponent_weights.shape != (3,)
            or np.any(self.opponent_weights < 0)
            or not np.isclose(self.opponent_weights.sum(), 1)
        ):
            raise ValueError("Opponent weights must be three nonnegative probabilities")
        self.pool = []
        self.opponent_policy = None
        self.agent_side = 0
        self.low_ticks = 10
        self.fallen_ticks = np.zeros(2, dtype=int)
        self.decisions = 0
        self.recording = None
        self.physics_ticks_total = 0
        self.key_bodies = [
            [
                self.world.model.body(f"g1_{i}/{name}").id
                for name in (
                    "torso_link",
                    "left_wrist_yaw_link",
                    "right_wrist_yaw_link",
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                )
            ]
            for i in range(2)
        ]

    def masks_for(self, i):
        mask = np.zeros(len(self.names), dtype=bool)
        mask[0] = True
        if self.world.ready(i):
            mask[:] = True
        return mask

    def action_masks(self):
        return self.masks_for(self.agent_side)

    def observe(self, i):
        d = self.world.data
        q = d.qpos[36 * i : 36 * i + 36]
        v = d.qvel[35 * i : 35 * i + 35]
        r = Rotation.from_quat(q[[4, 5, 6, 3]])
        other = 1 - i
        relative = r.inv().apply(d.xpos[self.key_bodies[other]] - q[:3])
        relative_self = r.inv().apply(d.xpos[self.key_bodies[i]] - q[:3])
        c = self.world.controllers[i]
        onehot = np.zeros(len(self.names))
        onehot[self.names.index(c.skill)] = 1
        progress = min(c.frame / max(len(self.world.clips[c.skill]["joint_pos"]), 1), 1)
        obs = np.r_[
            r.inv().apply([0, 0, -1]),
            r.inv().apply(v[:3]) / 3,
            v[3:6] / 5,
            q[7:] / 3,
            v[6:] / 20,
            relative.ravel() / 3,
            relative_self.ravel() / 2,
            q[2],
            self.world.score[i] / 10,
            self.world.score[other] / 10,
            progress,
            float(self.world.ready(i)),
            self.decisions / max(self.episode_steps, 1),
            onehot,
        ]
        return np.clip(obs, -10, 10).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.agent_side = int(options.get("side", self.np_random.integers(2)))
        self.world.reset(
            float(options.get("separation", self.np_random.uniform(*self.separation))),
            **(
                {"actuator_seed": int(self.np_random.integers(2**31))}
                if self.world.motors is not None
                else {}
            ),
        )
        self.fallen_ticks[:] = 0
        self.decisions = 0
        self.opponent_policy = None
        if self.opponent_mode == "mixed":
            kind = self.np_random.choice(
                ["hold", "random", "snapshot"], p=self.opponent_weights
            )
        else:
            kind = self.opponent_mode
        if kind == "snapshot" and self.pool:
            self.opponent_policy = self.pool[
                int(self.np_random.integers(len(self.pool)))
            ]
        self.opponent_kind = (
            kind if kind != "snapshot" or self.opponent_policy is not None else "random"
        )
        return self.observe(self.agent_side), {
            "opponent": self.opponent_kind,
            "side": self.agent_side,
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid skill ID")
        own = self.agent_side
        other = 1 - own
        before = self.world.score.copy()
        if self.opponent_policy is not None:
            other_action = int(
                self.opponent_policy.predict(
                    self.observe(other),
                    action_masks=self.masks_for(other),
                    deterministic=getattr(self, "snapshot_deterministic", False),
                )[0]
            )
        elif self.opponent_kind == "hold":
            other_action = 0
        elif self.opponent_kind == "scripted":
            # Held-out cyclic attacker, never included in the training mixture.
            attacks = [
                self.names.index(n)
                for n in ("left_punch", "right_punch", "right_kick")
                if n in self.names
            ]
            other_action = (
                attacks[(self.decisions // 20) % len(attacks)]
                if attacks and self.world.ready(other)
                else 0
            )
        else:
            other_action = int(
                self.np_random.choice(np.flatnonzero(self.masks_for(other)))
            )
        # Both selectors must observe the same instant, before either request
        # changes the active skill, phase or action mask.
        if self.action_masks()[int(action)]:
            self.world.command(own, self.names[int(action)])
        self.world.command(other, self.names[other_action])
        for _ in range(self.low_ticks):
            self.world.step()
            if self.recording is not None:
                self.recording.append(
                    (
                        self.world.data.qpos.copy(),
                        self.world.score.copy(),
                        [c.skill for c in self.world.controllers],
                    )
                )
            for i in range(2):
                self.fallen_ticks[i] = (
                    0 if self.world.upright(i) else self.fallen_ticks[i] + 1
                )
        self.decisions += 1
        self.physics_ticks_total += self.low_ticks
        fallen = self.fallen_ticks >= 75
        outside = np.array(
            [
                abs(self.world.data.qpos[36 * i]) > 2.2
                or abs(self.world.data.qpos[36 * i + 1]) > 1.5
                for i in range(2)
            ]
        )
        lost = fallen | outside
        match_over = bool(lost.any())
        clock_expired = self.decisions >= self.episode_steps
        # The clock is part of this finite-horizon game. Its outcome is terminal,
        # not a time-limit truncation eligible for value bootstrapping.
        terminated = match_over or clock_expired
        truncated = False
        delta = self.world.score - before
        reward = float(delta[own] - delta[other])
        # Bounded physical scoring; no reward for requested motions or proximity.
        outcome = 0
        if match_over:
            outcome = int(lost[other]) - int(lost[own])
        elif clock_expired:
            outcome = int(np.sign(self.world.score[own] - self.world.score[other]))
        if terminated or truncated:
            reward += 5 * outcome
        info = {
            "score": self.world.score.tolist(),
            "outcome": outcome,
            "side": own,
            "opponent": self.opponent_kind,
            "falls": fallen.tolist(),
            "ring_out": outside.tolist(),
            "contacts": len(self.world.events),
            "peak_contact_force_n": self.world.peak_contact_force,
        }
        return self.observe(own), reward, terminated, truncated, info


class SkillDecisionEnv(SkillFightEnv):
    """Collect a learning sample only when the agent can choose another move.

    Physics and the opponent still advance at their original rates. Rewards
    accumulate without discount inside a skill. With gamma=1 this preserves
    the finite match's undiscounted return, while removing forced hold samples.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        elapsed = self.low_ticks
        while not (terminated or truncated) and not self.world.ready(self.agent_side):
            obs, extra, terminated, truncated, info = super().step(0)
            reward += extra
            elapsed += self.low_ticks
        info["elapsed_control_ticks"] = elapsed
        return obs, reward, terminated, truncated, info


class FixedSkillOpponent:
    """A frozen training opponent that repeats one legal strike."""

    def __init__(self, names, skill):
        self.action = names.index(skill)
        self.skill = skill

    def predict(self, observation, *, action_masks, deterministic=False):
        return (self.action if action_masks[self.action] else 0), None
