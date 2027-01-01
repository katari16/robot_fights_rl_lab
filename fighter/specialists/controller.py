"""Proprioceptive specialist inference and bumpless GigaBrain handoffs in MuJoCo."""

import hashlib
import json
from collections import deque

import numpy as np
from evaluation.run import EXPECTED_DOF_NAMES
from scipy.spatial.transform import Rotation
from scipy.special import expit

from fighter.controller import Controller
from fighter.specialists import RETARGETED, REVISION, ROOT, SKILLS, STRIKES


def rotation(q):
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def yaw(mat):
    return Rotation.from_euler("z", np.arctan2(mat[1, 0], mat[0, 0])).as_matrix()


class Actor:
    """The two upstream SiLU networks, evaluated without a GPU or a pickle."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        self.reference = json.loads(str(arrays.pop("reference")))
        if self.reference.get("protocol") == 2:
            from fighter.specialists.residual import BOUND

            if self.reference.get("residual") != BOUND:
                raise ValueError("Incompatible residual bound")
        elif self.reference.get("protocol") != 1:
            raise ValueError("Unknown actor protocol")
        self.iteration = int(arrays.pop("iteration"))
        self.skill = self.reference["name"]
        retargeted = self.reference.get("source") == "retargeted_v2"
        if (
            self.skill not in (STRIKES if retargeted else SKILLS)
            or self.reference["upstream"] != REVISION
            or arrays.pop("joints").tolist() != list(EXPECTED_DOF_NAMES)
        ):
            raise ValueError("Unexpected specialist contract")
        source = (RETARGETED if retargeted else ROOT / "fighter/skills") / (
            self.skill + ".npz"
        )
        if hashlib.sha256(source.read_bytes()).hexdigest() != self.reference["sha256"]:
            raise ValueError("Reference fingerprint mismatch")
        if any(not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Nonfinite actor")
        self.goals = arrays["goals"]
        self.torso = arrays["torso"]
        self.q0 = arrays["q0"]
        self.scale = arrays["action_scale"]
        self.frames = self.reference["frames"]
        if (
            self.goals.shape != (self.frames, 680)
            or self.torso.shape != (self.frames, 4)
            or self.scale.shape != (29,)
            or self.q0.shape != (29,)
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Unexpected action or reference dimensions")
        self.params = arrays
        actual = self.action(arrays["test_obs"][0], 0, np.eye(3)[:, :2].ravel())
        self.parity_error = float(np.max(abs(actual - arrays["test_action"][0])))
        if not np.allclose(actual, arrays["test_action"][0], atol=2e-3, rtol=3e-3):
            raise ValueError(f"GPU and CPU actions disagree by {self.parity_error}")

    def mlp(self, key, x):
        for i in (0, 2, 4, 6):
            prefix = f"{key}.mlp.net.{i}."
            x = self.params[prefix + "weight"] @ x + self.params[prefix + "bias"]
            if i < 6:
                x = x * expit(x)
        return x

    def action(self, obs, frame, anchor):
        goal = np.concatenate((self.goals[frame], anchor)).astype(np.float32)
        z = np.tanh(
            self.mlp("encoders.motion", goal * self.params["encoders.motion.scale"])
        )
        o = obs.astype(np.float32) * self.params["decoder.scale"]
        action = self.mlp("decoder", np.concatenate((z, o)))
        if self.reference["protocol"] == 2:
            from fighter.specialists.residual import residual_action

            action = residual_action(action, goal, self.scale)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise FloatingPointError("Invalid specialist action")
        return action


SUPPORT = "gigabrain_limb_v1"
LIMB_JOINTS = {
    "left_punch": slice(15, 22),
    "right_punch": slice(22, 29),
    "right_kick": slice(6, 12),
    "right_knee": slice(6, 12),
}


def assisted_target(actor, current, base, target, alpha):
    """Keep GigaBrain in control of stance and add the learned limb correction."""
    limb = LIMB_JOINTS[actor.skill]
    correction = target - actor.q0 - actor.goals[current, :29]
    result = base.copy()
    result[limb] += 0.35 * alpha * correction[limb]
    return result


class Handoff(Controller):
    """Keep the original controller observing throughout a specialist request."""

    BLEND = 10
    SETTLE = 12
    TIMEOUT = 50

    def __init__(self, policy, library, actor, torso):
        self.actors = actor if isinstance(actor, dict) else {actor.skill: actor}
        if not self.actors or any(
            k != a.skill or k not in SKILLS for k, a in self.actors.items()
        ):
            raise ValueError("Invalid skill mapping")
        self.torso = torso
        super().__init__(policy, library)

    def reset(self):
        super().reset()
        self.history = deque(maxlen=10)
        self.active = False
        self.aborted = False
        self.returned = False
        self.tick = 0
        self.quiet = 0
        self.alpha = 0.0
        self.release = None
        self.raw = np.zeros(29)

    @property
    def busy(self):
        return self.active or super().busy

    def start(self, skill, qpos):
        if skill not in self.actors:
            return super().start(skill, qpos)
        if self.busy or not super().start("hold", qpos):
            return False
        self.skill = skill
        self.actor = self.actors[skill]
        self.assisted = getattr(self.actor, "support", None) == SUPPORT
        if self.assisted and (
            self.actor.reference["protocol"] != 2
            or self.actor.reference["tempo"] != 1
            or self.actor.frames != len(self.library[skill]["joint_pos"])
        ):
            raise ValueError("Assistance requires a residual on the original reference")
        self.active = True
        self.aborted = self.returned = False
        self.tick = self.quiet = 0
        self.release = None
        self.raw = np.zeros(29)
        self.history.clear()
        self.align = None
        return True

    def step(self, qpos, qvel, qacc):
        if not self.active:
            return super().step(qpos, qvel, qacc)
        # Keep a live recurrent nominal policy. Never reset physics, delays or its cache.
        requested = self.skill
        self.skill = requested if self.assisted else "hold"
        try:
            base = super().step(qpos, qvel, qacc)
        finally:
            self.skill = requested
        actor = self.actor
        current = min(self.tick, actor.frames - 1)
        torso = self.torso()
        ref = rotation(actor.torso[current])
        if self.align is None:
            self.align = yaw(torso) @ yaw(ref).T
        anchor = (torso.T @ self.align @ ref)[:, :2].ravel()
        mat = rotation(qpos[3:7])
        sample = (
            qpos[7:] - actor.q0,
            qvel[6:].copy(),
            qvel[3:6].copy(),
            -mat[2],
            self.raw,
        )
        if not self.history:
            self.history.extend([sample] * 10)
        else:
            self.history.append(sample)
        # SuperMimic flattens the history per observation term, oldest first.
        obs = np.concatenate(
            [np.concatenate(group) for group in zip(*self.history, strict=True)]
        )
        self.raw = actor.action(obs, current, anchor)
        target = actor.q0 + actor.scale * self.raw
        stable = (
            qpos[2] > 0.68
            and mat[2, 2] > np.cos(np.deg2rad(12))
            and np.linalg.norm(qvel[:2]) < 0.35
        )
        self.quiet = self.quiet + 1 if stable else 0
        if self.release is None:
            if (
                qpos[2] < 0.55
                or mat[2, 2] < 0.70
                or self.tick >= actor.frames + self.TIMEOUT
            ):
                self.aborted = True
                self.release = self.tick
            elif self.tick >= actor.frames - self.BLEND and self.quiet >= self.SETTLE:
                self.release = self.tick
        alpha = min(1.0, (self.tick + 1) / self.BLEND)
        if self.release is not None:
            previous = min(1.0, self.release / self.BLEND)
            alpha = previous * max(
                0.0, 1.0 - (self.tick - self.release + 1) / self.BLEND
            )
        self.alpha = alpha * alpha * (3 - 2 * alpha)
        self.tick += 1
        # The league reads progress relative to the original clip length.
        self.frame = round(
            self.tick * len(self.library[requested]["joint_pos"]) / actor.frames
        )
        if self.release is not None and self.alpha == 0:
            self.active = False
            self.returned = not self.aborted
            self.skill = "hold"
            self.frame = 0
            return base
        if self.assisted:
            result = assisted_target(actor, current, base, target, self.alpha)
            self.raw = (result - actor.q0) / actor.scale
            return result
        return base + self.alpha * (target - base)
