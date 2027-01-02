"""Batched SuperMimic residual inference for the contact lab. Simulation only."""

import hashlib

import numpy as np
import torch
from evaluation.run import EXPECTED_DOF_NAMES
from torch.nn import functional as F

from fighter.specialists.controller import LIMB_JOINTS, Actor
from fighter.specialists.residual import BOUND

from .tracker import rotation


def yaw_matrix(mat):
    x, y = F.normalize(mat[..., :2, 0], dim=-1).unbind(-1)
    z = torch.zeros_like(x)
    return torch.stack((x, -y, z, y, x, z, z, z, z + 1), -1).unflatten(-1, (3, 3))


class Specialist:
    """The exported motion encoder, actor and ten-frame proprioceptive history."""

    def __init__(self, path, count, device, mirror=False):
        actor = Actor(path)
        if actor.reference["protocol"] != 2 or actor.reference["tempo"] != 1:
            raise ValueError("Require a bounded residual on the original clip")
        self.mirror = bool(mirror)
        if mirror and actor.skill != "left_punch":
            raise ValueError("Only mirror a left punch")
        self.name = "right_punch" if mirror else actor.skill
        if mirror:
            self.reflect = Reflection(device)
        self.limb = LIMB_JOINTS[actor.skill]
        self.iteration = actor.iteration
        self.reference_sha = actor.reference["sha256"]
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.frames = actor.frames
        self.peak = actor.reference["peak"]
        self.p = {
            k: torch.as_tensor(x, dtype=torch.float32, device=device)
            for k, x in actor.params.items()
        }
        self.q0 = self.p["q0"]
        self.scale = self.p["action_scale"]
        self.torso = rotation(self.p["torso"])
        self.history = self.q0.new_zeros(count, 10, 93)
        self.raw = self.q0.new_zeros(count, 29)
        self.align = self.q0.new_zeros(count, 3, 3)
        anchor = torch.eye(3, device=device)[:, :2].flatten()[None]
        raw = self.infer(self.p["test_obs"][:1], self.p["goals"][:1], anchor)
        expected = actor.action(
            actor.params["test_obs"][0], 0, np.eye(3)[:, :2].ravel()
        )
        self.parity = float(np.abs(raw[0].cpu().numpy() - expected).max())
        if self.parity > 1e-4:
            raise ValueError("SuperMimic export parity failed")

    def mlp(self, key, x):
        for i in (0, 2, 4, 6):
            name = f"{key}.mlp.net.{i}."
            x = F.linear(x, self.p[name + "weight"], self.p[name + "bias"])
            if i != 6:
                x = F.silu(x)
        return x

    def infer(self, obs, goal, anchor):
        x = torch.cat((goal, anchor), 1) * self.p["encoders.motion.scale"]
        z = self.mlp("encoders.motion", x).tanh()
        action = self.mlp("decoder", torch.cat((z, obs * self.p["decoder.scale"]), 1))
        return goal[:, :29] / self.scale + BOUND * action.tanh()

    def step(self, q, v, torso, frame, start):
        if self.mirror:
            q, v, torso = self.reflect.state(q, v, torso)
        align = yaw_matrix(torso) @ yaw_matrix(self.torso[frame]).mT
        self.align.copy_(torch.where(start[:, None, None], align, self.align))
        anchor = (torso.mT @ self.align @ self.torso[frame])[:, :, :2].flatten(1)
        self.raw.masked_fill_(start[:, None], 0)
        sample = torch.cat(
            (
                q[:, 7:] - self.q0,
                v[:, 6:],
                v[:, 3:6],
                -rotation(q[:, 3:7])[:, 2],
                self.raw,
            ),
            1,
        )
        hist = torch.cat((self.history[:, 1:], sample[:, None]), 1)
        self.history.copy_(torch.where(start[:, None, None], sample[:, None], hist))
        obs = torch.cat(
            [x.flatten(1) for x in self.history.split((29, 29, 3, 3, 29), dim=-1)], 1
        )
        goal = self.p["goals"][frame]
        raw = self.infer(obs, goal, anchor)
        return raw * self.scale - goal[:, :29]

    def assist(self, base, correction, blend):
        if self.mirror:
            base = self.reflect.joints(base)
        result = base.clone()
        result[:, self.limb] += correction[:, self.limb] * blend
        self.raw.copy_((result - self.q0) / self.scale)
        return self.reflect.joints(result) if self.mirror else result


class Reflection:
    """Map proprioception and actions across the robot sagittal plane."""

    def __init__(self, device):
        def opposite(name):
            if name.startswith("left_"):
                return name.replace("left_", "right_")
            return name.replace("right_", "left_")

        names = list(EXPECTED_DOF_NAMES)
        self.index = torch.tensor(
            [names.index(opposite(name)) for name in names], device=device
        )
        self.sign = torch.tensor(
            [-1.0 if "yaw" in name or "roll" in name else 1.0 for name in names],
            device=device,
        )
        self.vector = torch.tensor([1.0, -1.0, 1.0], device=device)
        self.quat = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)

    def joints(self, x):
        return x.index_select(-1, self.index) * self.sign

    def state(self, q, v, torso):
        return (
            torch.cat(
                (q[:, :3] * self.vector, q[:, 3:7] * self.quat, self.joints(q[:, 7:])),
                1,
            ),
            torch.cat(
                (
                    v[:, :3] * self.vector,
                    -v[:, 3:6] * self.vector,
                    self.joints(v[:, 6:]),
                ),
                1,
            ),
            torso * self.vector[:, None] * self.vector,
        )
