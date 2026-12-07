"""Reconstruct a motion discriminator from the authors' boxing trajectories.

Both data sources use body-frame root angular velocity and absolute joint
angles, in oldest-to-newest temporal order. No transition crosses a reset.
This initializes a new discriminator; it does not recover the missing weights.
"""

import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def inverse_rotate(quat, vector):
    q = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    xyz = -q[..., 1:]
    cross = 2 * torch.cross(xyz, vector, dim=-1)
    return vector + q[..., :1] * cross + torch.cross(xyz, cross, dim=-1)


def reference_features(data):
    if float(np.asarray(data["fps"]).reshape(-1)[0]) != 50:
        raise ValueError("AMP references must match the 50 Hz control rate")
    quat = torch.from_numpy(data["body_quat_w"][:, 0]).float()
    angular = torch.from_numpy(data["body_ang_vel_w"][:, 0]).float()
    pos = torch.from_numpy(data["joint_pos"]).float()
    vel = torch.from_numpy(data["joint_vel"]).float()
    if pos.shape[1] != 29 or pos.shape != vel.shape:
        raise ValueError("Reference joint order must be the released 29-DoF G1 order")
    single = torch.cat((inverse_rotate(quat, angular), pos, vel), dim=-1)
    return torch.stack((single[:-1], single[1:]), dim=1)


class MotionStyle:
    def __init__(self, env, motion_dir, state=None, reflection=None):
        from rsl_rl.modules.amp_discriminator import AMPDiscriminator
        self.env = env
        self.reflection = reflection
        frames = []
        self.sources = {}
        for path in sorted(Path(motion_dir).glob("*.npz")):
            self.sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                frames.append(reference_features(data))
        if not frames:
            raise ValueError("No boxing references available")
        pairs = torch.cat(frames).to(env.device)
        if not torch.isfinite(pairs).all():
            raise ValueError("Nonfinite boxing reference")
        self.mean = pairs.flatten(0, 1).mean(0)
        self.std = pairs.flatten(0, 1).std(0).clamp_min(0.05)
        self.demo = self.normalize(pairs)
        self.network = AMPDiscriminator(122, [1024, 1024, 512], "relu").to(env.device)
        # A newly reconstructed discriminator should initially be uncertain,
        # rather than assign extreme rewards from a random output projection.
        torch.nn.init.uniform_(self.network.trunk[-1].weight, -0.01, 0.01)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=5e-5, weight_decay=1e-4)
        self.replay = torch.empty((100000, 122), device=env.device)
        self.replay_count = self.replay_cursor = 0
        if state is not None:
            if state["sources"] != self.sources:
                raise ValueError("Motion reference hashes changed")
            self.network.load_state_dict(state["network"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.mean = state["mean"].to(env.device)
            self.std = state["std"].to(env.device)
            if self.mean.shape != (61,) or self.std.shape != (61,) or not torch.isfinite(self.mean).all() or not (torch.isfinite(self.std) & (self.std >= 0.05)).all():
                raise ValueError("Invalid saved motion normalization")
            self.demo = self.normalize(pairs)
        self.previous = self.current()
        self.pending = []
        self.last_reward = None

    def normalize(self, pairs):
        return ((pairs-self.mean)/self.std).clamp(-10, 10).flatten(1)

    def current(self):
        robot = self.env.scene["robot_A"]
        if self.reflection is not None:
            r = self.reflection
            return torch.cat((robot.data.root_ang_vel_b*r.axial, robot.data.joint_pos[:,r.joints]*r.sign,
                              robot.data.joint_vel[:,r.joints]*r.sign), dim=-1).detach().clone()
        return torch.cat((robot.data.root_ang_vel_b, robot.data.joint_pos, robot.data.joint_vel), dim=-1).detach().clone()

    @torch.no_grad()
    def reward_before_reset(self):
        current = self.current()
        features = self.normalize(torch.stack((self.previous, current), dim=1))
        self.pending.append(features)
        self.previous = current
        # Equivalent to -log(1-sigmoid(logit)), with a finite upper bound.
        self.last_reward = F.softplus(self.network(features).squeeze(-1)).clamp(max=9.21034)
        return self.last_reward

    @torch.no_grad()
    def after_step(self, done):
        # env.step has now installed the reset state. Prevent a fake temporal
        # transition from a falling body into the next bout's standing pose.
        if done.any():
            self.previous[done] = self.current()[done]

    def update(self, updates=8, batch_size=512):
        agent = torch.cat(self.pending)
        self.pending = []
        records = []
        for _ in range(updates):
            positive = self.demo[torch.randint(len(self.demo), (batch_size,), device=agent.device)].detach().requires_grad_(True)
            negative = agent[torch.randint(len(agent), (batch_size,), device=agent.device)]
            if self.replay_count:
                replay = self.replay[torch.randint(self.replay_count, (batch_size,), device=agent.device)]
                negative = torch.cat((negative, replay))
            real = self.network(positive).squeeze(-1)
            fake = self.network(negative).squeeze(-1)
            classification = F.softplus(-real).mean() + F.softplus(fake).mean()
            gradient = torch.autograd.grad(real.sum(), positive, create_graph=True)[0]
            penalty = gradient.square().sum(-1).mean()
            loss = 5 * classification + 5 * penalty + 0.01 * self.network.trunk[-1].weight.square().sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite motion discriminator loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 50., error_if_nonfinite=True)
            self.optimizer.step()
            records.append({"loss": loss.item(), "real_accuracy": (real>0).float().mean().item(),
                            "fake_accuracy": (fake<0).float().mean().item(), "gradient_penalty": penalty.item()})
        with torch.no_grad():
            if len(agent) > len(self.replay):
                agent = agent[-len(self.replay):]
            indices = (torch.arange(len(agent), device=agent.device) + self.replay_cursor) % len(self.replay)
            self.replay[indices] = agent
            self.replay_cursor = int((self.replay_cursor + len(agent)) % len(self.replay))
            self.replay_count = min(len(self.replay), self.replay_count + len(agent))
        return {key: sum(r[key] for r in records)/len(records) for key in records[0]}

    def state_dict(self):
        return {"network": self.network.state_dict(), "optimizer": self.optimizer.state_dict(),
                "mean": self.mean, "std": self.std, "sources": self.sources,
                "features": "root angular velocity in body frame, absolute joint position, joint velocity; previous/current"}
