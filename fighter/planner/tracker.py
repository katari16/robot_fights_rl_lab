"""Vectorized inference for the pinned GigaBrain G1 ONNX pair.

The exports have a fixed batch of one. Use the same linear maps, rolling
attention cache, RoPE tables and reference coordinates in batched Torch.
"""

import hashlib
import json

import numpy as np
import onnx
import torch
from evaluation.run import (
    ACTION_SCALE,
    DEFAULT_ANGLES,
    HARDWARE_TO_POLICY,
    MUJOCO_TO_WBC_POLICY,
)
from torch.nn import functional as F

from fighter.controller import MODEL_DIR
from fighter.model import library
from fighter.planner import CLIPS


def clips():
    from fighter.league.footwork import SEGMENT, reference
    from fighter.specialists.mirror import mirrored
    from fighter.specialists.train import reference as retime

    motions = library()
    step = reference(*SEGMENT)
    if (
        hashlib.sha256(step.tobytes()).hexdigest()
        != "e783ce692fb2690c84e975d7041de4b1e5f8f6f3b68eb74db7ede32dfa404807"
    ):
        raise ValueError("Unexpected walk clip")
    from .footwork import variants

    for name, q in (
        ("left_punch", retime("left_punch", 1.5)[0]),
        ("right_punch", mirrored(1.3)),
        ("step_forward", step),
        *variants(step).items(),
    ):
        motions[name] = {
            "joint_pos": q[:, 7:],
            "body_pos": q[:, :3],
            "body_quat": q[:, 3:7],
        }
    return motions


def rotation(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


def heading(q):
    front = rotation(q)[..., :2, 0]
    c, s = F.normalize(front, dim=-1).unbind(-1)
    z = torch.zeros_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, z + 1), -1).unflatten(-1, (3, 3))


def weights(name, device):
    path = MODEL_DIR / f"policy_{name}.onnx"
    expected = json.loads((MODEL_DIR / "provenance.json").read_text())["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
        raise ValueError(f"GigaBrain export changed: {path.name}")
    graph = onnx.load(path).graph

    def tensor(item):
        return torch.as_tensor(onnx.numpy_helper.to_array(item).copy(), device=device)

    params = {item.name: tensor(item) for item in graph.initializer}
    if name == "encoder":
        return [
            (params[n.input[1]], params[n.input[2]])
            for n in graph.node
            if n.op_type == "Gemm"
        ]
    matrix = [
        params[n.input[1]]
        for n in graph.node
        if n.op_type == "MatMul" and n.input[1] in params
    ]
    freq = next(
        tensor(n.attribute[0].t) for n in graph.node if n.name == "/rope/Constant_2"
    )
    return (
        matrix,
        {k.removeprefix("module.decoders.g1_dyn."): v for k, v in params.items()},
        freq.reshape(1, 1, 1, 64),
    )


class Tracker:
    def __init__(self, count, device, motions=None, *, range_step=False):
        self.encoder = weights("encoder", device)
        self.matrix, self.bias, self.freq = weights("decoder", device)
        self.device = device
        self.count = count

        def tensor(a):
            return torch.as_tensor(a, device=device, dtype=torch.float32)

        self.default, self.scale = tensor(DEFAULT_ANGLES), tensor(ACTION_SCALE)
        self.to_policy = torch.tensor(MUJOCO_TO_WBC_POLICY, device=device)
        self.to_motor = torch.tensor(HARDWARE_TO_POLICY, device=device)
        self.sign = tensor([-1.0, 1.0] * 32)
        self.swaps = torch.arange(64, device=device) ^ 1
        self.indices = torch.arange(32, device=device)
        self.cache = torch.zeros(6, 2, count, 4, 32, 64, device=device)
        self.position = torch.zeros(count, device=device)
        self.last = torch.zeros(count, 29, device=device)
        self.axes = torch.eye(3, device=device).repeat(count, 1, 1)
        self.skill = torch.zeros(count, dtype=torch.long, device=device)
        self.frame = torch.zeros_like(self.skill)
        motions = clips() if motions is None else motions
        self.length = torch.tensor(
            [len(motions[a]["joint_pos"]) for a in CLIPS], device=device
        )
        self.offset = self.length.cumsum(0) - self.length
        self.future = torch.arange(10, device=device)

        def pack(key):
            return tensor(np.concatenate([motions[a][key] for a in CLIPS]))

        self.joints = pack("joint_pos")[:, self.to_policy]
        self.rot = rotation(pack("body_quat"))
        self.pos = pack("body_pos")
        self.short = None
        if range_step:
            from .footwork import adjust_step

            self.short = torch.zeros_like(self.skill, dtype=torch.bool)
            self.opposite = torch.arange(count, device=device) ^ 1
            index = CLIPS.index("step_forward")
            start = int(self.offset[index])
            size = int(self.length[index])
            original = self.joints, self.rot, self.pos
            self.joints, self.pos = self.joints.clone(), self.pos.clone()
            adjust_step(self, 0.43)
            self.short_offset = len(self.joints) - start
            self.joints, self.rot, self.pos = [
                torch.cat((base, variant[start : start + size]))
                for base, variant in zip(
                    original, (self.joints, self.rot, self.pos), strict=True
                )
            ]

    def reset(self):
        self.position.zero_()
        self.cache.zero_()
        self.last.zero_()
        self.skill.zero_()
        if self.short is not None:
            self.short.zero_()
        self.frame.zero_()

    def start(self, q, skill, mask):
        self.axes.copy_(torch.where(mask[:, None, None], heading(q[:, 3:7]), self.axes))
        self.frame.masked_fill_(mask, 0)
        self.skill.copy_(torch.where(mask, skill, self.skill))
        if self.short is not None:
            from .footwork import use_short_step

            self.short.copy_(
                torch.where(mask, use_short_step(q, skill, self.opposite), self.short)
            )

    def busy(self):
        return (self.skill != 0) & (self.frame < self.length[self.skill])

    def inputs(self, q):
        # Matrices act on column vectors. Local row vectors use right multiplication.
        orient = self.axes.mT @ rotation(q[:, 3:7])
        frame = torch.minimum(self.frame, self.length[self.skill] - 1)
        offset = self.offset[self.skill]
        if self.short is not None:
            offset = offset + self.short.long() * self.short_offset
        ix = offset[:, None] + torch.minimum(
            frame[:, None] + self.future, self.length[self.skill, None] - 1
        )
        prev = offset + (frame - 1).clamp_min(0)
        rel = orient.mT[:, None] @ self.rot[ix]
        delta = (self.pos[ix] - self.pos[prev, None]) @ self.rot[prev]
        # The benchmark selects mode 1. Its export masks the robot-relative
        # position block (selector <= 0), while preserving reference offsets.
        joints = self.joints[ix]
        if hasattr(self, "defense"):
            joints = joints + self.defense[:, None, :]
        encoded = torch.cat(
            (
                joints,
                rel[..., :2].flatten(2),
                delta,
                torch.zeros_like(delta),
                -self.rot[ix][:, :, 2],
            ),
            2,
        ).flatten(1)
        for w, b in self.encoder[:-1]:
            encoded = F.silu(F.linear(encoded, w, b))
        return F.linear(encoded, *self.encoder[-1])

    def decode(self, obs):
        def linear(x, i, key):
            return torch.addmm(self.bias[key + ".bias"], x, self.matrix[i])

        def norm(x, key):
            return F.layer_norm(
                x, (256,), self.bias[key + ".weight"], self.bias[key + ".bias"]
            )

        x = linear(obs, 0, "input_projection")
        angle = self.position[:, None, None, None] * self.freq
        co, si = angle.cos(), angle.sin() * self.sign
        mask = (
            self.indices[None, None, None, :] >= 31 - self.position[:, None, None, None]
        )
        for layer in range(6):
            i = 4 * layer + 1
            key = f"layers.{layer}."
            q, k, v = (
                linear(norm(x, key + "attn_norm"), i, key + "attn.qkv")
                .reshape(self.count, 3, 4, 1, 64)
                .unbind(1)
            )
            q = q * co + q.index_select(-1, self.swaps) * si
            k = k * co + k.index_select(-1, self.swaps) * si
            keys = torch.cat((self.cache[layer, 0, :, :, 1:], k), 2)
            values = torch.cat((self.cache[layer, 1, :, :, 1:], v), 2)
            self.cache[layer, 0].copy_(keys)
            self.cache[layer, 1].copy_(values)
            ctx = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            x = x + linear(ctx.reshape(self.count, 256), i + 1, key + "attn.output")
            h = linear(norm(x, key + "ffn_norm"), i + 2, key + "ffn.0")
            x = x + linear(F.silu(h), i + 3, key + "ffn.3")
        self.position.add_(1)
        return linear(norm(x, "final_norm"), 25, "action_head")

    def step(self, q, v):
        token = self.inputs(q)
        obs = torch.cat(
            (
                v[:, 3:6],
                (q[:, 7:] - self.default)[:, self.to_policy],
                v[:, 6:][:, self.to_policy],
                self.last,
                -rotation(q[:, 3:7])[:, 2],
                token,
            ),
            1,
        )
        self.last.copy_(self.decode(obs))
        self.frame.add_(1)
        return self.default + self.last[:, self.to_motor] * self.scale
