"""Basic math primitives for Isaac Lab: normalization, random floats, copysign, seeding."""

import torch


@torch.jit.script
def normalize(x, eps: float = 1e-9):
    return x / x.norm(p=2, dim=-1).clamp(min=eps, max=None).unsqueeze(-1)


