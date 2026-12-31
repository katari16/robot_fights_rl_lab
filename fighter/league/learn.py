"""Two independent RL learners for complete G1 matches."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fighter.league.arena import ACTIONS, WIDTH


def network(outputs):
    return nn.Sequential(
        nn.Linear(WIDTH, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, outputs),
    )


def weights(net):
    return tuple(p.detach().cpu().numpy().copy() for p in net.parameters())


def from_reference(reference):
    model = network(len(ACTIONS))
    with torch.no_grad():
        for param, array in zip(model.parameters(), reference, strict=True):
            if param.ndim == 2 and param.shape[1] == WIDTH:
                param.zero_()
                param[:, :108].copy_(torch.as_tensor(array))
            else:
                param.copy_(torch.as_tensor(array))
    return model


def descent(opt, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(
        opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True
    )
    opt.step()


def transitions(episodes):
    # A decision lasts from 10 to several hundred 50 Hz ticks. Use a time
    # discount with a ~28 s half-life and score the contact plus terminal return.
    for e in episodes:
        x, a, r, ticks = zip(*e, strict=True)
        obs = torch.from_numpy(np.stack(x))
        discount = torch.pow(0.9995, torch.tensor(ticks))
        discount[-1] = 0.0
        yield obs, torch.tensor(a), torch.tensor(r, dtype=torch.float32) / 5, discount


class PPO:
    """On-policy clipped actor critic, warm-started from the old fighter."""

    def __init__(self, reference):
        self.actor = from_reference(reference)
        self.value = network(1)
        self.opt = torch.optim.Adam(
            [*self.actor.parameters(), *self.value.parameters()], lr=0.0004
        )
        self.entropy = 0.017

    def explore(self, decisions):
        return -1.0

    def update(self, episodes):
        data = []
        with torch.no_grad():
            for x, a, r, g in transitions(episodes):
                v = self.value(x).flatten()
                delta = r + g * v.roll(-1) - v
                adv = delta.clone()
                for j in reversed(range(len(r) - 1)):
                    adv[j] += g[j] * 0.96 * adv[j + 1]
                data.append((x, a, adv, adv + v))
            x, a, adv, returns = [torch.cat(items) for items in zip(*data, strict=True)]
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
            old = torch.distributions.Categorical(logits=self.actor(x)).log_prob(a)
        for _ in range(5):
            dist = torch.distributions.Categorical(logits=self.actor(x))
            lr = dist.log_prob(a) - old
            kl = (lr.exp() - 1 - lr).mean()
            if kl.item() > 0.025:
                break
            ratio = lr.exp()
            pg = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            vf = F.mse_loss(self.value(x).flatten(), returns)
            entropy = dist.entropy().mean()
            descent(self.opt, pg + 0.5 * vf - self.entropy * entropy)
        return {"kl": kl.item(), "entropy": entropy.item(), "value_loss": vf.item()}

    def save(self):
        return {
            "actor": self.actor.state_dict(),
            "value": self.value.state_dict(),
            "optimizer": self.opt.state_dict(),
            "entropy": self.entropy,
        }

    def restore(self, d):
        self.actor.load_state_dict(d["actor"])
        self.value.load_state_dict(d["value"])
        self.opt.load_state_dict(d["optimizer"])
        self.entropy = d["entropy"]


def multistep(episodes, n=3):
    """Truncate the bootstrap at the terminal decision of each bout."""
    blocks = []
    for x, a, r, g in transitions(episodes):
        returns = torch.zeros_like(r)
        factor = torch.ones_like(r)
        for i in range(n):
            returns += factor * r.roll(-i)
            factor *= g.roll(-i)
        blocks.append((x, a, returns, factor, x.roll(-n, 0)))
    return tuple(torch.cat(c) for c in zip(*blocks, strict=True))


class DoubleQ:
    """Off-policy three-decision Double DQN with a slow target and bounded replay."""

    def __init__(self, reference):
        self.actor = network(len(ACTIONS))
        self.target = copy.deepcopy(self.actor).requires_grad_(False)
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=0.0005)
        self.replay = None
        self.floor = 0.09

    def explore(self, decisions):
        return max(self.floor, 0.65 * np.exp(-decisions / 18000))

    def update(self, episodes):
        block = multistep(episodes)
        if self.replay is None:
            self.replay = block
        else:
            self.replay = tuple(
                torch.cat((old, new))[-32768:].clone()
                for old, new in zip(self.replay, block, strict=True)
            )
        for _ in range(min(64, max(8, len(block[0]) // 16))):
            i = torch.randint(len(self.replay[0]), (128,))
            x, a, r, g, y = (col[i] for col in self.replay)
            with torch.no_grad():
                best = self.actor(y).argmax(1, keepdim=True)
                target = r + g * self.target(y).gather(1, best).flatten()
            pred = self.actor(x).gather(1, a[:, None]).flatten()
            loss = F.smooth_l1_loss(pred, target)
            descent(self.opt, loss)
            with torch.no_grad():
                for p, q in zip(
                    self.target.parameters(), self.actor.parameters(), strict=True
                ):
                    p.lerp_(q, 0.01)
        return {"td_loss": loss.item(), "replay": len(self.replay[0])}

    def save(self):
        return {
            "actor": self.actor.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.opt.state_dict(),
            "replay": self.replay,
            "floor": self.floor,
        }

    def restore(self, d):
        self.actor.load_state_dict(d["actor"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["optimizer"])
        self.replay = d["replay"]
        self.floor = d["floor"]


class Paired:
    """Learn action rankings from matched counterfactual simulation returns."""

    def __init__(self, reference, *, choices=None, initial=None):
        if choices is None:
            choices = len(ACTIONS)
        if initial is None:
            initial = ACTIONS.index("left_punch")
        self.actor = network(choices)
        with torch.no_grad():
            # Start with the strongest fixed move or a specified fallback.
            self.actor[-1].weight.zero_()
            self.actor[-1].bias.zero_()
            self.actor[-1].bias[initial] = 0.55
            # Give the network resolution within the narrow starting range.
            self.actor[0].weight[:8].zero_()
            self.actor[0].weight[:8, 183] = 15.0
            self.actor[0].bias[:8].copy_(-15 * torch.linspace(0.54, 0.76, 8))
        self.opt = torch.optim.AdamW(self.actor.parameters(), lr=0.00035)
        self.replay = None

    def explore(self, decisions):
        return "one_alternative"

    def update(self, episodes):
        pairs = []
        for base, alt in zip(episodes[::2], episodes[1::2], strict=True):
            for j, (left, right) in enumerate(zip(base, alt, strict=False)):
                if left[1] == right[1]:
                    continue
                if not np.allclose(left[0], right[0], atol=1e-5):
                    raise ValueError(
                        "Counterfactual state differs before the intervention"
                    )
                delta = sum(r[2] for r in alt[j:]) - sum(r[2] for r in base[j:])
                pairs.append((left[0], left[1], right[1], delta))
                break
        if not pairs:
            return {"comparisons": 0}
        x, a, b, d = zip(*pairs, strict=True)
        block = (
            torch.from_numpy(np.stack(x)),
            torch.tensor(a),
            torch.tensor(b),
            torch.tensor(d, dtype=torch.float32),
        )
        if self.replay is None:
            self.replay = block
        else:
            self.replay = tuple(
                torch.cat((old, new))[-8192:].clone()
                for old, new in zip(self.replay, block, strict=True)
            )
        for _ in range(4):
            i = torch.randint(len(self.replay[0]), (64,))
            x, a, b, d = (col[i] for col in self.replay)
            scores = self.actor(x)
            margin = scores.gather(1, b[:, None]) - scores.gather(1, a[:, None])
            # A tie is weak evidence. Temper targets to avoid unbounded logits.
            target = 0.5 + 0.45 * torch.tanh(d / 3)
            ce = F.binary_cross_entropy_with_logits(
                margin.flatten(), target, reduction="none"
            )
            loss = (
                ce * (0.12 + 0.88 * (d.abs() / 5).clamp(max=1))
            ).mean() + 0.002 * scores.square().mean()
            descent(self.opt, loss)
        return {
            "comparisons": len(pairs),
            "replay": len(self.replay[0]),
            "ranking_loss": loss.item(),
        }

    def save(self):
        return {
            "actor": self.actor.state_dict(),
            "optimizer": self.opt.state_dict(),
            "replay": self.replay,
        }

    def restore(self, d):
        self.actor.load_state_dict(d["actor"])
        self.opt.load_state_dict(d["optimizer"])
        self.replay = d["replay"]


METHODS = {"ppo": PPO, "doubleq": DoubleQ, "paired": Paired}
