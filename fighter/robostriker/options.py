"""A categorical strategy above immutable, state-reactive boxing skills.

Each skill predicts a motor latent from the *current* observation at 50 Hz.
The selector chooses a skill every 10 ticks. This is not joint playback.
"""

import copy
import torch
from torch import nn


def selector_network(width, count):
    model = nn.Sequential(nn.Linear(width + count, 256), nn.ELU(),
                          nn.Linear(256, 128), nn.ELU(), nn.Linear(128, count))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def league_probabilities(count, device):
    if count < 2:
        raise ValueError("Both original opponents must remain available")
    weights = torch.zeros(count, device=device)
    weights[:2] = .5 if count == 2 else .375
    recent = min(count-2, 2)
    if recent:
        weights[-recent:] = .25/recent
    return weights


def with_previous(obs, previous, count):
    return torch.cat((obs, torch.nn.functional.one_hot(previous, count).to(obs.dtype)), -1)


def choose_latent(experts, observation, choices):
    # Full dense batches are faster than many tiny indexed GEMMs on this GPU.
    values = torch.stack([expert(observation) for expert in experts], dim=1)
    return values[torch.arange(len(values), device=values.device), choices]


class OptionActor(nn.Module):
    """Deterministic inference adapter for the existing runner/evaluator."""

    def __init__(self, template, specification):
        super().__init__()
        self.names = specification["names"]
        self.period = specification["period"]
        self.experts = nn.ModuleList()
        mirrors = specification.get("expert_mirrors", [False]*len(self.names))
        for state, mirrored in zip(specification["expert_states"], mirrors):
            expert = copy.deepcopy(template)
            expert.load_state_dict(state)
            expert.mirrored = mirrored
            self.experts.append(expert)
        self.selector = selector_network(192, len(self.names))
        self.selector.load_state_dict(specification["selector_state"])
        self.requires_grad_(False)
        self.choices = None
        self.tick = 0
        self.counts = None
        self.forced_choice = None

    def select(self, observation):
        if self.choices is None or len(self.choices) != len(observation):
            self.choices = torch.zeros(len(observation), device=observation.device, dtype=torch.long)
            self.counts = torch.zeros(len(self.names), device=observation.device, dtype=torch.long)
            self.tick = 0
        if self.tick % self.period == 0:
            if self.forced_choice is None:
                self.choices = self.selector(with_previous(observation, self.choices, len(self.names))).argmax(-1)
            else:
                self.choices.fill_(self.forced_choice)
            self.counts += torch.bincount(self.choices, minlength=len(self.names))
        self.tick += 1
        return self.choices

    def forward(self, observation):
        if any(getattr(x, "mirrored", False) for x in self.experts):
            raise RuntimeError("Reflected skills require the complete symmetry.skill_action controller path")
        self.select(observation)
        return choose_latent(self.experts, observation, self.choices)

    def reset_options(self, done):
        # A bout ending midway through a decision interval uses the baseline
        # for the remaining ticks. The next interval makes a fresh choice.
        if self.choices is not None:
            self.choices[done] = 0


def update_selector(actor, critic, optimizer, batch, *, epochs=4, minibatch=4096,
                    entropy_coef=.01, target_kl=.02):
    obs, critic_obs, actions, logp, old_value, adv, returns = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    stats = []
    for _ in range(epochs):
        for index in torch.randperm(len(obs), device=obs.device).split(minibatch):
            dist = torch.distributions.Categorical(logits=actor(obs[index]))
            log_ratio = dist.log_prob(actions[index]) - logp[index]
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean()
            if not torch.isfinite(kl):
                raise FloatingPointError("Nonfinite option-policy divergence")
            if kl.item() > 1.5 * target_kl:
                return stats
            pg = -torch.minimum(adv[index]*ratio, adv[index]*ratio.clamp(.8, 1.2)).mean()
            value = critic(critic_obs[index]).squeeze(-1)
            # A new critic needs to fit the return scale before restrictive
            # value clipping would be appropriate.
            value_loss = (value - returns[index]).square().mean()
            entropy = dist.entropy().mean()
            loss = pg + .5 * value_loss - entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite option-policy loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 1., error_if_nonfinite=True)
            optimizer.step()
            stats.append(dict(policy_loss=pg.item(), value_loss=value_loss.item(), entropy=entropy.item(), kl=kl.item()))
    return stats


def accumulate_macro(total, reward, ended, done, discount):
    """Include a terminal reward, exclude all rewards after automatic reset."""
    return total + discount * reward * (~ended), ended | done
