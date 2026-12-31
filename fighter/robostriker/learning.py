"""Finite-bout PPO utilities for a frozen low-level motion hierarchy."""

import torch


def opponent_probabilities(count, original_weight, device):
    if count < 2:
        raise ValueError("Both original fighters must remain in the population")
    if original_weight is None or count == 2:
        return torch.full((count,), 1/count, device=device)
    if not 0 < original_weight <= 1:
        raise ValueError("Original-opponent weight must be in (0, 1]")
    weights = torch.full((count,), (1-original_weight)/(count-2), device=device)
    weights[:2] = original_weight/2
    return weights


def advantages(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """All bout endings are terminal; never bootstrap from an autoreset state."""
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        alive = (~dones[t]).to(rewards.dtype)
        delta = rewards[t] + gamma * next_value * alive - values[t]
        carry = delta + gamma * lam * alive * carry
        result[t] = carry
    return result, result + values


def ppo_update(actor, critic, log_std, optimizer, batch, *, epochs=4, minibatch=4096, anchor_weight=0.02, target_kl=0.02, entropy_coef=0.005):
    obs, critic_obs, actions, logp, old_value, adv, returns, anchor_mean = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    stats = []
    for _ in range(epochs):
        order = torch.randperm(len(obs), device=obs.device)
        for idx in order.split(minibatch):
            mean = actor(obs[idx])
            distribution = torch.distributions.Normal(mean, log_std.exp())
            new_logp = distribution.log_prob(actions[idx]).sum(-1)
            log_ratio = new_logp - logp[idx]
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean()
            if not torch.isfinite(kl):
                raise FloatingPointError("Nonfinite PPO divergence")
            if kl.item() > 1.5 * target_kl:
                return stats
            pg = -torch.minimum(adv[idx] * ratio, adv[idx] * ratio.clamp(0.8, 1.2)).mean()
            value = critic(critic_obs[idx]).squeeze(-1)
            clipped = old_value[idx] + (value - old_value[idx]).clamp(-0.2, 0.2)
            value_loss = torch.maximum((value - returns[idx]).square(), (clipped - returns[idx]).square()).mean()
            anchor_loss = (mean - anchor_mean[idx]).square().mean()
            entropy = distribution.entropy().sum(-1).mean()
            loss = pg + value_loss + anchor_weight * anchor_loss - entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), log_std], 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.append({"policy_loss": pg.item(), "value_loss": value_loss.item(), "anchor_loss": anchor_loss.item(), "kl": kl.item(), "grad_norm": grad.item()})
    return stats
