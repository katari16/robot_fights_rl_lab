"""Bounded reference tracking and a training proxy for pad momentum in mjlab."""

import numpy as np

from fighter.specialists import SKILLS

# A residual of 0.6 in the upstream action coordinates corresponds to 0.045
# to 0.33 radians, depending on the joint. The existing motor limits still apply.
BOUND = 0.6
HORIZON = 8
LR = 5e-5


def residual_action(raw, goal, scale):
    return goal[..., :29] / scale + BOUND * np.tanh(raw)


def pad_bonus(before, after, mass, tip, center, half_size):
    """Approximate change in pad momentum along the reference direction.

    Free drift is not an impact. Compensate for pad damping and gate the
    estimate by distance to the pad surface. This term belongs only to the
    learned world model. Qualification uses measured MuJoCo contact forces.
    """
    import torch

    # 20 ms control period, 1.8 N s/m linear damping, gravity compensated.
    delta = mass * (after - before * torch.exp(-0.036 / mass))
    gap = (torch.abs(tip - center) - half_size).clamp_min(0)
    near = torch.exp(-gap.square().sum(-1) / 0.045**2).detach()
    return 0.06 * near * torch.tanh(delta / 0.5)


def install(session, skill, size):
    """Install on this trainer instance before either physics or imagination runs."""
    import torch
    from supermimic.envs.box import CONTACT_POINTS
    from supermimic.envs.tracking_env_cfg import TRACKED_BODIES
    from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse

    term = session.env.action_manager.get_term("joint_pos")
    scale = term._scale[0].detach().clone()
    if scale.shape != (29,) or not torch.all(scale > 0):
        raise ValueError("Unexpected action scale")
    # The first 29 goal values are reference joint positions relative to q0.
    # Route simulator collection, imagination and the export test through this
    # same forward function. The replay history retains the executed actions.
    forward = session.policy.forward

    def residual(obs_hist, goal, *args, **kwargs):
        raw = forward(obs_hist, goal, *args, **kwargs)
        return goal[..., :29] / scale + BOUND * torch.tanh(raw)

    session.policy.forward = residual
    link, offset = CONTACT_POINTS[(0, 1, 3)[SKILLS.index(skill)]]
    index = TRACKED_BODIES.index(link)
    offset = scale.new_tensor(offset)
    half = scale.new_tensor(size)
    # The upstream world model packs the free box after the 71 robot values.
    # Its context ends with the randomized pad mass and friction. Wrap the
    # imagined step without changing the simulator or the dynamics fitting loss.
    trainer = session.policy_trainer
    step = trainer.step_fn

    class ContactStep:
        term_names = (*step.term_names, "pad_momentum")

        def __call__(self, state, action, previous, context, ref):
            nxt, reward, terms, *rest = step(state, action, previous, context, ref)
            with torch.no_grad():
                bodies = session.wm.heads.robot_bodies(nxt)
                pos = bodies["pos"][:, index]
                tip = pos + quat_apply(bodies["quat"][:, index], offset.expand_as(pos))
                local = quat_apply_inverse(nxt[:, 74:78], tip - nxt[:, 71:74])
            bonus = pad_bonus(state[:, 78], nxt[:, 78], context[:, 33], local, 0, half)
            return nxt, reward + bonus, torch.cat([terms, bonus[None]]), *rest

    trainer.step_fn = ContactStep()
