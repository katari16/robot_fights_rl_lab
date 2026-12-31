"""Load either released fighter onto either physical side with its statistics."""

import copy
import torch


def load_role(runner, checkpoint, source_role, target_role, kind="best_response"):
    if source_role not in ("ego", "opponent") or target_role not in ("ego", "opponent"):
        raise ValueError("Unknown policy role")
    state = checkpoint["model_state_dict"]
    # A shared decoder is legitimate only when both controllers use the same
    # frozen motor hierarchy and normalizers.
    for prefix in ("decoder", "prior"):
        current = getattr(runner.alg.policy, prefix).state_dict()
        for key, tensor in current.items():
            if not torch.equal(tensor, state[f"{prefix}.{key}"].to(tensor.device)):
                raise ValueError(f"Opponent has a different {prefix}; cannot share decoder")
        norm_name = f"{prefix}_obs_normalizer"
        for key, tensor in getattr(runner, norm_name).state_dict().items():
            if not torch.equal(tensor, checkpoint[f"{norm_name}_state_dict"][key].to(tensor.device)):
                raise ValueError(f"Opponent has different {prefix} normalization")
    # Preserve a plain actor template when switching between hierarchical and
    # original checkpoints in the same evaluator.
    if not hasattr(runner, "_plain_actor_template"):
        runner._plain_actor_template = copy.deepcopy(runner.alg.policy.taskpolicy_ego)
    actor = getattr(runner.alg.policy, f"taskpolicy_{target_role}")
    if hasattr(actor, "reset_options"):
        actor = copy.deepcopy(runner._plain_actor_template)
    # Keep ordinary actor Parameter identities: native optimizers already
    # reference them when a role is loaded for continuing flat-policy PPO.
    if kind == "average":
        key = "avg_model_state_dict" + ("_opponent" if source_role == "opponent" else "")
        actor.load_state_dict(checkpoint[key])
    else:
        prefix = f"taskpolicy_{source_role}."
        actor.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    actor.mirrored = checkpoint.get("mirrored", False) and source_role == "ego"
    if "option_policy" in checkpoint:
        if source_role != "ego" or kind != "best_response":
            raise ValueError("An option checkpoint contains only its trained ego selector")
        from options import OptionActor
        actor = OptionActor(actor, checkpoint["option_policy"]).to(next(actor.parameters()).device)
    setattr(runner.alg.policy, f"taskpolicy_{target_role}", actor)
    prefix = f"critic_{source_role}."
    getattr(runner.alg.policy, f"critic_{target_role}").load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})
    with torch.no_grad():
        getattr(runner.alg.policy, f"std_{target_role}").copy_(state[f"std_{source_role}"])
    for name in ("taskpolicy", "privileged"):
        getattr(runner, f"{name}_obs_normalizer_{target_role}").load_state_dict(checkpoint[f"{name}_obs_normalizer_{source_role}_state_dict"])


def reset_options(actor, done):
    if hasattr(actor, "reset_options"):
        actor.reset_options(done)
