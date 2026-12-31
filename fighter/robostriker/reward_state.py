"""Keep the preview's punch state local to each robot and each bout."""


class AgentRewardView:
    def __init__(self, env, agent):
        object.__setattr__(self, "env", env)
        if not hasattr(env, "local_punch_states"):
            env.local_punch_states = {}
        object.__setattr__(self, "state", env.local_punch_states.setdefault(agent, {}))

    def __getattr__(self, name):
        if name.startswith("_complete_punch_"):
            if name not in self.state:
                raise AttributeError(name)
            return self.state[name]
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if not name.startswith("_complete_punch_"):
            raise AttributeError(f"Unexpected reward state: {name}")
        self.state[name] = value


def isolated_punch_reward(env, asset_cfg, max_steps=40, v_start_thresh=0.75,
                          base_reward=1.0, retract_ratio=0.3, dist_rescale=True,
                          min_dist=0.5, max_dist=1.0, scale=0.04, penalty_shift=1.01):
    from whole_body_tracking.tasks.combat.mdp.rewards import complete_punch_reward
    return complete_punch_reward(AgentRewardView(env, asset_cfg.name), asset_cfg=asset_cfg,
                                 max_steps=max_steps, v_start_thresh=v_start_thresh,
                                 base_reward=base_reward, retract_ratio=retract_ratio,
                                 dist_rescale=dist_rescale, min_dist=min_dist, max_dist=max_dist,
                                 scale=scale, penalty_shift=penalty_shift)


def reset_punch_state(env, env_ids):
    for state in getattr(env, "local_punch_states", {}).values():
        for value in state.values():
            value[env_ids] = 0
