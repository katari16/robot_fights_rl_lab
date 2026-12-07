"""Isaac Lab 2.3 adapter for the pinned preview, without changing its dynamics."""

from whole_body_tracking.tasks.combat.combat_env import HumanoidCombatEnv


def termination_flags(manager):
    # 2.1 used a private dict; 2.3 stores a tensor. The public accessor is
    # stable, and clones preserve terminal evidence through automatic reset.
    return {name: manager.get_term(name).clone() for name in manager.active_terms}


class CompatibleCombatEnv(HumanoidCombatEnv):
    def step(self, actions):
        result = super().step(actions)
        self.physics_error_guard.check()
        return result

    def close(self):
        guard = getattr(self, "physics_error_guard", None)
        if guard is not None:
            guard.close()
            del self.physics_error_guard
        super().close()

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        from reward_state import reset_punch_state
        reset_punch_state(self, env_ids)

    def _get_dones(self):
        reset = {agent: manager.compute() for agent, manager in self.termination_managers.items()}
        timeouts = {agent: manager.time_outs for agent, manager in self.termination_managers.items()}
        for agent, manager in self.termination_managers.items():
            self.extras[agent]["dones"] = termination_flags(manager)
        return reset, timeouts
